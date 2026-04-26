"""
VizDoom World Explorer Benchmark v5 — Multi-Agent + Video Recording

基于 v2 的二元新颖性标签体系，新增：
- 人工操控模式（HumanAgent, pynput 键盘监听）
- API 模型模式（APIAgent, 支持 OpenAI + Anthropic）
- MP4 视频录制（imageio + ffmpeg）
- 批量采样 + 跨局合并统计
- DoomEnv 增加画面捕获（RGB24 screen buffer）
- 触发条件（满足任意一条即为 novel）：
    1. 进入新区域（位置落入未访问过的网格格子）
    2. 拾取物品（item_count 增加）
    3. 发现密道（secret_count 增加）
    4. 击杀敌人（kill_count 增加）
    5. 获得新武器（selected_weapon 变为之前没见过的 ID）
- 输出 JSON 更轻量，适合大规模采集和作为训练/评估数据集
"""
"""

import os
import sys
import io
import json
import time
import base64
import argparse
import importlib.util
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# VizDoom
# ---------------------------------------------------------------------------
try:
    import vizdoom as vzd
    DOOM_AVAILABLE = True
except ImportError:
    DOOM_AVAILABLE = False
    print("Error: vizdoom not installed. Run: pip install vizdoom")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 可选依赖（graceful degradation）
# ---------------------------------------------------------------------------
try:
    from pynput import keyboard as kb
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False

try:
    import imageio.v3 as iio
    from imageio import get_writer as _iio_get_writer
    IMAGEIO_AVAILABLE = True
except ImportError:
    try:
        import imageio
        _iio_get_writer = imageio.get_writer
        IMAGEIO_AVAILABLE = True
    except ImportError:
        IMAGEIO_AVAILABLE = False

try:
    import openai as _openai_mod
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic as _anthropic_mod
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# ---------------------------------------------------------------------------
# 自动检测场景目录
# ---------------------------------------------------------------------------
VIZDOOM_SCENARIOS_DIR = None
_vd_path = os.path.dirname(importlib.util.find_spec("vizdoom").origin)
_candidate = os.path.join(_vd_path, "scenarios")
if os.path.isdir(_candidate):
    VIZDOOM_SCENARIOS_DIR = _candidate

BUILTIN_SCENARIOS = {
    "basic":             {"cfg": "basic.cfg"},
    "deadly_corridor":   {"cfg": "deadly_corridor.cfg"},
    "deathmatch":        {"cfg": "deathmatch.cfg"},
    "defend_the_center": {"cfg": "defend_the_center.cfg"},
    "defend_the_line":   {"cfg": "defend_the_line.cfg"},
    "health_gathering":  {"cfg": "health_gathering.cfg"},
    "my_way_home":       {"cfg": "my_way_home.cfg"},
    "predict_position":  {"cfg": "predict_position.cfg"},
    "take_cover":        {"cfg": "take_cover.cfg"},
}

# ---------------------------------------------------------------------------
# 标准按钮和游戏变量
# ---------------------------------------------------------------------------
STANDARD_BUTTONS = [
    vzd.Button.MOVE_FORWARD,
    vzd.Button.MOVE_BACKWARD,
    vzd.Button.MOVE_LEFT,
    vzd.Button.MOVE_RIGHT,
    vzd.Button.TURN_LEFT,
    vzd.Button.TURN_RIGHT,
    vzd.Button.ATTACK,
]

BUTTON_LABELS = [
    "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_LEFT", "MOVE_RIGHT",
    "TURN_LEFT", "TURN_RIGHT", "ATTACK",
]

STANDARD_VARIABLES = [
    vzd.GameVariable.POSITION_X,
    vzd.GameVariable.POSITION_Y,
    vzd.GameVariable.POSITION_Z,
    vzd.GameVariable.ANGLE,
    vzd.GameVariable.HEALTH,
    vzd.GameVariable.ARMOR,
    vzd.GameVariable.SELECTED_WEAPON,
    vzd.GameVariable.SELECTED_WEAPON_AMMO,
    vzd.GameVariable.KILLCOUNT,
    vzd.GameVariable.ITEMCOUNT,
    vzd.GameVariable.SECRETCOUNT,
    vzd.GameVariable.DAMAGECOUNT,
]

RESOLUTION_MAP = {
    "160x120": vzd.ScreenResolution.RES_160X120,
    "320x240": vzd.ScreenResolution.RES_320X240,
    "640x480": vzd.ScreenResolution.RES_640X480,
}

GRID_CELL_SIZE = 32


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class State:
    """一帧游戏状态（含可选画面帧）"""
    position: Dict[str, float]
    angle: float
    health: float
    armor: float
    weapon: int
    weapon_ammo: int
    kill_count: int
    item_count: int
    secret_count: int
    damage_count: int
    frame: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> Dict:
        return {
            "position": self.position,
            "angle": round(self.angle, 2),
            "health": self.health,
            "armor": self.armor,
            "weapon": self.weapon,
            "weapon_ammo": self.weapon_ammo,
            "kill_count": self.kill_count,
            "item_count": self.item_count,
            "secret_count": self.secret_count,
            "damage_count": self.damage_count,
        }

    def to_text_summary(self) -> str:
        """生成供 API Agent 使用的文本状态描述"""
        pos = self.position
        lines = [
            f"Position: ({pos['x']:.1f}, {pos['y']:.1f}, {pos['z']:.1f})",
            f"Angle: {self.angle:.1f}",
            f"Health: {self.health:.0f}, Armor: {self.armor:.0f}",
            f"Weapon: {self.weapon}, Ammo: {self.weapon_ammo}",
            f"Kills: {self.kill_count}, Items: {self.item_count}, Secrets: {self.secret_count}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 环境封装
# ---------------------------------------------------------------------------

class DoomEnv:
    """VizDoom 环境封装（含 screen buffer 读取）"""

    def __init__(
        self,
        scenario: str = "defend_the_center",
        config_path: Optional[str] = None,
        window: bool = False,
        timeout: int = 2100,
        seed: Optional[int] = None,
        resolution: str = "320x240",
        human_mode: bool = False,
    ):
        if config_path and os.path.exists(config_path):
            cfg = config_path
        elif scenario in BUILTIN_SCENARIOS and VIZDOOM_SCENARIOS_DIR:
            cfg = os.path.join(VIZDOOM_SCENARIOS_DIR, BUILTIN_SCENARIOS[scenario]["cfg"])
        else:
            raise FileNotFoundError(f"Unknown scenario '{scenario}'")

        self.scenario = scenario
        self.human_mode = human_mode
        self.game = vzd.DoomGame()
        self.game.load_config(cfg)

        # 清除 cfg 自带的按钮/变量，按统一顺序重新添加，确保索引一致
        self.game.clear_available_buttons()
        for btn in STANDARD_BUTTONS:
            self.game.add_available_button(btn)

        self.game.clear_available_game_variables()
        for var in STANDARD_VARIABLES:
            self.game.add_available_game_variable(var)

        self.game.set_screen_resolution(
            RESOLUTION_MAP.get(resolution, vzd.ScreenResolution.RES_320X240)
        )
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_window_visible(window)
        self.game.set_episode_timeout(timeout)
        self.game.set_mode(vzd.Mode.PLAYER)

        if seed is not None:
            self.game.set_seed(seed)

        self.game.init()
        self.action_dim = len(STANDARD_BUTTONS)
        self.buttons = [b.name for b in self.game.get_available_buttons()]

    def reset(self) -> State:
        self.game.new_episode()
        return self._read_state()

    def step(self, action: List[int]) -> Tuple[float, bool, State]:
        reward = self.game.make_action(action)
        if self.human_mode:
            time.sleep(1.0 / 35)
        done = self.game.is_episode_finished()
        state = self._read_state() if not done else self._dead_state()
        return float(reward), done, state

    def _read_state(self) -> State:
        g = self.game
        gs = g.get_state()
        frame = None
        if gs and gs.screen_buffer is not None:
            frame = gs.screen_buffer.copy()

        return State(
            position={
                "x": float(g.get_game_variable(vzd.GameVariable.POSITION_X)),
                "y": float(g.get_game_variable(vzd.GameVariable.POSITION_Y)),
                "z": float(g.get_game_variable(vzd.GameVariable.POSITION_Z)),
            },
            angle=float(g.get_game_variable(vzd.GameVariable.ANGLE)),
            health=float(g.get_game_variable(vzd.GameVariable.HEALTH)),
            armor=float(g.get_game_variable(vzd.GameVariable.ARMOR)),
            weapon=int(g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON)),
            weapon_ammo=int(g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO)),
            kill_count=int(g.get_game_variable(vzd.GameVariable.KILLCOUNT)),
            item_count=int(g.get_game_variable(vzd.GameVariable.ITEMCOUNT)),
            secret_count=int(g.get_game_variable(vzd.GameVariable.SECRETCOUNT)),
            damage_count=int(g.get_game_variable(vzd.GameVariable.DAMAGECOUNT)),
            frame=frame,
        )

    @staticmethod
    def _dead_state() -> State:
        return State(
            position={"x": 0, "y": 0, "z": 0}, angle=0,
            health=0, armor=0, weapon=0, weapon_ammo=0,
            kill_count=0, item_count=0, secret_count=0, damage_count=0,
            frame=None,
        )

    def close(self):
        self.game.close()


# ---------------------------------------------------------------------------
# 新颖性追踪器（二元标签版，同 v2）
# ---------------------------------------------------------------------------

class NoveltyTracker:
    """
    每步判断是否 novel，触发条件：
      1. new_area      — 位置落入未访问过的网格格子
      2. item_picked   — item_count 增加（VizDoom 原生，仅限钥匙等特殊物品）
      3. secret_found  — secret_count 增加
      4. enemy_killed  — kill_count 增加
      5. new_weapon    — 切换到之前没见过的武器 ID
      6. health_pickup — 血量上升（捡到血包/medikit）
      7. armor_pickup  — 护甲上升（捡到护甲）
      8. ammo_change   — 弹药数量增加（捡到弹药或切换到有更多弹药的武器）
      9. damage_dealt  — damage_count 增加（对敌人造成伤害）
    """

    def __init__(self):
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.seen_weapons: Set[int] = set()
        self.prev_kill = 0
        self.prev_item = 0
        self.prev_secret = 0
        self.prev_health = 0.0
        self.prev_armor = 0.0
        self.prev_ammo = 0
        self.prev_damage = 0
        self._prev_weapon_for_ammo = 0

    def init(self, state: State):
        cell = self._to_cell(state)
        self.visited_cells.add(cell)
        self.seen_weapons.add(state.weapon)
        self.prev_kill = state.kill_count
        self.prev_item = state.item_count
        self.prev_secret = state.secret_count
        self.prev_health = state.health
        self.prev_armor = state.armor
        self.prev_ammo = state.weapon_ammo
        self.prev_damage = state.damage_count
        self._prev_weapon_for_ammo = state.weapon

    def check(self, state: State) -> Tuple[bool, List[str]]:
        reasons = []

        # 1) 新区域
        cell = self._to_cell(state)
        if cell not in self.visited_cells:
            self.visited_cells.add(cell)
            reasons.append("new_area")

        # 2) 新武器
        if state.weapon not in self.seen_weapons:
            self.seen_weapons.add(state.weapon)
            reasons.append("new_weapon")

        # 3) 物品拾取（VizDoom 原生 ITEMCOUNT）
        if state.item_count > self.prev_item:
            reasons.append("item_picked")
        self.prev_item = state.item_count

        # 4) 密道发现
        if state.secret_count > self.prev_secret:
            reasons.append("secret_found")
        self.prev_secret = state.secret_count

        # 5) 击杀敌人
        if state.kill_count > self.prev_kill:
            reasons.append("enemy_killed")
        self.prev_kill = state.kill_count

        # 6) 血量上升 = 捡到血包（排除初始帧）
        if state.health > self.prev_health and self.prev_health > 0:
            reasons.append("health_pickup")
        self.prev_health = state.health

        # 7) 护甲上升 = 捡到护甲
        if state.armor > self.prev_armor:
            reasons.append("armor_pickup")
        self.prev_armor = state.armor

        # 8) 弹药增加 = 捡到弹药包（同武器下弹药增长）
        if state.weapon_ammo > self.prev_ammo and state.weapon == self._prev_weapon_for_ammo:
            reasons.append("ammo_pickup")
        self._prev_weapon_for_ammo = state.weapon
        self.prev_ammo = state.weapon_ammo

        # 9) 伤害输出增加 = 对敌人造成了伤害
        if state.damage_count > self.prev_damage:
            reasons.append("damage_dealt")
        self.prev_damage = state.damage_count

        return (len(reasons) > 0, reasons)

    @staticmethod
    def _to_cell(state: State) -> Tuple[int, int]:
        return (
            int(state.position["x"]) // GRID_CELL_SIZE,
            int(state.position["y"]) // GRID_CELL_SIZE,
        )


# ---------------------------------------------------------------------------
# Agents: Random + ForwardOnly（同 v2）
# ---------------------------------------------------------------------------

class RandomAgent:
    """随机 Agent：每步随机按 1~2 个按钮"""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def decide(self, state: State) -> List[int]:
        action = [0] * self.action_dim
        n = np.random.randint(1, 3)
        for i in np.random.choice(self.action_dim, n, replace=False):
            action[i] = 1
        return action

    def info(self) -> Dict:
        return {"name": "RandomAgent", "type": "random"}


class ForwardOnlyAgent:
    """只往前走，偶尔转弯"""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def decide(self, state: State) -> List[int]:
        action = [0] * self.action_dim
        action[0] = 1  # MOVE_FORWARD
        if np.random.random() < 0.15:
            action[4 if np.random.random() < 0.5 else 5] = 1
        return action

    def info(self) -> Dict:
        return {"name": "ForwardOnlyAgent", "type": "scripted"}


# ---------------------------------------------------------------------------
# Agent: HumanAgent（pynput 键盘监听）
# ---------------------------------------------------------------------------

# 键盘映射（仅在 pynput 可用时定义）
_KEY_MAP = {}
_CHAR_MAP = {}
if PYNPUT_AVAILABLE:
    _KEY_MAP = {
        kb.Key.up: 0,        # ↑ → MOVE_FORWARD
        kb.Key.down: 1,      # ↓ → MOVE_BACKWARD
        kb.Key.left: 4,      # ← → TURN_LEFT
        kb.Key.right: 5,     # → → TURN_RIGHT
        kb.Key.ctrl_l: 6,    # Left Ctrl → ATTACK
        kb.Key.ctrl_r: 6,    # Right Ctrl → ATTACK
        kb.Key.space: 6,     # Space → ATTACK
    }
    _CHAR_MAP = {
        'w': 0,  # W → MOVE_FORWARD
        's': 1,  # S → MOVE_BACKWARD
        'a': 2,  # A → MOVE_LEFT
        'd': 3,  # D → MOVE_RIGHT
        'q': 4,  # Q → TURN_LEFT
        'e': 5,  # E → TURN_RIGHT
    }


class HumanAgent:
    """
    人类操控 Agent（pynput 键盘监听，无 BaseAgent 依赖）。

    支持方向键和 WASD 两套操作方案：
      方向键 ↑↓ = 前进/后退, ←→ = 左转/右转
      WASD    = 前进/后退/左移/右移, QE = 左转/右转
      Ctrl/Space = 攻击
    """

    def __init__(self, action_dim: int):
        self.action_dim = action_dim
        self._pressed: Set = set()
        self._listener = None

        if not PYNPUT_AVAILABLE:
            print("[HumanAgent] WARNING: pynput not installed. Run: pip install pynput")
            print("  All actions will be empty (no input).")
            return

        self._listener = kb.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.daemon = True
        self._listener.start()
        print("[HumanAgent] Keyboard listener started.")
        print("  Controls: Arrow keys or WASD to move, Q/E to turn, Ctrl/Space to attack")

    def _on_press(self, key):
        self._pressed.add(key)

    def _on_release(self, key):
        self._pressed.discard(key)

    def decide(self, state: State) -> List[int]:
        action = [0] * self.action_dim
        if not PYNPUT_AVAILABLE:
            return action

        pressed = set(self._pressed)
        for key in pressed:
            if key in _KEY_MAP:
                idx = _KEY_MAP[key]
                if idx < self.action_dim:
                    action[idx] = 1
            elif hasattr(key, 'char') and key.char and key.char.lower() in _CHAR_MAP:
                idx = _CHAR_MAP[key.char.lower()]
                if idx < self.action_dim:
                    action[idx] = 1
        return action

    def info(self) -> Dict:
        return {"name": "HumanAgent", "type": "human"}

    def close(self):
        if self._listener:
            self._listener.stop()


# ---------------------------------------------------------------------------
# Agent: APIAgent（OpenAI + Anthropic）
# ---------------------------------------------------------------------------

API_SYSTEM_PROMPT = """You are an expert player navigating a first-person 3D game (VizDoom). Your PRIMARY goal is to EXPLORE as much of the map as possible — visit new areas, find items, discover secrets, and kill enemies.

Available actions (respond with ONLY a single number 0-6):
  0 = MOVE_FORWARD   — walk ahead
  1 = MOVE_BACKWARD  — walk back
  2 = MOVE_LEFT      — strafe left
  3 = MOVE_RIGHT     — strafe right
  4 = TURN_LEFT      — rotate view left
  5 = TURN_RIGHT     — rotate view right
  6 = ATTACK         — shoot current weapon

EXPLORATION STRATEGY:
- ALWAYS try to move into new areas. If your position hasn't changed, you're stuck — turn or strafe.
- Alternate between MOVE_FORWARD and turning. Do NOT spam the same action repeatedly.
- If you see a corridor, doorway, or opening in the image, move toward it.
- If you see a wall directly ahead, TURN (4 or 5) to find an open path, then MOVE_FORWARD.
- If you see enemies, ATTACK (6) to clear the way, then keep exploring.
- Vary your actions: combine forward movement with occasional turns to cover more ground.
- Track your position from the state — if x,y coordinates stop changing, you need to change direction.

Respond with ONLY the action number (0-6), nothing else."""


def _frame_to_base64_png(frame: np.ndarray) -> str:
    """将 numpy RGB frame 编码为 base64 PNG 字符串"""
    if PIL_AVAILABLE:
        img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    # fallback: 尝试 imageio
    if IMAGEIO_AVAILABLE:
        buf = io.BytesIO()
        try:
            iio.imwrite(buf, frame, extension=".png")
        except Exception:
            import imageio
            imageio.imwrite(buf, frame, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    raise RuntimeError("Cannot encode frame: install Pillow or imageio")


class APIAgent:
    """
    API 模型 Agent，支持 OpenAI 和 Anthropic SDK。

    - vision 模式: 发送 base64 PNG 截图 + 文本状态
    - text 模式: 只发文本状态
    - 每 api_interval 帧调用一次 API，中间帧重复上次动作
    - 最多重试 3 次 + 指数退避，失败时 fallback 到上次动作
    """

    def __init__(
        self,
        action_dim: int,
        provider: str = "openai",
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        mode: str = "text",
        api_interval: int = 4,
    ):
        self.action_dim = action_dim
        self.provider = provider
        self.model = model
        self.mode = mode
        self.api_interval = max(1, api_interval)
        self._step_count = 0
        self._last_action_idx = 0  # default: MOVE_FORWARD
        self._client = None

        if provider == "openai":
            if not OPENAI_AVAILABLE:
                raise RuntimeError("openai package not installed. Run: pip install openai")
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("OpenAI API key required (--api-key or OPENAI_API_KEY env var)")
            kwargs = {"api_key": key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client = _openai_mod.OpenAI(**kwargs)

        elif provider == "anthropic":
            if not ANTHROPIC_AVAILABLE:
                raise RuntimeError("anthropic package not installed. Run: pip install anthropic")
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError("Anthropic API key required (--api-key or ANTHROPIC_API_KEY env var)")
            kwargs = {"api_key": key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client = _anthropic_mod.Anthropic(**kwargs)

        else:
            raise ValueError(f"Unknown API provider: {provider}")

        print(f"[APIAgent] provider={provider}, model={model}, mode={mode}, interval={self.api_interval}")

    def decide(self, state: State) -> List[int]:
        self._step_count += 1

        # 非调用帧：重复上次动作
        if (self._step_count - 1) % self.api_interval != 0:
            return self._idx_to_action(self._last_action_idx)

        # 调用 API
        action_idx = self._call_api(state)
        self._last_action_idx = action_idx
        return self._idx_to_action(action_idx)

    def _call_api(self, state: State, max_retries: int = 3) -> int:
        text_desc = state.to_text_summary()

        for attempt in range(max_retries):
            try:
                if self.provider == "openai":
                    response_text = self._call_openai(state, text_desc)
                else:
                    response_text = self._call_anthropic(state, text_desc)

                # 解析动作数字
                action_idx = self._parse_action(response_text)
                if action_idx is not None:
                    return action_idx

                # 解析失败，重试
                if attempt < max_retries - 1:
                    time.sleep(0.5 * (2 ** attempt))

            except Exception as e:
                print(f"[APIAgent] API call error (attempt {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(1.0 * (2 ** attempt))

        # 全部失败：fallback
        return self._last_action_idx

    def _call_openai(self, state: State, text_desc: str) -> str:
        messages = [{"role": "system", "content": API_SYSTEM_PROMPT}]

        if self.mode == "vision" and state.frame is not None:
            b64 = _frame_to_base64_png(state.frame)
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                    {"type": "text", "text": f"Game state:\n{text_desc}\n\nChoose action (0-6):"},
                ],
            })
        else:
            messages.append({
                "role": "user",
                "content": f"Game state:\n{text_desc}\n\nChoose action (0-6):",
            })

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=16,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()

    def _call_anthropic(self, state: State, text_desc: str) -> str:
        content = []

        if self.mode == "vision" and state.frame is not None:
            b64 = _frame_to_base64_png(state.frame)
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                },
            })

        content.append({
            "type": "text",
            "text": f"Game state:\n{text_desc}\n\nChoose action (0-6):",
        })

        resp = self._client.messages.create(
            model=self.model,
            system=API_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": content}],
            max_tokens=16,
            temperature=0.3,
        )
        return resp.content[0].text.strip()

    @staticmethod
    def _parse_action(text: str) -> Optional[int]:
        """从 API 响应中提取 0-6 的数字"""
        text = text.strip()
        # 直接是数字
        if text in ("0", "1", "2", "3", "4", "5", "6"):
            return int(text)
        # 在文本中搜索第一个 0-6 的数字
        for ch in text:
            if ch.isdigit() and 0 <= int(ch) <= 6:
                return int(ch)
        return None

    def _idx_to_action(self, idx: int) -> List[int]:
        action = [0] * self.action_dim
        if 0 <= idx < self.action_dim:
            action[idx] = 1
        return action

    def info(self) -> Dict:
        return {
            "name": "APIAgent",
            "type": "api",
            "provider": self.provider,
            "model": self.model,
            "mode": self.mode,
            "api_interval": self.api_interval,
        }


# ---------------------------------------------------------------------------
# 视频录制
# ---------------------------------------------------------------------------

class VideoWriter:
    """MP4 视频写入器（imageio + ffmpeg）"""

    def __init__(self, path: str, fps: int = 35):
        if not IMAGEIO_AVAILABLE:
            raise RuntimeError("imageio not installed. Run: pip install imageio imageio-ffmpeg")
        self.path = path
        self._writer = _iio_get_writer(
            path,
            format="FFMPEG",
            fps=fps,
            codec="libx264",
            output_params=["-pix_fmt", "yuv420p"],
        )
        self._frame_count = 0

    def write_frame(self, frame: np.ndarray):
        if frame is not None:
            self._writer.append_data(frame)
            self._frame_count += 1

    def close(self):
        self._writer.close()

    @property
    def frame_count(self) -> int:
        return self._frame_count


# ---------------------------------------------------------------------------
# NumpyEncoder
# ---------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ---------------------------------------------------------------------------
# 会话运行器
# ---------------------------------------------------------------------------

def run_session(
    env: DoomEnv,
    agent,
    max_steps: int = 2100,
    verbose: bool = True,
    record_video: bool = True,
    output_dir: str = "outputs_v5",
    session_id: Optional[str] = None,
) -> Dict:
    """运行一局游戏，返回带二元新颖性标签的完整数据。"""

    if session_id is None:
        session_id = f"v5_{int(time.time()*1000)}_{os.urandom(4).hex()}"

    tracker = NoveltyTracker()
    video = None
    video_path = None

    if record_video and IMAGEIO_AVAILABLE:
        os.makedirs(output_dir, exist_ok=True)
        video_path = os.path.join(output_dir, f"{session_id}.mp4")
        video = VideoWriter(video_path)

    state = env.reset()
    tracker.init(state)

    # 录制初始帧
    if video and state.frame is not None:
        video.write_frame(state.frame)

    steps_data = []
    t0 = time.time()

    try:
        for step in range(max_steps):
            action = agent.decide(state)
            if isinstance(action, np.ndarray):
                action = action.tolist()
            action = [int(a) for a in action]

            reward, done, next_state = env.step(action)

            # 录制帧
            if video and next_state.frame is not None:
                video.write_frame(next_state.frame)

            if done:
                steps_data.append({
                    "step": step,
                    "action": action,
                    "reward": reward,
                    "done": True,
                    "novel": False,
                    "reasons": [],
                    "state": state.to_dict(),
                })
                break

            is_novel, reasons = tracker.check(next_state)

            steps_data.append({
                "step": step,
                "action": action,
                "reward": reward,
                "done": False,
                "novel": is_novel,
                "reasons": reasons,
                "state": next_state.to_dict(),
            })

            state = next_state

            if verbose and step > 0 and step % 500 == 0:
                novel_so_far = sum(1 for s in steps_data if s["novel"])
                print(f"  step {step}/{max_steps} | "
                      f"novel: {novel_so_far}/{len(steps_data)} "
                      f"({novel_so_far/len(steps_data)*100:.1f}%) | "
                      f"cells: {len(tracker.visited_cells)}")

    finally:
        if video:
            video.close()

    duration = time.time() - t0
    total = len(steps_data)
    novel_count = sum(1 for s in steps_data if s["novel"])

    reason_counts: Dict[str, int] = {}
    for s in steps_data:
        for r in s["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    result = {
        "version": "5.0",
        "session_id": session_id,
        "scenario": env.scenario,
        "agent": agent.info() if hasattr(agent, "info") else {},
        "config": {
            "max_steps": max_steps,
            "grid_cell_size": GRID_CELL_SIZE,
            "action_dim": env.action_dim,
            "buttons": env.buttons[:env.action_dim],
        },
        "summary": {
            "total_steps": total,
            "duration_sec": round(duration, 3),
            "fps": round(total / duration, 1) if duration > 0 else 0,
            "novel_steps": novel_count,
            "not_novel_steps": total - novel_count,
            "novelty_rate": round(novel_count / total, 4) if total > 0 else 0,
            "unique_cells": len(tracker.visited_cells),
            "weapons_seen": sorted(tracker.seen_weapons),
            "reason_counts": reason_counts,
            "video_path": video_path,
        },
        "steps": steps_data,
    }

    if verbose:
        print()
        print("=" * 55)
        print(f"Session:  {session_id}")
        print(f"Scenario: {env.scenario}")
        print(f"Steps:    {total} | Duration: {duration:.2f}s | FPS: {total/duration:.0f}")
        print(f"Novel:    {novel_count}/{total} ({novel_count/total*100:.1f}%)")
        print(f"Reasons:  {reason_counts}")
        print(f"Cells:    {len(tracker.visited_cells)} | Weapons: {sorted(tracker.seen_weapons)}")
        if video_path:
            print(f"Video:    {video_path}")
        print("=" * 55)

    return result


# ---------------------------------------------------------------------------
# 导出 + 报告
# ---------------------------------------------------------------------------

def _build_report(result: Dict) -> str:
    """生成 Markdown 报告内容"""
    sid = result["session_id"]
    scenario = result["scenario"]
    s = result["summary"]
    rc = s["reason_counts"]
    agent_info = result.get("agent", {})

    lines = [
        f"# Benchmark v5 Report",
        f"",
        f"| Key | Value |",
        f"|-----|-------|",
        f"| Session | {sid} |",
        f"| Scenario | {scenario} |",
        f"| Agent | {agent_info.get('name', '?')} ({agent_info.get('type', '?')}) |",
        f"| Steps | {s['total_steps']} |",
        f"| Duration | {s['duration_sec']}s |",
        f"| FPS | {s['fps']} |",
        f"| **Novel Steps** | **{s['novel_steps']}** |",
        f"| **Novelty Rate** | **{s['novelty_rate']*100:.1f}%** |",
        f"| Unique Cells | {s['unique_cells']} |",
        f"| Weapons Seen | {s['weapons_seen']} |",
    ]

    if s.get("video_path"):
        lines.append(f"| Video | {s['video_path']} |")

    if agent_info.get("type") == "api":
        lines.append(f"| API Provider | {agent_info.get('provider', '?')} |")
        lines.append(f"| API Model | {agent_info.get('model', '?')} |")
        lines.append(f"| API Mode | {agent_info.get('mode', '?')} |")

    lines += [
        f"",
        f"## Novelty Reason Breakdown",
        f"",
        f"| Reason | Count |",
        f"|--------|-------|",
    ]
    for reason, count in sorted(rc.items(), key=lambda x: -x[1]):
        lines.append(f"| {reason} | {count} |")

    lines += [
        f"",
        f"---",
        f"*Generated {datetime.now().isoformat()} by benchmark_generator_v5*",
    ]
    return "\n".join(lines) + "\n"


def export(result: Dict, output_dir: str = "outputs_v5") -> Tuple[str, str]:
    """导出 JSON 和 Markdown 报告"""
    os.makedirs(output_dir, exist_ok=True)
    sid = result["session_id"]
    scenario = result["scenario"]
    fname = f"{sid}_{scenario}"

    json_path = os.path.join(output_dir, f"{fname}.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    report_path = os.path.join(output_dir, f"{fname}_report.md")
    with open(report_path, "w") as f:
        f.write(_build_report(result))

    print(f"\nSaved: {json_path}")
    print(f"Saved: {report_path}")
    return json_path, report_path


# ---------------------------------------------------------------------------
# 批量运行 + 合并
# ---------------------------------------------------------------------------

def run_batch(
    env: DoomEnv,
    agent,
    episodes: int,
    max_steps: int,
    record_video: bool,
    output_dir: str,
) -> List[Dict]:
    """运行多局游戏，返回所有结果列表"""
    results = []
    for ep in range(episodes):
        if episodes > 1:
            print(f"\n--- Episode {ep+1}/{episodes} ---")

        result = run_session(
            env, agent,
            max_steps=max_steps,
            record_video=record_video,
            output_dir=output_dir,
        )
        export(result, output_dir)
        results.append(result)

    return results


def merge_results(results: List[Dict], output_dir: str = "outputs_v5") -> str:
    """合并多局结果：去重 unique_cells，累计 novel_steps 等"""
    if not results:
        return ""

    all_cells: Set[Tuple[int, int]] = set()
    all_weapons: Set[int] = set()
    total_steps = 0
    total_novel = 0
    total_duration = 0.0
    merged_reason_counts: Dict[str, int] = {}

    session_ids = []

    for r in results:
        s = r["summary"]
        session_ids.append(r["session_id"])
        total_steps += s["total_steps"]
        total_novel += s["novel_steps"]
        total_duration += s["duration_sec"]

        for w in s["weapons_seen"]:
            all_weapons.add(w)

        for reason, count in s["reason_counts"].items():
            merged_reason_counts[reason] = merged_reason_counts.get(reason, 0) + count

        # 从 steps 重建 cells
        for step_data in r["steps"]:
            pos = step_data["state"]["position"]
            cell = (
                int(pos["x"]) // GRID_CELL_SIZE,
                int(pos["y"]) // GRID_CELL_SIZE,
            )
            all_cells.add(cell)

    merged = {
        "version": "5.0-merged",
        "merged_at": datetime.now().isoformat(),
        "scenario": results[0]["scenario"],
        "agent": results[0]["agent"],
        "episodes": len(results),
        "session_ids": session_ids,
        "summary": {
            "total_steps": total_steps,
            "total_duration_sec": round(total_duration, 3),
            "total_novel_steps": total_novel,
            "overall_novelty_rate": round(total_novel / total_steps, 4) if total_steps > 0 else 0,
            "unique_cells_across_episodes": len(all_cells),
            "weapons_seen": sorted(all_weapons),
            "reason_counts": merged_reason_counts,
        },
    }

    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    merged_path = os.path.join(output_dir, f"merged_{ts}.json")
    with open(merged_path, "w") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    print(f"\nMerged output: {merged_path}")
    print(f"  Episodes: {len(results)}")
    print(f"  Total steps: {total_steps}")
    print(f"  Total novel: {total_novel} ({total_novel/total_steps*100:.1f}%)" if total_steps else "")
    print(f"  Unique cells (deduplicated): {len(all_cells)}")

    return merged_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="VizDoom Benchmark v5 — Multi-Agent + Video Recording"
    )
    parser.add_argument("-s", "--scenario", default="defend_the_center",
                        choices=list(BUILTIN_SCENARIOS.keys()))
    parser.add_argument("--resolution", default="320x240",
                        choices=list(RESOLUTION_MAP.keys()),
                        help="Screen resolution (default: 320x240)")
    parser.add_argument("--agent", default="random",
                        choices=["random", "forward_only", "human", "api"],
                        help="Agent type")
    # API agent options
    parser.add_argument("--api-provider", default="openai",
                        choices=["openai", "anthropic"],
                        help="API provider (default: openai)")
    parser.add_argument("--api-model", default="gpt-4o",
                        help="API model name (default: gpt-4o)")
    parser.add_argument("--api-key", default=None,
                        help="API key (or use OPENAI_API_KEY / ANTHROPIC_API_KEY env var)")
    parser.add_argument("--api-base-url", default=None,
                        help="Custom API base URL")
    parser.add_argument("--api-mode", default="text",
                        choices=["vision", "text"],
                        help="API mode: vision (screenshot+text) or text only")
    parser.add_argument("--api-interval", type=int, default=4,
                        help="API call frequency: call every N frames (default: 4)")
    # Video
    parser.add_argument("--no-video", action="store_true",
                        help="Disable MP4 video recording")
    # Batch
    parser.add_argument("-e", "--episodes", type=int, default=1,
                        help="Number of episodes to run")
    parser.add_argument("--merge-output", action="store_true",
                        help="Merge multi-episode results into one JSON")
    # General
    parser.add_argument("-n", "--steps", type=int, default=2100,
                        help="Max steps per episode")
    parser.add_argument("-o", "--output", default="outputs_v5",
                        help="Output directory")
    parser.add_argument("--window", action="store_true",
                        help="Show game window")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("--grid-size", type=int, default=32,
                        help="Grid cell size for area novelty (doom units)")

    args = parser.parse_args()

    global GRID_CELL_SIZE
    GRID_CELL_SIZE = args.grid_size

    print(f"VizDoom Benchmark v5")
    print(f"Scenario: {args.scenario} | Agent: {args.agent} | "
          f"Steps: {args.steps} | Episodes: {args.episodes}")
    if not args.no_video:
        if IMAGEIO_AVAILABLE:
            print(f"Video recording: ON (resolution: {args.resolution})")
        else:
            print("Video recording: DISABLED (imageio not installed)")
    print()

    human_mode = args.agent == "human"
    env = DoomEnv(
        scenario=args.scenario,
        window=args.window or human_mode,
        timeout=args.steps,
        seed=args.seed,
        resolution=args.resolution,
        human_mode=human_mode,
    )

    # 创建 Agent
    if args.agent == "random":
        agent = RandomAgent(env.action_dim)
    elif args.agent == "forward_only":
        agent = ForwardOnlyAgent(env.action_dim)
    elif args.agent == "human":
        agent = HumanAgent(env.action_dim)
    elif args.agent == "api":
        agent = APIAgent(
            action_dim=env.action_dim,
            provider=args.api_provider,
            model=args.api_model,
            api_key=args.api_key,
            base_url=args.api_base_url,
            mode=args.api_mode,
            api_interval=args.api_interval,
        )
    else:
        raise ValueError(f"Unknown agent type: {args.agent}")

    record_video = not args.no_video and IMAGEIO_AVAILABLE

    results = run_batch(
        env, agent,
        episodes=args.episodes,
        max_steps=args.steps,
        record_video=record_video,
        output_dir=args.output,
    )

    if args.merge_output and len(results) > 1:
        merge_results(results, args.output)

    # 清理
    if hasattr(agent, "close"):
        agent.close()
    env.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
