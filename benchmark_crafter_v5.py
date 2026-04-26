"""
Crafter World Explorer Benchmark v5 — Multi-Agent + Video Recording

与 VizDoom benchmark_generator_v5.py 完全对齐的 Crafter 版本。
Crafter 是一个 2D 开放世界生存游戏（类 Minecraft），内置 22 个 achievement 科技树。

新颖性标签（满足任意一条即为 novel=true）：
    1.  new_area             — 位置落入未访问过的网格格子
    2.  new_terrain          — 首次踏入新的地形类型
    3.  achievement_unlocked — 新解锁了 achievement
    4.  new_item_collected   — inventory 中首次出现新物品种类
    5.  item_quantity_up     — 任意 inventory 物品数量增加
    6.  enemy_killed         — defeat_zombie/defeat_skeleton 计数增加
    7.  health_restored      — health 值上升
    8.  food_restored        — food 值上升
    9.  drink_restored       — drink 值上升
    10. craft_performed      — 执行 make_* 动作且成功
    11. placement_performed  — 执行 place_* 动作且成功
    12. new_depth_level      — 保留（Crafter 为 2D，暂不触发）
"""

import os
import sys
import io
import json
import time
import base64
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Crafter
# ---------------------------------------------------------------------------
try:
    import crafter
    import crafter.constants as crafter_consts
    CRAFTER_AVAILABLE = True
except ImportError:
    CRAFTER_AVAILABLE = False
    print("Error: crafter not installed. Run: pip install crafter")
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

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# ---------------------------------------------------------------------------
# Crafter 常量
# ---------------------------------------------------------------------------
ACTION_NAMES = list(crafter_consts.actions)   # 17 个动作
ACTION_DIM = len(ACTION_NAMES)

MATERIALS = list(crafter_consts.materials)    # 12 种地形/材料
MATERIAL_INDEX = {m: i for i, m in enumerate(MATERIALS)}

ACHIEVEMENTS = list(crafter_consts.achievements)  # 22 个成就

# inventory 中除 health/food/drink/energy 外的物品
ITEM_KEYS = [
    "sapling", "wood", "stone", "coal", "iron", "diamond",
    "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
    "wood_sword", "stone_sword", "iron_sword",
]

# 状态变量
STATUS_KEYS = ["health", "food", "drink", "energy"]

# make_* / place_* 动作索引
MAKE_ACTIONS = {i for i, name in enumerate(ACTION_NAMES) if name.startswith("make_")}
PLACE_ACTIONS = {i for i, name in enumerate(ACTION_NAMES) if name.startswith("place_")}

GRID_CELL_SIZE = 1  # Crafter 坐标是整数格子


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class CrafterState:
    """一帧 Crafter 游戏状态"""
    position: Dict[str, int]          # {"x": ..., "y": ...}
    health: float
    food: float
    drink: float
    energy: float
    inventory: Dict[str, int]         # {"wood": 3, "stone": 1, ...}
    achievements: Dict[str, int]      # {"collect_wood": 1, ...}
    terrain_at_player: Optional[str]  # 玩家所在地形类型
    frame: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> Dict:
        return {
            "position": self.position,
            "health": self.health,
            "food": self.food,
            "drink": self.drink,
            "energy": self.energy,
            "inventory": self.inventory,
            "achievements_count": sum(1 for v in self.achievements.values() if v > 0),
        }

    def to_text_summary(self) -> str:
        """生成供 API Agent 使用的文本状态描述"""
        pos = self.position
        lines = [
            f"Position: ({pos['x']}, {pos['y']})",
            f"Health: {self.health}, Food: {self.food}, Drink: {self.drink}, Energy: {self.energy}",
        ]
        held = {k: v for k, v in self.inventory.items() if v > 0}
        if held:
            lines.append(f"Inventory: {held}")
        else:
            lines.append("Inventory: empty")
        unlocked = [k for k, v in self.achievements.items() if v > 0]
        if unlocked:
            lines.append(f"Achievements: {unlocked}")
        if self.terrain_at_player:
            lines.append(f"Terrain: {self.terrain_at_player}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 环境封装
# ---------------------------------------------------------------------------

class CrafterEnv:
    """Crafter 环境封装，与 DoomEnv 接口对齐"""

    def __init__(self, size=(64, 64), seed=None, render=False):
        kwargs = {"size": size}
        if seed is not None:
            kwargs["seed"] = seed
        self.env = crafter.Env(**kwargs)
        self.action_names = ACTION_NAMES
        self.action_dim = ACTION_DIM
        self.scenario = "crafter_default"
        self.buttons = ACTION_NAMES  # 与 v5 对齐的字段名
        self._render = render

    def reset(self) -> CrafterState:
        obs = self.env.reset()
        # reset 不返回 info，做一步 noop 获取 info
        obs, _, _, info = self.env.step(0)  # noop
        return self._build_state(obs, info)

    def step(self, action_idx: int) -> Tuple[float, bool, CrafterState]:
        obs, reward, done, info = self.env.step(action_idx)
        state = self._build_state(obs, info)
        return float(reward), done, state

    def _build_state(self, obs: np.ndarray, info: dict) -> CrafterState:
        inv = info.get("inventory", {})
        ach = info.get("achievements", {})
        pos = info.get("player_pos", np.array([0, 0]))
        semantic = info.get("semantic", None)

        # 提取玩家所在地形
        # semantic 地图中心像素可能是 player object (>=12) 而非地形，
        # 此时用周围 8 格中最常见的地形材料作为替代
        terrain_at_player = None
        if semantic is not None:
            h, w = semantic.shape
            cy, cx = h // 2, w // 2
            center_val = int(semantic[cy, cx])
            if 0 <= center_val < len(MATERIALS):
                terrain_at_player = MATERIALS[center_val]
            else:
                # center 是 player/object，取周围 8 格最常见地形
                from collections import Counter
                ring = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            v = int(semantic[ny, nx])
                            if 0 <= v < len(MATERIALS):
                                ring.append(v)
                if ring:
                    most_common_idx = Counter(ring).most_common(1)[0][0]
                    terrain_at_player = MATERIALS[most_common_idx]

        return CrafterState(
            position={"x": int(pos[0]), "y": int(pos[1])},
            health=inv.get("health", 0),
            food=inv.get("food", 0),
            drink=inv.get("drink", 0),
            energy=inv.get("energy", 0),
            inventory={k: inv.get(k, 0) for k in ITEM_KEYS},
            achievements=dict(ach),
            terrain_at_player=terrain_at_player,
            frame=obs.copy() if obs is not None else None,
        )

    def close(self):
        pass  # crafter.Env 没有 close 方法


# ---------------------------------------------------------------------------
# 新颖性追踪器（12 条客观规则）
# ---------------------------------------------------------------------------

class CrafterNoveltyTracker:
    """
    每步判断是否 novel，触发条件（满足任意一条即为 novel=true）：
      1.  new_area             — 位置落入未访问过的网格格子
      2.  new_terrain          — 首次踏入新的地形类型
      3.  achievement_unlocked — 新解锁了 achievement
      4.  new_item_collected   — inventory 中首次出现新物品种类
      5.  item_quantity_up     — 任意 inventory 物品数量增加
      6.  enemy_killed         — defeat_zombie/defeat_skeleton 计数增加
      7.  health_restored      — health 值上升
      8.  food_restored        — food 值上升
      9.  drink_restored       — drink 值上升
      10. craft_performed      — 执行 make_* 动作且成功（inventory 变化确认）
      11. placement_performed  — 执行 place_* 动作且成功
      12. new_depth_level      — 保留（Crafter 为 2D，暂不触发）
    """

    def __init__(self):
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.seen_terrains: Set[str] = set()
        self.unlocked_achievements: Set[str] = set()
        self.seen_item_types: Set[str] = set()
        self.prev_inventory: Dict[str, int] = {}
        self.prev_health: float = 0
        self.prev_food: float = 0
        self.prev_drink: float = 0
        self.prev_defeat_counts: Dict[str, int] = {}
        self.prev_achievements: Dict[str, int] = {}

    def init(self, state: CrafterState):
        cell = (state.position["x"], state.position["y"])
        self.visited_cells.add(cell)

        if state.terrain_at_player:
            self.seen_terrains.add(state.terrain_at_player)

        for k, v in state.achievements.items():
            if v > 0:
                self.unlocked_achievements.add(k)
        self.prev_achievements = dict(state.achievements)

        for k, v in state.inventory.items():
            if v > 0:
                self.seen_item_types.add(k)
        self.prev_inventory = dict(state.inventory)

        self.prev_health = state.health
        self.prev_food = state.food
        self.prev_drink = state.drink

        self.prev_defeat_counts = {
            "defeat_zombie": state.achievements.get("defeat_zombie", 0),
            "defeat_skeleton": state.achievements.get("defeat_skeleton", 0),
        }

    def check(self, state: CrafterState, action_idx: int) -> Tuple[bool, List[str]]:
        reasons: List[str] = []

        # 1) new_area — 位置落入未访问过的网格格子
        cell = (state.position["x"], state.position["y"])
        if cell not in self.visited_cells:
            self.visited_cells.add(cell)
            reasons.append("new_area")

        # 2) new_terrain — 首次踏入新的地形类型
        if state.terrain_at_player and state.terrain_at_player not in self.seen_terrains:
            self.seen_terrains.add(state.terrain_at_player)
            reasons.append("new_terrain")

        # 3) achievement_unlocked — 新解锁了 achievement
        for k, v in state.achievements.items():
            if v > 0 and k not in self.unlocked_achievements:
                self.unlocked_achievements.add(k)
                reasons.append("achievement_unlocked")
                break  # 一步只记一次

        # 4) new_item_collected — inventory 中首次出现新物品种类
        for k, v in state.inventory.items():
            if v > 0 and k not in self.seen_item_types:
                self.seen_item_types.add(k)
                reasons.append("new_item_collected")
                break  # 一步只记一次

        # 5) item_quantity_up — 任意 inventory 物品数量增加
        quantity_up = False
        for k, v in state.inventory.items():
            if v > self.prev_inventory.get(k, 0):
                quantity_up = True
                break
        if quantity_up:
            reasons.append("item_quantity_up")

        # 6) enemy_killed — defeat_zombie/defeat_skeleton 计数增加
        for dk in ("defeat_zombie", "defeat_skeleton"):
            cur = state.achievements.get(dk, 0)
            prev = self.prev_defeat_counts.get(dk, 0)
            if cur > prev:
                reasons.append("enemy_killed")
                break

        # 7) health_restored — health 值上升
        if state.health > self.prev_health and self.prev_health > 0:
            reasons.append("health_restored")

        # 8) food_restored — food 值上升
        if state.food > self.prev_food and self.prev_food > 0:
            reasons.append("food_restored")

        # 9) drink_restored — drink 值上升
        if state.drink > self.prev_drink and self.prev_drink > 0:
            reasons.append("drink_restored")

        # 10) craft_performed — 执行 make_* 动作且成功（inventory 变化确认）
        if action_idx in MAKE_ACTIONS:
            # 检查是否有新工具/武器出现
            for k in ("wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
                       "wood_sword", "stone_sword", "iron_sword"):
                if state.inventory.get(k, 0) > self.prev_inventory.get(k, 0):
                    reasons.append("craft_performed")
                    break

        # 11) placement_performed — 执行 place_* 动作且成功
        if action_idx in PLACE_ACTIONS:
            # 检查 achievement 或 inventory 变化来确认放置成功
            place_name = ACTION_NAMES[action_idx]  # e.g. "place_stone"
            ach_key = place_name  # achievement 同名
            cur_ach = state.achievements.get(ach_key, 0)
            prev_ach = self.prev_achievements.get(ach_key, 0)
            if cur_ach > prev_ach:
                reasons.append("placement_performed")
            else:
                # 也可通过 inventory 减少确认（放置消耗物品）
                mat = place_name.replace("place_", "")
                if mat == "table":
                    if state.inventory.get("wood", 0) < self.prev_inventory.get("wood", 0):
                        reasons.append("placement_performed")
                elif mat == "furnace":
                    if state.inventory.get("stone", 0) < self.prev_inventory.get("stone", 0):
                        reasons.append("placement_performed")
                elif mat == "plant":
                    if state.inventory.get("sapling", 0) < self.prev_inventory.get("sapling", 0):
                        reasons.append("placement_performed")
                elif mat == "stone":
                    if state.inventory.get("stone", 0) < self.prev_inventory.get("stone", 0):
                        reasons.append("placement_performed")

        # 12) new_depth_level — 保留（Crafter 为 2D 无深度层级）

        # 更新前一帧状态
        self.prev_inventory = dict(state.inventory)
        self.prev_health = state.health
        self.prev_food = state.food
        self.prev_drink = state.drink
        self.prev_achievements = dict(state.achievements)
        self.prev_defeat_counts = {
            "defeat_zombie": state.achievements.get("defeat_zombie", 0),
            "defeat_skeleton": state.achievements.get("defeat_skeleton", 0),
        }

        return (len(reasons) > 0, reasons)


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

class RandomAgent:
    """随机 Agent：每步随机选一个 0-16 的动作"""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def decide(self, state: CrafterState) -> int:
        return np.random.randint(0, self.action_dim)

    def info(self) -> Dict:
        return {"name": "RandomAgent", "type": "random"}


class SmartRandomAgent:
    """
    带简单策略的随机 Agent：
    - 优先移动探索（60% 移动）
    - 看到树/资源时 interact（do）
    - 有材料时尝试 craft
    - 偶尔随机其他动作
    """

    def __init__(self, action_dim: int):
        self.action_dim = action_dim
        self._step_count = 0

    def decide(self, state: CrafterState) -> int:
        self._step_count += 1
        inv = state.inventory
        r = np.random.random()

        # 60% 移动（探索）
        if r < 0.6:
            return np.random.choice([1, 2, 3, 4])  # move_left/right/up/down

        # 15% interact（采集资源）
        if r < 0.75:
            return 5  # do

        # 10% 尝试 craft（如果有材料）
        if r < 0.85:
            # 按科技树优先级尝试
            if inv.get("wood", 0) >= 1 and inv.get("wood_pickaxe", 0) == 0:
                return 11  # make_wood_pickaxe
            if inv.get("wood", 0) >= 2:
                return 8  # place_table
            if inv.get("wood", 0) >= 1 and inv.get("wood_sword", 0) == 0:
                return 14  # make_wood_sword
            if inv.get("stone", 0) >= 1 and inv.get("wood", 0) >= 1 and inv.get("stone_pickaxe", 0) == 0:
                return 12  # make_stone_pickaxe
            return 5  # fallback: interact

        # 10% sleep（恢复能量）
        if r < 0.95 and state.energy <= 3:
            return 6  # sleep

        # 5% 完全随机
        return np.random.randint(0, self.action_dim)

    def info(self) -> Dict:
        return {"name": "SmartRandomAgent", "type": "smart_random"}


# ---------------------------------------------------------------------------
# Agent: HumanAgent（OpenCV 窗口渲染 + 键盘操控）
# ---------------------------------------------------------------------------

# OpenCV keycode → Crafter action 映射
_CV2_KEY_MAP = {
    ord('w'): 3,   # W → move_up
    ord('s'): 4,   # S → move_down
    ord('a'): 1,   # A → move_left
    ord('d'): 2,   # D → move_right
    ord('e'): 5,   # E → do (interact/attack)
    ord('r'): 6,   # R → sleep
    ord(' '): 5,   # Space → do
    # 数字键 → craft/place
    ord('1'): 7,   # 1 → place_stone
    ord('2'): 8,   # 2 → place_table
    ord('3'): 9,   # 3 → place_furnace
    ord('4'): 10,  # 4 → place_plant
    ord('5'): 11,  # 5 → make_wood_pickaxe
    ord('6'): 12,  # 6 → make_stone_pickaxe
    ord('7'): 13,  # 7 → make_iron_pickaxe
    ord('8'): 14,  # 8 → make_wood_sword
    ord('9'): 15,  # 9 → make_stone_sword
    ord('0'): 16,  # 0 → make_iron_sword
    # 方向键（macOS OpenCV 特殊码）
    0: 1,   # ← → move_left   (arrow keys)
    1: 3,   # ↑ → move_up
    2: 2,   # → → move_right
    3: 4,   # ↓ → move_down
}

# 箭头键的跨平台处理
_ARROW_KEYS = {63232: 3, 63233: 4, 63234: 1, 63235: 2}  # macOS
_ARROW_KEYS.update({65362: 3, 65364: 4, 65361: 1, 65363: 2})  # Linux


def _render_hud(frame: np.ndarray, state, render_size: int = 512) -> np.ndarray:
    """在放大的帧底部绘制 HUD（状态栏）"""
    if not CV2_AVAILABLE:
        return frame

    # 放大帧
    img = cv2.resize(frame, (render_size, render_size), interpolation=cv2.INTER_NEAREST)
    # RGB → BGR for OpenCV
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 在底部添加 HUD 区域
    hud_h = 100
    canvas = np.zeros((render_size + hud_h, render_size, 3), dtype=np.uint8)
    canvas[:render_size] = img
    canvas[render_size:] = (30, 30, 30)  # 深灰背景

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.45
    c_white = (255, 255, 255)
    c_red = (80, 80, 255)
    c_green = (80, 255, 80)
    c_blue = (255, 180, 80)
    c_yellow = (80, 255, 255)

    y0 = render_size + 18
    # 第一行: 生命值条
    hp = int(state.health)
    fd = int(state.food)
    dk = int(state.drink)
    en = int(state.energy)
    cv2.putText(canvas, f"HP:{hp}", (8, y0), font, fs, c_red, 1)
    cv2.putText(canvas, f"Food:{fd}", (80, y0), font, fs, c_green, 1)
    cv2.putText(canvas, f"Drink:{dk}", (168, y0), font, fs, c_blue, 1)
    cv2.putText(canvas, f"Energy:{en}", (268, y0), font, fs, c_yellow, 1)
    pos = state.position
    cv2.putText(canvas, f"({pos['x']},{pos['y']})", (380, y0), font, fs, c_white, 1)

    # 第二行: Inventory
    y1 = y0 + 20
    held = [f"{k}:{v}" for k, v in state.inventory.items() if v > 0]
    inv_text = "Inv: " + (", ".join(held) if held else "empty")
    cv2.putText(canvas, inv_text, (8, y1), font, fs, c_white, 1)

    # 第三行: Achievements 数
    y2 = y1 + 20
    ach_count = sum(1 for v in state.achievements.values() if v > 0)
    cv2.putText(canvas, f"Achievements: {ach_count}/22", (8, y2), font, fs, c_yellow, 1)

    # 第四行: 操作提示
    y3 = y2 + 20
    cv2.putText(canvas, "WASD:move E/Space:interact R:sleep 1-4:place 5-0:craft Q:quit",
                (8, y3), font, 0.35, (150, 150, 150), 1)

    return canvas


class HumanAgent:
    """
    人类操控 Agent（OpenCV 窗口实时渲染 + 键盘操控）。

    控制方案：
      WASD / 方向键 = 移动
      E / Space     = interact (do)
      R             = sleep
      1-4           = place_stone / place_table / place_furnace / place_plant
      5-7           = make_wood/stone/iron_pickaxe
      8-0           = make_wood/stone/iron_sword
      Q / ESC       = 退出
    """

    def __init__(self, action_dim: int, render_size: int = 512, fps: int = 8):
        self.action_dim = action_dim
        self.render_size = render_size
        self.fps = fps
        self._wait_ms = max(1, 1000 // fps)
        self._quit = False
        self._window_name = "Crafter - Human Play"

        if not CV2_AVAILABLE:
            raise RuntimeError("OpenCV not installed. Run: pip install opencv-python")

        cv2.namedWindow(self._window_name, cv2.WINDOW_AUTOSIZE)
        print(f"[HumanAgent] OpenCV window opened ({render_size}x{render_size}, {fps} FPS)")
        print("  WASD/Arrows = move, E/Space = interact, R = sleep")
        print("  1-4 = place, 5-7 = pickaxe, 8-0 = sword, Q/ESC = quit")

    def decide(self, state) -> int:
        """显示当前帧，等待按键，返回动作"""
        if state.frame is not None:
            canvas = _render_hud(state.frame, state, self.render_size)
            cv2.imshow(self._window_name, canvas)

        key = cv2.waitKey(self._wait_ms) & 0xFFFF

        # Q 或 ESC 退出
        if key == ord('q') or key == 27:
            self._quit = True
            return 0

        # 标准按键
        if key in _CV2_KEY_MAP:
            return _CV2_KEY_MAP[key]

        # 跨平台箭头键
        if key in _ARROW_KEYS:
            return _ARROW_KEYS[key]

        return 0  # noop

    @property
    def quit_requested(self) -> bool:
        return self._quit

    def info(self) -> Dict:
        return {"name": "HumanAgent", "type": "human"}

    def close(self):
        if CV2_AVAILABLE:
            cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Agent: APIAgent（OpenAI + Anthropic）
# ---------------------------------------------------------------------------

CRAFTER_API_SYSTEM_PROMPT = """You are an expert player in Crafter, a 2D open-world survival game (Minecraft-like). Your goal is to EXPLORE, SURVIVE, and PROGRESS through the tech tree.

Available actions (respond with ONLY a single number 0-16):
  0  = noop              — do nothing
  1  = move_left         — move left
  2  = move_right        — move right
  3  = move_up           — move up
  4  = move_down         — move down
  5  = do                — interact/attack (chop tree, mine stone, attack enemy, drink water)
  6  = sleep             — rest to restore energy
  7  = place_stone       — place stone block (needs stone)
  8  = place_table       — place crafting table (needs 2 wood)
  9  = place_furnace     — place furnace (needs 4 stone)
  10 = place_plant       — plant sapling (needs sapling)
  11 = make_wood_pickaxe — craft wood pickaxe (needs 1 wood, near table)
  12 = make_stone_pickaxe— craft stone pickaxe (needs wood+stone, near table)
  13 = make_iron_pickaxe — craft iron pickaxe (needs wood+coal+iron, near table+furnace)
  14 = make_wood_sword   — craft wood sword (needs 1 wood, near table)
  15 = make_stone_sword  — craft stone sword (needs wood+stone, near table)
  16 = make_iron_sword   — craft iron sword (needs wood+coal+iron, near table+furnace)

STRATEGY:
- First, collect wood by moving near trees and pressing 'do' (action 5)
- Place a crafting table (action 8) when you have 2+ wood
- Craft a wood pickaxe (action 11) to mine stone
- Explore to find stone, coal, iron deposits
- Keep food, drink, and energy above 3 to survive
- When energy is low, sleep (action 6)
- When drink is low, move near water and use 'do' (action 5)
- When food is low, find and attack cows with 'do' (action 5)
- Avoid zombies and skeletons unless you have a sword

Respond with ONLY the action number (0-16), nothing else."""


def _frame_to_base64_png(frame: np.ndarray) -> str:
    """将 numpy RGB frame 编码为 base64 PNG 字符串"""
    if PIL_AVAILABLE:
        img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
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
        self._last_action_idx = 3  # default: move_up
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

    def decide(self, state: CrafterState) -> int:
        self._step_count += 1

        # 非调用帧：重复上次动作
        if (self._step_count - 1) % self.api_interval != 0:
            return self._last_action_idx

        action_idx = self._call_api(state)
        self._last_action_idx = action_idx
        return action_idx

    def _call_api(self, state: CrafterState, max_retries: int = 3) -> int:
        text_desc = state.to_text_summary()

        for attempt in range(max_retries):
            try:
                if self.provider == "openai":
                    response_text = self._call_openai(state, text_desc)
                else:
                    response_text = self._call_anthropic(state, text_desc)

                action_idx = self._parse_action(response_text)
                if action_idx is not None:
                    return action_idx

                if attempt < max_retries - 1:
                    time.sleep(0.5 * (2 ** attempt))

            except Exception as e:
                print(f"[APIAgent] API call error (attempt {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(1.0 * (2 ** attempt))

        return self._last_action_idx

    def _call_openai(self, state: CrafterState, text_desc: str) -> str:
        messages = [{"role": "system", "content": CRAFTER_API_SYSTEM_PROMPT}]

        if self.mode == "vision" and state.frame is not None:
            # 放大到 256x256 以便模型看清
            frame = state.frame
            if PIL_AVAILABLE and frame.shape[0] < 128:
                img = Image.fromarray(frame)
                img = img.resize((256, 256), Image.NEAREST)
                frame = np.array(img)
            b64 = _frame_to_base64_png(frame)
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                    {"type": "text", "text": f"Game state:\n{text_desc}\n\nChoose action (0-16):"},
                ],
            })
        else:
            messages.append({
                "role": "user",
                "content": f"Game state:\n{text_desc}\n\nChoose action (0-16):",
            })

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=16,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()

    def _call_anthropic(self, state: CrafterState, text_desc: str) -> str:
        content = []

        if self.mode == "vision" and state.frame is not None:
            frame = state.frame
            if PIL_AVAILABLE and frame.shape[0] < 128:
                img = Image.fromarray(frame)
                img = img.resize((256, 256), Image.NEAREST)
                frame = np.array(img)
            b64 = _frame_to_base64_png(frame)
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
            "text": f"Game state:\n{text_desc}\n\nChoose action (0-16):",
        })

        resp = self._client.messages.create(
            model=self.model,
            system=CRAFTER_API_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": content}],
            max_tokens=16,
            temperature=0.3,
        )
        return resp.content[0].text.strip()

    @staticmethod
    def _parse_action(text: str) -> Optional[int]:
        """从 API 响应中提取 0-16 的数字"""
        text = text.strip()
        # 直接是 1-2 位数字
        if text.isdigit():
            val = int(text)
            if 0 <= val <= 16:
                return val
        # 搜索第一个合法数字（优先匹配两位数）
        import re
        matches = re.findall(r'\b(\d{1,2})\b', text)
        for m in matches:
            val = int(m)
            if 0 <= val <= 16:
                return val
        return None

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
    """MP4 视频写入器（imageio + ffmpeg），支持放大渲染"""

    def __init__(self, path: str, fps: int = 10, render_size: int = 256):
        if not IMAGEIO_AVAILABLE:
            raise RuntimeError("imageio not installed. Run: pip install imageio imageio-ffmpeg")
        self.path = path
        self.render_size = render_size
        self._writer = _iio_get_writer(
            path,
            format="FFMPEG",
            fps=fps,
            codec="libx264",
            output_params=["-pix_fmt", "yuv420p"],
        )
        self._frame_count = 0

    def write_frame(self, frame: np.ndarray):
        if frame is None:
            return
        # 放大小帧以便人类观看
        if frame.shape[0] < self.render_size and PIL_AVAILABLE:
            img = Image.fromarray(frame)
            img = img.resize((self.render_size, self.render_size), Image.NEAREST)
            frame = np.array(img)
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
    env: CrafterEnv,
    agent,
    max_steps: int = 10000,
    verbose: bool = True,
    record_video: bool = True,
    output_dir: str = "outputs_crafter_v5",
    session_id: Optional[str] = None,
    render_size: int = 256,
    multi_life: bool = False,
) -> Dict:
    """运行一局 Crafter 游戏，返回带二元新颖性标签的完整数据。

    Args:
        multi_life: 若为 True，死亡后自动重生继续，直到跑满 max_steps。
                    NoveltyTracker 状态跨生命保持（已访问格子、已解锁成就等不重置）。
    """

    if session_id is None:
        session_id = f"crafter_v5_{int(time.time()*1000)}_{os.urandom(4).hex()}"

    tracker = CrafterNoveltyTracker()
    video = None
    video_path = None

    if record_video and IMAGEIO_AVAILABLE:
        os.makedirs(output_dir, exist_ok=True)
        video_path = os.path.join(output_dir, f"{session_id}.mp4")
        video = VideoWriter(video_path, fps=10, render_size=render_size)

    state = env.reset()
    tracker.init(state)

    # 录制初始帧
    if video and state.frame is not None:
        video.write_frame(state.frame)

    steps_data = []
    deaths = 0
    t0 = time.time()

    try:
        for step in range(max_steps):
            # Human agent 可主动退出
            if hasattr(agent, 'quit_requested') and agent.quit_requested:
                break

            action_idx = agent.decide(state)
            action_idx = int(action_idx)

            reward, done, next_state = env.step(action_idx)

            # 录制帧
            if video and next_state.frame is not None:
                video.write_frame(next_state.frame)

            if done:
                deaths += 1
                steps_data.append({
                    "step": step,
                    "action": action_idx,
                    "action_name": ACTION_NAMES[action_idx] if action_idx < len(ACTION_NAMES) else "?",
                    "reward": reward,
                    "done": True,
                    "novel": False,
                    "reasons": ["death"],
                    "state": state.to_dict(),
                })

                if multi_life:
                    # 自动重生：重置环境，但保持 tracker 状态
                    state = env.reset()
                    # 重新初始化 tracker 的 prev 值（避免误判），但保留历史集合
                    tracker.prev_inventory = dict(state.inventory)
                    tracker.prev_health = state.health
                    tracker.prev_food = state.food
                    tracker.prev_drink = state.drink
                    tracker.prev_achievements = dict(state.achievements)
                    tracker.prev_defeat_counts = {
                        "defeat_zombie": state.achievements.get("defeat_zombie", 0),
                        "defeat_skeleton": state.achievements.get("defeat_skeleton", 0),
                    }
                    if video and state.frame is not None:
                        video.write_frame(state.frame)
                    if verbose:
                        print(f"  [life {deaths+1}] Respawned at step {step+1}")
                    continue
                else:
                    break

            is_novel, reasons = tracker.check(next_state, action_idx)

            steps_data.append({
                "step": step,
                "action": action_idx,
                "action_name": ACTION_NAMES[action_idx] if action_idx < len(ACTION_NAMES) else "?",
                "reward": reward,
                "done": False,
                "novel": is_novel,
                "reasons": reasons,
                "state": next_state.to_dict(),
            })

            state = next_state

            if verbose and step > 0 and step % 500 == 0:
                novel_so_far = sum(1 for s in steps_data if s["novel"])
                unlocked = sorted(tracker.unlocked_achievements)
                life_info = f" | deaths: {deaths}" if multi_life else ""
                print(f"  step {step}/{max_steps} | "
                      f"novel: {novel_so_far}/{len(steps_data)} "
                      f"({novel_so_far/len(steps_data)*100:.1f}%) | "
                      f"cells: {len(tracker.visited_cells)} | "
                      f"ach: {len(unlocked)}{life_info}")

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
        "scenario": "crafter_default",
        "agent": agent.info() if hasattr(agent, "info") else {},
        "config": {
            "max_steps": max_steps,
            "grid_cell_size": GRID_CELL_SIZE,
            "action_dim": ACTION_DIM,
            "buttons": ACTION_NAMES,
            "multi_life": multi_life,
        },
        "summary": {
            "total_steps": total,
            "duration_sec": round(duration, 3),
            "fps": round(total / duration, 1) if duration > 0 else 0,
            "novel_steps": novel_count,
            "not_novel_steps": total - novel_count,
            "novelty_rate": round(novel_count / total, 4) if total > 0 else 0,
            "unique_cells": len(tracker.visited_cells),
            "deaths": deaths,
            "achievements_unlocked": sorted(tracker.unlocked_achievements),
            "terrains_seen": sorted(tracker.seen_terrains),
            "items_discovered": sorted(tracker.seen_item_types),
            "reason_counts": reason_counts,
            "video_path": video_path,
        },
        "steps": steps_data,
    }

    if verbose:
        print()
        print("=" * 60)
        print(f"Session:      {session_id}")
        print(f"Steps:        {total} | Duration: {duration:.2f}s | FPS: {total/duration:.0f}" if duration > 0 else f"Steps: {total}")
        if multi_life:
            print(f"Deaths:       {deaths} (multi-life ON)")
        print(f"Novel:        {novel_count}/{total} ({novel_count/total*100:.1f}%)" if total > 0 else "Novel: 0")
        print(f"Reasons:      {reason_counts}")
        print(f"Cells:        {len(tracker.visited_cells)}")
        print(f"Achievements: {sorted(tracker.unlocked_achievements)}")
        print(f"Terrains:     {sorted(tracker.seen_terrains)}")
        print(f"Items:        {sorted(tracker.seen_item_types)}")
        if video_path:
            print(f"Video:        {video_path}")
        print("=" * 60)

    return result


# ---------------------------------------------------------------------------
# 导出 + 报告
# ---------------------------------------------------------------------------

def _build_report(result: Dict) -> str:
    """生成 Markdown 报告内容"""
    sid = result["session_id"]
    s = result["summary"]
    rc = s["reason_counts"]
    agent_info = result.get("agent", {})

    lines = [
        f"# Crafter Benchmark v5 Report",
        f"",
        f"| Key | Value |",
        f"|-----|-------|",
        f"| Session | {sid} |",
        f"| Agent | {agent_info.get('name', '?')} ({agent_info.get('type', '?')}) |",
        f"| Steps | {s['total_steps']} |",
        f"| Duration | {s['duration_sec']}s |",
        f"| FPS | {s['fps']} |",
        f"| **Novel Steps** | **{s['novel_steps']}** |",
        f"| **Novelty Rate** | **{s['novelty_rate']*100:.1f}%** |",
        f"| Unique Cells | {s['unique_cells']} |",
        f"| Deaths | {s.get('deaths', '?')} |",
        f"| Achievements | {', '.join(s.get('achievements_unlocked', [])) or 'none'} |",
        f"| Terrains | {', '.join(s.get('terrains_seen', []))} |",
        f"| Items | {', '.join(s.get('items_discovered', [])) or 'none'} |",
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

    if s.get("achievements_unlocked"):
        lines += [
            f"",
            f"## Achievements Unlocked ({len(s['achievements_unlocked'])} / 22)",
            f"",
        ]
        for ach in s["achievements_unlocked"]:
            lines.append(f"- {ach}")

    lines += [
        f"",
        f"---",
        f"*Generated {datetime.now().isoformat()} by benchmark_crafter_v5*",
    ]
    return "\n".join(lines) + "\n"


def export(result: Dict, output_dir: str = "outputs_crafter_v5") -> Tuple[str, str]:
    """导出 JSON 和 Markdown 报告"""
    os.makedirs(output_dir, exist_ok=True)
    sid = result["session_id"]
    fname = sid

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
    env: CrafterEnv,
    agent,
    episodes: int,
    max_steps: int,
    record_video: bool,
    output_dir: str,
    render_size: int = 256,
    multi_life: bool = False,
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
            render_size=render_size,
            multi_life=multi_life,
        )
        export(result, output_dir)
        results.append(result)

    return results


def merge_results(results: List[Dict], output_dir: str = "outputs_crafter_v5") -> str:
    """合并多局结果：去重 unique_cells，累计 novel_steps 等"""
    if not results:
        return ""

    all_cells: Set[Tuple[int, int]] = set()
    all_achievements: Set[str] = set()
    all_terrains: Set[str] = set()
    all_items: Set[str] = set()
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

        for ach in s.get("achievements_unlocked", []):
            all_achievements.add(ach)
        for t in s.get("terrains_seen", []):
            all_terrains.add(t)
        for it in s.get("items_discovered", []):
            all_items.add(it)

        for reason, count in s["reason_counts"].items():
            merged_reason_counts[reason] = merged_reason_counts.get(reason, 0) + count

        # 从 steps 重建 cells
        for step_data in r["steps"]:
            pos = step_data["state"]["position"]
            cell = (int(pos["x"]), int(pos["y"]))
            all_cells.add(cell)

    merged = {
        "version": "5.0-merged",
        "merged_at": datetime.now().isoformat(),
        "scenario": "crafter_default",
        "agent": results[0]["agent"],
        "episodes": len(results),
        "session_ids": session_ids,
        "summary": {
            "total_steps": total_steps,
            "total_duration_sec": round(total_duration, 3),
            "total_novel_steps": total_novel,
            "overall_novelty_rate": round(total_novel / total_steps, 4) if total_steps > 0 else 0,
            "unique_cells_across_episodes": len(all_cells),
            "achievements_unlocked": sorted(all_achievements),
            "terrains_seen": sorted(all_terrains),
            "items_discovered": sorted(all_items),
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
    if total_steps:
        print(f"  Total novel: {total_novel} ({total_novel/total_steps*100:.1f}%)")
    print(f"  Unique cells (deduplicated): {len(all_cells)}")
    print(f"  Achievements: {sorted(all_achievements)}")

    return merged_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Crafter Benchmark v5 — Multi-Agent + Video Recording"
    )
    parser.add_argument("--agent", default="random",
                        choices=["random", "smart_random", "human", "api"],
                        help="Agent type (default: random)")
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
    parser.add_argument("--render-size", type=int, default=256,
                        help="Video render size (upscale from 64x64, default: 256)")
    parser.add_argument("--multi-life", action="store_true",
                        help="Auto-respawn on death to fill full step budget")
    # Human agent options
    parser.add_argument("--human-fps", type=int, default=8,
                        help="Human play frame rate (default: 8)")
    parser.add_argument("--human-size", type=int, default=512,
                        help="Human play window size (default: 512)")
    # Batch
    parser.add_argument("-e", "--episodes", type=int, default=1,
                        help="Number of episodes to run")
    parser.add_argument("--merge-output", action="store_true",
                        help="Merge multi-episode results into one JSON")
    # General
    parser.add_argument("-n", "--steps", type=int, default=10000,
                        help="Max steps per episode (default: 10000)")
    parser.add_argument("-o", "--output", default="outputs_crafter_v5",
                        help="Output directory")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")

    args = parser.parse_args()

    print(f"Crafter Benchmark v5")
    print(f"Agent: {args.agent} | Steps: {args.steps} | Episodes: {args.episodes}"
          f"{' | multi-life' if args.multi_life else ''}")
    if not args.no_video:
        if IMAGEIO_AVAILABLE:
            print(f"Video recording: ON (render size: {args.render_size})")
        else:
            print("Video recording: DISABLED (imageio not installed)")
    print()

    if args.seed is not None:
        np.random.seed(args.seed)

    env = CrafterEnv(
        size=(64, 64),
        seed=args.seed,
    )

    # 创建 Agent
    if args.agent == "random":
        agent = RandomAgent(env.action_dim)
    elif args.agent == "smart_random":
        agent = SmartRandomAgent(env.action_dim)
    elif args.agent == "human":
        agent = HumanAgent(env.action_dim, render_size=args.human_size, fps=args.human_fps)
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
        render_size=args.render_size,
        multi_life=args.multi_life,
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
