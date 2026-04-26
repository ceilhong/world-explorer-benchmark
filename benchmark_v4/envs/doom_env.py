"""VizDoom 环境适配器（从 v3 重构，实现 BaseEnv 接口）"""

import os
import time
import importlib.util
from typing import Dict, List, Optional

import numpy as np

from .base_env import BaseEnv, Observation
from ..config import BUILTIN_SCENARIOS

try:
    import vizdoom as vzd
    DOOM_AVAILABLE = True
except ImportError:
    DOOM_AVAILABLE = False

# 标准按钮和变量（延迟到 DOOM_AVAILABLE 后定义）
STANDARD_BUTTONS = []
STANDARD_VARIABLES = []
VIZDOOM_SCENARIOS_DIR: Optional[str] = None

if DOOM_AVAILABLE:
    STANDARD_BUTTONS = [
        vzd.Button.MOVE_FORWARD,
        vzd.Button.MOVE_BACKWARD,
        vzd.Button.MOVE_LEFT,
        vzd.Button.MOVE_RIGHT,
        vzd.Button.TURN_LEFT,
        vzd.Button.TURN_RIGHT,
        vzd.Button.ATTACK,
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
    _vd_path = os.path.dirname(importlib.util.find_spec("vizdoom").origin)
    _candidate = os.path.join(_vd_path, "scenarios")
    if os.path.isdir(_candidate):
        VIZDOOM_SCENARIOS_DIR = _candidate

BUTTON_LABELS = [
    "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_LEFT", "MOVE_RIGHT",
    "TURN_LEFT", "TURN_RIGHT", "ATTACK",
]


class DoomEnv(BaseEnv):
    """VizDoom 环境封装（支持 PLAYER / SPECTATOR 模式）"""

    def __init__(
        self,
        scenario: str = "defend_the_center",
        config_path: Optional[str] = None,
        window: bool = False,
        timeout: int = 2100,
        seed: Optional[int] = None,
        human_mode: bool = False,
        resolution: str = "160x120",
    ):
        if not DOOM_AVAILABLE:
            raise RuntimeError("VizDoom not installed. Run: pip install vizdoom")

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

        for btn in STANDARD_BUTTONS:
            self.game.add_available_button(btn)
        for var in STANDARD_VARIABLES:
            self.game.add_available_game_variable(var)

        res_map = {
            "160x120": vzd.ScreenResolution.RES_160X120,
            "320x240": vzd.ScreenResolution.RES_320X240,
            "640x480": vzd.ScreenResolution.RES_640X480,
        }
        self.game.set_screen_resolution(res_map.get(resolution, vzd.ScreenResolution.RES_160X120))
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_window_visible(window)
        self.game.set_episode_timeout(timeout)

        if human_mode:
            # macOS 上 SPECTATOR/ASYNC_SPECTATOR 无法捕获键盘输入，
            # 改用 PLAYER 模式 + HumanAgent（pynput 监听键盘）发送动作
            self.game.set_mode(vzd.Mode.PLAYER)
        else:
            self.game.set_mode(vzd.Mode.PLAYER)

        if seed is not None:
            self.game.set_seed(seed)

        self.game.init()
        self.action_dim = len(STANDARD_BUTTONS)
        self.action_labels = BUTTON_LABELS[:]
        self._last_action: List[int] = [0] * self.action_dim

    def reset(self) -> Observation:
        self.game.new_episode()
        return self._read_obs()

    def step(self, action: List[int]) -> Observation:
        if self.human_mode:
            # PLAYER 模式 + pynput：由 HumanAgent 提供动作
            self.game.make_action(action)
            self._last_action = action
            # 控制帧率给人类反应时间
            time.sleep(1.0 / 35)
        else:
            self.game.make_action(action)
            self._last_action = action

        done = self.game.is_episode_finished()
        if done:
            return Observation(
                frame=np.zeros((120, 160, 3), dtype=np.uint8),
                metadata=self._dead_metadata(),
                done=True,
                reward=self.game.get_last_reward(),
            )
        return self._read_obs()

    def get_last_action(self) -> List[int]:
        return self._last_action

    def _read_obs(self) -> Observation:
        g = self.game
        gs = g.get_state()
        frame = gs.screen_buffer if gs and gs.screen_buffer is not None else np.zeros((120, 160, 3), dtype=np.uint8)

        metadata = {
            "position": {
                "x": float(g.get_game_variable(vzd.GameVariable.POSITION_X)),
                "y": float(g.get_game_variable(vzd.GameVariable.POSITION_Y)),
                "z": float(g.get_game_variable(vzd.GameVariable.POSITION_Z)),
            },
            "angle": float(g.get_game_variable(vzd.GameVariable.ANGLE)),
            "health": float(g.get_game_variable(vzd.GameVariable.HEALTH)),
            "armor": float(g.get_game_variable(vzd.GameVariable.ARMOR)),
            "weapon": int(g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON)),
            "weapon_ammo": int(g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO)),
            "kill_count": int(g.get_game_variable(vzd.GameVariable.KILLCOUNT)),
            "item_count": int(g.get_game_variable(vzd.GameVariable.ITEMCOUNT)),
            "secret_count": int(g.get_game_variable(vzd.GameVariable.SECRETCOUNT)),
            "damage_count": int(g.get_game_variable(vzd.GameVariable.DAMAGECOUNT)),
        }

        return Observation(
            frame=frame,
            metadata=metadata,
            done=False,
            reward=self.game.get_last_reward(),
        )

    @staticmethod
    def _dead_metadata() -> Dict:
        return {
            "position": {"x": 0, "y": 0, "z": 0},
            "angle": 0, "health": 0, "armor": 0,
            "weapon": 0, "weapon_ammo": 0,
            "kill_count": 0, "item_count": 0,
            "secret_count": 0, "damage_count": 0,
        }

    def close(self) -> None:
        self.game.close()
