"""人类操控 Agent — pynput 键盘监听（macOS 兼容）"""

import threading
from typing import Dict, List, Set

from .base_agent import BaseAgent
from ..envs.base_env import Observation

try:
    from pynput import keyboard
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False

# 键盘映射：按键 → 动作索引
# 动作顺序: MOVE_FORWARD(0), MOVE_BACKWARD(1), MOVE_LEFT(2), MOVE_RIGHT(3),
#           TURN_LEFT(4), TURN_RIGHT(5), ATTACK(6)
_KEY_MAP = {
    keyboard.Key.up: 0,        # ↑ → MOVE_FORWARD
    keyboard.Key.down: 1,      # ↓ → MOVE_BACKWARD
    keyboard.Key.left: 4,      # ← → TURN_LEFT
    keyboard.Key.right: 5,     # → → TURN_RIGHT
    keyboard.Key.ctrl_l: 6,    # Left Ctrl → ATTACK
    keyboard.Key.ctrl_r: 6,    # Right Ctrl → ATTACK
    keyboard.Key.space: 6,     # Space → ATTACK
} if PYNPUT_AVAILABLE else {}

_CHAR_MAP = {
    'w': 0,  # W → MOVE_FORWARD
    's': 1,  # S → MOVE_BACKWARD
    'a': 2,  # A → MOVE_LEFT
    'd': 3,  # D → MOVE_RIGHT
    'q': 4,  # Q → TURN_LEFT
    'e': 5,  # E → TURN_RIGHT
}


class HumanAgent(BaseAgent):
    """
    人类操控 Agent。

    通过 pynput 监听键盘输入，将按键映射为 VizDoom 动作。
    支持方向键和 WASD 两套操作方案：

      方向键 ↑↓ = 前进/后退, ←→ = 左转/右转
      WASD    = 前进/后退/左移/右移, QE = 左转/右转
      Ctrl/Space = 攻击

    使用 PLAYER 模式（非 SPECTATOR），由 Agent 直接发送动作。
    """

    def __init__(self, action_dim: int, action_labels: list | None = None):
        super().__init__(action_dim, action_labels)
        self._pressed: Set = set()
        self._listener = None

        if PYNPUT_AVAILABLE:
            self._listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self._listener.daemon = True
            self._listener.start()
            print("[HumanAgent] Keyboard listener started.")
            print("  Controls: Arrow keys or WASD to move, Q/E to turn, Ctrl/Space to attack")
        else:
            print("[HumanAgent] WARNING: pynput not installed. Run: pip install pynput")
            print("  All actions will be empty (no input).")

    def _on_press(self, key):
        self._pressed.add(key)

    def _on_release(self, key):
        self._pressed.discard(key)

    def decide(self, obs: Observation) -> List[int]:
        action = [0] * self.action_dim
        if not PYNPUT_AVAILABLE:
            return action

        pressed = set(self._pressed)  # snapshot
        for key in pressed:
            # 特殊键（方向键、Ctrl 等）
            if key in _KEY_MAP:
                idx = _KEY_MAP[key]
                if idx < self.action_dim:
                    action[idx] = 1
            # 字符键（WASD、QE）
            elif hasattr(key, 'char') and key.char and key.char.lower() in _CHAR_MAP:
                idx = _CHAR_MAP[key.char.lower()]
                if idx < self.action_dim:
                    action[idx] = 1

        return action

    def info(self) -> Dict:
        return {"name": "HumanPlayer", "type": "human"}
