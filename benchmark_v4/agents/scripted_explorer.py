"""脚本探索 Agent（从 v3 改进）"""

from typing import Dict, List, Tuple

import numpy as np

from .base_agent import BaseAgent
from ..envs.base_env import Observation


class ScriptedExplorer(BaseAgent):
    """
    脚本化探索 Agent：
    - 大部分时间前进
    - 周期性转向
    - 检测"卡住"（位置不变）→ 随机大转弯
    - 偶尔攻击和侧移
    """

    def __init__(self, action_dim: int, action_labels: List[str] | None = None):
        super().__init__(action_dim, action_labels)
        self._step = 0
        self._last_positions: List[Tuple[float, float]] = []
        self._turn_dir = 1
        self._stuck_counter = 0

    def decide(self, obs: Observation) -> List[int]:
        action = [0] * self.action_dim
        self._step += 1

        pos_data = obs.metadata.get("position", {})
        pos = (pos_data.get("x", 0.0), pos_data.get("y", 0.0))
        self._last_positions.append(pos)
        if len(self._last_positions) > 30:
            self._last_positions.pop(0)

        is_stuck = False
        if len(self._last_positions) >= 20:
            recent = self._last_positions[-20:]
            dx = max(p[0] for p in recent) - min(p[0] for p in recent)
            dy = max(p[1] for p in recent) - min(p[1] for p in recent)
            if dx < 5 and dy < 5:
                is_stuck = True
                self._stuck_counter += 1

        if is_stuck:
            if self._stuck_counter % 3 == 0:
                self._turn_dir = 1 - self._turn_dir
            turn_idx = min(4 + self._turn_dir, self.action_dim - 1)
            action[turn_idx] = 1
            if np.random.random() < 0.3 and self.action_dim > 1:
                action[1] = 1  # MOVE_BACKWARD
            if self._stuck_counter > 5:
                action = [0] * self.action_dim
                for i in np.random.choice(self.action_dim, min(3, self.action_dim), replace=False):
                    action[i] = 1
                self._stuck_counter = 0
        else:
            self._stuck_counter = 0
            action[0] = 1  # MOVE_FORWARD

            turn_period = 15 + (self._step // 100) % 10
            if self._step % turn_period < 5:
                turn_idx = min(4 + self._turn_dir, self.action_dim - 1)
                action[turn_idx] = 1

            if self._step % 50 == 0:
                self._turn_dir = 1 - self._turn_dir

            if np.random.random() < 0.1 and self.action_dim > 3:
                action[2 + int(np.random.random() > 0.5)] = 1

            if np.random.random() < 0.15 and self.action_dim > 6:
                action[6] = 1  # ATTACK

        return action

    def info(self) -> Dict:
        return {"name": "ScriptedExplorer", "type": "scripted_explorer"}
