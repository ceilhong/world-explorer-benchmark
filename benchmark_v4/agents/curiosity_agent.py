"""
好奇心驱动 Agent — 用检测器分数引导探索

策略：
- 新颖性低 → 大转弯探索新区域
- 新颖性高 → 减速观察（前进 + 偶尔转头）
- 结合 ScriptedExplorer 的卡住检测
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from .base_agent import BaseAgent
from ..envs.base_env import Observation


class CuriosityDrivenAgent(BaseAgent):
    """用检测器新颖性分数引导探索的 Agent。"""

    def __init__(self, action_dim: int, action_labels: List[str] | None = None):
        super().__init__(action_dim, action_labels)
        self._step = 0
        self._last_positions: List[Tuple[float, float]] = []
        self._turn_dir = 1
        self._stuck_counter = 0
        self._novelty_score: float = 0.0  # 外部通过 set_novelty 更新

    def set_novelty(self, score: float):
        """由 SessionRunner 在每步后调用，传入当前帧的平均新颖性分数。"""
        self._novelty_score = score

    def decide(self, obs: Observation) -> List[int]:
        action = [0] * self.action_dim
        self._step += 1

        # 卡住检测
        pos_data = obs.metadata.get("position", {})
        pos = (pos_data.get("x", 0.0), pos_data.get("y", 0.0))
        self._last_positions.append(pos)
        if len(self._last_positions) > 30:
            self._last_positions.pop(0)

        is_stuck = self._check_stuck()

        if is_stuck:
            return self._unstuck_action()

        # 好奇心策略
        if self._novelty_score > 0.5:
            # 新颖性高 → 减速观察：慢慢前进 + 左右看
            action[0] = 1  # MOVE_FORWARD
            if self._step % 10 < 3 and self.action_dim > 5:
                action[4 + (self._step % 2)] = 1  # 交替转头
        else:
            # 新颖性低 → 大转弯探索
            turn_idx = min(4 + self._turn_dir, self.action_dim - 1)
            action[turn_idx] = 1
            if self._step % 8 < 5:
                action[0] = 1  # 前进
            if self._step % 40 == 0:
                self._turn_dir = 1 - self._turn_dir

        # 偶尔攻击
        if np.random.random() < 0.1 and self.action_dim > 6:
            action[6] = 1

        return action

    def _check_stuck(self) -> bool:
        if len(self._last_positions) < 20:
            return False
        recent = self._last_positions[-20:]
        dx = max(p[0] for p in recent) - min(p[0] for p in recent)
        dy = max(p[1] for p in recent) - min(p[1] for p in recent)
        if dx < 5 and dy < 5:
            self._stuck_counter += 1
            return True
        self._stuck_counter = 0
        return False

    def _unstuck_action(self) -> List[int]:
        action = [0] * self.action_dim
        if self._stuck_counter % 3 == 0:
            self._turn_dir = 1 - self._turn_dir
        turn_idx = min(4 + self._turn_dir, self.action_dim - 1)
        action[turn_idx] = 1
        if np.random.random() < 0.3 and self.action_dim > 1:
            action[1] = 1
        if self._stuck_counter > 5:
            action = [0] * self.action_dim
            for i in np.random.choice(self.action_dim, min(3, self.action_dim), replace=False):
                action[i] = 1
            self._stuck_counter = 0
        return action

    def info(self) -> Dict:
        return {"name": "CuriosityDrivenAgent", "type": "curiosity"}
