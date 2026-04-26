"""随机 Agent"""

from typing import Dict, List

import numpy as np

from .base_agent import BaseAgent
from ..envs.base_env import Observation


class RandomAgent(BaseAgent):
    """随机按 1-2 个按键。"""

    def decide(self, obs: Observation) -> List[int]:
        action = [0] * self.action_dim
        n = np.random.randint(1, 3)
        for i in np.random.choice(self.action_dim, n, replace=False):
            action[i] = 1
        return action

    def info(self) -> Dict:
        return {"name": "RandomAgent", "type": "random"}
