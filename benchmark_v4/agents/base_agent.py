"""Agent 抽象基类"""

from abc import ABC, abstractmethod
from typing import Dict, List

from ..envs.base_env import Observation


class BaseAgent(ABC):
    """所有 Agent 的抽象基类。"""

    def __init__(self, action_dim: int, action_labels: List[str] | None = None):
        self.action_dim = action_dim
        self.action_labels = action_labels or []

    @abstractmethod
    def decide(self, obs: Observation) -> List[int]:
        """根据当前观测返回动作向量。"""
        ...

    @abstractmethod
    def info(self) -> Dict:
        """返回 Agent 元信息。"""
        ...
