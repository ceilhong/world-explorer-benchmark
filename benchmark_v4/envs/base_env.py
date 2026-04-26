"""环境抽象基类 + Observation 数据类"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np


@dataclass
class Observation:
    """一帧观测，只要求 RGB 帧，其他可选。"""
    frame: np.ndarray                           # (H, W, 3) uint8 RGB — 唯一必填
    metadata: Dict[str, Any] = field(default_factory=dict)  # 环境特定信息
    done: bool = False
    reward: float = 0.0


class BaseEnv(ABC):
    """环境抽象基类。只要能产出 RGB 帧的源都可接入。"""

    action_dim: int = 0
    action_labels: List[str] = []

    @abstractmethod
    def reset(self) -> Observation:
        ...

    @abstractmethod
    def step(self, action: List[int]) -> Observation:
        ...

    @abstractmethod
    def close(self) -> None:
        ...
