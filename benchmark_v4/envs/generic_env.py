"""通用帧环境（任意 RGB 源，如视频文件、摄像头、Crafter 等）"""

from typing import Callable, Dict, List, Optional

import numpy as np

from .base_env import BaseEnv, Observation


class GenericFrameEnv(BaseEnv):
    """
    通用 RGB 帧环境。

    接受一个 step_fn 回调，返回 (frame, metadata, done, reward)。
    适用于将任意帧源（视频、摄像头、其他游戏引擎）包装为 BaseEnv。
    """

    def __init__(
        self,
        step_fn: Callable[[List[int]], tuple],
        reset_fn: Callable[[], np.ndarray],
        action_dim: int = 1,
        action_labels: Optional[List[str]] = None,
    ):
        self.step_fn = step_fn
        self.reset_fn = reset_fn
        self.action_dim = action_dim
        self.action_labels = action_labels or [f"action_{i}" for i in range(action_dim)]

    def reset(self) -> Observation:
        frame = self.reset_fn()
        return Observation(frame=frame)

    def step(self, action: List[int]) -> Observation:
        frame, metadata, done, reward = self.step_fn(action)
        return Observation(frame=frame, metadata=metadata, done=done, reward=reward)

    def close(self) -> None:
        pass
