"""新颖性检测器抽象基类 + 结果数据类 + NoveltyScorer"""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..config import (
    NOVELTY_PERCENTILE_THRESHOLD,
    NOVELTY_EMA_ALPHA,
    NOVELTY_EMA_ZSCORE,
    NOVELTY_WARMUP_STEPS,
    NOVELTY_WINDOW_SIZE,
)


@dataclass
class DetectorResult:
    """单检测器对一帧的判定结果"""
    score: float       # 新颖性原始分数（越高越新颖）
    is_novel: bool     # 是否判定为新颖


class NoveltyScorer:
    """Percentile + EMA z-score 双重新颖性判定。

    关键改进：
    - **先判断，后更新**：当前 score 不参与自身的阈值计算
    - **Percentile**：分布无关，窄带也能检出（top 10% 即 novel）
    - **EMA z-score**：z > 1.0 即为 novel（比旧 1.5 阈值更灵敏）
    - **Warm-up 返回 False**：消除前 N 步全 novel 的假象
    """

    def __init__(
        self,
        percentile: float = NOVELTY_PERCENTILE_THRESHOLD,
        ema_alpha: float = NOVELTY_EMA_ALPHA,
        ema_zscore: float = NOVELTY_EMA_ZSCORE,
        warmup: int = NOVELTY_WARMUP_STEPS,
        window: int = NOVELTY_WINDOW_SIZE,
    ):
        self.percentile = percentile
        self.ema_alpha = ema_alpha
        self.ema_zscore = ema_zscore
        self.warmup = warmup
        self.window = window

        self._scores: deque = deque(maxlen=window)
        self._ema_mean: float = 0.0
        self._ema_var: float = 0.0
        self._count: int = 0

    def __call__(self, score: float) -> bool:
        """先判断 novel，再更新内部状态。"""
        is_novel = self._judge(score)
        self._update(score)
        return is_novel

    def _judge(self, score: float) -> bool:
        if self._count < self.warmup:
            return False

        # Percentile check — 当前 score 不在窗口中
        pct_threshold = float(np.percentile(list(self._scores), self.percentile))
        pct_novel = score > pct_threshold

        # EMA z-score check
        std = max(np.sqrt(self._ema_var), 1e-8)
        z = (score - self._ema_mean) / std
        ema_novel = z > self.ema_zscore

        # 任一方法判定 novel 即为 novel
        return pct_novel or ema_novel

    def _update(self, score: float):
        self._scores.append(score)
        self._count += 1

        if self._count == 1:
            self._ema_mean = score
            self._ema_var = 0.0
        else:
            alpha = self.ema_alpha
            delta = score - self._ema_mean
            self._ema_mean += alpha * delta
            self._ema_var = (1 - alpha) * (self._ema_var + alpha * delta * delta)

    def reset(self):
        self._scores.clear()
        self._ema_mean = 0.0
        self._ema_var = 0.0
        self._count = 0


class BaseNoveltyDetector(ABC):
    """新颖性检测器抽象基类"""

    name: str = "base"

    @abstractmethod
    def check(self, frame: np.ndarray) -> DetectorResult:
        """检测一帧是否新颖。frame: (H, W, 3) float32 已归一化。"""
        ...

    def reset_episode(self) -> None:
        """Episode 重置时调用（清除 episodic memory 等）。默认空操作。"""
        pass

    def get_stats(self) -> Dict:
        """返回检测器内部统计信息。"""
        return {}
