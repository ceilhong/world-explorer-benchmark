"""
RND 检测器 — Random Network Distillation + RMS 归一化 + 正交初始化

论文来源：RND (ICLR'19) + RLeXplore 改进 (ICML'24)
核心原理：
  1. target_net: 固定随机初始化 CNN
  2. predictor_net: 可训练 CNN（正交初始化）
  3. 预测误差 = MSE(predictor(frame), target(frame))
  4. 见过的帧 → 误差小 → not novel；新帧 → 误差大 → novel
"""

from typing import Dict, List

import numpy as np

from .base_detector import BaseNoveltyDetector, DetectorResult, NoveltyScorer
from ..config import DEFAULT_EMBED_DIM, DEFAULT_RND_LR

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _orthogonal_init(module: "nn.Module", gain: float = 1.0):
    """正交初始化（RLeXplore 推荐）"""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class RNDDetector(BaseNoveltyDetector):
    name = "rnd"

    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        lr: float = DEFAULT_RND_LR,
    ):
        self.embed_dim = embed_dim
        self.lr = lr
        self.errors: List[float] = []
        self._scorer = NoveltyScorer()

        if TORCH_AVAILABLE:
            self._init_torch()
        else:
            self.use_torch = False
            self.prev_frame = None

    def _init_torch(self):
        self.use_torch = True

        def make_cnn():
            return nn.Sequential(
                nn.Conv2d(3, 32, 8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, 4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(64, self.embed_dim),
            )

        # Target: 固定随机网络
        self.target = make_cnn()
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad = False

        # Predictor: 正交初始化 + 可训练
        self.predictor = make_cnn()
        self.predictor.apply(lambda m: _orthogonal_init(m, gain=np.sqrt(2)))
        self.optimizer = optim.Adam(self.predictor.parameters(), lr=self.lr)

    def check(self, frame: np.ndarray) -> DetectorResult:
        if self.use_torch:
            return self._check_torch(frame)
        return self._check_numpy(frame)

    def _check_torch(self, frame: np.ndarray) -> DetectorResult:
        x = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()

        with torch.no_grad():
            target_emb = self.target(x)
        pred_emb = self.predictor(x)

        error = ((pred_emb - target_emb) ** 2).mean().item()

        # 训练 predictor
        loss = ((pred_emb - target_emb.detach()) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.errors.append(error)
        is_novel = self._scorer(error)
        return DetectorResult(score=error, is_novel=is_novel)

    def _check_numpy(self, frame: np.ndarray) -> DetectorResult:
        small = frame[::4, ::4, :].astype(np.float32)
        if self.prev_frame is not None:
            diff = float(np.abs(small - self.prev_frame).mean())
        else:
            diff = 999.0
        self.prev_frame = small.copy()
        self.errors.append(diff)
        is_novel = self._scorer(diff)
        return DetectorResult(score=diff, is_novel=is_novel)

    def reset_episode(self) -> None:
        self.errors.clear()
        self._scorer.reset()
        if not self.use_torch:
            self.prev_frame = None

    def get_stats(self) -> Dict:
        if not self.errors:
            return {}
        recent = self.errors[-200:]
        return {
            "mean_error": float(np.mean(recent)),
            "std_error": float(np.std(recent)),
            "total_frames": len(self.errors),
            "backend": "torch_rnd" if self.use_torch else "numpy_pixeldiff",
        }
