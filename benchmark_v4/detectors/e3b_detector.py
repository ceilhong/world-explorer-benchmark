"""
E3B 检测器 — Elliptical Episodic Bonus

论文来源：E3B (NeurIPS'22) + RLeXplore (ICML'24)
核心原理：
  1. 固定随机编码器将帧映射为 embedding
  2. 维护逆协方差矩阵 C^{-1}（Sherman-Morrison 在线更新）
  3. bonus = e^T C^{-1} e（椭球形 episodic bonus）
  4. 首次见到的方向 → bonus 大 → novel
"""

from typing import Dict, List

import numpy as np

from .base_detector import BaseNoveltyDetector, DetectorResult, NoveltyScorer
from ..config import DEFAULT_EMBED_DIM

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class E3BDetector(BaseNoveltyDetector):
    name = "e3b"

    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        ridge: float = 0.1,
    ):
        self.embed_dim = embed_dim
        self.ridge = ridge
        self.scores: List[float] = []
        self._scorer = NoveltyScorer()

        # C^{-1}: 逆协方差矩阵，初始化为 (1/ridge) * I
        self.C_inv: np.ndarray = np.eye(embed_dim, dtype=np.float32) / ridge

        if TORCH_AVAILABLE:
            self._init_encoder()
        else:
            self.encoder = None

    def _init_encoder(self):
        """固定随机 CNN 编码器"""
        self.encoder = nn.Sequential(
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
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def _encode(self, frame: np.ndarray) -> np.ndarray:
        if self.encoder is not None:
            with torch.no_grad():
                t = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()
                emb = self.encoder(t).squeeze(0).numpy()
            return emb
        small = frame[::4, ::4, :].flatten()
        rng = np.random.RandomState(123)
        proj = rng.randn(len(small), self.embed_dim).astype(np.float32) * 0.01
        return small @ proj

    def check(self, frame: np.ndarray) -> DetectorResult:
        emb = self._encode(frame)  # (D,)

        # bonus = e^T C^{-1} e
        u = self.C_inv @ emb   # (D,)
        bonus = float(emb @ u)

        # Sherman-Morrison 更新: C^{-1} -= (C^{-1} e)(e^T C^{-1}) / (1 + e^T C^{-1} e)
        denom = 1.0 + bonus
        self.C_inv -= np.outer(u, u) / denom

        self.scores.append(bonus)
        is_novel = self._scorer(bonus)
        return DetectorResult(score=bonus, is_novel=is_novel)

    def reset_episode(self) -> None:
        self.C_inv = np.eye(self.embed_dim, dtype=np.float32) / self.ridge
        self.scores.clear()
        self._scorer.reset()

    def get_stats(self) -> Dict:
        if not self.scores:
            return {}
        recent = self.scores[-200:]
        return {
            "mean_score": float(np.mean(recent)),
            "std_score": float(np.std(recent)),
            "total_frames": len(self.scores),
            "backend": "torch" if self.encoder is not None else "numpy",
        }
