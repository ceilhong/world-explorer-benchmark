"""
RE3 检测器 — 固定随机编码器 + k-NN 距离

论文来源：RLeXplore (ICML'24)
核心原理：
  1. 固定随机初始化的 CNN 编码器（零训练）
  2. 将每帧编码为低维 embedding
  3. 计算与历史 embedding 的 k-NN 距离作为新颖性分数
  4. 距离越远 → 越新颖
"""

from typing import Dict, List

import numpy as np

from .base_detector import BaseNoveltyDetector, DetectorResult, NoveltyScorer
from ..config import DEFAULT_EMBED_DIM, DEFAULT_KNN_K

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class RE3Detector(BaseNoveltyDetector):
    name = "re3"

    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        k: int = DEFAULT_KNN_K,
        max_memory: int = 5000,
    ):
        self.embed_dim = embed_dim
        self.k = k
        self.max_memory = max_memory
        self.embeddings: List[np.ndarray] = []
        self.scores: List[float] = []
        self._scorer = NoveltyScorer()

        if TORCH_AVAILABLE:
            self._init_encoder()
        else:
            self.encoder = None

    def _init_encoder(self):
        """构建固定随机 CNN 编码器"""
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
        # 固定参数（零训练）
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def _encode(self, frame: np.ndarray) -> np.ndarray:
        """frame: (H,W,3) float32 → embedding (embed_dim,)"""
        if self.encoder is not None:
            with torch.no_grad():
                t = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()
                emb = self.encoder(t).squeeze(0).numpy()
            return emb
        # numpy fallback: 下采样 + 展平
        small = frame[::4, ::4, :].flatten()
        rng = np.random.RandomState(42)
        proj = rng.randn(len(small), self.embed_dim).astype(np.float32) * 0.01
        return small @ proj

    def _knn_distance(self, emb: np.ndarray) -> float:
        n = len(self.embeddings)
        if n < self.k:
            return float("inf")
        stack = np.stack(self.embeddings)  # (N, D)
        dists = np.linalg.norm(stack - emb, axis=1)
        k = min(self.k, n)
        knn = np.partition(dists, k - 1)[:k]
        return float(np.mean(knn))

    def check(self, frame: np.ndarray) -> DetectorResult:
        emb = self._encode(frame)
        score = self._knn_distance(emb)

        # 存储 embedding（FIFO）
        self.embeddings.append(emb)
        if len(self.embeddings) > self.max_memory:
            self.embeddings.pop(0)

        self.scores.append(score)
        is_novel = self._scorer(score)
        return DetectorResult(score=score, is_novel=is_novel)

    def reset_episode(self) -> None:
        self.embeddings.clear()
        self.scores.clear()
        self._scorer.reset()

    def get_stats(self) -> Dict:
        if not self.scores:
            return {}
        recent = [s for s in self.scores[-200:] if np.isfinite(s)]
        if not recent:
            return {"memory_size": len(self.embeddings), "backend": "torch" if self.encoder is not None else "numpy"}
        return {
            "mean_score": float(np.mean(recent)),
            "std_score": float(np.std(recent)),
            "memory_size": len(self.embeddings),
            "backend": "torch" if self.encoder is not None else "numpy",
        }
