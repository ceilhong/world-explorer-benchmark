"""
PIE-G 检测器 — 冻结 ImageNet ResNet-18 Layer2 特征 + k-NN

论文来源：PIE-G (NeurIPS'22)
核心原理：
  1. 使用 ImageNet 预训练的 ResNet-18（冻结 Layer2 输出）
  2. 将帧编码为中层特征向量（语义丰富且泛化）
  3. k-NN 距离做新颖性评分
  4. 零训练：不更新任何网络参数
"""

from typing import Dict, List

import numpy as np

from .base_detector import BaseNoveltyDetector, DetectorResult, NoveltyScorer
from ..config import DEFAULT_KNN_K

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from torchvision import models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


class PIEGDetector(BaseNoveltyDetector):
    name = "pieg"

    def __init__(
        self,
        k: int = DEFAULT_KNN_K,
        max_memory: int = 5000,
    ):
        self.k = k
        self.max_memory = max_memory
        self.embeddings: List[np.ndarray] = []
        self.scores: List[float] = []
        self.embed_dim = 0
        self._scorer = NoveltyScorer()

        if TORCH_AVAILABLE and TORCHVISION_AVAILABLE:
            self._init_resnet()
        else:
            self.encoder = None

    def _init_resnet(self):
        """冻结 ResNet-18 Layer2 作为特征提取器"""
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # 截取到 layer2 输出
        self.encoder = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        # layer2 输出通道数 = 128
        self.embed_dim = 128

    def _encode(self, frame: np.ndarray) -> np.ndarray:
        if self.encoder is not None:
            with torch.no_grad():
                t = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()
                # ImageNet 归一化
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                t = (t - mean) / std
                emb = self.encoder(t).squeeze(0).numpy()
            return emb
        # fallback
        small = frame[::8, ::8, :].flatten()
        self.embed_dim = min(len(small), 128)
        return small[:self.embed_dim]

    def _knn_distance(self, emb: np.ndarray) -> float:
        n = len(self.embeddings)
        if n < self.k:
            return float("inf")
        stack = np.stack(self.embeddings)
        dists = np.linalg.norm(stack - emb, axis=1)
        k = min(self.k, n)
        knn = np.partition(dists, k - 1)[:k]
        return float(np.mean(knn))

    def check(self, frame: np.ndarray) -> DetectorResult:
        emb = self._encode(frame)
        score = self._knn_distance(emb)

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
            return {"memory_size": len(self.embeddings), "backend": "resnet18_layer2" if self.encoder is not None else "numpy_fallback"}
        return {
            "mean_score": float(np.mean(recent)),
            "std_score": float(np.std(recent)),
            "memory_size": len(self.embeddings),
            "backend": "resnet18_layer2" if self.encoder is not None else "numpy_fallback",
        }
