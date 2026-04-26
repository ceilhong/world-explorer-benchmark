"""
多检测器流水线 + 观测 RMS 归一化

来自 RLeXplore 论文的关键改进：
- 所有检测器共享观测 RMS 归一化
- 维护帧的 running mean/var，归一化后送入各检测器
- 统一运行所有检测器并汇总结果
"""

from typing import Dict, List, Tuple

import numpy as np

from .base_detector import BaseNoveltyDetector, DetectorResult
from .re3_detector import RE3Detector
from .pieg_detector import PIEGDetector
from .rnd_detector import RNDDetector
from .e3b_detector import E3BDetector
from ..config import RMS_EPSILON, RMS_CLIP


class RunningMeanStd:
    """Welford 在线算法维护 running mean/var（用于 RMS 归一化）"""

    def __init__(self, shape: Tuple[int, ...] = ()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        batch_mean = np.mean(x)
        batch_var = np.var(x)
        batch_count = x.size

        delta = batch_mean - self.mean
        total = self.count + batch_count

        self.mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / total
        self.var = m2 / total
        self.count = total


DETECTOR_REGISTRY = {
    "re3": RE3Detector,
    "pieg": PIEGDetector,
    "rnd": RNDDetector,
    "e3b": E3BDetector,
}


class DetectorPipeline:
    """
    多检测器流水线。

    1. 接收 uint8 帧 → RMS 归一化为 float32
    2. 将归一化帧依次送入各检测器
    3. 汇总所有检测器结果
    """

    def __init__(self, detector_names: List[str], **kwargs):
        self.rms = RunningMeanStd()
        self.detectors: Dict[str, BaseNoveltyDetector] = {}

        for name in detector_names:
            if name not in DETECTOR_REGISTRY:
                raise ValueError(f"Unknown detector: {name}. Available: {list(DETECTOR_REGISTRY)}")
            self.detectors[name] = DETECTOR_REGISTRY[name](**kwargs)

    def process(self, frame: np.ndarray) -> Dict[str, DetectorResult]:
        """处理一帧，返回所有检测器的结果。frame: (H,W,3) uint8"""
        # 转 float32 并归一化到 [0, 1]
        f = frame.astype(np.float32) / 255.0

        # RMS 归一化
        self.rms.update(f)
        f_norm = (f - self.rms.mean) / np.sqrt(self.rms.var + RMS_EPSILON)
        f_norm = np.clip(f_norm, -RMS_CLIP, RMS_CLIP).astype(np.float32)

        results = {}
        for name, det in self.detectors.items():
            results[name] = det.check(f_norm)
        return results

    def reset_episode(self):
        for det in self.detectors.values():
            det.reset_episode()

    def get_all_stats(self) -> Dict[str, Dict]:
        return {name: det.get_stats() for name, det in self.detectors.items()}

    @staticmethod
    def aggregate(results: Dict[str, "DetectorResult"]) -> Dict[str, bool]:
        """跨检测器聚合判断。

        返回:
            {"any_novel": bool, "majority_novel": bool}
        """
        if not results:
            return {"any_novel": False, "majority_novel": False}
        novel_flags = [r.is_novel for r in results.values()]
        any_novel = any(novel_flags)
        majority_novel = sum(novel_flags) > len(novel_flags) / 2
        return {"any_novel": any_novel, "majority_novel": majority_novel}
