"""VLN Agents — 基线导航策略

提供四种 baseline agent 用于 VLN benchmark 评测：
  1. RandomVLNAgent: 随机选择可达邻居
  2. OracleVLNAgent: 严格按 ground-truth 路径导航
  3. ShortestPathAgent: 每步选择最短路径上的下一跳
  4. FrontierVLNAgent: 优先选择未访问过的 viewpoint (curiosity-driven)
"""

import random
from typing import Dict, List, Set

from .base_agent import BaseAgent
from ..envs.base_env import Observation


class RandomVLNAgent(BaseAgent):
    """随机导航 agent：每步随机选择一个可达邻居。"""

    def __init__(self, action_dim: int = 16, action_labels: List[str] | None = None,
                 stop_prob: float = 0.05, seed: int | None = None):
        super().__init__(action_dim, action_labels)
        self.stop_prob = stop_prob
        self.rng = random.Random(seed)

    def decide(self, obs: Observation) -> List[int]:
        navigable = obs.metadata.get("navigable", [])
        if not navigable or self.rng.random() < self.stop_prob:
            return [0]  # STOP

        # 随机选择一个邻居（action 1..N）
        idx = self.rng.randint(1, len(navigable))
        return [idx]

    def info(self) -> Dict:
        return {"name": "RandomVLNAgent", "type": "random_vln"}


class OracleVLNAgent(BaseAgent):
    """Oracle agent：严格按 ground-truth 路径导航。

    作为性能上限参考。
    """

    def __init__(self, action_dim: int = 16, action_labels: List[str] | None = None):
        super().__init__(action_dim, action_labels)
        self._path_idx: int = 0  # 当前在 GT 路径的第几步

    def decide(self, obs: Observation) -> List[int]:
        gt_path = obs.metadata.get("gt_path", [])
        current_vp = obs.metadata.get("viewpoint_id", "")
        navigable = obs.metadata.get("navigable", [])

        # 找到当前在 GT 路径中的位置
        if current_vp in gt_path:
            self._path_idx = gt_path.index(current_vp)

        # 下一个目标 viewpoint
        next_idx = self._path_idx + 1
        if next_idx >= len(gt_path):
            return [0]  # 已到终点，STOP

        target_vp = gt_path[next_idx]

        # 在可达邻居中找到目标
        for i, nb in enumerate(navigable):
            if nb["viewpoint_id"] == target_vp:
                return [i + 1]  # action 1-indexed

        # 目标不在直接邻居中（GT 路径可能跳跃），STOP
        return [0]

    def info(self) -> Dict:
        return {"name": "OracleVLNAgent", "type": "oracle_vln"}


class ShortestPathAgent(BaseAgent):
    """最短路径 agent：每步选择离目标最近的邻居。

    需要知道目标位置（从 metadata 的 gt_goal 获取）。
    """

    def __init__(self, action_dim: int = 16, action_labels: List[str] | None = None):
        super().__init__(action_dim, action_labels)

    def decide(self, obs: Observation) -> List[int]:
        navigable = obs.metadata.get("navigable", [])
        dist_to_goal = obs.metadata.get("distance_to_goal", float("inf"))

        if not navigable:
            return [0]

        # 如果已经很近了，停止
        if dist_to_goal <= 3.0:
            return [0]

        # 选择距离目标最近的邻居
        # 注意：这里用的是 metadata 中的 distance（到邻居的距离），
        # 需要配合导航图的最短距离来选择。简化版：选最近的邻居。
        best_idx = -1
        best_dist = dist_to_goal  # 当前距离

        for i, nb in enumerate(navigable):
            # 简单启发：选离目标方向最近的
            # 这里假设 nb 的 distance 是到邻居的距离
            # 实际应该计算 nb 到 goal 的距离，但需要导航图
            # 简化：选距离当前位置最远的（倾向前进而非原地）
            nb_dist = nb.get("distance", 0)
            if best_idx == -1 or nb_dist > best_dist:
                best_dist = nb_dist
                best_idx = i

        if best_idx >= 0:
            return [best_idx + 1]
        return [0]

    def info(self) -> Dict:
        return {"name": "ShortestPathAgent", "type": "shortest_path_vln"}


class FrontierVLNAgent(BaseAgent):
    """Frontier agent：优先选择未访问过的 viewpoint。

    类似 curiosity-driven 探索策略：
      - 有未访问邻居时，优先选择未访问的
      - 所有邻居都访问过时，随机选一个
      - 有一定概率 STOP（避免无限游走）
    """

    def __init__(self, action_dim: int = 16, action_labels: List[str] | None = None,
                 stop_prob: float = 0.02, seed: int | None = None):
        super().__init__(action_dim, action_labels)
        self.stop_prob = stop_prob
        self.rng = random.Random(seed)
        self._visited: Set[str] = set()

    def decide(self, obs: Observation) -> List[int]:
        navigable = obs.metadata.get("navigable", [])
        current_vp = obs.metadata.get("viewpoint_id", "")
        self._visited.add(current_vp)

        if not navigable:
            return [0]

        # 概率停止
        if self.rng.random() < self.stop_prob:
            return [0]

        # 找未访问的邻居
        unvisited = [
            (i, nb) for i, nb in enumerate(navigable)
            if nb["viewpoint_id"] not in self._visited
        ]

        if unvisited:
            # 随机选一个未访问的
            idx, _ = self.rng.choice(unvisited)
            return [idx + 1]
        else:
            # 全都访问过了，随机选
            idx = self.rng.randint(0, len(navigable) - 1)
            return [idx + 1]

    def info(self) -> Dict:
        return {
            "name": "FrontierVLNAgent",
            "type": "frontier_vln",
            "visited_count": len(self._visited),
        }
