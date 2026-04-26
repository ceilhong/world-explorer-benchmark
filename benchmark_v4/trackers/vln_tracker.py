"""VLN Novelty Tracker — 基于规则的 ground-truth 新颖性判断

追踪 agent 在 VLN 导航过程中遇到的 "新颖" 状态事件：
  - new_viewpoint: 首次到达某个 viewpoint 节点
  - new_room: 首次进入某个房间/区域
  - new_object_seen: 视野中出现之前未见过的物体类别
  - new_scan: 切换到新的 Matterport3D 场景
  - instruction_progress: 沿 GT 路径前进（更接近目标）
  - backtrack_detected: 回到已访问的 viewpoint（非新颖，标记回溯）
"""

from typing import Dict, List, Set, Tuple

from ..envs.base_env import Observation


class VLNNoveltyTracker:
    """基于状态规则的 VLN 新颖性检测（作为 ground-truth label）。

    接口与 StateNoveltyTracker 一致：init() + check() + get_stats()。
    """

    def __init__(self):
        # 已访问的 viewpoint ID 集合
        self.visited_viewpoints: Set[str] = set()
        # 已访问的房间/区域 ID 集合
        self.visited_rooms: Set[str] = set()
        # 已见过的物体类别集合
        self.seen_objects: Set[str] = set()
        # 已访问的场景 ID 集合
        self.visited_scans: Set[str] = set()

        # 距目标的最小距离（用于判断 instruction_progress）
        self.best_distance_to_goal: float = float("inf")
        # 上一步的 viewpoint（用于判断移动）
        self.prev_viewpoint: str = ""

        # 统计计数
        self._counts: Dict[str, int] = {
            "new_viewpoint": 0,
            "new_room": 0,
            "new_object_seen": 0,
            "new_scan": 0,
            "instruction_progress": 0,
            "backtrack_detected": 0,
        }
        self._total_checks: int = 0

    def init(self, obs: Observation):
        """初始化 tracker，记录 episode 起始状态。"""
        m = obs.metadata

        vp_id = m.get("viewpoint_id", "")
        self.visited_viewpoints = {vp_id}
        self.prev_viewpoint = vp_id

        room_id = m.get("region_id", "")
        if room_id:
            self.visited_rooms = {room_id}

        scan_id = m.get("scan_id", "")
        if scan_id:
            self.visited_scans = {scan_id}

        # 初始可见物体
        visible = m.get("visible_objects", [])
        self.seen_objects = set(visible)

        # 初始距目标距离
        self.best_distance_to_goal = m.get("distance_to_goal", float("inf"))

        # 重置计数
        for k in self._counts:
            self._counts[k] = 0
        self._total_checks = 0

    def check(self, obs: Observation) -> Tuple[bool, List[str]]:
        """检查当前观测是否包含新颖事件。

        Returns:
            (is_novel, reasons): is_novel 为 True 表示至少有一条新颖原因
        """
        m = obs.metadata
        reasons: List[str] = []
        self._total_checks += 1

        vp_id = m.get("viewpoint_id", "")
        scan_id = m.get("scan_id", "")
        room_id = m.get("region_id", "")
        visible_objects = m.get("visible_objects", [])
        dist_to_goal = m.get("distance_to_goal", float("inf"))

        # ── 规则 1: new_viewpoint ────────────────────────
        if vp_id and vp_id not in self.visited_viewpoints:
            self.visited_viewpoints.add(vp_id)
            reasons.append("new_viewpoint")
            self._counts["new_viewpoint"] += 1

        # ── 规则 2: new_room ─────────────────────────────
        if room_id and room_id not in self.visited_rooms:
            self.visited_rooms.add(room_id)
            reasons.append("new_room")
            self._counts["new_room"] += 1

        # ── 规则 3: new_object_seen ──────────────────────
        new_objs = set(visible_objects) - self.seen_objects
        if new_objs:
            self.seen_objects.update(new_objs)
            reasons.append("new_object_seen")
            self._counts["new_object_seen"] += 1

        # ── 规则 4: new_scan ─────────────────────────────
        if scan_id and scan_id not in self.visited_scans:
            self.visited_scans.add(scan_id)
            reasons.append("new_scan")
            self._counts["new_scan"] += 1

        # ── 规则 5: instruction_progress ─────────────────
        # 距目标更近则视为进展（阈值 0.5m 避免噪声）
        if dist_to_goal < self.best_distance_to_goal - 0.5:
            self.best_distance_to_goal = dist_to_goal
            reasons.append("instruction_progress")
            self._counts["instruction_progress"] += 1

        # ── 规则 6: backtrack_detected ───────────────────
        # 回到之前访问过的 viewpoint（不是新颖，但有信息量）
        if vp_id and vp_id != self.prev_viewpoint and vp_id in self.visited_viewpoints and "new_viewpoint" not in reasons:
            reasons.append("backtrack_detected")
            self._counts["backtrack_detected"] += 1

        self.prev_viewpoint = vp_id

        # backtrack 不算新颖，只有其他原因算
        is_novel = any(r != "backtrack_detected" for r in reasons)
        return (is_novel, reasons)

    def get_stats(self) -> Dict:
        """返回 tracker 统计信息。"""
        return {
            "unique_viewpoints": len(self.visited_viewpoints),
            "unique_rooms": len(self.visited_rooms),
            "unique_objects": len(self.seen_objects),
            "unique_scans": len(self.visited_scans),
            "best_distance_to_goal": round(self.best_distance_to_goal, 3),
            "reason_counts": dict(self._counts),
            "total_checks": self._total_checks,
        }


class VLNCoverageTracker:
    """追踪 VLN 导航的空间覆盖率。

    与 CoverageTracker 类似，但基于 viewpoint 图节点而非连续网格。
    """

    def __init__(self):
        self.visited_viewpoints: Set[str] = set()
        self.total_steps: int = 0
        self.discovery_timeline: List[int] = []  # 发现新节点的步数

    def update(self, obs: Observation, step: int):
        self.total_steps = step + 1
        vp_id = obs.metadata.get("viewpoint_id", "")
        if vp_id and vp_id not in self.visited_viewpoints:
            self.visited_viewpoints.add(vp_id)
            self.discovery_timeline.append(step)

    def get_stats(self) -> Dict:
        n = len(self.visited_viewpoints)
        return {
            "unique_viewpoints": n,
            "total_steps": self.total_steps,
            "viewpoints_per_10_steps": round(n / max(self.total_steps, 1) * 10, 2),
            "discovery_timeline": self.discovery_timeline[-20:] if self.discovery_timeline else [],
        }
