"""VLN 环境封装 — 基于 R2R 导航图的离散 VLN 环境

Agent 在 Matterport3D 场景的 viewpoint 导航图上移动：
  - 每步从可达邻居中选择下一个 viewpoint（离散动作）
  - 返回当前 viewpoint 的 RGB 图像（真实全景或占位色块）
  - metadata 包含位置、朝向、指令、可达邻居等信息

数据格式兼容 R2R / Matterport3DSimulator。
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base_env import BaseEnv, Observation
from ..vln_config import (
    R2R_CONNECTIVITY_DIR,
    R2R_INSTRUCTIONS_DIR,
    MATTERPORT_IMAGES_DIR,
    VLN_DEFAULT_MAX_STEPS,
    VLN_IMAGE_WIDTH,
    VLN_IMAGE_HEIGHT,
    R2R_SPLITS,
)


# ── 导航图加载 ────────────────────────────────────────────

class NavigationGraph:
    """Matterport3D 单场景导航图。

    每个 viewpoint 节点包含:
      - image_id: 唯一 ID
      - position: (x, y, z) 世界坐标
      - neighbors: 可直达的邻居 viewpoint ID 列表
      - region_id: 所属房间/区域 ID（如有）
    """

    def __init__(self, scan_id: str, connectivity_dir: str = R2R_CONNECTIVITY_DIR):
        self.scan_id = scan_id
        self.viewpoints: Dict[str, Dict[str, Any]] = {}
        self.adjacency: Dict[str, List[str]] = {}
        self._load(connectivity_dir)

    def _load(self, connectivity_dir: str):
        fpath = os.path.join(connectivity_dir, f"{self.scan_id}_connectivity.json")
        if not os.path.exists(fpath):
            raise FileNotFoundError(
                f"Connectivity 文件不存在: {fpath}\n"
                f"请运行: python -m benchmark_v4.data.vln_download download"
            )

        with open(fpath) as f:
            raw = json.load(f)

        for vp_data in raw:
            vp_id = vp_data["image_id"]
            # 从 4x4 pose 矩阵提取位置 (列优先存储)
            pose = vp_data.get("pose", [0] * 16)
            x, y, z = pose[3], pose[7], pose[11]

            self.viewpoints[vp_id] = {
                "image_id": vp_id,
                "position": {"x": x, "y": y, "z": z},
                "height": vp_data.get("height", 1.5),
                "included": vp_data.get("included", True),
            }

            # 从 unobstructed 矩阵构建邻接表
            neighbors = []
            unobstructed = vp_data.get("unobstructed", [])
            for j, is_neighbor in enumerate(unobstructed):
                if is_neighbor and j < len(raw):
                    neighbor_id = raw[j]["image_id"]
                    if neighbor_id != vp_id:
                        neighbors.append(neighbor_id)
            self.adjacency[vp_id] = neighbors

    def get_position(self, vp_id: str) -> Dict[str, float]:
        return self.viewpoints[vp_id]["position"]

    def get_neighbors(self, vp_id: str) -> List[str]:
        return self.adjacency.get(vp_id, [])

    def get_included_viewpoints(self) -> List[str]:
        return [vp_id for vp_id, vp in self.viewpoints.items()
                if vp.get("included", True)]

    def distance(self, vp1: str, vp2: str) -> float:
        p1 = self.get_position(vp1)
        p2 = self.get_position(vp2)
        return math.sqrt(
            (p1["x"] - p2["x"]) ** 2 +
            (p1["y"] - p2["y"]) ** 2 +
            (p1["z"] - p2["z"]) ** 2
        )

    def shortest_path(self, start: str, goal: str) -> List[str]:
        """BFS 最短路径。"""
        if start == goal:
            return [start]
        from collections import deque
        visited = {start}
        queue = deque([(start, [start])])
        while queue:
            node, path = queue.popleft()
            for neighbor in self.get_neighbors(node):
                if neighbor == goal:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        return []  # 不可达

    def shortest_distance(self, start: str, goal: str) -> float:
        """沿导航图的最短路径距离（米）。"""
        path = self.shortest_path(start, goal)
        if len(path) < 2:
            return 0.0 if path else float("inf")
        total = 0.0
        for i in range(len(path) - 1):
            total += self.distance(path[i], path[i + 1])
        return total


# ── R2R 数据集加载 ────────────────────────────────────────

class R2RDataset:
    """加载 R2R instruction 数据集。"""

    def __init__(self, split: str = "val_unseen",
                 instructions_dir: str = R2R_INSTRUCTIONS_DIR):
        self.split = split
        self.episodes: List[Dict] = []
        self._load(instructions_dir)

    def _load(self, instructions_dir: str):
        fname = R2R_SPLITS.get(self.split, f"R2R_{self.split}.json")
        fpath = os.path.join(instructions_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(
                f"R2R 数据文件不存在: {fpath}\n"
                f"请运行: python -m benchmark_v4.data.vln_download download"
            )

        with open(fpath) as f:
            raw = json.load(f)

        for item in raw:
            instructions = item.get("instructions", [])
            for instr_idx, instr in enumerate(instructions):
                self.episodes.append({
                    "path_id": item["path_id"],
                    "scan": item["scan"],
                    "path": item["path"],
                    "heading": item.get("heading", 0.0),
                    "instruction": instr,
                    "instr_idx": instr_idx,
                })

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> Dict:
        return self.episodes[idx]


# ── 图像加载 ─────────────────────────────────────────────

class ImageLoader:
    """加载 viewpoint 图像。支持真实全景图和占位色块。"""

    def __init__(self, images_dir: str = MATTERPORT_IMAGES_DIR,
                 width: int = VLN_IMAGE_WIDTH,
                 height: int = VLN_IMAGE_HEIGHT):
        self.images_dir = images_dir
        self.width = width
        self.height = height
        self._cache: Dict[str, np.ndarray] = {}

    def load(self, scan_id: str, viewpoint_id: str,
             heading: float = 0.0, elevation: float = 0.0) -> np.ndarray:
        """加载指定 viewpoint 的 RGB 图像。

        如果真实图像存在则加载，否则生成基于位置的占位色块。
        """
        cache_key = f"{scan_id}_{viewpoint_id}_{heading:.1f}_{elevation:.1f}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        frame = self._try_load_real(scan_id, viewpoint_id, heading, elevation)
        if frame is None:
            frame = self._generate_placeholder(scan_id, viewpoint_id, heading)

        self._cache[cache_key] = frame
        # 限制缓存大小
        if len(self._cache) > 500:
            oldest = next(iter(self._cache))
            del self._cache[oldest]

        return frame

    def _try_load_real(self, scan_id: str, viewpoint_id: str,
                       heading: float, elevation: float) -> Optional[np.ndarray]:
        """尝试加载真实图像。"""
        # 常见的 Matterport3D 图像目录结构:
        # images/{scan_id}/matterport_skybox_images/{viewpoint_id}_skybox{0-5}_sami.jpg
        # 或 panoramas/{scan_id}/{viewpoint_id}.jpg
        for pattern in [
            os.path.join(self.images_dir, scan_id, f"{viewpoint_id}.jpg"),
            os.path.join(self.images_dir, scan_id, f"{viewpoint_id}.png"),
            os.path.join(self.images_dir, scan_id, "panoramas", f"{viewpoint_id}.jpg"),
        ]:
            if os.path.exists(pattern):
                try:
                    from PIL import Image
                    img = Image.open(pattern).convert("RGB")
                    img = img.resize((self.width, self.height))
                    return np.array(img, dtype=np.uint8)
                except ImportError:
                    pass
        return None

    def _generate_placeholder(self, scan_id: str, viewpoint_id: str,
                              heading: float) -> np.ndarray:
        """生成基于 viewpoint ID hash 的占位色块图像。

        不同 viewpoint 生成不同颜色，便于视觉区分。
        """
        # 用 viewpoint ID 的 hash 决定基础颜色
        h = hash(f"{scan_id}_{viewpoint_id}") & 0xFFFFFF
        base_r = (h >> 16) & 0xFF
        base_g = (h >> 8) & 0xFF
        base_b = h & 0xFF

        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, 0] = base_r
        frame[:, :, 1] = base_g
        frame[:, :, 2] = base_b

        # 用 heading 添加一个方向性渐变条纹
        heading_norm = (heading % (2 * math.pi)) / (2 * math.pi)
        stripe_offset = int(heading_norm * self.width)
        stripe_width = self.width // 8
        x_start = stripe_offset % self.width
        x_end = min(x_start + stripe_width, self.width)
        frame[:, x_start:x_end, :] = np.clip(
            frame[:, x_start:x_end, :].astype(np.int16) + 60, 0, 255
        ).astype(np.uint8)

        # 中间画一个十字准星（方便识别朝向）
        cy, cx = self.height // 2, self.width // 2
        frame[cy - 1:cy + 2, cx - 15:cx + 16, :] = 255
        frame[cy - 15:cy + 16, cx - 1:cx + 2, :] = 255

        return frame


# ── VLN 环境 ─────────────────────────────────────────────

class VLNEnv(BaseEnv):
    """基于 R2R 导航图的 VLN 环境。

    动作空间:
      - action 是一个整数索引：
        - 0 = STOP（停止）
        - 1..N = 选择第 i 个可达邻居
      - 通过 step(action=[action_idx]) 传入（兼容 BaseEnv 的 List[int] 接口）

    Observation.metadata 包含:
      - viewpoint_id, scan_id, position, heading, elevation
      - instruction, gt_path, gt_goal
      - navigable: 当前可达邻居列表 [{viewpoint_id, position, distance}]
      - region_id: 所在房间
      - step_count: 当前步数
      - distance_to_goal: 到终点的距离
    """

    # action_dim 是动态的，但这里设一个上限作为接口兼容
    action_dim = 16  # 最多 15 个邻居 + 1 个 STOP
    action_labels = ["STOP"] + [f"NAV_{i}" for i in range(1, 16)]

    def __init__(
        self,
        dataset: Optional[R2RDataset] = None,
        split: str = "val_unseen",
        connectivity_dir: str = R2R_CONNECTIVITY_DIR,
        images_dir: str = MATTERPORT_IMAGES_DIR,
        image_width: int = VLN_IMAGE_WIDTH,
        image_height: int = VLN_IMAGE_HEIGHT,
        max_steps: int = VLN_DEFAULT_MAX_STEPS,
    ):
        self.dataset = dataset or R2RDataset(split)
        self.connectivity_dir = connectivity_dir
        self.max_steps = max_steps
        self.image_loader = ImageLoader(images_dir, image_width, image_height)

        # 导航图缓存（按场景 ID）
        self._graphs: Dict[str, NavigationGraph] = {}

        # 当前 episode 状态
        self._episode_idx: int = -1
        self._episode: Optional[Dict] = None
        self._graph: Optional[NavigationGraph] = None
        self._current_vp: str = ""
        self._heading: float = 0.0
        self._elevation: float = 0.0
        self._step_count: int = 0
        self._stopped: bool = False
        self._trajectory: List[str] = []

        # 场景名（用于 session result）
        self.scenario = "vln_r2r"

    def _get_graph(self, scan_id: str) -> NavigationGraph:
        if scan_id not in self._graphs:
            self._graphs[scan_id] = NavigationGraph(scan_id, self.connectivity_dir)
        return self._graphs[scan_id]

    def set_episode(self, idx: int):
        """手动设置要运行的 episode 索引。"""
        self._episode_idx = idx - 1  # reset() 会 +1

    def reset(self) -> Observation:
        """重置到下一个 episode 的起点。"""
        self._episode_idx += 1
        if self._episode_idx >= len(self.dataset):
            self._episode_idx = 0

        self._episode = self.dataset[self._episode_idx]
        self._graph = self._get_graph(self._episode["scan"])
        self._current_vp = self._episode["path"][0]
        self._heading = self._episode.get("heading", 0.0)
        self._elevation = 0.0
        self._step_count = 0
        self._stopped = False
        self._trajectory = [self._current_vp]

        return self._make_observation(done=False)

    def step(self, action: List[int]) -> Observation:
        """执行一步导航。

        action[0] 为动作索引:
          - 0 = STOP
          - 1..N = 导航到第 i 个邻居
        """
        if self._stopped:
            return self._make_observation(done=True)

        action_idx = action[0] if action else 0
        self._step_count += 1

        navigable = self._get_navigable()

        if action_idx == 0:
            # STOP
            self._stopped = True
            return self._make_observation(done=True)

        # 导航到指定邻居
        nav_idx = action_idx - 1  # 转为 0-indexed
        if 0 <= nav_idx < len(navigable):
            target = navigable[nav_idx]
            # 更新 heading 朝向目标
            self._heading = self._compute_heading(
                self._current_vp, target["viewpoint_id"]
            )
            self._current_vp = target["viewpoint_id"]
            self._trajectory.append(self._current_vp)
        # else: 无效动作，原地不动

        done = self._step_count >= self.max_steps
        if done:
            self._stopped = True

        return self._make_observation(done=done)

    def close(self) -> None:
        self._cache_clear()

    def _cache_clear(self):
        self.image_loader._cache.clear()

    def _get_navigable(self) -> List[Dict]:
        """获取当前 viewpoint 的可达邻居信息。"""
        if self._graph is None:
            return []
        neighbors = self._graph.get_neighbors(self._current_vp)
        result = []
        for nb_id in neighbors:
            nb_pos = self._graph.get_position(nb_id)
            dist = self._graph.distance(self._current_vp, nb_id)
            # 计算相对方位角
            cur_pos = self._graph.get_position(self._current_vp)
            rel_heading = math.atan2(
                nb_pos["x"] - cur_pos["x"],
                nb_pos["z"] - cur_pos["z"]
            )
            result.append({
                "viewpoint_id": nb_id,
                "position": nb_pos,
                "distance": round(dist, 3),
                "rel_heading": round(rel_heading, 4),
            })
        # 按相对方位角排序，使动作索引有空间一致性
        result.sort(key=lambda x: x["rel_heading"])
        return result

    def _compute_heading(self, from_vp: str, to_vp: str) -> float:
        """计算从 from_vp 到 to_vp 的方位角。"""
        if self._graph is None:
            return 0.0
        p1 = self._graph.get_position(from_vp)
        p2 = self._graph.get_position(to_vp)
        return math.atan2(p2["x"] - p1["x"], p2["z"] - p1["z"])

    def _make_observation(self, done: bool) -> Observation:
        """构建当前步的 Observation。"""
        frame = self.image_loader.load(
            self._episode["scan"], self._current_vp,
            self._heading, self._elevation
        )

        navigable = self._get_navigable()
        cur_pos = self._graph.get_position(self._current_vp) if self._graph else {}
        gt_goal = self._episode["path"][-1] if self._episode else ""

        # 计算到终点的距离
        dist_to_goal = float("inf")
        if self._graph and gt_goal:
            dist_to_goal = self._graph.shortest_distance(self._current_vp, gt_goal)

        metadata = {
            # 空间信息
            "viewpoint_id": self._current_vp,
            "scan_id": self._episode["scan"] if self._episode else "",
            "position": cur_pos,
            "heading": round(self._heading, 4),
            "elevation": round(self._elevation, 4),

            # 导航图信息
            "navigable": navigable,
            "num_navigable": len(navigable),

            # 任务信息
            "instruction": self._episode.get("instruction", "") if self._episode else "",
            "gt_path": self._episode.get("path", []) if self._episode else [],
            "gt_goal": gt_goal,
            "path_id": self._episode.get("path_id", -1) if self._episode else -1,

            # 状态追踪
            "step_count": self._step_count,
            "trajectory": list(self._trajectory),
            "distance_to_goal": round(dist_to_goal, 3),

            # episode 信息
            "episode_idx": self._episode_idx,
        }

        return Observation(frame=frame, metadata=metadata, done=done)

    # ── 评测辅助 ────────────────────────────────────────

    def get_episode_info(self) -> Dict:
        """返回当前 episode 的完整信息。"""
        if self._episode is None:
            return {}
        return dict(self._episode)

    def get_trajectory(self) -> List[str]:
        """返回 agent 实际走过的 viewpoint 轨迹。"""
        return list(self._trajectory)

    @property
    def num_episodes(self) -> int:
        return len(self.dataset)


# ── 自由探索模式 ─────────────────────────────────────────

class VLNExploreEnv(VLNEnv):
    """自由探索模式：无指令，agent 在场景中自由移动。

    用于学长文档提出的 "先探索再导航" 评测模式。
    """

    def __init__(self, scan_id: str, start_viewpoint: Optional[str] = None, **kwargs):
        # 创建一个伪数据集，只包含一个无指令 episode
        super().__init__(dataset=None, **kwargs)
        self._explore_scan = scan_id
        self._explore_start = start_viewpoint
        self.scenario = f"vln_explore_{scan_id}"

        # 覆盖 dataset
        graph = self._get_graph(scan_id)
        included = graph.get_included_viewpoints()
        start = start_viewpoint or (included[0] if included else "")

        self.dataset = type("FakeDataset", (), {
            "episodes": [{
                "path_id": -1,
                "scan": scan_id,
                "path": [start],
                "heading": 0.0,
                "instruction": "[Free Exploration - No Instruction]",
                "instr_idx": 0,
            }],
            "__len__": lambda self: 1,
            "__getitem__": lambda self, idx: self.episodes[idx],
        })()

    def reset(self) -> Observation:
        self._episode_idx = -1
        return super().reset()
