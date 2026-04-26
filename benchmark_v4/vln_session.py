"""VLN Session Runner — VLN benchmark 主循环

支持两种评测模式：
  1. 标准导航评测：agent 按指令导航，评测 NE/SR/SPL + novelty
  2. 先探索再导航：Phase 1 自由探索积累记忆，Phase 2 按指令导航，
     对比有/无探索的性能差异
"""

import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .envs.base_env import Observation
from .envs.vln_env import VLNEnv, VLNExploreEnv, R2RDataset, NavigationGraph
from .agents.base_agent import BaseAgent
from .trackers.vln_tracker import VLNNoveltyTracker, VLNCoverageTracker
from .vln_config import (
    VLN_DEFAULT_MAX_STEPS,
    VLN_DEFAULT_OUTPUT_DIR,
    VLN_SUCCESS_THRESHOLD,
)

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# ── VLN 评测指标计算 ──────────────────────────────────────

def compute_vln_metrics(
    trajectory: List[str],
    gt_path: List[str],
    graph: NavigationGraph,
) -> Dict[str, float]:
    """计算标准 VLN 评测指标。

    Returns:
        - navigation_error (NE): 终点到目标的最短路径距离
        - success_rate (SR): NE ≤ 3m 则成功
        - oracle_success (OS): 轨迹中任意点到目标 ≤ 3m
        - spl: Success weighted by Path Length
        - trajectory_length (TL): 实际走过的路径长度
        - gt_path_length: ground truth 路径长度
    """
    if not trajectory or not gt_path:
        return {
            "navigation_error": float("inf"),
            "success": False,
            "oracle_success": False,
            "spl": 0.0,
            "trajectory_length": 0.0,
            "gt_path_length": 0.0,
        }

    goal = gt_path[-1]

    # Navigation Error: 终点到目标的距离
    ne = graph.shortest_distance(trajectory[-1], goal)

    # Success: NE ≤ threshold
    success = ne <= VLN_SUCCESS_THRESHOLD

    # Oracle Success: 轨迹中最近的点
    min_dist = float("inf")
    for vp in trajectory:
        d = graph.shortest_distance(vp, goal)
        if d < min_dist:
            min_dist = d
    oracle_success = min_dist <= VLN_SUCCESS_THRESHOLD

    # Trajectory Length
    tl = 0.0
    for i in range(len(trajectory) - 1):
        tl += graph.distance(trajectory[i], trajectory[i + 1])

    # GT Path Length
    gt_len = 0.0
    for i in range(len(gt_path) - 1):
        gt_len += graph.distance(gt_path[i], gt_path[i + 1])

    # SPL
    spl = 0.0
    if success and tl > 0:
        spl = gt_len / max(tl, gt_len)

    return {
        "navigation_error": round(ne, 3),
        "success": success,
        "oracle_success": oracle_success,
        "spl": round(spl, 4),
        "trajectory_length": round(tl, 3),
        "gt_path_length": round(gt_len, 3),
    }


# ── VLN Session Runner ───────────────────────────────────

class VLNSessionRunner:
    """VLN benchmark 主循环。"""

    def __init__(
        self,
        env: VLNEnv,
        agent: BaseAgent,
        max_steps: int = VLN_DEFAULT_MAX_STEPS,
        num_episodes: int = -1,
        verbose: bool = True,
        save_frames: bool = False,
        output_dir: str = VLN_DEFAULT_OUTPUT_DIR,
    ):
        self.env = env
        self.agent = agent
        self.max_steps = max_steps
        self.num_episodes = num_episodes if num_episodes > 0 else env.num_episodes
        self.verbose = verbose
        self.save_frames = save_frames
        self.output_dir = output_dir

    def run(self) -> Dict:
        """运行多 episode 评测。"""
        session_id = f"vln_{int(time.time() * 1000)}_{os.urandom(4).hex()}"
        t0 = time.time()

        episode_results: List[Dict] = []

        n = min(self.num_episodes, self.env.num_episodes)
        for ep_idx in range(n):
            if self.verbose and ep_idx % 10 == 0:
                print(f"  Episode {ep_idx + 1}/{n} ...")

            result = self._run_episode(ep_idx)
            episode_results.append(result)

        duration = time.time() - t0
        summary = self._build_summary(session_id, episode_results, duration)

        if self.verbose:
            self._print_summary(summary)

        return summary

    def _run_episode(self, ep_idx: int) -> Dict:
        """运行单个 episode。"""
        self.env.set_episode(ep_idx)
        obs = self.env.reset()

        tracker = VLNNoveltyTracker()
        coverage = VLNCoverageTracker()
        tracker.init(obs)
        coverage.update(obs, 0)

        steps_data: List[Dict] = []

        for step in range(self.max_steps):
            action = self.agent.decide(obs)
            if isinstance(action, np.ndarray):
                action = action.tolist()
            action = [int(a) for a in action]

            next_obs = self.env.step(action)

            # Novelty ground truth
            state_novel, state_reasons = tracker.check(next_obs)
            coverage.update(next_obs, step + 1)

            steps_data.append({
                "step": step,
                "action": action,
                "done": next_obs.done,
                "ground_truth": {
                    "is_novel": state_novel,
                    "reasons": state_reasons,
                },
                "viewpoint_id": next_obs.metadata.get("viewpoint_id", ""),
                "distance_to_goal": next_obs.metadata.get("distance_to_goal", -1),
            })

            if next_obs.done:
                break
            obs = next_obs

        # 计算 VLN 指标
        trajectory = self.env.get_trajectory()
        episode_info = self.env.get_episode_info()
        gt_path = episode_info.get("path", [])
        scan_id = episode_info.get("scan", "")

        vln_metrics = {}
        if gt_path and scan_id:
            graph = self.env._get_graph(scan_id)
            vln_metrics = compute_vln_metrics(trajectory, gt_path, graph)

        # Novelty 统计
        novel_steps = sum(1 for s in steps_data if s["ground_truth"]["is_novel"])
        reason_counts: Dict[str, int] = {}
        for s in steps_data:
            for r in s["ground_truth"]["reasons"]:
                reason_counts[r] = reason_counts.get(r, 0) + 1

        return {
            "episode_idx": ep_idx,
            "path_id": episode_info.get("path_id", -1),
            "scan": scan_id,
            "instruction": episode_info.get("instruction", "")[:200],
            "total_steps": len(steps_data),
            "trajectory": trajectory,
            "vln_metrics": vln_metrics,
            "novelty": {
                "novel_steps": novel_steps,
                "total_steps": len(steps_data),
                "novelty_rate": round(novel_steps / max(len(steps_data), 1), 4),
                "reason_counts": reason_counts,
            },
            "coverage": coverage.get_stats(),
            "tracker_stats": tracker.get_stats(),
            "steps": steps_data,
        }

    def _build_summary(self, session_id: str, episodes: List[Dict],
                       duration: float) -> Dict:
        """构建多 episode 汇总结果。"""
        n = len(episodes)

        # VLN 指标聚合
        ne_list = [e["vln_metrics"].get("navigation_error", float("inf"))
                    for e in episodes if e["vln_metrics"]]
        sr_list = [1.0 if e["vln_metrics"].get("success", False) else 0.0
                   for e in episodes if e["vln_metrics"]]
        os_list = [1.0 if e["vln_metrics"].get("oracle_success", False) else 0.0
                   for e in episodes if e["vln_metrics"]]
        spl_list = [e["vln_metrics"].get("spl", 0.0)
                    for e in episodes if e["vln_metrics"]]
        tl_list = [e["vln_metrics"].get("trajectory_length", 0.0)
                   for e in episodes if e["vln_metrics"]]

        # Novelty 指标聚合
        total_novel = sum(e["novelty"]["novel_steps"] for e in episodes)
        total_steps = sum(e["novelty"]["total_steps"] for e in episodes)
        all_reasons: Dict[str, int] = {}
        for e in episodes:
            for r, c in e["novelty"]["reason_counts"].items():
                all_reasons[r] = all_reasons.get(r, 0) + c

        # Coverage 聚合
        total_vps = sum(e["coverage"]["unique_viewpoints"] for e in episodes)

        return {
            "version": "vln_1.0",
            "session_id": session_id,
            "scenario": getattr(self.env, "scenario", "vln_r2r"),
            "agent": self.agent.info(),
            "config": {
                "max_steps": self.max_steps,
                "num_episodes": n,
                "success_threshold": VLN_SUCCESS_THRESHOLD,
            },
            "summary": {
                "total_episodes": n,
                "duration_sec": round(duration, 3),
                "eps_per_sec": round(n / duration, 2) if duration > 0 else 0,

                # VLN 标准指标
                "vln_metrics": {
                    "NE": round(np.mean(ne_list), 3) if ne_list else -1,
                    "SR": round(np.mean(sr_list), 4) if sr_list else 0,
                    "OS": round(np.mean(os_list), 4) if os_list else 0,
                    "SPL": round(np.mean(spl_list), 4) if spl_list else 0,
                    "TL": round(np.mean(tl_list), 3) if tl_list else 0,
                },

                # Novelty 指标
                "novelty": {
                    "total_novel_steps": total_novel,
                    "total_steps": total_steps,
                    "overall_novelty_rate": round(
                        total_novel / max(total_steps, 1), 4),
                    "reason_counts": all_reasons,
                },

                # Coverage
                "coverage": {
                    "total_unique_viewpoints": total_vps,
                    "avg_viewpoints_per_episode": round(total_vps / max(n, 1), 2),
                },
            },
            "episodes": episodes,
        }

    def _print_summary(self, result: Dict):
        s = result["summary"]
        vm = s["vln_metrics"]
        nv = s["novelty"]
        cov = s["coverage"]

        print()
        print("=" * 70)
        print(f"Session:     {result['session_id']}")
        print(f"Agent:       {result['agent']['name']}")
        print(f"Episodes:    {s['total_episodes']} | {s['duration_sec']}s | "
              f"{s['eps_per_sec']} eps/s")
        print()
        print("VLN Metrics:")
        print(f"  NE:  {vm['NE']:.3f} m")
        print(f"  SR:  {vm['SR']*100:.1f}%")
        print(f"  OS:  {vm['OS']*100:.1f}%")
        print(f"  SPL: {vm['SPL']*100:.1f}%")
        print(f"  TL:  {vm['TL']:.1f} m")
        print()
        print("Novelty:")
        print(f"  Novel steps: {nv['total_novel_steps']}/{nv['total_steps']} "
              f"({nv['overall_novelty_rate']*100:.1f}%)")
        print(f"  Reasons: {nv['reason_counts']}")
        print()
        print("Coverage:")
        print(f"  Unique viewpoints: {cov['total_unique_viewpoints']} total | "
              f"{cov['avg_viewpoints_per_episode']:.1f} avg/episode")
        print("=" * 70)


# ── 先探索再导航模式 ──────────────────────────────────────

class ExploreNavigateRunner:
    """两阶段评测：先自由探索，再按指令导航。

    用于测试 "记忆" 对导航的帮助效果。

    Phase 1 (Explore): agent 在场景中自由移动，积累对环境的认知
    Phase 2 (Navigate): 给定指令，执行导航任务

    对比：
      - with_explore: Phase 1 + Phase 2
      - without_explore: 直接 Phase 2（无探索）
    """

    def __init__(
        self,
        nav_env: VLNEnv,
        explore_agent: BaseAgent,
        nav_agent: BaseAgent,
        explore_steps: int = 100,
        nav_max_steps: int = VLN_DEFAULT_MAX_STEPS,
        num_episodes: int = -1,
        verbose: bool = True,
        output_dir: str = VLN_DEFAULT_OUTPUT_DIR,
    ):
        self.nav_env = nav_env
        self.explore_agent = explore_agent
        self.nav_agent = nav_agent
        self.explore_steps = explore_steps
        self.nav_max_steps = nav_max_steps
        self.num_episodes = num_episodes if num_episodes > 0 else nav_env.num_episodes
        self.verbose = verbose
        self.output_dir = output_dir

    def run(self) -> Dict:
        """运行两阶段评测。"""
        session_id = f"vln_explore_{int(time.time() * 1000)}_{os.urandom(4).hex()}"
        t0 = time.time()

        results: List[Dict] = []
        n = min(self.num_episodes, self.nav_env.num_episodes)

        for ep_idx in range(n):
            if self.verbose and ep_idx % 5 == 0:
                print(f"  Episode {ep_idx + 1}/{n} ...")

            ep_result = self._run_two_phase(ep_idx)
            results.append(ep_result)

        duration = time.time() - t0

        # 分别聚合 with/without explore 的结果
        summary = self._build_comparison(session_id, results, duration)

        if self.verbose:
            self._print_comparison(summary)

        return summary

    def _run_two_phase(self, ep_idx: int) -> Dict:
        """对单个 episode 运行两阶段。"""
        episode_info = self.nav_env.dataset[ep_idx]
        scan_id = episode_info["scan"]

        # ── Phase 1: 自由探索 ────────────────────────────
        explore_tracker = VLNNoveltyTracker()

        try:
            explore_env = VLNExploreEnv(
                scan_id=scan_id,
                start_viewpoint=episode_info["path"][0],
                connectivity_dir=self.nav_env.connectivity_dir,
                images_dir=self.nav_env.image_loader.images_dir,
                max_steps=self.explore_steps,
            )
        except FileNotFoundError:
            # 场景数据不可用时跳过探索阶段
            explore_env = None

        explore_data = {"steps": 0, "unique_viewpoints": 0, "novelty_events": 0}
        if explore_env:
            obs = explore_env.reset()
            explore_tracker.init(obs)
            for step in range(self.explore_steps):
                action = self.explore_agent.decide(obs)
                if isinstance(action, np.ndarray):
                    action = action.tolist()
                action = [int(a) for a in action]
                obs = explore_env.step(action)
                novel, reasons = explore_tracker.check(obs)
                if novel:
                    explore_data["novelty_events"] += 1
                if obs.done:
                    break
            explore_data["steps"] = step + 1
            explore_data["unique_viewpoints"] = len(explore_tracker.visited_viewpoints)
            explore_env.close()

        # ── Phase 2: 按指令导航（有探索记忆） ────────────
        nav_with = self._run_navigation(ep_idx, "with_explore")

        # ── Phase 2b: 按指令导航（无探索） ───────────────
        nav_without = self._run_navigation(ep_idx, "without_explore")

        return {
            "episode_idx": ep_idx,
            "scan": scan_id,
            "instruction": episode_info.get("instruction", "")[:200],
            "explore_phase": explore_data,
            "navigate_with_explore": nav_with,
            "navigate_without_explore": nav_without,
        }

    def _run_navigation(self, ep_idx: int, tag: str) -> Dict:
        """运行导航阶段。"""
        self.nav_env.set_episode(ep_idx)
        obs = self.nav_env.reset()

        tracker = VLNNoveltyTracker()
        tracker.init(obs)

        for step in range(self.nav_max_steps):
            action = self.nav_agent.decide(obs)
            if isinstance(action, np.ndarray):
                action = action.tolist()
            action = [int(a) for a in action]
            obs = self.nav_env.step(action)
            tracker.check(obs)
            if obs.done:
                break

        trajectory = self.nav_env.get_trajectory()
        episode_info = self.nav_env.get_episode_info()
        gt_path = episode_info.get("path", [])
        scan_id = episode_info.get("scan", "")

        vln_metrics = {}
        if gt_path and scan_id:
            graph = self.nav_env._get_graph(scan_id)
            vln_metrics = compute_vln_metrics(trajectory, gt_path, graph)

        return {
            "tag": tag,
            "steps": step + 1 if 'step' in dir() else 0,
            "trajectory": trajectory,
            "vln_metrics": vln_metrics,
            "tracker_stats": tracker.get_stats(),
        }

    def _build_comparison(self, session_id: str, results: List[Dict],
                          duration: float) -> Dict:
        """构建对比汇总。"""
        n = len(results)

        def _avg_metrics(key: str) -> Dict:
            ne, sr, spl = [], [], []
            for r in results:
                m = r[key].get("vln_metrics", {})
                if m:
                    ne.append(m.get("navigation_error", float("inf")))
                    sr.append(1.0 if m.get("success", False) else 0.0)
                    spl.append(m.get("spl", 0.0))
            return {
                "NE": round(np.mean(ne), 3) if ne else -1,
                "SR": round(np.mean(sr), 4) if sr else 0,
                "SPL": round(np.mean(spl), 4) if spl else 0,
            }

        return {
            "version": "vln_explore_1.0",
            "session_id": session_id,
            "agent": {
                "explore": self.explore_agent.info(),
                "navigate": self.nav_agent.info(),
            },
            "config": {
                "explore_steps": self.explore_steps,
                "nav_max_steps": self.nav_max_steps,
                "num_episodes": n,
            },
            "summary": {
                "duration_sec": round(duration, 3),
                "with_explore": _avg_metrics("navigate_with_explore"),
                "without_explore": _avg_metrics("navigate_without_explore"),
                "explore_stats": {
                    "avg_steps": round(np.mean([r["explore_phase"]["steps"] for r in results]), 1),
                    "avg_viewpoints": round(np.mean([r["explore_phase"]["unique_viewpoints"] for r in results]), 1),
                    "avg_novelty_events": round(np.mean([r["explore_phase"]["novelty_events"] for r in results]), 1),
                },
            },
            "episodes": results,
        }

    def _print_comparison(self, result: Dict):
        s = result["summary"]
        w = s["with_explore"]
        wo = s["without_explore"]
        ex = s["explore_stats"]

        print()
        print("=" * 70)
        print("VLN Explore-Navigate Benchmark")
        print(f"Session: {result['session_id']}")
        print(f"Episodes: {result['config']['num_episodes']} | "
              f"{s['duration_sec']}s")
        print()
        print("Exploration Phase:")
        print(f"  Avg steps: {ex['avg_steps']}")
        print(f"  Avg viewpoints discovered: {ex['avg_viewpoints']}")
        print(f"  Avg novelty events: {ex['avg_novelty_events']}")
        print()
        print("Navigation Results:")
        print(f"  {'Metric':<8} {'With Explore':>14} {'Without Explore':>16} {'Delta':>10}")
        print(f"  {'NE':8s} {w['NE']:14.3f} {wo['NE']:16.3f} "
              f"{wo['NE']-w['NE']:+10.3f}")
        print(f"  {'SR':8s} {w['SR']*100:13.1f}% {wo['SR']*100:15.1f}% "
              f"{(w['SR']-wo['SR'])*100:+9.1f}%")
        print(f"  {'SPL':8s} {w['SPL']*100:13.1f}% {wo['SPL']*100:15.1f}% "
              f"{(w['SPL']-wo['SPL'])*100:+9.1f}%")
        print("=" * 70)
