"""SessionRunner 主循环"""

import os
import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np

from .envs.base_env import BaseEnv, Observation
from .agents.base_agent import BaseAgent
from .agents.curiosity_agent import CuriosityDrivenAgent
from .detectors.pipeline import DetectorPipeline
from .trackers.state_tracker import StateNoveltyTracker
from .trackers.coverage_tracker import CoverageTracker
from .config import DEFAULT_MAX_STEPS, GRID_CELL_SIZE

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class SessionRunner:
    """运行一局游戏，收集多检测器新颖性数据。"""

    def __init__(
        self,
        env: BaseEnv,
        agent: BaseAgent,
        detector_names: List[str],
        max_steps: int = DEFAULT_MAX_STEPS,
        grid_cell_size: int = GRID_CELL_SIZE,
        verbose: bool = True,
        save_frames: bool = False,
        output_dir: str = "outputs_v4",
    ):
        self.env = env
        self.agent = agent
        self.max_steps = max_steps
        self.verbose = verbose
        self.save_frames = save_frames
        self.output_dir = output_dir

        self.pipeline = DetectorPipeline(detector_names)
        self.state_tracker = StateNoveltyTracker(grid_cell_size)
        self.coverage_tracker = CoverageTracker(grid_cell_size)

    def run(self) -> Dict:
        session_id = f"v4_{int(time.time() * 1000)}_{os.urandom(4).hex()}"

        # 帧保存目录
        frames_dir: Optional[str] = None
        if self.save_frames:
            if not PIL_AVAILABLE:
                print("Warning: Pillow not installed, --save-frames disabled. Run: pip install Pillow")
                self.save_frames = False
            else:
                frames_dir = os.path.join(self.output_dir, "frames", session_id)
                os.makedirs(frames_dir, exist_ok=True)

        obs = self.env.reset()
        self.state_tracker.init(obs)
        self.pipeline.reset_episode()

        steps_data: List[Dict] = []
        saved_frame_paths: List[str] = []
        t0 = time.time()
        is_human = hasattr(self.env, "human_mode") and self.env.human_mode

        # 环形缓冲：保存最近一帧非新颖帧（用于 context 对比截图）
        last_non_novel_frame: Optional[np.ndarray] = None
        last_non_novel_step: int = -1

        for step in range(self.max_steps):
            action = self.agent.decide(obs)
            if isinstance(action, np.ndarray):
                action = action.tolist()
            action = [int(a) for a in action]

            next_obs = self.env.step(action)

            # 记录实际动作（人类模式从引擎读取）
            actual_action = action
            if is_human and hasattr(self.env, "get_last_action"):
                actual_action = self.env.get_last_action()

            if next_obs.done:
                steps_data.append(self._make_step_record(
                    step, actual_action, done=True,
                    detector_results={}, aggregated={"any_novel": False, "majority_novel": False},
                    state_novel=False, state_reasons=[], metadata=obs.metadata,
                ))
                break

            # 多检测器处理
            det_results = self.pipeline.process(next_obs.frame)

            # 跨检测器聚合
            aggregated = DetectorPipeline.aggregate(det_results)

            # ground-truth 状态新颖性
            state_novel, state_reasons = self.state_tracker.check(next_obs)
            self.coverage_tracker.update(next_obs, step)

            # 好奇心 Agent：传入平均新颖性分数
            if isinstance(self.agent, CuriosityDrivenAgent) and det_results:
                avg_novel = np.mean([int(r.is_novel) for r in det_results.values()])
                self.agent.set_novelty(avg_novel)

            # 序列化检测器结果
            det_dict = {}
            for name, result in det_results.items():
                det_dict[name] = {
                    "score": round(result.score, 6) if np.isfinite(result.score) else 0.0,
                    "is_novel": bool(result.is_novel),
                }

            # 帧截图保存
            if self.save_frames and frames_dir and aggregated["any_novel"]:
                self._save_frame(next_obs.frame, frames_dir, step, "novel", saved_frame_paths)
                # 保存最近一帧非新颖帧作 context 对比
                if last_non_novel_frame is not None:
                    self._save_frame(last_non_novel_frame, frames_dir, last_non_novel_step, "context", saved_frame_paths)

            if not aggregated["any_novel"]:
                last_non_novel_frame = next_obs.frame.copy() if next_obs.frame is not None else None
                last_non_novel_step = step

            steps_data.append(self._make_step_record(
                step, actual_action, done=False,
                detector_results=det_dict, aggregated=aggregated,
                state_novel=state_novel, state_reasons=state_reasons,
                metadata=next_obs.metadata,
            ))

            obs = next_obs

            if self.verbose and step > 0 and step % 500 == 0:
                self._print_progress(step, steps_data)

        duration = time.time() - t0
        result = self._build_result(session_id, steps_data, duration, saved_frame_paths)

        if self.verbose:
            self._print_summary(result)

        return result

    @staticmethod
    def _save_frame(frame: np.ndarray, frames_dir: str, step: int, tag: str, paths_list: List[str]):
        """保存帧为 PNG 截图。"""
        fname = f"step_{step:05d}_{tag}.png"
        fpath = os.path.join(frames_dir, fname)
        # frame 可能是 float32 归一化 或 uint8
        if frame.dtype != np.uint8:
            img_data = np.clip(frame * 255, 0, 255).astype(np.uint8)
        else:
            img_data = frame
        img = Image.fromarray(img_data)
        img.save(fpath)
        paths_list.append(fpath)

    @staticmethod
    def _make_step_record(
        step: int, action: List[int], done: bool,
        detector_results: Dict, aggregated: Dict,
        state_novel: bool, state_reasons: List[str], metadata: Dict,
    ) -> Dict:
        return {
            "step": step,
            "action": action,
            "done": done,
            "detectors": detector_results,
            "aggregated": aggregated,
            "ground_truth": {
                "is_novel": state_novel,
                "reasons": state_reasons,
            },
            "metadata": metadata,
        }

    def _build_result(self, session_id: str, steps_data: List[Dict],
                      duration: float, saved_frame_paths: List[str]) -> Dict:
        total = len(steps_data)

        # 各检测器的新颖帧统计
        detector_stats = {}
        det_names = list(self.pipeline.detectors.keys())
        for name in det_names:
            novel_count = sum(
                1 for s in steps_data
                if not s["done"] and s["detectors"].get(name, {}).get("is_novel", False)
            )
            detector_stats[name] = {
                "novel_steps": novel_count,
                "novelty_rate": round(novel_count / max(total, 1), 4),
                **self.pipeline.detectors[name].get_stats(),
            }

        state_novel_count = sum(
            1 for s in steps_data if s["ground_truth"]["is_novel"]
        )

        reason_counts: Dict[str, int] = {}
        for s in steps_data:
            for r in s["ground_truth"]["reasons"]:
                reason_counts[r] = reason_counts.get(r, 0) + 1

        # 聚合统计
        any_novel_steps = sum(
            1 for s in steps_data
            if not s["done"] and s["aggregated"].get("any_novel", False)
        )
        majority_novel_steps = sum(
            1 for s in steps_data
            if not s["done"] and s["aggregated"].get("majority_novel", False)
        )

        # ground-truth 命中率：每个检测器对 ground-truth 新颖事件的命中率
        gt_novel_steps = [
            s for s in steps_data
            if s["ground_truth"]["is_novel"] and not s["done"]
        ]
        gt_total = len(gt_novel_steps)
        agreement = {}
        for name in det_names:
            if gt_total > 0:
                hits = sum(
                    1 for s in gt_novel_steps
                    if s["detectors"].get(name, {}).get("is_novel", False)
                )
                agreement[name] = round(hits / gt_total, 4)
            else:
                agreement[name] = 0.0
        # any_novel 对 ground-truth 的命中率
        if gt_total > 0:
            any_hits = sum(
                1 for s in gt_novel_steps
                if s["aggregated"].get("any_novel", False)
            )
            agreement["any_novel"] = round(any_hits / gt_total, 4)
        else:
            agreement["any_novel"] = 0.0

        return {
            "version": "4.0",
            "session_id": session_id,
            "scenario": getattr(self.env, "scenario", "unknown"),
            "agent": self.agent.info(),
            "config": {
                "max_steps": self.max_steps,
                "detectors": det_names,
                "action_dim": self.env.action_dim,
                "action_labels": self.env.action_labels,
            },
            "summary": {
                "total_steps": total,
                "duration_sec": round(duration, 3),
                "fps": round(total / duration, 1) if duration > 0 else 0,
                "state_novel_steps": state_novel_count,
                "state_novelty_rate": round(state_novel_count / max(total, 1), 4),
                "state_reason_counts": reason_counts,
                "detector_stats": detector_stats,
                "coverage": self.coverage_tracker.get_stats(),
                "aggregated": {
                    "any_novel_steps": any_novel_steps,
                    "majority_novel_steps": majority_novel_steps,
                    "agreement_with_ground_truth": agreement,
                },
                "saved_frames": len(saved_frame_paths),
                "saved_frame_paths": saved_frame_paths,
            },
            "steps": steps_data,
        }

    def _print_progress(self, step: int, steps_data: List[Dict]):
        total = len(steps_data)
        s_novel = sum(1 for s in steps_data if s["ground_truth"]["is_novel"])
        det_summary = []
        for name in self.pipeline.detectors:
            n = sum(1 for s in steps_data
                    if not s["done"] and s["detectors"].get(name, {}).get("is_novel", False))
            det_summary.append(f"{name}:{n}")
        det_str = " | ".join(det_summary)
        cov = self.coverage_tracker.get_stats()
        print(f"  step {step}/{self.max_steps} | "
              f"state_novel: {s_novel}/{total} | {det_str} | "
              f"cells: {cov['unique_cells']}")

    def _print_summary(self, result: Dict):
        s = result["summary"]
        print()
        print("=" * 70)
        print(f"Session:    {result['session_id']}")
        print(f"Scenario:   {result['scenario']}")
        print(f"Agent:      {result['agent']['name']}")
        print(f"Steps:      {s['total_steps']} | {s['duration_sec']}s | {s['fps']} FPS")
        print(f"State Novel: {s['state_novel_steps']}/{s['total_steps']} "
              f"({s['state_novelty_rate']*100:.1f}%)")
        print(f"State Reasons: {s['state_reason_counts']}")
        print()
        print("Detector Results:")
        for name, ds in s["detector_stats"].items():
            print(f"  {name:8s}: {ds['novel_steps']} novel "
                  f"({ds['novelty_rate']*100:.1f}%)")
        agg = s["aggregated"]
        print(f"\nAggregated: any_novel={agg['any_novel_steps']} | "
              f"majority_novel={agg['majority_novel_steps']}")
        gt_agree = agg["agreement_with_ground_truth"]
        if gt_agree:
            parts = [f"{k}:{v*100:.0f}%" for k, v in gt_agree.items()]
            print(f"GT Hit Rate: {' | '.join(parts)}")
        cov = s["coverage"]
        print(f"\nCoverage: {cov['unique_cells']} cells | "
              f"{cov['cells_per_100_steps']} cells/100 steps")
        if s["saved_frames"] > 0:
            print(f"Saved Frames: {s['saved_frames']} PNG files")
        print("=" * 70)
