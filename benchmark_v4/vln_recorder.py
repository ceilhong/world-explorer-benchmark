#!/usr/bin/env python3
"""VLN Episode 视频录制器

为每个 episode 生成可视化视频，包含：
  - 左侧：场景导航图俯视图（节点、边、agent 位置、轨迹、GT 路径）
  - 右侧：当前 viewpoint 的 RGB 图 + 指令 + novelty 标注

用法:
  python -m benchmark_v4.vln_recorder --agent oracle --episodes 3
  python -m benchmark_v4.vln_recorder --agent random --episodes 5
  python -m benchmark_v4.vln_recorder --agent frontier --episodes 3
"""

import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmark_v4.envs.vln_env import VLNEnv, R2RDataset, NavigationGraph
from benchmark_v4.agents.vln_agents import (
    RandomVLNAgent, OracleVLNAgent, FrontierVLNAgent,
)
from benchmark_v4.trackers.vln_tracker import VLNNoveltyTracker
from benchmark_v4.vln_session import compute_vln_metrics
from benchmark_v4.vln_config import VLN_DEFAULT_MAX_STEPS

# ── 视频参数 ──────────────────────────────────────────────
MAP_SIZE = 512         # 俯视图尺寸
VIEW_W = 400           # 右侧视角图宽度
VIEW_H = 300           # 右侧视角图高度
FRAME_W = 928          # 总帧宽（16 的倍数）
FRAME_H = 560          # 总帧高（16 的倍数）
FPS = 2                # 视频帧率（VLN 每步停留 0.5s）
MARGIN = 10

# 颜色
COL_BG = (30, 30, 40)
COL_NODE = (100, 100, 120)
COL_NODE_VISITED = (80, 180, 80)
COL_NODE_CURRENT = (255, 60, 60)
COL_EDGE = (60, 60, 70)
COL_GT_PATH = (60, 200, 60)
COL_TRAJECTORY = (255, 100, 100)
COL_TEXT = (220, 220, 220)
COL_NOVEL = (50, 255, 50)
COL_NOT_NOVEL = (180, 180, 180)
COL_BACKTRACK = (255, 200, 50)
COL_PANEL_BG = (40, 40, 50)


def _try_load_font(size: int):
    """尝试加载字体。"""
    for path in [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


FONT_SM = _try_load_font(12)
FONT_MD = _try_load_font(14)
FONT_LG = _try_load_font(18)


class VLNRecorder:
    """VLN episode 视频录制器。"""

    def __init__(self, env: VLNEnv, agent, max_steps: int = VLN_DEFAULT_MAX_STEPS):
        self.env = env
        self.agent = agent
        self.max_steps = max_steps

    def record_episode(self, ep_idx: int, output_path: str) -> Dict:
        """录制单个 episode 并保存为 mp4。"""
        import imageio

        self.env.set_episode(ep_idx)
        obs = self.env.reset()

        tracker = VLNNoveltyTracker()
        tracker.init(obs)

        episode_info = self.env.get_episode_info()
        scan_id = episode_info["scan"]
        graph = self.env._get_graph(scan_id)
        gt_path = episode_info.get("path", [])
        instruction = episode_info.get("instruction", "")

        # 预计算导航图的坐标映射
        coord_map = self._build_coord_map(graph, MAP_SIZE)

        frames = []
        trajectory = [obs.metadata["viewpoint_id"]]
        visited = {obs.metadata["viewpoint_id"]}
        step_infos = []

        # 起始帧
        frame = self._render_frame(
            graph, coord_map, gt_path, trajectory, visited,
            obs.metadata["viewpoint_id"], obs.frame, instruction,
            step=0, novelty_info={"is_novel": False, "reasons": ["start"]},
            dist_to_goal=obs.metadata.get("distance_to_goal", -1),
            agent_name=self.agent.info()["name"],
        )
        frames.append(np.array(frame))

        for step in range(self.max_steps):
            action = self.agent.decide(obs)
            if isinstance(action, np.ndarray):
                action = action.tolist()
            action = [int(a) for a in action]

            next_obs = self.env.step(action)
            novel, reasons = tracker.check(next_obs)

            vp = next_obs.metadata.get("viewpoint_id", "")
            trajectory.append(vp)
            visited.add(vp)

            step_infos.append({
                "step": step + 1,
                "vp": vp,
                "novel": novel,
                "reasons": reasons,
                "action": action,
                "dist": next_obs.metadata.get("distance_to_goal", -1),
            })

            frame = self._render_frame(
                graph, coord_map, gt_path, trajectory, visited,
                vp, next_obs.frame, instruction,
                step=step + 1,
                novelty_info={"is_novel": novel, "reasons": reasons},
                dist_to_goal=next_obs.metadata.get("distance_to_goal", -1),
                agent_name=self.agent.info()["name"],
            )
            frames.append(np.array(frame))

            if next_obs.done:
                break
            obs = next_obs

        # 末尾多停留几帧
        for _ in range(FPS * 2):
            frames.append(frames[-1])

        # 写视频
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        writer = imageio.get_writer(output_path, fps=FPS, codec="libx264",
                                    quality=8)
        for f in frames:
            writer.append_data(f)
        writer.close()

        # 计算 VLN 指标
        actual_traj = self.env.get_trajectory()
        metrics = compute_vln_metrics(actual_traj, gt_path, graph)

        return {
            "output": output_path,
            "episode_idx": ep_idx,
            "scan": scan_id,
            "steps": len(step_infos),
            "metrics": metrics,
            "tracker_stats": tracker.get_stats(),
        }

    def _build_coord_map(self, graph: NavigationGraph,
                         size: int) -> Dict[str, Tuple[int, int]]:
        """将 3D viewpoint 坐标映射到 2D 俯视图像素坐标。"""
        positions = {}
        for vp_id, vp_data in graph.viewpoints.items():
            if not vp_data.get("included", True):
                continue
            pos = vp_data["position"]
            positions[vp_id] = (pos["x"], pos["z"])  # 俯视图用 x-z 平面

        if not positions:
            return {}

        xs = [p[0] for p in positions.values()]
        zs = [p[1] for p in positions.values()]
        min_x, max_x = min(xs), max(xs)
        min_z, max_z = min(zs), max(zs)

        # 留边距
        pad = 40
        usable = size - 2 * pad
        range_x = max(max_x - min_x, 0.1)
        range_z = max(max_z - min_z, 0.1)
        scale = usable / max(range_x, range_z)

        # 居中
        offset_x = pad + (usable - range_x * scale) / 2
        offset_z = pad + (usable - range_z * scale) / 2

        coord_map = {}
        for vp_id, (x, z) in positions.items():
            px = int((x - min_x) * scale + offset_x)
            pz = int((z - min_z) * scale + offset_z)
            coord_map[vp_id] = (px, pz)

        return coord_map

    def _render_frame(
        self,
        graph: NavigationGraph,
        coord_map: Dict[str, Tuple[int, int]],
        gt_path: List[str],
        trajectory: List[str],
        visited: set,
        current_vp: str,
        view_frame: np.ndarray,
        instruction: str,
        step: int,
        novelty_info: Dict,
        dist_to_goal: float,
        agent_name: str,
    ) -> Image.Image:
        """渲染一帧完整的可视化图像。"""
        img = Image.new("RGB", (FRAME_W, FRAME_H), COL_BG)
        draw = ImageDraw.Draw(img)

        # ── 左侧：导航图俯视图 ────────────────────────────
        self._draw_map(draw, graph, coord_map, gt_path, trajectory,
                       visited, current_vp)

        # ── 右侧面板 ─────────────────────────────────────
        panel_x = MAP_SIZE + MARGIN
        panel_y = MARGIN

        # 标题
        draw.text((panel_x, panel_y), f"VLN Episode - {agent_name}",
                  fill=COL_TEXT, font=FONT_LG)
        panel_y += 25

        # 当前 viewpoint 图像
        if view_frame is not None:
            view_img = Image.fromarray(view_frame).resize((VIEW_W, VIEW_H))
            img.paste(view_img, (panel_x, panel_y))

            # 边框颜色表示 novelty
            border_col = COL_NOVEL if novelty_info["is_novel"] else COL_NOT_NOVEL
            if "backtrack_detected" in novelty_info.get("reasons", []) and not novelty_info["is_novel"]:
                border_col = COL_BACKTRACK
            for i in range(3):
                draw.rectangle(
                    [panel_x - i, panel_y - i,
                     panel_x + VIEW_W + i, panel_y + VIEW_H + i],
                    outline=border_col)

        panel_y += VIEW_H + 10

        # Step 信息
        draw.text((panel_x, panel_y), f"Step: {step}", fill=COL_TEXT, font=FONT_MD)
        panel_y += 20

        # Viewpoint
        vp_short = current_vp[:16] + "..." if len(current_vp) > 16 else current_vp
        draw.text((panel_x, panel_y), f"VP: {vp_short}", fill=COL_TEXT, font=FONT_SM)
        panel_y += 18

        # 距离
        dist_str = f"{dist_to_goal:.1f}m" if dist_to_goal < 1000 else "N/A"
        draw.text((panel_x, panel_y), f"Dist to goal: {dist_str}",
                  fill=COL_TEXT, font=FONT_SM)
        panel_y += 18

        # Novelty 状态
        novel_text = "NOVEL" if novelty_info["is_novel"] else "not novel"
        novel_col = COL_NOVEL if novelty_info["is_novel"] else COL_NOT_NOVEL
        reasons = novelty_info.get("reasons", [])
        if "backtrack_detected" in reasons and not novelty_info["is_novel"]:
            novel_text = "BACKTRACK"
            novel_col = COL_BACKTRACK
        draw.text((panel_x, panel_y), f"Novelty: {novel_text}",
                  fill=novel_col, font=FONT_MD)
        panel_y += 20

        if reasons:
            reason_str = ", ".join(reasons)
            draw.text((panel_x + 10, panel_y), reason_str,
                      fill=novel_col, font=FONT_SM)
            panel_y += 18

        panel_y += 5

        # 指令文本（自动换行）
        draw.text((panel_x, panel_y), "Instruction:", fill=(180, 180, 200), font=FONT_SM)
        panel_y += 16
        self._draw_wrapped_text(draw, panel_x, panel_y, instruction,
                                VIEW_W, COL_TEXT, FONT_SM)
        panel_y += 60

        # 图例
        self._draw_legend(draw, panel_x, FRAME_H - 80)

        return img

    def _draw_map(self, draw, graph, coord_map, gt_path, trajectory,
                  visited, current_vp):
        """绘制导航图俯视图。"""
        # 背景
        draw.rectangle([0, 0, MAP_SIZE, MAP_SIZE], fill=(25, 25, 35))

        # 边
        for vp_id, neighbors in graph.adjacency.items():
            if vp_id not in coord_map:
                continue
            x1, y1 = coord_map[vp_id]
            for nb in neighbors:
                if nb in coord_map:
                    x2, y2 = coord_map[nb]
                    draw.line([(x1, y1), (x2, y2)], fill=COL_EDGE, width=1)

        # GT 路径（绿色粗线）
        for i in range(len(gt_path) - 1):
            if gt_path[i] in coord_map and gt_path[i + 1] in coord_map:
                x1, y1 = coord_map[gt_path[i]]
                x2, y2 = coord_map[gt_path[i + 1]]
                draw.line([(x1, y1), (x2, y2)], fill=COL_GT_PATH, width=3)

        # Agent 轨迹（红色线）
        for i in range(len(trajectory) - 1):
            if trajectory[i] in coord_map and trajectory[i + 1] in coord_map:
                x1, y1 = coord_map[trajectory[i]]
                x2, y2 = coord_map[trajectory[i + 1]]
                draw.line([(x1, y1), (x2, y2)], fill=COL_TRAJECTORY, width=2)

        # 所有节点
        for vp_id, (px, py) in coord_map.items():
            r = 3
            col = COL_NODE
            if vp_id in visited:
                col = COL_NODE_VISITED
                r = 4
            draw.ellipse([px - r, py - r, px + r, py + r], fill=col)

        # GT 起点（绿色方块）和终点（绿色菱形）
        if gt_path and gt_path[0] in coord_map:
            x, y = coord_map[gt_path[0]]
            draw.rectangle([x - 6, y - 6, x + 6, y + 6], fill=COL_GT_PATH)
            draw.text((x + 8, y - 8), "S", fill=COL_GT_PATH, font=FONT_SM)
        if gt_path and gt_path[-1] in coord_map:
            x, y = coord_map[gt_path[-1]]
            draw.polygon([(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)],
                         fill=COL_GT_PATH)
            draw.text((x + 10, y - 8), "G", fill=COL_GT_PATH, font=FONT_SM)

        # 当前 agent 位置（大红圆）
        if current_vp in coord_map:
            x, y = coord_map[current_vp]
            draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=COL_NODE_CURRENT,
                         outline=(255, 255, 255), width=2)

    def _draw_wrapped_text(self, draw, x, y, text, max_width, fill, font):
        """绘制自动换行文本。"""
        words = text.split()
        lines = []
        current_line = ""
        for word in words:
            test = f"{current_line} {word}".strip()
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] > max_width:
                if current_line:
                    lines.append(current_line)
                current_line = word
            else:
                current_line = test
        if current_line:
            lines.append(current_line)

        for i, line in enumerate(lines[:4]):  # 最多 4 行
            draw.text((x, y + i * 15), line, fill=fill, font=font)

    def _draw_legend(self, draw, x, y):
        """绘制图例。"""
        draw.text((x, y), "Legend:", fill=(150, 150, 160), font=FONT_SM)
        y += 16
        items = [
            (COL_GT_PATH, "GT Path"),
            (COL_TRAJECTORY, "Agent trajectory"),
            (COL_NODE_CURRENT, "Current position"),
            (COL_NODE_VISITED, "Visited node"),
        ]
        for col, label in items:
            draw.ellipse([x, y + 2, x + 8, y + 10], fill=col)
            draw.text((x + 14, y), label, fill=COL_TEXT, font=FONT_SM)
            y += 15


AGENT_REGISTRY = {
    "random": RandomVLNAgent,
    "oracle": OracleVLNAgent,
    "frontier": FrontierVLNAgent,
}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="VLN Episode 视频录制器")
    parser.add_argument("--agent", choices=list(AGENT_REGISTRY.keys()),
                        default="oracle")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=VLN_DEFAULT_MAX_STEPS)
    parser.add_argument("--output-dir", default="outputs_vln/videos")
    args = parser.parse_args()

    dataset = R2RDataset(split=args.split)
    env = VLNEnv(dataset=dataset, max_steps=args.steps)
    agent_cls = AGENT_REGISTRY[args.agent]
    agent = agent_cls(action_dim=env.action_dim)

    recorder = VLNRecorder(env, agent, max_steps=args.steps)

    print(f"=== VLN 视频录制 ===")
    print(f"  Agent: {args.agent}")
    print(f"  Split: {args.split}")
    print(f"  Episodes: {args.episodes}")
    print()

    for i in range(args.episodes):
        out_path = os.path.join(
            args.output_dir,
            f"{args.agent}_ep{i:03d}_{args.split}.mp4"
        )
        print(f"  Recording episode {i}...", end="", flush=True)
        result = recorder.record_episode(i, out_path)
        m = result["metrics"]
        ts = result["tracker_stats"]
        print(f" done ({result['steps']} steps)")
        print(f"    NE={m['navigation_error']:.1f}m  "
              f"SR={'✓' if m['success'] else '✗'}  "
              f"SPL={m['spl']*100:.0f}%  "
              f"Novelty={ts['reason_counts'].get('new_viewpoint', 0)} new VPs")
        print(f"    → {out_path}")

    env.close()
    print(f"\n✓ 完成，视频保存在 {args.output_dir}/")


if __name__ == "__main__":
    main()
