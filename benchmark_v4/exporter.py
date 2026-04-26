"""JSON + Markdown 导出"""

import json
import os
from datetime import datetime
from typing import Dict, Tuple

import numpy as np


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def export(result: Dict, output_dir: str = "outputs_v4") -> Tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    sid = result["session_id"]
    scenario = result["scenario"]
    fname = f"{sid}_{scenario}"

    # JSON
    json_path = os.path.join(output_dir, f"{fname}.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    # Markdown 报告
    report_path = os.path.join(output_dir, f"{fname}_report.md")
    with open(report_path, "w") as f:
        f.write(_build_report(result))

    print(f"\nSaved: {json_path}")
    print(f"Saved: {report_path}")
    return json_path, report_path


def _build_report(result: Dict) -> str:
    sid = result["session_id"]
    scenario = result["scenario"]
    s = result["summary"]
    rc = s["state_reason_counts"]
    ds = s["detector_stats"]
    cov = s["coverage"]

    lines = [
        "# Benchmark v4 Report (Multi-Detector Vision Novelty)",
        "",
        "| Key | Value |",
        "|-----|-------|",
        f"| Session | {sid} |",
        f"| Scenario | {scenario} |",
        f"| Agent | {result['agent'].get('name', '?')} |",
        f"| Steps | {s['total_steps']} |",
        f"| Duration | {s['duration_sec']}s |",
        f"| FPS | {s['fps']} |",
        f"| **State Novel Steps** | **{s['state_novel_steps']}** ({s['state_novelty_rate']*100:.1f}%) |",
        f"| Unique Cells | {cov['unique_cells']} |",
        f"| Coverage Rate | {cov['cells_per_100_steps']} cells/100 steps |",
        "",
        "## Detector Comparison",
        "",
        "| Detector | Novel Steps | Novelty Rate |",
        "|----------|-------------|--------------|",
    ]

    for name, stat in ds.items():
        lines.append(
            f"| **{name.upper()}** | {stat['novel_steps']} | "
            f"{stat['novelty_rate']*100:.1f}% |"
        )

    lines += [
        "",
        "## State Novelty Reason Breakdown",
        "",
        "| Reason | Count |",
        "|--------|-------|",
    ]
    for reason, count in sorted(rc.items(), key=lambda x: -x[1]):
        lines.append(f"| {reason} | {count} |")

    # 聚合统计表
    agg = s.get("aggregated", {})
    if agg:
        lines += [
            "",
            "## Aggregated Novelty",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| any_novel_steps | {agg.get('any_novel_steps', 0)} |",
            f"| majority_novel_steps | {agg.get('majority_novel_steps', 0)} |",
        ]
        gt_agree = agg.get("agreement_with_ground_truth", {})
        if gt_agree:
            lines += [
                "",
                "## Agreement with Ground Truth",
                "",
                "| Detector | Hit Rate |",
                "|----------|----------|",
            ]
            for name, rate in gt_agree.items():
                lines.append(f"| {name} | {rate*100:.1f}% |")

    lines += [
        "",
        "## Detector Details",
        "",
    ]
    for name, stat in ds.items():
        lines.append(f"### {name.upper()}")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for k, v in stat.items():
            if k not in ("novel_steps", "novelty_rate"):
                lines.append(f"| {k} | {v} |")
        lines.append("")

    # 截图路径
    saved_frames = s.get("saved_frames", 0)
    frame_paths = s.get("saved_frame_paths", [])
    if saved_frames > 0:
        lines += [
            "## Saved Frames",
            "",
            f"Total: {saved_frames} PNG files",
            "",
        ]
        for p in frame_paths[:20]:  # 最多列 20 条
            lines.append(f"- `{p}`")
        if len(frame_paths) > 20:
            lines.append(f"- ... and {len(frame_paths) - 20} more")
        lines.append("")

    lines += [
        "---",
        f"*Generated {datetime.now().isoformat()} by benchmark_generator_v4*",
        "",
    ]

    return "\n".join(lines)
