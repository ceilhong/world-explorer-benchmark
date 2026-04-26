#!/usr/bin/env python3
"""R2R 数据集下载 / 检查脚本

自动下载 VLN / R2R 所需的公开数据：
  1. connectivity 导航图 (Matterport3D viewpoint 连接关系)
  2. R2R instruction JSON (train / val_seen / val_unseen / test)

Matterport3D 全景图像需要单独申请授权，此脚本仅提供说明。
"""

import json
import os
import sys
import urllib.request

# ── 路径 ────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BENCHMARK_DIR = os.path.dirname(_SCRIPT_DIR)           # benchmark_v4/
_PROJECT_ROOT = os.path.dirname(_BENCHMARK_DIR)          # game_benchmark/
VLN_DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "vln")

CONNECTIVITY_DIR = os.path.join(VLN_DATA_DIR, "connectivity")
R2R_DIR = os.path.join(VLN_DATA_DIR, "R2R")

# ── 下载源 ──────────────────────────────────────────────
# Matterport3D connectivity (GitHub raw)
CONNECTIVITY_RAW_URL = (
    "https://raw.githubusercontent.com/peteanderson80/"
    "Matterport3DSimulator/master/connectivity/"
)

# R2R instructions (Dropbox, 官方源)
R2R_DROPBOX_URLS = {
    "R2R_train.json":      "https://www.dropbox.com/s/hh5qec8o5urcztn/R2R_train.json?dl=1",
    "R2R_val_seen.json":   "https://www.dropbox.com/s/8ye4gqce7v8yzdm/R2R_val_seen.json?dl=1",
    "R2R_val_unseen.json": "https://www.dropbox.com/s/p6hlckr70a07wka/R2R_val_unseen.json?dl=1",
    "R2R_test.json":       "https://www.dropbox.com/s/w4pnbwqamwzdwd1/R2R_test.json?dl=1",
}


def _download_file(url: str, dest: str, desc: str = "") -> bool:
    """下载单个文件，返回是否成功。"""
    if os.path.exists(dest):
        size = os.path.getsize(dest)
        if size > 100:  # 排除空文件/损坏文件
            print(f"  [跳过] {desc or os.path.basename(dest)} 已存在 ({size:,} bytes)")
            return True
    label = desc or os.path.basename(dest)
    print(f"  [下载] {label} ...", end="", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        print(f" OK ({len(data):,} bytes)")
        return True
    except Exception as e:
        print(f" 失败: {e}")
        return False


def download_connectivity():
    """下载 connectivity 导航图数据。"""
    print("\n=== 下载 Connectivity 导航图 ===")
    os.makedirs(CONNECTIVITY_DIR, exist_ok=True)

    # 1. 下载 scans.txt（场景 ID 列表）
    scans_url = CONNECTIVITY_RAW_URL + "scans.txt"
    scans_file = os.path.join(CONNECTIVITY_DIR, "scans.txt")
    if not _download_file(scans_url, scans_file, "scans.txt"):
        print("  [错误] 无法下载 scans.txt")
        return

    with open(scans_file) as f:
        scans = [line.strip() for line in f if line.strip()]
    print(f"  共 {len(scans)} 个场景")

    # 2. 下载每个场景的 connectivity JSON
    downloaded, skipped, failed = 0, 0, 0
    for i, scan_id in enumerate(scans):
        fname = f"{scan_id}_connectivity.json"
        dest = os.path.join(CONNECTIVITY_DIR, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 100:
            skipped += 1
            continue
        url = CONNECTIVITY_RAW_URL + fname
        if _download_file(url, dest, f"[{i+1}/{len(scans)}] {fname}"):
            downloaded += 1
        else:
            failed += 1

    print(f"  完成: 下载 {downloaded}, 跳过 {skipped}, 失败 {failed}")


def download_r2r_instructions():
    """下载 R2R instruction JSON。"""
    print("\n=== 下载 R2R Instructions ===")
    os.makedirs(R2R_DIR, exist_ok=True)

    for fname, url in R2R_DROPBOX_URLS.items():
        dest = os.path.join(R2R_DIR, fname)
        _download_file(url, dest, fname)


def check_data():
    """检查数据完整性。"""
    print("\n=== 数据检查 ===")
    all_ok = True

    # Connectivity
    scans_file = os.path.join(CONNECTIVITY_DIR, "scans.txt")
    if os.path.exists(scans_file):
        with open(scans_file) as f:
            scans = [line.strip() for line in f if line.strip()]
        conn_count = sum(
            1 for s in scans
            if os.path.exists(os.path.join(CONNECTIVITY_DIR, f"{s}_connectivity.json"))
        )
        print(f"  Connectivity: {conn_count}/{len(scans)} 场景")
        if conn_count < len(scans):
            all_ok = False
    else:
        print("  Connectivity: scans.txt 不存在")
        all_ok = False

    # R2R Instructions
    for fname in R2R_DROPBOX_URLS:
        fpath = os.path.join(R2R_DIR, fname)
        if os.path.exists(fpath):
            try:
                with open(fpath) as f:
                    data = json.load(f)
                n_instr = sum(len(item.get("instructions", [])) for item in data)
                print(f"  {fname}: {len(data)} 路径, {n_instr} 条指令")
            except json.JSONDecodeError:
                print(f"  {fname}: 文件损坏")
                all_ok = False
        else:
            print(f"  {fname}: 未找到")
            all_ok = False

    # Matterport3D 图像
    img_dir = os.path.join(VLN_DATA_DIR, "images")
    if os.path.isdir(img_dir) and os.listdir(img_dir):
        scan_dirs = [d for d in os.listdir(img_dir) if os.path.isdir(os.path.join(img_dir, d))]
        print(f"  Matterport3D 图像: {len(scan_dirs)} 个场景目录")
    else:
        print("  Matterport3D 图像: 未找到（可选，环境支持占位模式）")

    if all_ok:
        print("\n  ✓ 基础数据完整，可以运行 VLN benchmark")
    else:
        print("\n  ✗ 部分数据缺失，请重新运行 download")

    return all_ok


def generate_mock_data():
    """生成模拟数据，用于在无真实数据时测试 pipeline。"""
    print("\n=== 生成模拟测试数据 ===")
    os.makedirs(CONNECTIVITY_DIR, exist_ok=True)
    os.makedirs(R2R_DIR, exist_ok=True)

    import math
    import random
    random.seed(42)

    mock_scan = "mock_scan_001"
    scans_file = os.path.join(CONNECTIVITY_DIR, "scans.txt")
    if not os.path.exists(scans_file):
        with open(scans_file, "w") as f:
            f.write(f"{mock_scan}\n")

    viewpoints = []
    for i in range(10):
        angle = (i / 10) * 2 * math.pi
        radius = 3.0 + random.uniform(-0.5, 0.5)
        vp = {
            "image_id": f"vp_{i:03d}",
            "pose": [
                1, 0, 0, radius * math.cos(angle),
                0, 1, 0, 0,
                0, 0, 1, radius * math.sin(angle),
                0, 0, 0, 1,
            ],
            "included": True,
            "visible": [True] * 10,
            "unobstructed": [False] * 10,
            "height": 1.5,
        }
        neighbors = [(i - 1) % 10, (i + 1) % 10]
        if i == 0:
            neighbors.append(5)
        for j in range(10):
            vp["unobstructed"][j] = j in neighbors
        viewpoints.append(vp)

    conn_file = os.path.join(CONNECTIVITY_DIR, f"{mock_scan}_connectivity.json")
    with open(conn_file, "w") as f:
        json.dump(viewpoints, f, indent=2)
    print(f"  生成 connectivity: {conn_file}")

    mock_instructions = [
        {
            "path_id": 1001, "scan": mock_scan,
            "path": [f"vp_{i:03d}" for i in [0, 1, 2, 3, 4]],
            "heading": 0.0,
            "instructions": [
                "Walk forward past the first room, then turn right and continue to the end.",
                "Go straight through the hallway, make a right at the fork, and stop.",
                "Head down the main corridor, take the right branch, and proceed to the end.",
            ],
        },
        {
            "path_id": 1002, "scan": mock_scan,
            "path": [f"vp_{i:03d}" for i in [0, 9, 8, 7]],
            "heading": 3.14,
            "instructions": [
                "Turn around and walk backwards along the corridor, passing two doorways.",
                "Go back the way you came, past the kitchen area, and stop at the bedroom.",
            ],
        },
        {
            "path_id": 1003, "scan": mock_scan,
            "path": [f"vp_{i:03d}" for i in [3, 4, 5, 6, 7]],
            "heading": 1.57,
            "instructions": [
                "From the dining room, continue forward through the living room to the balcony.",
            ],
        },
    ]

    for split_name in ["R2R_train.json", "R2R_val_unseen.json"]:
        fpath = os.path.join(R2R_DIR, split_name)
        with open(fpath, "w") as f:
            json.dump(mock_instructions, f, indent=2)
        print(f"  生成 instructions: {fpath}")

    print("  ✓ 模拟数据生成完成")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="VLN 数据集下载 / 检查工具")
    parser.add_argument("action", choices=["download", "check", "mock"],
                        help="download=下载真实数据, check=检查数据, mock=生成模拟数据")
    args = parser.parse_args()

    if args.action == "download":
        download_connectivity()
        download_r2r_instructions()
        check_data()
    elif args.action == "check":
        check_data()
    elif args.action == "mock":
        generate_mock_data()
        check_data()


if __name__ == "__main__":
    main()
