"""VLN (Vision-Language Navigation) 配置常量"""

import os

# ── 数据路径 ──────────────────────────────────────────────
# 相对于项目根目录
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VLN_DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "vln")
R2R_CONNECTIVITY_DIR = os.path.join(VLN_DATA_DIR, "connectivity")
R2R_INSTRUCTIONS_DIR = os.path.join(VLN_DATA_DIR, "R2R")
MATTERPORT_IMAGES_DIR = os.path.join(VLN_DATA_DIR, "images")

# ── 环境参数 ──────────────────────────────────────────────
VLN_DEFAULT_MAX_STEPS = 30          # 单 episode 最大步数（R2R 平均路径约 5-7 步）
VLN_IMAGE_WIDTH = 640               # perspective view 宽度
VLN_IMAGE_HEIGHT = 480              # perspective view 高度
VLN_VFOV = 60                       # 垂直视场角（度）
VLN_NUM_VIEWS = 36                  # 全景离散化为 36 个朝向（每 30° 一个 × 3 仰角）
VLN_HEADING_INC = 30                # 相邻朝向间隔（度）

# ── Novelty 判断 ─────────────────────────────────────────
VLN_GRID_CELL_SIZE = 1.0            # 米为单位的网格大小（用于 coverage）

# ── 评测指标 ──────────────────────────────────────────────
VLN_SUCCESS_THRESHOLD = 3.0         # 导航误差 ≤ 3m 视为成功
VLN_ORACLE_SUCCESS_THRESHOLD = 3.0  # Oracle 成功阈值

# ── Session 默认 ─────────────────────────────────────────
VLN_DEFAULT_OUTPUT_DIR = "outputs_vln"
VLN_DEFAULT_SPLIT = "val_unseen"    # 默认评测 split

# ── 数据集 split 文件名映射 ───────────────────────────────
R2R_SPLITS = {
    "train":       "R2R_train.json",
    "val_seen":    "R2R_val_seen.json",
    "val_unseen":  "R2R_val_unseen.json",
    "test":        "R2R_test.json",
}
