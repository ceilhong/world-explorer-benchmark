"""共享配置常量"""

# 默认帧尺寸（VizDoom 160x120）
DEFAULT_FRAME_WIDTH = 160
DEFAULT_FRAME_HEIGHT = 120
DEFAULT_FRAME_SHAPE = (DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, 3)

# 检测器默认参数
DEFAULT_EMBED_DIM = 128
DEFAULT_KNN_K = 5
DEFAULT_NOVELTY_THRESHOLD = 1.5
DEFAULT_RND_LR = 1e-4

# RMS 归一化
RMS_EPSILON = 1e-8
RMS_CLIP = 5.0

# NoveltyScorer 参数
NOVELTY_PERCENTILE_THRESHOLD = 90     # top 10% 即为 novel
NOVELTY_EMA_ALPHA = 0.01              # EMA 平滑系数
NOVELTY_EMA_ZSCORE = 1.0              # EMA z-score 阈值
NOVELTY_WARMUP_STEPS = 20             # warm-up 期间返回 False
NOVELTY_WINDOW_SIZE = 200             # 滑动窗口大小

# 状态追踪
GRID_CELL_SIZE = 32

# 会话
DEFAULT_MAX_STEPS = 2100
DEFAULT_OUTPUT_DIR = "outputs_v4"

# 可用检测器名称
DETECTOR_NAMES = ("re3", "pieg", "rnd", "e3b")
DEFAULT_DETECTORS = ("re3", "pieg", "rnd")

# VizDoom 内置场景
BUILTIN_SCENARIOS = {
    "basic":             {"cfg": "basic.cfg"},
    "deadly_corridor":   {"cfg": "deadly_corridor.cfg"},
    "deathmatch":        {"cfg": "deathmatch.cfg"},
    "defend_the_center": {"cfg": "defend_the_center.cfg"},
    "defend_the_line":   {"cfg": "defend_the_line.cfg"},
    "health_gathering":  {"cfg": "health_gathering.cfg"},
    "my_way_home":       {"cfg": "my_way_home.cfg"},
    "predict_position":  {"cfg": "predict_position.cfg"},
    "take_cover":        {"cfg": "take_cover.cfg"},
}
