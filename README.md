# VizDoom World Explorer Benchmark

基于 VizDoom FPS 游戏引擎的真实环境数据采集与新颖性评估 Benchmark。

---

## 项目概述

本项目通过真实 VizDoom 游戏引擎采集 AI Agent（或人类玩家）的行为数据，并从多个维度量化评估其好奇心驱动的探索能力。

### 核心特性

1. **真实环境采集** -- 连接 VizDoom 引擎，获取真实的游戏状态（位置、血量、物品等）
2. **预测误差新颖性** -- 通过 Forward Dynamics Model 计算行为新颖性（核心创新）
3. **多维度评分** -- 空间探索、物品发现、行为新颖性、探索效率四个维度
4. **人类录制模式** -- 支持人类键盘操控并自动记录 benchmark 数据
5. **标准化输出** -- 统一的 JSON 数据格式 + Markdown 报告

---

## 快速开始

### 安装依赖

```bash
pip install vizdoom numpy torch   # torch 可选，用于更精确的前向动力学模型
```

### 自动 Agent 采集（随机探索）

```bash
# 默认 defend_the_center 场景，500 步
python benchmark_generator.py --steps 500

# 指定场景
python benchmark_generator.py --scenario health_gathering --steps 1000

# 多 episode
python benchmark_generator.py --scenario deathmatch --steps 2100 --episodes 5

# 显示游戏窗口
python benchmark_generator.py --steps 500 --window
```

### 人类录制模式

```bash
# 弹出 VizDoom 窗口，用键盘操控
python humans_play.py --scenario my_way_home --steps 2100 --window

# 自定义场景
python humans_play.py --scenario deathmatch --steps 5000 --window --secrets 8
```

### 自定义 Agent

```python
from benchmark_generator import DoomEnv, ExplorationSession, export_result

class MyAgent:
    def __init__(self, action_dim):
        self.action_dim = action_dim

    def decide(self, state):
        """state 是 GameSnapshot 对象，包含 position/health/angle 等"""
        # 实现你的决策逻辑
        action = [0] * self.action_dim
        action[0] = 1  # MOVE_FORWARD
        return action

    def get_info(self):
        return {"name": "MyAgent", "type": "custom"}

# 创建环境
env = DoomEnv(scenario_name="defend_the_center", window_visible=False)

# 创建会话并运行
session = ExplorationSession(env=env, agent=MyAgent(env.get_action_dim()))
result = session.run(max_steps=1000)

# 导出
export_result(result, "outputs")

env.close()
```

---

## 可用场景

| 场景名 | 描述 | 特点 |
|--------|------|------|
| `basic` | 基础导航 | 简单环境，无战斗 |
| `deadly_corridor` | 死亡走廊 | 长走廊+敌人，需要前进 |
| `deathmatch` | 死亡竞赛 | 完整竞技场，多敌人多武器 |
| `defend_the_center` | 防御中心 | 保卫中心区域，敌人波次 |
| `defend_the_line` | 防守防线 | 侧面来敌 |
| `health_gathering` | 收集生命 | 限时收集生命包 |
| `my_way_home` | 回家之路 | 需要钥匙和秘密通道 |
| `predict_position` | 位置预测 | 追踪移动目标 |
| `take_cover` | 寻找掩护 | 在敌人火力下生存 |

---

## 新颖性评分体系

### 总分公式

```
总分 = 0.30 × 探索分数 + 0.25 × 发现分数 + 0.30 × 行为新颖性 + 0.15 × 探索效率
```

### 四个维度

#### 1. 空间探索 (30%)

| 指标 | 权重 | 计算方式 |
|------|------|---------|
| 地图覆盖率 | 35% | 已访问格子 / 估计总格子数 |
| 区域发现率 | 25% | 已到访区域 / 总区域数 |
| 秘密发现率 | 25% | 已找到秘密 / 总秘密数 |
| 路径多样性 | 15% | 基于状态哈希的信息熵（归一化） |

#### 2. 物品发现 (25%)

| 指标 | 权重 | 计算方式 |
|------|------|---------|
| 物品获取数 | 40% | item_count 变化次数 / 10 |
| 秘密发现 | 30% | secrets_found / total_secrets |
| 武器发现 | 30% | weapons_found / 5 |

#### 3. 行为新颖性 (30%)

| 指标 | 权重 | 计算方式 |
|------|------|---------|
| 动作多样性 | 30% | 使用的按钮种类 / 总按钮数 |
| 序列多样性 | 30% | 唯一动作序列数 / 20 |
| **预测误差新颖性** | **40%** | **Forward Dynamics Model 的平均预测误差** |

**预测误差新颖性是核心指标**，原理如下：
- 训练一个前向模型 `f(state_t, action_t) -> predicted_state_{t+1}`
- 当 Agent 在熟悉的区域活动时，模型预测准确，误差小 → 行为不新颖
- 当 Agent 到达新区域或做出新行为时，模型预测不准，误差大 → 行为新颖
- 误差越大，新颖性越高

实现方式：
- 有 PyTorch：使用在线训练的 MLP 模型
- 无 PyTorch：使用 KNN（K-最近邻）预测作为 fallback

#### 4. 探索效率 (15%)

| 指标 | 权重 | 计算方式 |
|------|------|---------|
| 发现密度 | 60% | (发现次数 / 总步数) × 100 |
| 发现一致性 | 40% | 1 - std(发现间隔) / mean(发现间隔) |

### 评级标准

| 评级 | 分数范围 | 描述 |
|------|----------|------|
| S | >= 0.95 | 优异的探索和发现能力 |
| A | >= 0.85 | 优秀的表现 |
| B | >= 0.70 | 良好的表现 |
| C | >= 0.50 | 平均表现 |
| D | >= 0.30 | 低于平均 |
| F | < 0.30 | 表现不佳 |

---

## 输出数据格式

### JSON 数据 (`session_xxx.json`)

```json
{
  "exportVersion": "2.0.0",
  "session": {
    "id": "session_xxx",
    "totalSteps": 500,
    "duration_sec": 4.5,
    "fps": 111
  },
  "novelty_analysis": {
    "overall_novelty_score": 0.450,
    "exploration_score": { "total": 0.30, ... },
    "discovery_score": { "total": 0.10, ... },
    "behavioral_novelty": { "total": 0.65, ... },
    "efficiency_score": { "total": 0.50, ... }
  },
  "prediction_error_stats": {
    "mean": 5.2,
    "std": 3.1,
    "trend": "decreasing"
  },
  "events": [...],
  "snapshots": [...],
  "trajectory": {
    "path": [{"step": 0, "x": 0, "y": 0, "z": 0, ...}],
    "heat_map": {...}
  },
  "rating": "C"
}
```

### Markdown 报告 (`session_xxx_report.md`)

自动生成的分析报告，包含评分详情和事件统计。

---

## 命令行参数

### benchmark_generator.py

| 参数 | 缩写 | 默认值 | 说明 |
|------|------|--------|------|
| `--scenario` | `-s` | defend_the_center | 场景名 |
| `--config` | `-c` | None | 自定义 cfg 配置路径 |
| `--wad` | `-w` | None | 自定义 wad 地图路径 |
| `--steps` | `-n` | 2100 | 每局最大步数 |
| `--episodes` | `-e` | 1 | 运行局数 |
| `--output` | `-o` | outputs | 输出目录 |
| `--window` | | False | 显示游戏窗口 |
| `--agent` | | random | Agent 类型 (random/forward_only) |
| `--seed` | | None | 随机种子 |
| `--secrets` | | 0 | 地图总秘密数 |
| `--zones` | | 6 | 地图总区域数 |
| `--snapshot-interval` | | 10 | 状态快照保存间隔 |

### humans_play.py

额外支持 `--no-window` 参数隐藏窗口。

---

## 项目结构

```
game_benchmark/
├── benchmark_generator.py    # 主程序（真实环境采集 + 评分）
├── humans_play.py            # 人类录制模式
├── quick_generate.py         # 快速生成模拟数据（旧版，保留兼容）
├── environments.json         # 环境配置汇总
├── vizdoom_deathmatch/
│   └── env.json              # Deathmatch 场景详细配置
├── scenarios/
│   └── deathmatch.cfg        # 自定义场景配置示例
├── outputs/                  # 生成的会话数据
└── README.md                 # 本文档
```

---

## 参考文献

- [VizDoom: Doom-based AI Research Platform](https://github.com/mwydmuch/ViZDoom)
- [Curiosity-driven Exploration by Self-supervised Prediction (ICM)](https://arxiv.org/abs/1705.05363)
- [Intrinsic Motivation and Curiosity in RL](https://arxiv.org/abs/1708.02590)
- [Large-Scale Study of Curiosity-Driven Learning (RND)](https://arxiv.org/abs/1808.04355)

---

## 许可证

MIT License
