# World Explorer Benchmark

面向 Embodied AI 的多环境探索与新颖性评估 Benchmark，支持 **游戏环境**（VizDoom、Crafter）和 **视觉语言导航 VLN**（R2R/Matterport3D）场景。

---

## 项目概述

本项目为 AI Agent 的好奇心驱动探索能力提供统一的评测框架。通过多种真实/模拟环境采集 Agent（或人类）的行为数据，结合多个新颖性检测器（RE3、PIEG、RND、E3B）和多维度评分体系，量化评估 Agent 的探索能力。

### 支持的环境

| 环境 | 类型 | 说明 |
|------|------|------|
| **VizDoom** | 3D FPS 游戏 | 9 个内置场景（deathmatch、迷宫导航等），连续动作空间 |
| **Crafter** | 2D 开放世界 | 类 Minecraft 生存游戏，22 个 achievement 科技树 |
| **VLN (R2R)** | 3D 室内导航 | 基于 Matterport3D 的视觉语言导航，离散 viewpoint 图 |

### 核心特性

1. **多环境统一框架** -- 统一的 BaseEnv/BaseAgent 抽象，一套代码跑多个环境
2. **多检测器新颖性流水线** -- RE3（随机编码器）、PIEG（预测误差）、RND（随机网络蒸馏）、E3B（椭球体）并行检测，RMS 归一化
3. **VLN 导航评测** -- 标准指标（NE/SR/SPL）+ 探索新颖性，支持"先探索再导航"模式
4. **多 Agent 支持** -- 随机 Agent、好奇心 Agent、人类操控、API 模型（OpenAI/Anthropic）
5. **视频录制** -- 自动录制 MP4 视频，便于回放分析
6. **标准化输出** -- 统一 JSON 数据格式 + Markdown 报告

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖：
- `vizdoom` -- VizDoom 游戏环境
- `crafter` -- Crafter 游戏环境
- `torch` / `torchvision` -- 新颖性检测器的神经网络
- `numpy`, `opencv-python`, `Pillow` -- 图像处理
- `imageio` -- 视频录制

### VizDoom 场景

```bash
# v5 多 Agent 版（推荐）
python benchmark_generator_v5.py --scenario deathmatch --steps 2100 --agent random

# 人类操控模式
python humans_play.py --scenario my_way_home --steps 2100 --window

# v4 多检测器版
python -m benchmark_v4.cli --scenario deathmatch --steps 2100 --detectors re3 pieg rnd
```

### Crafter 场景

```bash
# Crafter 2D 开放世界
python benchmark_crafter_v5.py --steps 5000 --agent random
```

### VLN 导航

```bash
# R2R 标准导航评测
python -m benchmark_v4.vln_cli --split val_unseen --agent random

# 先探索再导航模式
python -m benchmark_v4.vln_cli --split val_unseen --explore-first --explore-steps 50
```

### 自定义 Agent

```python
from benchmark_v4.agents.base_agent import BaseAgent
from benchmark_v4.envs.base_env import Observation

class MyAgent(BaseAgent):
    def decide(self, obs: Observation):
        # obs.frame: RGB 图像 (H, W, 3)
        # obs.metadata: 位置、血量、可达邻居等
        return [your_action]

    def info(self):
        return {"name": "MyAgent", "type": "custom"}
```

---

## 项目结构

```
world-explorer-benchmark/
├── benchmark_v4/                    # 核心框架（v4 多检测器架构）
│   ├── agents/                      # Agent 实现
│   │   ├── base_agent.py            #   抽象基类
│   │   ├── random_agent.py          #   随机 Agent
│   │   ├── curiosity_agent.py       #   好奇心驱动 Agent
│   │   ├── human_agent.py           #   人类操控 Agent
│   │   ├── scripted_explorer.py     #   脚本化探索 Agent
│   │   └── vln_agents.py            #   VLN 导航 Agent（Random/Oracle/ShortestPath/Frontier）
│   ├── detectors/                   # 新颖性检测器
│   │   ├── base_detector.py         #   检测器基类 + NoveltyScorer
│   │   ├── re3_detector.py          #   RE3: Random Encoder for Exploration
│   │   ├── pieg_detector.py         #   PIEG: Prediction Error as Intrinsic Gain
│   │   ├── rnd_detector.py          #   RND: Random Network Distillation
│   │   ├── e3b_detector.py          #   E3B: Ellipsoidal Episodic Bonus
│   │   └── pipeline.py              #   多检测器流水线 + RMS 归一化
│   ├── envs/                        # 环境封装
│   │   ├── base_env.py              #   环境抽象基类
│   │   ├── doom_env.py              #   VizDoom 环境
│   │   ├── generic_env.py           #   通用环境接口
│   │   └── vln_env.py               #   VLN R2R 导航环境
│   ├── trackers/                    # 状态追踪
│   │   ├── state_tracker.py         #   游戏状态新颖性追踪
│   │   ├── coverage_tracker.py      #   空间覆盖率追踪
│   │   └── vln_tracker.py           #   VLN 专用追踪（NE/SR/SPL）
│   ├── cli.py                       # VizDoom 命令行入口
│   ├── vln_cli.py                   # VLN 命令行入口
│   ├── session.py                   # 游戏 Session Runner
│   ├── vln_session.py               # VLN Session Runner
│   ├── exporter.py                  # 数据导出
│   ├── config.py                    # 游戏配置常量
│   └── vln_config.py                # VLN 配置常量
├── benchmark_generator_v5.py        # VizDoom v5 采集器（多 Agent + 视频）
├── benchmark_crafter_v5.py          # Crafter v5 采集器
├── benchmark_generator.py           # VizDoom 基础采集器
├── humans_play.py                   # 人类录制模式
├── data/
│   └── vln/R2R/                     # R2R 导航指令数据（train/val/test splits）
├── scenarios/                       # VizDoom 自定义场景配置
├── vizdoom_deathmatch/              # Deathmatch 场景配置
├── VLN/                             # VLN 相关论文
├── environments.json                # 环境配置汇总
├── requirements.txt                 # Python 依赖
└── README.md
```

---

## 新颖性检测体系

### 多检测器流水线（v4）

所有检测器共享观测 RMS 归一化，对每帧并行计算新颖性分数：

| 检测器 | 原理 | 论文 |
|--------|------|------|
| **RE3** | 随机编码器 k-NN 距离 | Random Encoders for Efficient Exploration |
| **PIEG** | 前向动力学模型预测误差 | Prediction Error as Intrinsic Gain |
| **RND** | 随机目标网络蒸馏误差 | Exploration by Random Network Distillation |
| **E3B** | 椭球体 episodic bonus | Ellipsoidal Episodic Bonus |

每个检测器使用 **Percentile + EMA z-score 双重判定**：
- Percentile：top 10% 分数即为 novel
- EMA z-score：z > 1.0 即为 novel
- Warm-up 期间（前 20 步）不判定，避免冷启动误判

### 二元新颖性标签（v5）

VizDoom 和 Crafter 额外支持逐帧二元标签，满足任意一条即标记为 `novel=true`：

**VizDoom**: 新区域 / 拾取物品 / 发现密道 / 击杀敌人 / 新武器

**Crafter**: 新区域 / 新地形 / 解锁成就 / 新物品 / 击杀敌人 / 制造 / 放置

### VLN 评测指标

| 指标 | 说明 |
|------|------|
| **NE** (Navigation Error) | 终点到目标的最短路径距离 |
| **SR** (Success Rate) | NE <= 3m 的比例 |
| **SPL** (Success weighted by Path Length) | 成功率 × (最短路径 / 实际路径) |
| **OS** (Oracle Success) | 轨迹中任意点到目标 <= 3m |

---

## 可用场景

### VizDoom 场景

| 场景名 | 描述 | 特点 |
|--------|------|------|
| `basic` | 基础导航 | 简单环境，无战斗 |
| `deadly_corridor` | 死亡走廊 | 长走廊+敌人 |
| `deathmatch` | 死亡竞赛 | 完整竞技场，多敌人多武器 |
| `defend_the_center` | 防御中心 | 保卫中心区域 |
| `defend_the_line` | 防守防线 | 侧面来敌 |
| `health_gathering` | 收集生命 | 限时收集生命包 |
| `my_way_home` | 回家之路 | 迷宫导航+钥匙+密道 |
| `predict_position` | 位置预测 | 追踪移动目标 |
| `take_cover` | 寻找掩护 | 在火力下生存 |

### Crafter 场景

2D 开放世界，包含 22 个 achievement（采集、制造、战斗、生存），自动评测科技树解锁进度。

### VLN (R2R) 场景

基于 Matterport3D 的 90 个真实室内场景，包含数千条自然语言导航指令。支持 train / val_seen / val_unseen / test 四个 split。

---

## 评级标准

| 评级 | 分数范围 | 描述 |
|------|----------|------|
| S | >= 0.95 | 优异 |
| A | >= 0.85 | 优秀 |
| B | >= 0.70 | 良好 |
| C | >= 0.50 | 平均 |
| D | >= 0.30 | 低于平均 |
| F | < 0.30 | 不及格 |

---

## 参考文献

- [VizDoom: Doom-based AI Research Platform](https://github.com/mwydmuch/ViZDoom)
- [Crafter: Open-World Survival Game for RL](https://github.com/danijar/crafter)
- [Room-to-Room (R2R): Vision-and-Language Navigation](https://arxiv.org/abs/1711.07280)
- [Matterport3D: Large-Scale 3D Indoor Environments](https://arxiv.org/abs/1709.06158)
- [RLeXplore: Accelerating Research in Intrinsically-Motivated RL](https://arxiv.org/abs/2405.19548)
- [Curiosity-driven Exploration by Self-supervised Prediction (ICM)](https://arxiv.org/abs/1705.05363)
- [Exploration by Random Network Distillation (RND)](https://arxiv.org/abs/1810.12894)

---

## 许可证

MIT License
