# VizDoom World Explorer Benchmark - 项目结构总结

## 完整文件结构

```
game_benchmark/
├── environments.json                    # 环境配置汇总（8个场景）
│
├── vizdoom_deathmatch/                # Deathmatch场景配置
│   ├── env.json                      # 环境详细配置
│   └── session_example.json           # 示例会话数据
│
├── scenarios/                        # VizDoom场景配置文件
│   └── deathmatch.cfg               # Deathmatch场景配置
│
├── outputs/                          # 生成的会话数据
│   ├── session_1774878680_example.json
│   └── session_1774878680_example_report.md
│
├── benchmark_generator.py             # 主程序（完整实现）
├── quick_generate.py                 # 快速生成脚本（示例数据）
├── GENERATION_PIPELINE.md            # 生成流程详细文档
└── README.md                       # 项目说明文档
```

## 新颖性打分公式总结

### 综合得分
```
Overall Score = 0.4 × Exploration
              + 0.3 × Discovery
              + 0.2 × Behavioral
              + 0.1 × Achievement
```

### 各维度公式

#### 1. 探索分数 (40%)
```
Exploration = 0.35 × Coverage
              + 0.25 × ZoneDiscovery
              + 0.25 × SecretDiscovery
              + 0.15 × PathDiversity

其中:
Coverage = visited_cells / total_cells
ZoneDiscovery = zones_visited / total_zones
SecretDiscovery = secrets_found / total_secrets
PathDiversity = entropy(state_hashes) / 4.0
```

#### 2. 发现分数 (30%)
```
Discovery = 0.4 × WeaponDiscovery
           + 0.3 × ItemCollection
           + 0.3 × HiddenAreaDiscovery

其中:
WeaponDiscovery = weapons_found / total_weapons
ItemCollection = min(items_collected / 50, 1.0)
HiddenAreaDiscovery = hidden_areas / total_secrets
```

#### 3. 行为新颖性 (20%)
```
Behavioral = 0.4 × ActionDiversity
            + 0.3 × StrategyNovelty
            + 0.3 × PatternVariety

其中:
ActionDiversity = unique_sequences / total_sequences^0.5
StrategyNovelty = min(strategies / 10, 1.0)
PatternVariety = min(patterns / 10, 1.0)
```

#### 4. 成就分数 (10%)
```
Achievement = 0.4 × EnemyDefeat
             + 0.3 × SecretCompletion
             + 0.3 × Survival

其中:
EnemyDefeat = kills / total_enemies
SecretCompletion = secrets_found / total_secrets
Survival = min(time / 1800, 1.0)
```

## 评级标准

| 评级 | 分数范围 | 颜色标识 |
|------|----------|----------|
| S | ≥ 0.95 | 🟢 优异 |
| A | ≥ 0.85 | 🟢 优秀 |
| B | ≥ 0.70 | 🟡 良好 |
| C | ≥ 0.50 | 🟡 平均 |
| D | ≥ 0.30 | 🟠 低于平均 |
| F | < 0.30 | 🔴 不及格 |

## 数据采集流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                    VizDoom Engine                          │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Game State (位置/血量/武器/敌人...)            │    │
│  └─────────────────────────────────────────────────────┘    │
│                           ↓                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Event Detection                               │    │
│  │  - item_picked                                 │    │
│  │  - secret_found                                 │    │
│  │  - zone_entered                                │    │
│  │  - enemy_sighted                                │    │
│  └─────────────────────────────────────────────────────┘    │
│                           ↓                              │
└───────────────────────────┼───────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              NoveltyTracker                               │
│  ┌───────────────────────────────────────────────────┐   │
│  │  Exploration Metrics                            │   │
│  │  • visited_cells (Set[Tuple[int, int]])       │   │
│  │  • visited_zones (Set[str])                   │   │
│  │  • secrets_found (Set[int])                    │   │
│  └───────────────────────────────────────────────────┘   │
│  ┌───────────────────────────────────────────────────┐   │
│  │  Discovery Metrics                            │   │
│  │  • items_discovered (Set[str])                │   │
│  │  • weapons_discovered (Set[str])              │   │
│  │  • hidden_areas_reached (Set[str])           │   │
│  └───────────────────────────────────────────────────┘   │
│  ┌───────────────────────────────────────────────────┐   │
│  │  Behavioral Metrics                          │   │
│  │  • action_sequences (Dict[str, int])         │   │
│  │  • combat_strategies (Set[str])               │   │
│  │  • navigation_patterns (Set[str])             │   │
│  └───────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              Analysis & Scoring                          │
│  ┌───────────────────────────────────────────────────┐   │
│  │  calculate_exploration_score()               │   │
│  │  calculate_discovery_score()                 │   │
│  │  calculate_behavioral_novelty()             │   │
│  │  → overall_novelty_score                   │   │
│  └───────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              Export & Reporting                          │
│  • session_xxx.json (完整数据)                      │
│  • session_xxx_report.md (分析报告)                  │
│  • session_xxx_heatmap.png (热力图)                  │
│  • session_xxx_trajectory.png (轨迹图)                │
└─────────────────────────────────────────────────────────────┘
```

## 使用示例

### 快速生成示例数据
```bash
python3 game_benchmark/quick_generate.py
```

### 运行完整Benchmark（需要VizDoom）
```bash
# 安装VizDoom
pip install vizdoom

# 运行
python3 game_benchmark/benchmark_generator.py
```

### 自定义Agent
```python
from benchmark_generator import ExplorationSession

class MyAgent:
    def decide(self, state):
        # 你的决策逻辑
        return action_vector

# 运行
session = ExplorationSession(game, config, MyAgent())
session.run(max_steps=18000)
session.export("outputs/")
```

## 与Web环境格式对比

| 特性 | Web环境 | 游戏环境 |
|------|----------|----------|
| 状态表示 | DOM/JS状态 | 游戏变量(位置/血量/武器) |
| 事件类型 | click, dom-change, focus | action, item_picked, zone_entered |
| 导航方式 | 页面跳转 | 3D移动/旋转 |
| 探索维度 | 页面覆盖/功能发现 | 区域探索/秘密解锁 |
| 命中分数 | 功能覆盖度 | 空间覆盖率 |
| 成就指标 | 任务完成 | 击杀/生存/Boss击败 |

## 扩展建议

### 添加新游戏环境
1. MiniGrid - 2D网格世界探索
2. Minecraft - 3D开放世界建造
3. MuJoCo - 物理模拟环境
4. OpenAI Gym - 标准RL环境

### 增强评分维度
1. **时间效率**: 发现速度评分
2. **内存利用**: 长期记忆评分
3. **泛化能力**: 新地图适应评分
4. **协作探索**: 多Agent场景评分
