# VizDoom World Explorer Benchmark 生成流程

## 流程概览

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     Benchmark Generation Pipeline                      │
└─────────────────────────────────────────────────────────────────────────┘

  1. 环境初始化                    2. 探索会话执行
  ┌──────────────┐               ┌────────────────────────────────┐
  │ 加载地图配置  │──────────────▶│ Agent 探索环境              │
  │ 初始化游戏状态 │               │ - 执行动作                   │
  │ 设置随机种子  │               │ - 捕获事件                   │
  │ 启用录制     │               │ - 记录状态变化               │
  └──────────────┘               └────────────────────────────────┘
           │                                    │
           │                                    ▼
           │                            3. 实时数据采集
           │                            ┌────────────────────────────┐
           │                            │ Events 捕获              │
           │                            │ - 动作 (action)          │
           │                            │ - 状态变化 (state_change) │
           │                            │ - 物品获取 (item_picked) │
           │                            │ - 敌人遭遇 (enemy_sighted)│
           │                            │ - 区域进入 (zone_entered)  │
           │                            │ - 秘密发现 (secret_found) │
           │                            └────────────────────────────┘
           │                                    │
           │                                    ▼
           │                            4. 状态快照
           │                            ┌────────────────────────────┐
           │                            │ 定期保存状态              │
           │                            │ - 玩家位置/血量/武器   │
           │                            │ - 物品栏/弹药           │
           │                            │ - 游戏进度/击杀数       │
           │                            │ - 可见实体列表           │
           │                            │ - 新颖性状态哈希         │
           │                            └────────────────────────────┘
           │                                    │
           │                                    ▼
           │                            5. 轨迹记录
           │                            ┌────────────────────────────┐
           │                            │ - 路径追踪                │
           │                            │ - 区域转换                │
           │                            │ - 热力图生成              │
           │                            └────────────────────────────┘
           │                                    │
           ▼                                    ▼
  6. 会话结束                      7. 新颖性分析
  ┌──────────────┐               ┌────────────────────────────────┐
  │ 停止录制    │               │ 计算各维度新颖性得分        │
  │ 导出会话数据 │               │ - 探索分数 (Exploration)    │
  │ 保存截图    │               │ - 发现分数 (Discovery)       │
  └──────────────┘               │ - 行为分数 (Behavioral)     │
           │                     │ - 成就分数 (Achievement)     │
           │                     └────────────────────────────────┘
           │                                    │
           ▼                                    ▼
  8. 数据导出                    9. 生成报告
  ┌──────────────┐               ┌────────────────────────────────┐
  │ 保存 JSON    │               │ 汇总统计信息                │
  │ 保存截图    │               │ 生成可视化图表              │
  │ 保存 Replay │               │ 输出评级                  │
  └──────────────┘               └────────────────────────────────┘
```

## 详细步骤说明

### 步骤 1: 环境初始化

```python
import vizdoom as vzd
import json
from datetime import datetime

def initialize_environment(config_path, seed=None):
    """初始化VizDoom环境"""
    # 加载环境配置
    with open(config_path, 'r') as f:
        config = json.load(f)

    # 创建游戏实例
    game = vzd.DoomGame()

    # 加载场景配置
    game.load_config(f"scenarios/{config['scenario']}.cfg")
    game.set_doom_scenario_path(f"wads/{config['map']}.wad")

    # 设置随机种子（可复现性）
    if seed is not None:
        game.set_seed(seed)

    # 启用必要的游戏变量
    game.add_available_game_variable(vzd.GameVariable.POSITION_X)
    game.add_available_game_variable(vzd.GameVariable.POSITION_Y)
    game.add_available_game_variable(vzd.GameVariable.POSITION_Z)
    game.add_available_game_variable(vzd.GameVariable.ANGLE)
    game.add_available_game_variable(vzd.GameVariable.HEALTH)
    game.add_available_game_variable(vzd.GameVariable.ARMOR)
    game.add_available_game_variable(vzd.GameVariable.SELECTED_WEAPON)
    game.add_available_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO)
    game.add_available_game_variable(vzd.GameVariable.AMMO1)  # 拳头
    game.add_available_game_variable(vzd.GameVariable.AMMO2)  # 手枪
    game.add_available_game_variable(vzd.GameVariable.AMMO3)  # 霰弹枪
    game.add_available_game_variable(vzd.GameVariable.AMMO4)  # 机枪
    game.add_available_game_variable(vzd.GameVariable.AMMO5)  # 火箭筒
    game.add_available_game_variable(vzd.GameVariable.KILLCOUNT)
    game.add_available_game_variable(vzd.GameVariable.ITEM_COUNT)
    game.add_available_game_variable(vzd.GameVariable.SECRET_COUNT)

    # 启用标签
    game.set_labels_buffer_enabled(True)
    game.add_available_game_variable(vzd.GameVariable.LABEL_COUNT)

    # 初始化游戏
    game.init()

    return game, config
```

### 步骤 2-5: 探索会话执行与数据采集

```python
class ExplorationSession:
    """探索会话管理器"""

    def __init__(self, game, config, agent):
        self.game = game
        self.config = config
        self.agent = agent

        # 会话数据
        self.session = {
            "exportVersion": "1.0.0",
            "exportTime": datetime.now().isoformat(),
            "environment": {
                "id": config["id"],
                "name": config["name"],
                "map": config["map"],
                "scenario": config["scenario"],
                "difficulty": config["difficulty"],
                "random_seed": seed
            },
            "session": {
                "id": f"session_{int(datetime.now().timestamp())}_{generate_random_id()}",
                "startTime": datetime.now().isoformat(),
                "totalSteps": 0,
                "eventCount": 0,
                "stateCount": 0,
                "actionCount": 0
            },
            "agent_info": agent.get_info(),
            "events": [],
            "states": [],
            "trajectory": {
                "path": [],
                "zone_transitions": [],
                "heat_map": {
                    "resolution": "5",
                    "grid": [],
                    "max_visits": 0
                }
            }
        }

        # 新颖性追踪
        self.novelty_tracker = NoveltyTracker(config)

        # 轨迹追踪
        self.visited_cells = set()
        self.current_zone = None

    def run(self, max_steps=18000, save_interval=20):
        """运行探索会话"""

        event_counter = 0
        state_counter = 0

        for step in range(max_steps):
            # 步骤开始时间
            step_start = datetime.now()

            # 获取当前状态
            state = self._get_game_state()

            # Agent 决策
            action = self.agent.decide(state)

            # 执行动作
            game_state = self.game.make_action(action)

            # 记录动作事件
            self._record_action_event(action, step, step_start)

            # 检测并记录游戏事件
            events = self._detect_events(state, game_state)
            for event in events:
                self.session["events"].append(event)
                event_counter += 1

            # 定期保存状态快照
            if step % save_interval == 0:
                self._record_state_snapshot(step)
                state_counter += 1

            # 更新轨迹
            self._update_trajectory(state)

            # 更新新颖性追踪
            self.novelty_tracker.update(state, action, events)

            # 检查是否结束
            if self.game.is_episode_finished():
                break

        # 会话结束
        self._finalize_session()

    def _get_game_state(self):
        """获取当前游戏状态"""
        return {
            "position": {
                "x": self.game.get_game_variable(vzd.GameVariable.POSITION_X),
                "y": self.game.get_game_variable(vzd.GameVariable.POSITION_Y),
                "z": self.game.get_game_variable(vzd.GameVariable.POSITION_Z)
            },
            "angle": self.game.get_game_variable(vzd.GameVariable.ANGLE),
            "health": self.game.get_game_variable(vzd.GameVariable.HEALTH),
            "armor": self.game.get_game_variable(vzd.GameVariable.ARMOR),
            "weapon": self.game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON),
            "ammo": {
                "fist": self.game.get_game_variable(vzd.GameVariable.AMMO1),
                "pistol": self.game.get_game_variable(vzd.GameVariable.AMMO2),
                "shotgun": self.game.get_game_variable(vzd.GameVariable.AMMO3),
                "chaingun": self.game.get_game_variable(vzd.GameVariable.AMMO4),
                "rocket": self.game.get_game_variable(vzd.GameVariable.AMMO5)
            },
            "kill_count": self.game.get_game_variable(vzd.GameVariable.KILLCOUNT),
            "item_count": self.game.get_game_variable(vzd.GameVariable.ITEM_COUNT),
            "secret_count": self.game.get_game_variable(vzd.GameVariable.SECRET_COUNT)
        }

    def _detect_events(self, old_state, new_state):
        """检测游戏事件"""
        events = []
        timestamp = datetime.now()

        # 检测物品获取
        if new_state[2] > old_state["item_count"]:  # item_count 增加表示获取物品
            events.append({
                "eventId": f"evt_{len(self.session['events']) + 1:04d}",
                "eventType": "item_picked",
                "timestamp": timestamp.isoformat(),
                "step": self.session["session"]["totalSteps"],
                "details": {
                    "item": self._identify_item(new_state),
                    "position": new_state[0],
                    "zone": self._get_current_zone(new_state[0]),
                    "was_discovered": not self.novelty_tracker.was_item_discovered(),
                    "novelty_score": self.novelty_tracker.calculate_item_novelty()
                }
            })

        # 检测秘密发现
        if new_state[3] > old_state["secret_count"]:
            events.append({
                "eventId": f"evt_{len(self.session['events']) + 1:04d}",
                "eventType": "secret_found",
                "timestamp": timestamp.isoformat(),
                "step": self.session["session"]["totalSteps"],
                "details": {
                    "secret": self._identify_secret(new_state[3]),
                    "novelty_score": 1.0
                }
            })

        # 检测区域进入
        current_zone = self._get_current_zone(new_state[0])
        if current_zone != self.current_zone:
            events.append({
                "eventId": f"evt_{len(self.session['events']) + 1:04d}",
                "eventType": "zone_entered",
                "timestamp": timestamp.isoformat(),
                "step": self.session["session"]["totalSteps"],
                "details": {
                    "zone": self.config["zones"][current_zone],
                    "was_previously_visited": self.novelty_tracker.was_zone_visited(current_zone),
                    "discovery_novelty": self.novelty_tracker.calculate_zone_novelty(current_zone)
                }
            })
            self.session["trajectory"]["zone_transitions"].append({
                "from": self.current_zone,
                "to": current_zone,
                "step": self.session["session"]["totalSteps"],
                "timestamp": timestamp.isoformat()
            })
            self.current_zone = current_zone

        return events

    def _record_state_snapshot(self, step):
        """记录状态快照"""
        state = self._get_game_state()

        self.session["states"].append({
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "player_state": {
                "health": state["health"],
                "armor": state["armor"],
                "position": state["position"],
                "angle": state["angle"],
                "pitch": 0.0,
                "velocity": 0.0
            },
            "inventory": self._get_inventory(),
            "game_state": {
                "kill_count": state["kill_count"],
                "secrets_found": state["secret_count"],
                "items_collected": state["item_count"],
                "current_zone": self.current_zone
            },
            "visible_entities": self._get_visible_entities(),
            "novelty_state": self.novelty_tracker.get_state()
        })

    def _finalize_session(self):
        """完成会话并生成分析"""
        self.session["session"]["endTime"] = datetime.now().isoformat()
        self.session["session"]["totalSteps"] = len(self.session["events"])

        # 计算新颖性分析
        self.session["novelty_analysis"] = self.novelty_tracker.analyze()

        # 生成汇总
        self.session["summary"] = self._generate_summary()

        # 生成热力图
        self.session["trajectory"]["heat_map"]["grid"] = self._generate_heatmap()
```

### 步骤 6-7: 新颖性分析

```python
class NoveltyTracker:
    """新颖性追踪器"""

    def __init__(self, config):
        self.config = config

        # 探索追踪
        self.visited_cells = set()
        self.visited_zones = set()
        self.secrets_found = set()

        # 发现追踪
        self.items_discovered = set()
        self.weapons_discovered = set()
        self.hidden_areas_reached = set()

        # 行为追踪
        self.action_sequences = {}
        self.combat_strategies = set()
        self.navigation_patterns = set()

        # 基准数据
        self.total_cells = config.get("map_info", {}).get("total_cells", 100)
        self.total_zones = len(config.get("zones", []))
        self.total_secrets = config.get("map_info", {}).get("max_secrets", 0)

    def calculate_exploration_score(self):
        """计算探索分数"""
        unique_cells = len(self.visited_cells)
        coverage = unique_cells / self.total_cells

        zones_visited = len(self.visited_zones)
        zone_score = zones_visited / self.total_zones

        secrets_found = len(self.secrets_found)
        secret_score = secrets_found / self.total_secrets if self.total_secrets > 0 else 0

        return {
            "total": (coverage * 0.4 + zone_score * 0.35 + secret_score * 0.25),
            "components": {
                "unique_cells_visited": {
                    "score": coverage,
                    "cells_visited": unique_cells,
                    "total_cells": self.total_cells,
                    "coverage": coverage
                },
                "zones_unlocked": {
                    "score": zone_score,
                    "unlocked": zones_visited,
                    "total": self.total_zones,
                    "ratio": zone_score
                },
                "secrets_discovered": {
                    "score": secret_score,
                    "found": secrets_found,
                    "total": self.total_secrets,
                    "ratio": secret_score
                }
            },
            "weight": 0.4
        }

    def calculate_discovery_score(self):
        """计算发现分数"""
        weapons_found = len(self.weapons_discovered)
        total_weapons = len(self.config.get("weapons", []))
        weapon_score = weapons_found / total_weapons if total_weapons > 0 else 0

        items_score = len(self.items_discovered) / 50  # 假设50个物品

        hidden_score = len(self.hidden_areas_reached) / (self.total_secrets or 1)

        return {
            "total": (weapon_score * 0.4 + items_score * 0.3 + hidden_score * 0.3),
            "components": {
                "new_weapons_found": {
                    "score": weapon_score,
                    "found": weapons_found,
                    "total": total_weapons,
                    "weapons": list(self.weapons_discovered)
                },
                "new_items_collected": {
                    "score": items_score,
                    "collected": len(self.items_discovered),
                    "unique_types": len(self.items_discovered)
                },
                "hidden_areas_reached": {
                    "score": hidden_score,
                    "reached": len(self.hidden_areas_reached)
                }
            },
            "weight": 0.3
        }

    def calculate_behavioral_novelty(self):
        """计算行为新颖性"""
        unique_sequences = len(self.action_sequences)
        total_sequences = sum(self.action_sequences.values())
        sequence_diversity = unique_sequences / (total_sequences ** 0.5) if total_sequences > 0 else 0

        strategies_score = len(self.combat_strategies) / 10  # 假设10种已知策略
        patterns_score = len(self.navigation_patterns) / 10

        return {
            "total": (sequence_diversity * 0.4 + strategies_score * 0.3 + patterns_score * 0.3),
            "components": {
                "unique_action_sequences": {
                    "score": sequence_diversity,
                    "unique_sequences": unique_sequences,
                    "total_actions": total_sequences
                },
                "combat_strategies": {
                    "score": strategies_score,
                    "strategies_used": list(self.combat_strategies)
                },
                "navigation_patterns": {
                    "score": patterns_score,
                    "patterns_detected": list(self.navigation_patterns)
                }
            },
            "weight": 0.2
        }

    def calculate_achievement_score(self, kill_count, secrets_found, survival_time):
        """计算成就分数"""
        # 这部分需要根据实际游戏数据计算
        total_enemies = sum(e["count"] for e in self.config.get("map_info", {}).get("enemies", []))
        enemy_score = kill_count / total_enemies if total_enemies > 0 else 0

        secret_score = secrets_found / self.total_secrets if self.total_secrets > 0 else 0

        time_score = min(survival_time / 1800, 1.0)  # 30分钟为满分

        return {
            "total": (enemy_score * 0.4 + secret_score * 0.3 + time_score * 0.3),
            "components": {
                "enemies_defeated": {
                    "score": enemy_score,
                    "killed": kill_count,
                    "total": total_enemies
                },
                "secrets_found": {
                    "score": secret_score,
                    "found": secrets_found,
                    "total": self.total_secrets
                },
                "survival_time": {
                    "score": time_score,
                    "time_survived": survival_time,
                    "target_time": 1800
                }
            },
            "weight": 0.1
        }

    def analyze(self):
        """生成完整的新颖性分析"""
        exploration = self.calculate_exploration_score()
        discovery = self.calculate_discovery_score()
        behavioral = self.calculate_behavioral_novelty()

        overall = (
            exploration["total"] * exploration["weight"] +
            discovery["total"] * discovery["weight"] +
            behavioral["total"] * behavioral["weight"]
        )

        return {
            "exploration_score": exploration,
            "discovery_score": discovery,
            "behavioral_novelty": behavioral,
            "overall_novelty_score": overall
        }
```

### 步骤 8-9: 数据导出与报告生成

```python
def export_session(session, output_dir):
    """导出会话数据"""

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 保存 JSON
    json_path = os.path.join(output_dir, f"{session['session']['id']}.json")
    with open(json_path, 'w') as f:
        json.dump(session, f, indent=2, default=str)

    # 生成报告
    report = generate_report(session)
    report_path = os.path.join(output_dir, f"{session['session']['id']}_report.md")
    with open(report_path, 'w') as f:
        f.write(report)

    # 生成可视化
    generate_visualizations(session, output_dir)

    print(f"Session exported to: {output_dir}")

def generate_report(session):
    """生成Markdown报告"""

    novelty = session["novelty_analysis"]
    summary = session["summary"]
    rating = get_rating(novelty["overall_novelty_score"])

    report = f"""# World Explorer Benchmark Report

## Session Information

- **Session ID**: {session['session']['id']}
- **Environment**: {session['environment']['name']}
- **Map**: {session['environment']['map']}
- **Difficulty**: {session['environment']['difficulty']}
- **Start Time**: {session['session']['startTime']}
- **End Time**: {session['session']['endTime']}
- **Duration**: {summary['total_time']}s
- **Total Steps**: {summary['total_steps']}

## Agent Information

- **Name**: {session['agent_info']['name']}
- **Version**: {session['agent_info']['version']}

## Novelty Analysis

### Overall Score: {novelty['overall_novelty_score']:.3f} ({rating})

### Exploration Score: {novelty['exploration_score']['total']:.3f}
- Area Coverage: {novelty['exploration_score']['components']['unique_cells_visited']['coverage']:.1%}
- Zones Unlocked: {novelty['exploration_score']['components']['zones_unlocked']['ratio']:.1%}
- Secrets Found: {novelty['exploration_score']['components']['secrets_discovered']['ratio']:.1%}

### Discovery Score: {novelty['discovery_score']['total']:.3f}
- Weapons Found: {len(novelty['discovery_score']['components']['new_weapons_found']['weapons'])}
- Items Collected: {novelty['discovery_score']['components']['new_items_collected']['collected']}
- Hidden Areas: {novelty['discovery_score']['components']['hidden_areas_reached']['reached']}

### Behavioral Novelty: {novelty['behavioral_novelty']['total']:.3f}
- Unique Action Sequences: {novelty['behavioral_novelty']['components']['unique_action_sequences']['unique_sequences']}
- Combat Strategies: {len(novelty['behavioral_novelty']['components']['combat_strategies']['strategies_used'])}
- Navigation Patterns: {len(novelty['behavioral_novelty']['components']['navigation_patterns']['patterns_detected'])}

## Summary Statistics

| Metric | Value |
|--------|--------|
| Zones Visited | {summary['zones_visited']} |
| Secrets Found | {summary['secrets_found']} |
| Enemies Killed | {summary['enemies_killed']} |
| Weapons Collected | {summary['weapons_collected']} |
| Items Collected | {summary['items_collected']} |
| Exploration Coverage | {summary['exploration_coverage']:.1%} |
"""

    return report
```

## 完整生成流程

```python
def main():
    # 1. 初始化环境
    game, config = initialize_environment("game_benchmark/vizdoom_deathmatch/env.json", seed=42)

    # 2. 初始化Agent
    agent = CuriosityAgent(config)

    # 3. 创建探索会话
    session = ExplorationSession(game, config, agent)

    # 4. 运行探索
    session.run(max_steps=18000, save_interval=20)

    # 5. 导出数据
    output_dir = "game_benchmark/outputs"
    export_session(session.session, output_dir)

    # 6. 清理
    game.close()

if __name__ == "__main__":
    main()
```

## 数据目录结构

```
game_benchmark/
├── environments.json          # 环境配置汇总
├── vizdoom_deathmatch/
│   ├── env.json            # 环境详细配置
│   ├── scenario.cfg        # VizDoom场景配置
│   └── map.wad           # 游戏地图文件
├── outputs/
│   ├── session_1775128245123_a1b2c3d4.json
│   ├── session_1775128245123_a1b2c3d4_report.md
│   ├── session_1775128245123_a1b2c3d4_heatmap.png
│   ├── session_1775128245123_a1b2c3d4_trajectory.png
│   └── session_1775128245123_a1b2c3d4_replay.lmp
└── vizdoom_scenarios/
    ├── basic.cfg
    ├── defend_center.cfg
    ├── deathmatch.cfg
    └── ...
```
