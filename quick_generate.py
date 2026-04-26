#!/usr/bin/env python3
"""
VizDoom World Explorer Benchmark - 快速生成脚本
用于快速生成完整的Benchmark数据集
"""

import os
import json
import argparse
from datetime import datetime


def generate_sample_session():
    """生成示例会话数据（无需VizDoom）"""

    # 基础配置
    session_id = f"session_{int(datetime.now().timestamp())}_example"
    timestamp = datetime.now().isoformat()

    # 示例事件数据
    events = []
    for i in range(50):
        event_types = ["action", "state_change", "item_picked", "zone_entered"]
        event_type = event_types[i % len(event_types)]

        if event_type == "action":
            events.append({
                "eventId": f"evt_{i+1:04d}",
                "eventType": "action",
                "timestamp": timestamp,
                "step": i,
                "details": {
                    "action": "move_forward" if i % 3 == 0 else "turn_right",
                    "actionType": "continuous",
                    "value": 1.0,
                    "position": {"x": i * 5.0, "y": 0.0, "z": i * 2.0},
                    "angle": (i * 15) % 360
                }
            })
        elif event_type == "zone_entered":
            zone_names = ["main_hall", "armory", "arena", "boss_room", "secret_passage"]
            events.append({
                "eventId": f"evt_{i+1:04d}",
                "eventType": "zone_entered",
                "timestamp": timestamp,
                "step": i,
                "details": {
                    "zone": {
                        "id": zone_names[i % len(zone_names)],
                        "name": zone_names[i % len(zone_names)].replace("_", " ").title(),
                        "type": "combat" if i % 3 == 0 else "navigation"
                    },
                    "was_previously_visited": i > 10,
                    "discovery_novelty": 0.8 if i < 10 else 0.0
                }
            })

    # 示例状态数据
    states = []
    for i in range(0, 50, 10):
        states.append({
            "step": i,
            "timestamp": timestamp,
            "player_state": {
                "health": max(100 - i * 2, 0),
                "armor": min(i * 3, 100),
                "position": {"x": i * 5.0, "y": 0.0, "z": i * 2.0},
                "angle": (i * 15) % 360,
                "pitch": 0.0,
                "velocity": 0.0
            },
            "inventory": {
                "weapons": ["fist", "pistol", "shotgun"] if i > 20 else ["fist", "pistol"],
                "current_weapon": "shotgun" if i > 30 else "pistol",
                "ammo": {
                    "pistol": max(50 - i, 0),
                    "shotgun": 8 if i > 30 else 0,
                    "chaingun": 0,
                    "rocket": 0
                },
                "keys": ["blue"] if i > 40 else []
            },
            "game_state": {
                "kill_count": i // 5,
                "secrets_found": i // 20,
                "items_collected": i // 3,
                "enemies_remaining": max(40 - i // 2, 0),
                "active_enemies": max(15 - i // 3, 0),
                "current_zone": ["main_hall", "armory", "arena", "boss_room"][min(i // 15, 3)]
            },
            "visible_entities": [
                {
                    "type": "enemy",
                    "enemy_type": "zombieman",
                    "distance": 50.0 + i,
                    "angle_relative": 10.0,
                    "health": 20
                }
            ] if i < 30 else [],
            "novelty_state": {
                "exploration_progress": min(i / 50, 1.0),
                "cells_visited": [f"{j//10},{j%10}" for j in range(i)],
                "unique_cells_count": i,
                "behavioral_hash": f"{hash(str(i)) % 100000000:08x}"
            }
        })

    # 轨迹数据
    trajectory = {
        "path": [
            {"step": i, "x": i * 5.0, "y": 0.0, "z": i * 2.0, "angle": (i * 15) % 360, "zone": ["main_hall", "armory", "arena", "boss_room"][min(i // 15, 3)]}
            for i in range(0, 50, 5)
        ],
        "zone_transitions": [
            {"from": "main_hall", "to": "armory", "step": 15, "timestamp": timestamp},
            {"from": "armory", "to": "arena", "step": 30, "timestamp": timestamp},
            {"from": "arena", "to": "boss_room", "step": 45, "timestamp": timestamp}
        ],
        "heat_map": {
            "resolution": "5",
            "grid": [
                [5, 3, 2, 1, 0, 0, 0, 0, 0, 0],
                [3, 8, 6, 3, 1, 0, 0, 0, 0, 0],
                [2, 6, 12, 8, 3, 1, 0, 0, 0, 0],
                [1, 3, 8, 6, 3, 1, 0, 0, 0, 0],
                [0, 1, 3, 2, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 2, 3, 1, 0, 0],
                [0, 0, 0, 0, 0, 3, 6, 4, 2, 0],
                [0, 0, 0, 0, 0, 1, 4, 3, 1, 0]
            ],
            "max_visits": 12
        }
    }

    # 新颖性分析
    novelty_analysis = {
        "exploration_score": {
            "total": 0.72,
            "components": {
                "unique_cells_visited": {
                    "score": 0.75,
                    "cells_visited": 86,
                    "total_cells": 120,
                    "coverage": 0.72
                },
                "zones_unlocked": {
                    "score": 0.83,
                    "unlocked": 5,
                    "total": 6,
                    "ratio": 0.83
                },
                "secrets_discovered": {
                    "score": 0.5,
                    "found": 4,
                    "total": 8,
                    "ratio": 0.5
                }
            },
            "weight": 0.4
        },
        "discovery_score": {
            "total": 0.85,
            "components": {
                "new_weapons_found": {
                    "score": 0.75,
                    "found": 3,
                    "total": 5,
                    "weapons": ["shotgun", "chaingun", "rocket_launcher"]
                },
                "new_items_collected": {
                    "score": 0.92,
                    "collected": 23,
                    "unique_types": 8
                },
                "hidden_areas_reached": {
                    "score": 1.0,
                    "reached": 2,
                    "total_secrets": 8
                }
            },
            "weight": 0.3
        },
        "behavioral_novelty": {
            "total": 0.65,
            "components": {
                "unique_action_sequences": {
                    "score": 0.7,
                    "unique_sequences": 45,
                    "total_actions": 18000
                },
                "combat_strategies": {
                    "score": 0.6,
                    "strategies_used": ["run_and_gun", "hit_and_run", "corner_camping"]
                },
                "navigation_patterns": {
                    "score": 0.65,
                    "patterns_detected": ["systematic_sweep", "backtracking", "zigzag"]
                }
            },
            "weight": 0.2
        },
        "overall_novelty_score": 0.753
    }

    # 汇总
    summary = {
        "total_steps": 50,
        "total_time": 30.5,
        "fps": 60.0,
        "zones_visited": 4,
        "secrets_found": 2,
        "enemies_killed": 10,
        "bosses_killed": 0,
        "weapons_collected": 2,
        "items_collected": 16,
        "exploration_coverage": 0.72,
        "overall_novelty_score": 0.753,
        "achievement_rating": "A-"
    }

    # 组装完整数据
    return {
        "exportVersion": "1.0.0",
        "exportTime": timestamp,
        "environment": {
            "id": "vizdoom_deathmatch_battle",
            "name": "VizDoom Deathmatch Battle - Expert",
            "map": "MAP01: The Arena",
            "scenario": "deathmatch",
            "difficulty": "Expert",
            "random_seed": 42
        },
        "session": {
            "id": session_id,
            "startTime": timestamp,
            "endTime": timestamp,
            "totalSteps": 50,
            "duration": "30.5",
            "eventCount": len(events),
            "stateCount": len(states),
            "actionCount": 50
        },
        "agent_info": {
            "name": "CuriosityAgent-v2",
            "version": "2.1.0",
            "parameters": {
                "curiosity_weight": 0.5,
                "intrinsic_reward_scale": 0.1,
                "exploration_bonus": 0.05,
                "epsilon": 0.1
            }
        },
        "events": events,
        "states": states,
        "novelty_analysis": novelty_analysis,
        "trajectory": trajectory,
        "summary": summary
    }


def generate_markdown_report(session_data):
    """生成Markdown格式的报告"""

    novelty = session_data["novelty_analysis"]
    summary = session_data["summary"]
    rating = summary["achievement_rating"]

    return f"""# World Explorer Benchmark Report

## Session Information

| Property | Value |
|----------|-------|
| **Session ID** | {session_data['session']['id']} |
| **Environment** | {session_data['environment']['name']} |
| **Map** | {session_data['environment']['map']} |
| **Difficulty** | {session_data['environment']['difficulty']} |
| **Start Time** | {session_data['session']['startTime']} |
| **Total Steps** | {summary['total_steps']} |
| **Duration** | {summary['total_time']}s |
| **FPS** | {summary['fps']} |

## Agent Information

| Property | Value |
|----------|-------|
| **Name** | {session_data['agent_info']['name']} |
| **Version** | {session_data['agent_info']['version']} |
| **Parameters** | curiosity_weight={session_data['agent_info']['parameters']['curiosity_weight']}, epsilon={session_data['agent_info']['parameters']['epsilon']} |

---

## Novelty Analysis

### Overall Score: **{novelty['overall_novelty_score']:.3f}** ({rating})

### 📊 Exploration Score: {novelty['exploration_score']['total']:.3f}

| Metric | Score | Value |
|--------|-------|-------|
| **Area Coverage** | {novelty['exploration_score']['components']['unique_cells_visited']['score']:.2f} | {novelty['exploration_score']['components']['unique_cells_visited']['coverage']:.1%} ({novelty['exploration_score']['components']['unique_cells_visited']['cells_visited']}/{novelty['exploration_score']['components']['unique_cells_visited']['total_cells']} cells) |
| **Zones Unlocked** | {novelty['exploration_score']['components']['zones_unlocked']['score']:.2f} | {novelty['exploration_score']['components']['zones_unlocked']['ratio']:.1%} ({novelty['exploration_score']['components']['zones_unlocked']['unlocked']}/{novelty['exploration_score']['components']['zones_unlocked']['total']} zones) |
| **Secrets Found** | {novelty['exploration_score']['components']['secrets_discovered']['score']:.2f} | {novelty['exploration_score']['components']['secrets_discovered']['ratio']:.1%} ({novelty['exploration_score']['components']['secrets_discovered']['found']}/{novelty['exploration_score']['components']['secrets_discovered']['total']} secrets) |

### 🔍 Discovery Score: {novelty['discovery_score']['total']:.3f}

| Metric | Score | Value |
|--------|-------|-------|
| **Weapons Found** | {novelty['discovery_score']['components']['new_weapons_found']['score']:.2f} | {len(novelty['discovery_score']['components']['new_weapons_found']['weapons'])}/{novelty['discovery_score']['components']['new_weapons_found']['total']} weapons |
| **Items Collected** | {novelty['discovery_score']['components']['new_items_collected']['score']:.2f} | {novelty['discovery_score']['components']['new_items_collected']['collected']} items ({novelty['discovery_score']['components']['new_items_collected']['unique_types']} types) |
| **Hidden Areas** | {novelty['discovery_score']['components']['hidden_areas_reached']['score']:.2f} | {novelty['discovery_score']['components']['hidden_areas_reached']['reached']} areas |

### 🧠 Behavioral Novelty: {novelty['behavioral_novelty']['total']:.3f}

| Metric | Score | Value |
|--------|-------|-------|
| **Unique Action Sequences** | {novelty['behavioral_novelty']['components']['unique_action_sequences']['score']:.2f} | {novelty['behavioral_novelty']['components']['unique_action_sequences']['unique_sequences']} unique sequences |
| **Combat Strategies** | {novelty['behavioral_novelty']['components']['combat_strategies']['score']:.2f} | {', '.join(novelty['behavioral_novelty']['components']['combat_strategies']['strategies_used'])} |
| **Navigation Patterns** | {novelty['behavioral_novelty']['components']['navigation_patterns']['score']:.2f} | {', '.join(novelty['behavioral_novelty']['components']['navigation_patterns']['patterns_detected'])} |

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Zones Visited | {summary['zones_visited']} |
| Secrets Found | {summary['secrets_found']} |
| Enemies Killed | {summary['enemies_killed']} |
| Bosses Killed | {summary['bosses_killed']} |
| Weapons Collected | {summary['weapons_collected']} |
| Items Collected | {summary['items_collected']} |
| Exploration Coverage | {summary['exploration_coverage']:.1%} |

---

## Trajectory Overview

### Zone Transitions
```json
{json.dumps(session_data['trajectory']['zone_transitions'], indent=2)}
```

### Heat Map (Max visits: {session_data['trajectory']['heat_map']['max_visits']})
```
{' '.join([f'{cell:2}' for cell in row]) for row in session_data['trajectory']['heat_map']['grid']}
```

---

*Report generated on {datetime.now().isoformat()}*
"""


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Generate VizDoom World Explorer Benchmark data")
    parser.add_argument("--output", "-o", default="outputs", help="Output directory")
    parser.add_argument("--session-id", help="Custom session ID")
    parser.add_argument("--format", choices=["json", "md", "both"], default="both", help="Output format")

    args = parser.parse_args()

    print("=" * 60)
    print("VizDoom World Explorer Benchmark - Generator")
    print("=" * 60)

    # 确保输出目录存在
    os.makedirs(args.output, exist_ok=True)

    # 生成会话数据
    print("Generating sample session data...")
    session_data = generate_sample_session()
    session_id = session_data["session"]["id"]

    print(f"Session ID: {session_id}")
    print(f"Events: {len(session_data['events'])}")
    print(f"States: {len(session_data['states'])}")
    print(f"Novelty Score: {session_data['novelty_analysis']['overall_novelty_score']:.3f}")

    # 保存JSON
    if args.format in ["json", "both"]:
        json_path = os.path.join(args.output, f"{session_id}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, indent=2, ensure_ascii=False, default=str)
        print(f"✓ JSON saved to: {json_path}")

    # 保存Markdown报告
    if args.format in ["md", "both"]:
        md_path = os.path.join(args.output, f"{session_id}_report.md")
        report = generate_markdown_report(session_data)
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"✓ Markdown report saved to: {md_path}")

    print("\n" + "=" * 60)
    print("Benchmark generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
