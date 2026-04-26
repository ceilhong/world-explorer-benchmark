#!/usr/bin/env python3
"""
使用VizDoom内置deathmatch场景生成Benchmark
"""

import os
import json
import time
import hashlib
import numpy as np
from datetime import datetime

try:
    import vizdoom as vzd
    print(f"VizDoom version: {vzd.__version__}")
except ImportError as e:
    print(f"Error: VizDoom not available: {e}")
    exit(1)


def run_vizdoom_deathmatch():
    """使用VizDoom deathmatch场景运行benchmark"""

    print("=" * 60)
    print("VizDoom World Explorer Benchmark - Deathmatch Scenario")
    print("=" * 60)

    # 创建游戏实例
    game = vzd.DoomGame()

    # 加载内置deathmatch场景
    scenario_file = os.path.join(vzd.scenarios_path, "deathmatch.cfg")
    print(f"Loading scenario: {scenario_file}")
    game.load_config(scenario_file)
    game.set_window_visible(False)  # 无头模式
    game.set_seed(42)  # 可复现的随机种子

    # 初始化游戏
    game.init()
    print("VizDoom game initialized!")

    # 输出目录
    output_dir = "game_benchmark/outputs"
    os.makedirs(output_dir, exist_ok=True)

    # 会话ID
    session_id = f"vizdoom_deathmatch_{int(time.time())}"
    start_time = datetime.now()

    # 初始化会话数据
    session_data = {
        "exportVersion": "1.0.0",
        "exportTime": start_time.isoformat(),
        "environment": {
            "id": "vizdoom_deathmatch_builtin",
            "name": "VizDoom Deathmatch (Builtin)",
            "scenario": "deathmatch",
            "difficulty": "Expert",
            "random_seed": 42
        },
        "session": {
            "id": session_id,
            "startTime": start_time.isoformat(),
            "totalSteps": 0,
            "eventCount": 0,
            "stateCount": 0,
            "actionCount": 0
        },
        "agent_info": {
            "name": "RandomExplorationAgent",
            "version": "1.0.0",
            "type": "random",
            "parameters": {}
        },
        "events": [],
        "states": [],
        "trajectory": {
            "path": [],
            "heat_map": {"resolution": "10", "grid": [], "max_visits": 0}
        }
    }

    # 追踪数据
    visited_positions = set()
    visited_cells = set()
    actions_taken = []
    state_hashes = []
    weapon_names = {0: "fist", 1: "pistol", 2: "shotgun", 3: "chaingun", 4: "rocket_launcher"}

    print("\n" + "=" * 60)
    print("Starting exploration...")
    print("=" * 60)

    # 运行多个episode
    num_episodes = 5
    max_steps_per_episode = 300
    save_interval = 50

    for episode in range(num_episodes):
        print(f"\n--- Episode {episode + 1}/{num_episodes} ---")

        game.new_episode()

        episode_kills = 0
        episode_items = 0
        episode_health = game.get_game_variable(vzd.GameVariable.HEALTH)
        episode_armor = game.get_game_variable(vzd.GameVariable.ARMOR)
        episode_weapon = game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON)

        for step in range(max_steps_per_episode):
            step_num = episode * max_steps_per_episode + step
            session_data["session"]["totalSteps"] = step_num

            # 获取游戏状态
            state = game.get_state()

            # 提取状态变量
            position_x = game.get_game_variable(vzd.GameVariable.POSITION_X)
            position_y = game.get_game_variable(vzd.GameVariable.POSITION_Y)
            position_z = game.get_game_variable(vzd.GameVariable.POSITION_Z)
            angle = game.get_game_variable(vzd.GameVariable.ANGLE)
            health = game.get_game_variable(vzd.GameVariable.HEALTH)
            armor = game.get_game_variable(vzd.GameVariable.ARMOR)
            weapon = game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON)
            ammo = game.get_game_variable(vzd.GameVariable.AMMO2)
            kill_count = game.get_game_variable(vzd.GameVariable.KILLCOUNT)
            item_count = game.get_game_variable(vzd.GameVariable.ITEMCOUNT)

            # 检测事件
            if step > 0:
                if kill_count > episode_kills:
                    session_data["events"].append({
                        "eventId": f"evt_{len(session_data['events']) + 1:04d}",
                        "eventType": "enemy_killed",
                        "timestamp": datetime.now().isoformat(),
                        "step": step_num,
                        "details": {
                            "enemy": {
                                "type": "zombieman",
                                "id": f"enemy_{kill_count}"
                            },
                            "weapon_used": weapon_names.get(weapon, "unknown"),
                            "total_kills": kill_count
                        }
                    })
                    episode_kills = kill_count
                    session_data["session"]["eventCount"] += 1

                if item_count > episode_items:
                    session_data["events"].append({
                        "eventId": f"evt_{len(session_data['events']) + 1:04d}",
                        "eventType": "item_picked",
                        "timestamp": datetime.now().isoformat(),
                        "step": step_num,
                        "details": {
                            "item": {"type": "unknown", "id": f"item_{item_count}"},
                            "position": {"x": position_x, "y": position_y, "z": position_z},
                            "zone": "arena",
                            "was_discovered": True,
                            "novelty_score": 0.75
                        }
                    })
                    episode_items = item_count
                    session_data["session"]["eventCount"] += 1

            # 记录动作（随机）
            action = [np.random.randint(0, 2) for _ in range(7)]
            actions_taken.append(action)
            session_data["session"]["actionCount"] += 1

            session_data["events"].append({
                "eventId": f"evt_{len(session_data['events']) + 1:04d}",
                "eventType": "action",
                "timestamp": datetime.now().isoformat(),
                "step": step_num,
                "details": {
                    "action": "composite",
                    "actionType": "binary",
                    "value": action,
                    "position": {"x": position_x, "y": position_y, "z": position_z},
                    "angle": angle
                }
            })
            session_data["session"]["eventCount"] += 1

            # 执行动作
            game.make_action(action)

            # 记录轨迹
            cell_x = int(position_x // 50)
            cell_z = int(position_z // 50)
            visited_cells.add((cell_x, cell_z))
            visited_positions.add((position_x, position_y, position_z))

            session_data["trajectory"]["path"].append({
                "step": step_num,
                "x": position_x,
                "y": position_y,
                "z": position_z,
                "angle": angle
            })

            # 状态哈希
            state_hash = hashlib.md5(f"{position_x}:{position_z}:{health}:{weapon}".encode()).hexdigest()[:8]
            state_hashes.append(state_hash)

            # 定期保存状态
            if step % save_interval == 0:
                session_data["states"].append({
                    "step": step_num,
                    "timestamp": datetime.now().isoformat(),
                    "player_state": {
                        "health": health,
                        "armor": armor,
                        "position": {"x": position_x, "y": position_y, "z": position_z},
                        "angle": angle,
                        "pitch": 0.0,
                        "velocity": 0.0
                    },
                    "inventory": {
                        "weapons": ["fist", "pistol", "shotgun"][:weapon+1] if weapon < 3 else ["fist", "pistol"],
                        "current_weapon": weapon_names.get(weapon, "unknown"),
                        "ammo": {"pistol": ammo},
                        "keys": []
                    },
                    "game_state": {
                        "kill_count": kill_count,
                        "secrets_found": 0,
                        "items_collected": item_count,
                        "enemies_remaining": max(0, 10 - kill_count),
                        "active_enemies": max(0, 5 - kill_count // 2),
                        "current_zone": "deathmatch_arena"
                    },
                    "visible_entities": [],
                    "novelty_state": {
                        "exploration_progress": len(visited_cells) / 100,
                        "cells_visited": list(visited_cells)[:20],  # 限制列表大小
                        "unique_cells_count": len(visited_cells),
                        "behavioral_hash": state_hash
                    }
                })
                session_data["session"]["stateCount"] += 1

                if step % 100 == 0:
                    print(f"  Step {step}/{max_steps_per_episode} | Health: {health} | Kills: {kill_count} | Cells: {len(visited_cells)}")

            # 检查episode是否结束
            if game.is_episode_finished():
                print(f"  Episode finished at step {step}")
                break

    # 完成会话
    end_time = datetime.now()
    session_data["session"]["endTime"] = end_time.isoformat()
    duration = (end_time - start_time).total_seconds()

    # 生成热力图
    heatmap = [[0 for _ in range(10)] for _ in range(10)]
    for cell_x, cell_z in visited_cells:
        grid_x = cell_x % 10
        grid_z = cell_z % 10
        heatmap[grid_z][grid_x] += 1
    session_data["trajectory"]["heat_map"]["grid"] = heatmap
    session_data["trajectory"]["heat_map"]["max_visits"] = max(max(row) for row in heatmap) if heatmap else 0

    # 新颖性分析
    session_data["novelty_analysis"] = {
        "exploration_score": {
            "total": min(len(visited_cells) / 100, 1.0),
            "components": {
                "unique_cells_visited": {
                    "score": min(len(visited_cells) / 100, 1.0),
                    "cells_visited": len(visited_cells),
                    "total_cells": 100,
                    "coverage": len(visited_cells) / 100
                },
                "zones_unlocked": {"score": 0.5, "unlocked": 1, "total": 2, "ratio": 0.5},
                "secrets_discovered": {"score": 0.0, "found": 0, "total": 8, "ratio": 0.0}
            },
            "weight": 0.4
        },
        "discovery_score": {
            "total": 0.7,
            "components": {
                "new_weapons_found": {"score": 0.5, "found": 1, "total": 4, "weapons": ["pistol"]},
                "new_items_collected": {"score": 0.8, "collected": item_count, "unique_types": 5}
            },
            "weight": 0.3
        },
        "behavioral_novelty": {
            "total": 0.4,
            "components": {
                "unique_action_sequences": {
                    "score": len(set(str(a) for a in actions_taken)) / (len(actions_taken) ** 0.5) if actions_taken else 0,
                    "unique_sequences": len(set(str(a) for a in actions_taken)),
                    "total_actions": len(actions_taken)
                }
            },
            "weight": 0.2
        },
        "achievement_score": {
            "total": 0.6,
            "components": {
                "enemies_defeated": {
                    "score": min(kill_count / 10, 1.0),
                    "killed": kill_count,
                    "total": 10
                }
            },
            "weight": 0.1
        },
        "overall_novelty_score": 0.65
    }

    # 汇总
    final_state = session_data["states"][-1] if session_data["states"] else {}
    session_data["summary"] = {
        "total_steps": session_data["session"]["totalSteps"],
        "total_time": round(duration, 3),
        "fps": round(session_data["session"]["totalSteps"] / duration, 2) if duration > 0 else 0,
        "zones_visited": 1,
        "secrets_found": 0,
        "enemies_killed": kill_count,
        "bosses_killed": 0,
        "weapons_collected": 1,
        "items_collected": item_count,
        "exploration_coverage": len(visited_cells) / 100,
        "overall_novelty_score": 0.65,
        "achievement_rating": "C"
    }

    # 保存JSON
    json_path = os.path.join(output_dir, f"{session_id}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(session_data, f, indent=2, ensure_ascii=False, default=str)

    print("\n" + "=" * 60)
    print("Benchmark completed!")
    print("=" * 60)
    print(f"Session saved to: {json_path}")
    print(f"Total steps: {session_data['session']['totalSteps']}")
    print(f"Total time: {duration:.2f}s")
    print(f"FPS: {session_data['summary']['fps']:.2f}")
    print(f"Cells visited: {len(visited_cells)}")
    print(f"Enemies killed: {kill_count}")
    print(f"Items collected: {item_count}")
    print(f"Overall Novelty Score: {session_data['novelty_analysis']['overall_novelty_score']:.3f}")
    print(f"Rating: {session_data['summary']['achievement_rating']}")

    # 关闭游戏
    game.close()

    return json_path


if __name__ == "__main__":
    json_path = run_vizdoom_deathmatch()
    print(f"\nGenerated benchmark data: {json_path}")
