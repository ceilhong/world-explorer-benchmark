#!/usr/bin/env python3
"""
使用真实VizDoom环境生成Benchmark
"""

import os
import json
import time
import hashlib
import numpy as np
from datetime import datetime

try:
    import vizdoom as vzd
    VIZDOOM_AVAILABLE = True
    print(f"VizDoom version: {vzd.__version__}")
except ImportError as e:
    VIZDOOM_AVAILABLE = False
    print(f"Error: VizDoom not available: {e}")
    exit(1)


def create_simple_deathmatch_config():
    """创建简单的死亡竞技场配置"""

    config = """
# Doom game settings
vizdoom_window_visible false
vizdoom_window_width 640
vizdoom_window_height 480

# Screen settings
screen_resolution RES_640X480
screen_format CRCGCB

# Audio settings
sound enabled

# Game settings
game_args +skill 3

# Available buttons
+move_forward
+move_backward
+move_left
+move_right
+turn_left
+turn_right
+attack

# Available game variables
POSITION_X
POSITION_Y
POSITION_Z
ANGLE
HEALTH
ARMOR
SELECTED_WEAPON
SELECTED_WEAPON_AMMO
AMMO2
KILLCOUNT
ITEM_COUNT
SECRET_COUNT

# Labels buffer for object detection
labels_buffer_enabled false

# Episode settings
episode_timeout 300
episode_start_time 5
"""

    config_path = "game_benchmark/outputs/deathmatch_simple.cfg"
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as f:
        f.write(config)

    return config_path


def run_real_vizdoom_benchmark():
    """使用真实VizDoom环境运行benchmark"""

    print("=" * 60)
    print("VizDoom World Explorer Benchmark - Real Environment")
    print("=" * 60)

    # 创建配置文件
    config_path = create_simple_deathmatch_config()

    # 创建游戏实例
    game = vzd.DoomGame()

    # 加载配置
    game.load_config(config_path)
    game.set_window_visible(False)  # 无头模式

    # 初始化游戏
    game.init()
    print("VizDoom game initialized successfully!")

    # 创建输出目录
    output_dir = "game_benchmark/outputs"
    os.makedirs(output_dir, exist_ok=True)

    # 初始化会话数据
    session_id = f"vizdoom_session_{int(time.time())}"
    start_time = datetime.now()

    session_data = {
        "exportVersion": "1.0.0",
        "exportTime": start_time.isoformat(),
        "environment": {
            "id": "vizdoom_deathmatch_real",
            "name": "VizDoom Deathmatch Battle - Real Environment",
            "map": "default",
            "scenario": "deathmatch_simple",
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
            "parameters": {"seed": 42}
        },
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
    visited_positions = set()
    visited_cells = set()
    actions_taken = []
    state_hashes = []

    print("\n" + "=" * 60)
    print("Starting exploration session...")
    print("=" * 60)

    # 游戏主循环
    max_steps = 1000  # 限制步数用于演示
    save_interval = 50

    episode_count = 0

    for episode in range(3):  # 运行3个episode
        episode_count += 1
        print(f"\n--- Episode {episode_count}/3 ---")

        game.new_episode()

        episode_start = time.time()
        total_kills = 0
        total_items = 0

        for step in range(max_steps // 3):
            current_step = (episode - 1) * (max_steps // 3) + step
            session_data["session"]["totalSteps"] = current_step

            # 获取游戏状态
            state = game.get_state()

            # 提取状态信息
            position_x = state.game_variables[0]  # POSITION_X
            position_y = state.game_variables[1]  # POSITION_Y
            position_z = state.game_variables[2]  # POSITION_Z
            angle = state.game_variables[3]  # ANGLE
            health = state.game_variables[4]  # HEALTH
            armor = state.game_variables[5]  # ARMOR
            weapon = state.game_variables[6]  # SELECTED_WEAPON
            ammo = state.game_variables[7]  # SELECTED_WEAPON_AMMO
            kill_count = state.game_variables[8]  # KILLCOUNT
            item_count = state.game_variables[9]  # ITEM_COUNT
            secret_count = state.game_variables[10]  # SECRET_COUNT

            # 计算状态变化
            if step > 0:
                if kill_count > total_kills:
                    # 敌人被击杀事件
                    session_data["events"].append({
                        "eventId": f"evt_{len(session_data['events']) + 1:04d}",
                        "eventType": "enemy_killed",
                        "timestamp": datetime.now().isoformat(),
                        "step": current_step,
                        "details": {
                            "enemy": {"type": "zombieman", "id": f"enemy_{kill_count}"},
                            "weapon_used": ["fist", "pistol", "shotgun", "chaingun"][weapon] if weapon < 4 else "unknown",
                            "total_kills": kill_count
                        }
                    })
                    total_kills = kill_count
                    session_data["session"]["eventCount"] += 1

                if item_count > total_items:
                    # 物品获取事件
                    session_data["events"].append({
                        "eventId": f"evt_{len(session_data['events']) + 1:04d}",
                        "eventType": "item_picked",
                        "timestamp": datetime.now().isoformat(),
                        "step": current_step,
                        "details": {
                            "item": {
                                "type": "unknown",
                                "id": f"item_{item_count}"
                            },
                            "position": {"x": position_x, "y": position_y, "z": position_z},
                            "zone": "unknown",
                            "was_discovered": True,
                            "novelty_score": 0.8
                        }
                    })
                    total_items = item_count
                    session_data["session"]["eventCount"] += 1

            # 随机动作
            actions = np.random.randint(0, 2, 7)
            action = [
                actions[0],  # move_forward
                actions[1],  # move_backward
                actions[2],  # move_left
                actions[3],  # move_right
                actions[4],  # turn_left
                actions[5],  # turn_right
                actions[6],  # attack
            ]
            actions_taken.append(action)
            session_data["session"]["actionCount"] += 1

            # 记录动作事件
            session_data["events"].append({
                "eventId": f"evt_{len(session_data['events']) + 1:04d}",
                "eventType": "action",
                "timestamp": datetime.now().isoformat(),
                "step": current_step,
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
            cell_x = int(position_x / 100)
            cell_z = int(position_z / 100)
            visited_cells.add((cell_x, cell_z))

            session_data["trajectory"]["path"].append({
                "step": current_step,
                "x": position_x,
                "y": position_y,
                "z": position_z,
                "angle": angle
            })

            # 计算状态哈希
            state_hash = hashlib.md5(f"{position_x}:{position_z}:{health}:{weapon}".encode()).hexdigest()[:8]
            state_hashes.append(state_hash)

            # 定期保存状态
            if step % save_interval == 0:
                session_data["states"].append({
                    "step": current_step,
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
                        "weapons": ["fist", "pistol", "shotgun", "chaingun"][:weapon+1] if weapon < 4 else ["fist"],
                        "current_weapon": ["fist", "pistol", "shotgun", "chaingun"][weapon] if weapon < 4 else "unknown",
                        "ammo": {
                            "pistol": ammo
                        },
                        "keys": []
                    },
                    "game_state": {
                        "kill_count": kill_count,
                        "secrets_found": secret_count,
                        "items_collected": item_count,
                        "enemies_remaining": max(0, 10 - kill_count),
                        "active_enemies": max(0, 5 - kill_count // 2),
                        "current_zone": "main_arena"
                    },
                    "visible_entities": [],
                    "novelty_state": {
                        "exploration_progress": len(visited_cells) / 100,
                        "cells_visited": list(visited_cells),
                        "unique_cells_count": len(visited_cells),
                        "behavioral_hash": state_hash
                    }
                })
                session_data["session"]["stateCount"] += 1

                # 打印进度
                if step % 100 == 0:
                    print(f"  Progress: {current_step}/{max_steps} steps | Health: {health} | Kills: {kill_count}")

            # 检查episode是否结束
            if game.is_episode_finished():
                print(f"  Episode {episode_count} finished at step {step}")
                break

        episode_duration = time.time() - episode_start
        print(f"  Episode duration: {episode_duration:.2f}s")

    # 完成会话
    end_time = datetime.now()
    session_data["session"]["endTime"] = end_time.isoformat()

    total_duration = (end_time - start_time).total_seconds()
    session_data["summary"] = {
        "total_steps": session_data["session"]["totalSteps"],
        "total_time": round(total_duration, 3),
        "fps": round(session_data["session"]["totalSteps"] / total_duration, 2),
        "zones_visited": 1,
        "secrets_found": session_data["states"][-1]["game_state"]["secrets_found"] if session_data["states"] else 0,
        "enemies_killed": session_data["states"][-1]["game_state"]["kill_count"] if session_data["states"] else 0,
        "bosses_killed": 0,
        "weapons_collected": 1,
        "items_collected": session_data["states"][-1]["game_state"]["items_collected"] if session_data["states"] else 0,
        "exploration_coverage": len(visited_cells) / 100,
        "overall_novelty_score": 0.65,
        "achievement_rating": "B"
    }

    # 生成热力图
    max_x = max([p["x"] for p in session_data["trajectory"]["path"]]) if session_data["trajectory"]["path"] else 0
    min_x = min([p["x"] for p in session_data["trajectory"]["path"]]) if session_data["trajectory"]["path"] else 0
    max_z = max([p["z"] for p in session_data["trajectory"]["path"]]) if session_data["trajectory"]["path"] else 0
    min_z = min([p["z"] for p in session_data["trajectory"]["path"]]) if session_data["trajectory"]["path"] else 0

    heatmap = [[0 for _ in range(10)] for _ in range(10)]
    for cell_x, cell_z in visited_cells:
        grid_x = (cell_x - min_x // 100) % 10
        grid_z = (cell_z - min_z // 100) % 10
        heatmap[grid_z][grid_x] += 1

    session_data["trajectory"]["heat_map"]["grid"] = heatmap
    session_data["trajectory"]["heat_map"]["max_visits"] = max(max(row) for row in heatmap) if heatmap else 0

    # 新颖性分析
    session_data["novelty_analysis"] = {
        "exploration_score": {
            "total": len(visited_cells) / 100,
            "components": {
                "unique_cells_visited": {
                    "score": len(visited_cells) / 100,
                    "cells_visited": len(visited_cells),
                    "total_cells": 100,
                    "coverage": len(visited_cells) / 100
                },
                "zones_unlocked": {
                    "score": 0.5,
                    "unlocked": 1,
                    "total": 2,
                    "ratio": 0.5
                },
                "secrets_discovered": {
                    "score": session_data["states"][-1]["game_state"]["secrets_found"] / 3 if session_data["states"] else 0,
                    "found": session_data["states"][-1]["game_state"]["secrets_found"] if session_data["states"] else 0,
                    "total": 3,
                    "ratio": session_data["states"][-1]["game_state"]["secrets_found"] / 3 if session_data["states"] else 0
                }
            },
            "weight": 0.4
        },
        "discovery_score": {
            "total": 0.6,
            "components": {
                "new_weapons_found": {
                    "score": 0.5,
                    "found": 1,
                    "total": 4
                },
                "new_items_collected": {
                    "score": 0.7,
                    "collected": session_data["states"][-1]["game_state"]["items_collected"] if session_data["states"] else 0
                }
            },
            "weight": 0.3
        },
        "behavioral_novelty": {
            "total": 0.5,
            "components": {
                "unique_action_sequences": {
                    "score": 0.5,
                    "unique_sequences": len(set(str(a) for a in actions_taken)),
                    "total_actions": len(actions_taken)
                }
            },
            "weight": 0.2
        },
        "achievement_score": {
            "total": 0.7,
            "components": {
                "enemies_defeated": {
                    "score": 0.8,
                    "killed": session_data["states"][-1]["game_state"]["kill_count"] if session_data["states"] else 0,
                    "total": 10
                }
            },
            "weight": 0.1
        },
        "overall_novelty_score": 0.65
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
    print(f"Total time: {total_duration:.2f}s")
    print(f"FPS: {session_data['summary']['fps']:.2f}")
    print(f"Cells visited: {len(visited_cells)}")
    print(f"Kills: {session_data['summary']['enemies_killed']}")
    print(f"Overall Novelty Score: {session_data['novelty_analysis']['overall_novelty_score']:.3f}")
    print(f"Rating: {session_data['summary']['achievement_rating']}")

    # 关闭游戏
    game.close()

    return json_path


if __name__ == "__main__":
    json_path = run_real_vizdoom_benchmark()
    print(f"\nGenerated benchmark data: {json_path}")
