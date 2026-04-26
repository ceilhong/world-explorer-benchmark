"""
VizDoom World Explorer Benchmark v2 — Binary Novelty Labels

核心改动（相对 v1）：
- 去掉复杂的加权评分体系和 Forward Dynamics Model
- 每步输出一个二元标签：novel / not_novel
- 触发条件（满足任意一条即为 novel）：
    1. 进入新区域（位置落入未访问过的网格格子）
    2. 拾取物品（item_count 增加）
    3. 发现密道（secret_count 增加）
    4. 击杀敌人（kill_count 增加）
    5. 获得新武器（selected_weapon 变为之前没见过的 ID）
- 输出 JSON 更轻量，适合大规模采集和作为训练/评估数据集
"""

import os
import sys
import json
import time
import argparse
import importlib.util
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# VizDoom
# ---------------------------------------------------------------------------
try:
    import vizdoom as vzd
    DOOM_AVAILABLE = True
except ImportError:
    DOOM_AVAILABLE = False
    print("Error: vizdoom not installed. Run: pip install vizdoom")
    sys.exit(1)

# 自动检测场景目录
VIZDOOM_SCENARIOS_DIR = None
_vd_path = os.path.dirname(importlib.util.find_spec("vizdoom").origin)
_candidate = os.path.join(_vd_path, "scenarios")
if os.path.isdir(_candidate):
    VIZDOOM_SCENARIOS_DIR = _candidate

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

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class State:
    """一帧游戏状态"""
    position: Dict[str, float]  # {x, y, z}
    angle: float
    health: float
    armor: float
    weapon: int
    weapon_ammo: int
    kill_count: int
    item_count: int
    secret_count: int
    damage_count: int

    def to_dict(self) -> Dict:
        return {
            "position": self.position,
            "angle": round(self.angle, 2),
            "health": self.health,
            "armor": self.armor,
            "weapon": self.weapon,
            "weapon_ammo": self.weapon_ammo,
            "kill_count": self.kill_count,
            "item_count": self.item_count,
            "secret_count": self.secret_count,
            "damage_count": self.damage_count,
        }


# ---------------------------------------------------------------------------
# 环境封装
# ---------------------------------------------------------------------------

STANDARD_BUTTONS = [
    vzd.Button.MOVE_FORWARD,
    vzd.Button.MOVE_BACKWARD,
    vzd.Button.MOVE_LEFT,
    vzd.Button.MOVE_RIGHT,
    vzd.Button.TURN_LEFT,
    vzd.Button.TURN_RIGHT,
    vzd.Button.ATTACK,
]

STANDARD_VARIABLES = [
    vzd.GameVariable.POSITION_X,
    vzd.GameVariable.POSITION_Y,
    vzd.GameVariable.POSITION_Z,
    vzd.GameVariable.ANGLE,
    vzd.GameVariable.HEALTH,
    vzd.GameVariable.ARMOR,
    vzd.GameVariable.SELECTED_WEAPON,
    vzd.GameVariable.SELECTED_WEAPON_AMMO,
    vzd.GameVariable.KILLCOUNT,
    vzd.GameVariable.ITEMCOUNT,
    vzd.GameVariable.SECRETCOUNT,
    vzd.GameVariable.DAMAGECOUNT,
]


class DoomEnv:
    """轻量级 VizDoom 环境封装"""

    def __init__(self, scenario: str = "defend_the_center",
                 config_path: Optional[str] = None,
                 window: bool = False,
                 timeout: int = 2100,
                 seed: Optional[int] = None):

        if config_path and os.path.exists(config_path):
            cfg = config_path
        elif scenario in BUILTIN_SCENARIOS and VIZDOOM_SCENARIOS_DIR:
            cfg = os.path.join(VIZDOOM_SCENARIOS_DIR, BUILTIN_SCENARIOS[scenario]["cfg"])
        else:
            raise FileNotFoundError(f"Unknown scenario '{scenario}'")

        self.scenario = scenario
        self.game = vzd.DoomGame()
        self.game.load_config(cfg)

        for btn in STANDARD_BUTTONS:
            self.game.add_available_button(btn)
        for var in STANDARD_VARIABLES:
            self.game.add_available_game_variable(var)

        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_window_visible(window)
        self.game.set_episode_timeout(timeout)
        self.game.set_mode(vzd.Mode.PLAYER)
        if seed is not None:
            self.game.set_seed(seed)

        self.game.init()
        self.action_dim = len(STANDARD_BUTTONS)
        self.buttons = [b.name for b in self.game.get_available_buttons()]

    def reset(self) -> State:
        self.game.new_episode()
        return self._read_state()

    def step(self, action: List[int]) -> Tuple[float, bool, State]:
        reward = self.game.make_action(action)
        done = self.game.is_episode_finished()
        state = self._read_state() if not done else self._dead_state()
        return float(reward), done, state

    def _read_state(self) -> State:
        g = self.game
        return State(
            position={
                "x": float(g.get_game_variable(vzd.GameVariable.POSITION_X)),
                "y": float(g.get_game_variable(vzd.GameVariable.POSITION_Y)),
                "z": float(g.get_game_variable(vzd.GameVariable.POSITION_Z)),
            },
            angle=float(g.get_game_variable(vzd.GameVariable.ANGLE)),
            health=float(g.get_game_variable(vzd.GameVariable.HEALTH)),
            armor=float(g.get_game_variable(vzd.GameVariable.ARMOR)),
            weapon=int(g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON)),
            weapon_ammo=int(g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO)),
            kill_count=int(g.get_game_variable(vzd.GameVariable.KILLCOUNT)),
            item_count=int(g.get_game_variable(vzd.GameVariable.ITEMCOUNT)),
            secret_count=int(g.get_game_variable(vzd.GameVariable.SECRETCOUNT)),
            damage_count=int(g.get_game_variable(vzd.GameVariable.DAMAGECOUNT)),
        )

    @staticmethod
    def _dead_state() -> State:
        return State(
            position={"x": 0, "y": 0, "z": 0}, angle=0,
            health=0, armor=0, weapon=0, weapon_ammo=0,
            kill_count=0, item_count=0, secret_count=0, damage_count=0,
        )

    def close(self):
        self.game.close()


# ---------------------------------------------------------------------------
# 新颖性追踪器（二元标签版）
# ---------------------------------------------------------------------------

GRID_CELL_SIZE = 32  # 位置离散化格子大小（单位: doom unit）


class NoveltyTracker:
    """
    每步判断是否 novel，触发条件：
      1. new_area    — 位置落入未访问过的网格格子
      2. item_picked — item_count 增加
      3. secret_found — secret_count 增加
      4. enemy_killed — kill_count 增加
      5. new_weapon  — 切换到之前没见过的武器 ID
    """

    def __init__(self):
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.seen_weapons: Set[int] = set()
        # 上一步的累计值
        self.prev_kill = 0
        self.prev_item = 0
        self.prev_secret = 0

    def init(self, state: State):
        """用初始状态初始化"""
        cell = self._to_cell(state)
        self.visited_cells.add(cell)
        self.seen_weapons.add(state.weapon)
        self.prev_kill = state.kill_count
        self.prev_item = state.item_count
        self.prev_secret = state.secret_count

    def check(self, state: State) -> Tuple[bool, List[str]]:
        """
        检测当前帧是否 novel。

        Returns:
            (is_novel, reasons)  reasons 为触发的条件列表
        """
        reasons = []

        # 1) 新区域
        cell = self._to_cell(state)
        if cell not in self.visited_cells:
            self.visited_cells.add(cell)
            reasons.append("new_area")

        # 2) 新武器
        if state.weapon not in self.seen_weapons:
            self.seen_weapons.add(state.weapon)
            reasons.append("new_weapon")

        # 3) 物品拾取
        if state.item_count > self.prev_item:
            reasons.append("item_picked")
        self.prev_item = state.item_count

        # 4) 密道发现
        if state.secret_count > self.prev_secret:
            reasons.append("secret_found")
        self.prev_secret = state.secret_count

        # 5) 击杀敌人
        if state.kill_count > self.prev_kill:
            reasons.append("enemy_killed")
        self.prev_kill = state.kill_count

        return (len(reasons) > 0, reasons)

    @staticmethod
    def _to_cell(state: State) -> Tuple[int, int]:
        return (
            int(state.position["x"]) // GRID_CELL_SIZE,
            int(state.position["y"]) // GRID_CELL_SIZE,
        )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class RandomAgent:
    """随机 Agent：每步随机按 1~2 个按钮"""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def decide(self, state: State) -> List[int]:
        action = [0] * self.action_dim
        n = np.random.randint(1, 3)
        for i in np.random.choice(self.action_dim, n, replace=False):
            action[i] = 1
        return action

    def info(self) -> Dict:
        return {"name": "RandomAgent", "type": "random"}


class ForwardOnlyAgent:
    """只往前走，偶尔转弯"""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def decide(self, state: State) -> List[int]:
        action = [0] * self.action_dim
        action[0] = 1  # MOVE_FORWARD
        if np.random.random() < 0.15:
            action[4 if np.random.random() < 0.5 else 5] = 1
        return action

    def info(self) -> Dict:
        return {"name": "ForwardOnlyAgent", "type": "scripted"}


# ---------------------------------------------------------------------------
# 会话运行器
# ---------------------------------------------------------------------------

def run_session(env: DoomEnv, agent, max_steps: int = 2100,
                verbose: bool = True) -> Dict:
    """
    运行一局游戏，返回带二元新颖性标签的完整数据。
    """
    session_id = f"v2_{int(time.time()*1000)}_{os.urandom(4).hex()}"
    tracker = NoveltyTracker()

    # 重置
    state = env.reset()
    tracker.init(state)

    steps_data = []
    t0 = time.time()

    for step in range(max_steps):
        # Agent 决策
        action = agent.decide(state)
        if isinstance(action, np.ndarray):
            action = action.tolist()
        action = [int(a) for a in action]

        # 执行
        reward, done, next_state = env.step(action)

        if done:
            # 记录最终步（标记为 not_novel，状态可能无效）
            steps_data.append({
                "step": step,
                "action": action,
                "reward": reward,
                "done": True,
                "novel": False,
                "reasons": [],
                "state": state.to_dict(),
            })
            break

        # 新颖性判定
        is_novel, reasons = tracker.check(next_state)

        steps_data.append({
            "step": step,
            "action": action,
            "reward": reward,
            "done": False,
            "novel": is_novel,
            "reasons": reasons,
            "state": next_state.to_dict(),
        })

        state = next_state

        if verbose and step > 0 and step % 500 == 0:
            novel_so_far = sum(1 for s in steps_data if s["novel"])
            print(f"  step {step}/{max_steps} | "
                  f"novel: {novel_so_far}/{len(steps_data)} "
                  f"({novel_so_far/len(steps_data)*100:.1f}%) | "
                  f"cells: {len(tracker.visited_cells)}")

    duration = time.time() - t0
    total = len(steps_data)
    novel_count = sum(1 for s in steps_data if s["novel"])

    # 统计各 reason 出现次数
    reason_counts: Dict[str, int] = {}
    for s in steps_data:
        for r in s["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    result = {
        "version": "2.0",
        "session_id": session_id,
        "scenario": env.scenario,
        "agent": agent.info() if hasattr(agent, "info") else {},
        "config": {
            "max_steps": max_steps,
            "grid_cell_size": GRID_CELL_SIZE,
            "action_dim": env.action_dim,
            "buttons": env.buttons[:env.action_dim],
        },
        "summary": {
            "total_steps": total,
            "duration_sec": round(duration, 3),
            "fps": round(total / duration, 1) if duration > 0 else 0,
            "novel_steps": novel_count,
            "not_novel_steps": total - novel_count,
            "novelty_rate": round(novel_count / total, 4) if total > 0 else 0,
            "unique_cells": len(tracker.visited_cells),
            "weapons_seen": sorted(tracker.seen_weapons),
            "reason_counts": reason_counts,
        },
        "steps": steps_data,
    }

    if verbose:
        print()
        print("=" * 55)
        print(f"Session:  {session_id}")
        print(f"Scenario: {env.scenario}")
        print(f"Steps:    {total} | Duration: {duration:.2f}s | FPS: {total/duration:.0f}")
        print(f"Novel:    {novel_count}/{total} ({novel_count/total*100:.1f}%)")
        print(f"Reasons:  {reason_counts}")
        print(f"Cells:    {len(tracker.visited_cells)} | Weapons: {sorted(tracker.seen_weapons)}")
        print("=" * 55)

    return result


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------

def export(result: Dict, output_dir: str = "outputs_v2"):
    os.makedirs(output_dir, exist_ok=True)
    sid = result["session_id"]
    scenario = result["scenario"]
    fname = f"{sid}_{scenario}"

    # JSON
    json_path = os.path.join(output_dir, f"{fname}.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # 轻量 Markdown 报告
    report_path = os.path.join(output_dir, f"{fname}_report.md")
    s = result["summary"]
    rc = s["reason_counts"]
    lines = [
        f"# Benchmark v2 Report",
        f"",
        f"| Key | Value |",
        f"|-----|-------|",
        f"| Session | {sid} |",
        f"| Scenario | {scenario} |",
        f"| Agent | {result['agent'].get('name', '?')} |",
        f"| Steps | {s['total_steps']} |",
        f"| Duration | {s['duration_sec']}s |",
        f"| FPS | {s['fps']} |",
        f"| **Novel Steps** | **{s['novel_steps']}** |",
        f"| **Novelty Rate** | **{s['novelty_rate']*100:.1f}%** |",
        f"| Unique Cells | {s['unique_cells']} |",
        f"| Weapons Seen | {s['weapons_seen']} |",
        f"",
        f"## Novelty Reason Breakdown",
        f"",
        f"| Reason | Count |",
        f"|--------|-------|",
    ]
    for reason, count in sorted(rc.items(), key=lambda x: -x[1]):
        lines.append(f"| {reason} | {count} |")

    lines += [
        f"",
        f"---",
        f"*Generated {datetime.now().isoformat()} by benchmark_generator_v2*",
    ]
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved: {json_path}")
    print(f"Saved: {report_path}")
    return json_path, report_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="VizDoom Benchmark v2 — Binary Novelty")
    parser.add_argument("-s", "--scenario", default="defend_the_center",
                        choices=list(BUILTIN_SCENARIOS.keys()))
    parser.add_argument("-n", "--steps", type=int, default=2100)
    parser.add_argument("-e", "--episodes", type=int, default=1)
    parser.add_argument("-o", "--output", default="outputs_v2")
    parser.add_argument("--agent", default="random", choices=["random", "forward_only"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--grid-size", type=int, default=32,
                        help="Grid cell size for area novelty (doom units)")
    args = parser.parse_args()

    global GRID_CELL_SIZE
    GRID_CELL_SIZE = args.grid_size

    print(f"VizDoom Benchmark v2")
    print(f"Scenario: {args.scenario} | Steps: {args.steps} | Episodes: {args.episodes}")
    print()

    env = DoomEnv(
        scenario=args.scenario,
        window=args.window,
        timeout=args.steps,
        seed=args.seed,
    )

    agent_cls = RandomAgent if args.agent == "random" else ForwardOnlyAgent
    agent = agent_cls(env.action_dim)

    for ep in range(args.episodes):
        if args.episodes > 1:
            print(f"\n--- Episode {ep+1}/{args.episodes} ---")

        result = run_session(env, agent, max_steps=args.steps)
        export(result, args.output)

    env.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
