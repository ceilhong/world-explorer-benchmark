#!/usr/bin/env python3
"""
人类操控录制模式

用法：
    python humans_play.py --scenario defend_the_center --window --steps 2100

说明：
    1. 启动后 VizDoom 窗口弹出，用键盘操控
    2. 程序在后台自动记录所有游戏状态和行为数据
    3. 结束后自动计算新颖性评分并导出 benchmark 数据
    
键盘控制：
    W / Arrow Up    - 前进
    S / Arrow Down  - 后退
    A / Arrow Left  - 左移
    D / Arrow Right - 右移
    Left / Right    - 左转/右转
    Space           - 攻击
    ESC             - 提前结束录制
"""

import argparse
import time
import sys
import threading

from benchmark_generator import (
    DoomEnv, ExplorationSession, RandomAgent,
    export_result, BUILTIN_SCENARIOS,
)


class HumanAgent:
    """
    人类操控 Agent
    
    在独立线程中监听键盘事件，将按键映射为 VizDoom 动作。
    VizDoom 自身也可以接收键盘输入，这里通过一个简单的映射来
    同步人类的键盘操作和游戏动作。
    """

    # 键盘到动作按钮索引的映射
    # 0=MOVE_FORWARD, 1=MOVE_BACKWARD, 2=MOVE_LEFT, 3=MOVE_RIGHT,
    # 4=TURN_LEFT, 5=TURN_RIGHT, 6=ATTACK
    KEY_MAP = {
        "forward": 0,
        "backward": 1,
        "move_left": 2,
        "move_right": 3,
        "turn_left": 4,
        "turn_right": 5,
        "attack": 6,
    }

    def __init__(self, action_dim: int = 7):
        self.action_dim = action_dim
        self.current_action = [0] * action_dim
        self.running = True
        self.early_stop = False

        # 按键状态
        self.key_state = {k: False for k in self.KEY_MAP}

        # 启动键盘监听线程
        self._listener_thread = threading.Thread(target=self._key_listener, daemon=True)
        self._listener_thread.start()

    def _key_listener(self):
        """监听键盘输入（终端模式）"""
        if sys.platform == "darwin" or sys.platform == "linux":
            try:
                import tty
                import termios
            except ImportError:
                print("Warning: Cannot import tty/termios. Keyboard control unavailable.")
                print("VizDoom window will still accept input directly.")
                return

            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)

            try:
                tty.setraw(sys.stdin)
                print("Keyboard listener started. Press ESC to stop.")

                while self.running:
                    key = sys.stdin.read(1) if self.running else ""
                    if not key:
                        continue

                    # ESC
                    if key == '\x1b':
                        self.early_stop = True
                        self.running = False
                        break

                    # WASD / Arrow keys
                    elif key.lower() == 'w' or key == 'A':
                        self.key_state["forward"] = True
                    elif key.lower() == 's' or key == 'B':
                        self.key_state["backward"] = True
                    elif key.lower() == 'a' or key == 'D':
                        self.key_state["move_left"] = True
                    elif key.lower() == 'd' or key == 'C':
                        self.key_state["move_right"] = True
                    elif key == '\x1b[D':  # Left arrow
                        self.key_state["turn_left"] = True
                    elif key == '\x1b[C':  # Right arrow
                        self.key_state["turn_right"] = True
                    elif key == ' ':
                        self.key_state["attack"] = True

                    # 更新动作
                    action = [0] * self.action_dim
                    for k, idx in self.KEY_MAP.items():
                        action[idx] = 1 if self.key_state[k] else 0
                    self.current_action = action

                    time.sleep(0.01)

            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    def decide(self, state) -> list:
        """返回当前键盘动作"""
        return self.current_action

    def stop(self):
        self.running = False
        self.early_stop = True

    def get_info(self) -> dict:
        return {
            "name": "HumanPlayer",
            "type": "human",
            "control": "keyboard",
        }


def main():
    parser = argparse.ArgumentParser(
        description="Human Play Mode - Record human gameplay for benchmark"
    )
    parser.add_argument("--scenario", "-s", default="defend_the_center",
                        choices=list(BUILTIN_SCENARIOS.keys()),
                        help="VizDoom scenario name")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Custom scenario config path (.cfg)")
    parser.add_argument("--wad", "-w", type=str, default=None,
                        help="Custom WAD map path")
    parser.add_argument("--steps", "-n", type=int, default=2100,
                        help="Max steps per episode (default: 2100 = ~35 seconds)")
    parser.add_argument("--output", "-o", default="outputs",
                        help="Output directory")
    parser.add_argument("--window", action="store_true", default=True,
                        help="Show VizDoom window (default: True)")
    parser.add_argument("--no-window", dest="window", action="store_false",
                        help="Hide VizDoom window")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("--secrets", type=int, default=0,
                        help="Total secrets in map (for scoring)")
    parser.add_argument("--zones", type=int, default=6,
                        help="Total zones in map (for scoring)")
    parser.add_argument("--snapshot-interval", type=int, default=5,
                        help="Save state snapshot every N steps (default: 5)")

    args = parser.parse_args()

    print("=" * 60)
    print("Human Play Mode")
    print("=" * 60)
    print()
    print("Controls:")
    print("  W / Up Arrow    - Move Forward")
    print("  S / Down Arrow  - Move Backward")
    print("  A / Left Arrow  - Move Left")
    print("  D / Right Arrow - Move Right")
    print("  Arrow Left/Right- Turn Left/Right")
    print("  Space           - Attack")
    print("  ESC             - Stop Recording")
    print()
    print(f"Scenario: {args.scenario}")
    print(f"Max steps: {args.steps}")
    print()

    if not args.window:
        print("WARNING: Window is hidden. You won't see the game.")
        print("         VizDoom can still receive keyboard input.")
        print()

    # 创建环境
    env = DoomEnv(
        scenario_name=args.scenario,
        config_path=args.config,
        wad_path=args.wad,
        window_visible=args.window,
        episode_timeout=args.steps,
        seed=args.seed,
    )

    # 创建人类 Agent
    agent = HumanAgent(action_dim=env.get_action_dim())

    try:
        # 创建会话
        session = ExplorationSession(
            env=env,
            agent=agent,
            session_name=f"human_{args.scenario}",
            total_secrets=args.secrets,
            total_zones=args.zones,
        )

        print("Recording started! Play the game...")
        print()

        # 运行
        result = session.run(
            max_steps=args.steps,
            snapshot_interval=args.snapshot_interval,
            verbose=True,
        )

        # 导出
        print()
        json_path, md_path = export_result(result, args.output)
        print()
        print(f"Benchmark data saved!")
        print(f"  JSON:   {json_path}")
        print(f"  Report: {md_path}")

    except KeyboardInterrupt:
        print("\nRecording stopped by user.")
        agent.stop()
    finally:
        env.close()
        agent.stop()

    print("\nDone.")


if __name__ == "__main__":
    main()
