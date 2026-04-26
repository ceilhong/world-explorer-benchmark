"""CLI 入口 — argparse"""

import argparse
import sys
from typing import List

from .config import (
    BUILTIN_SCENARIOS, DETECTOR_NAMES, DEFAULT_DETECTORS,
    DEFAULT_MAX_STEPS, DEFAULT_OUTPUT_DIR, GRID_CELL_SIZE,
)
from .envs.doom_env import DoomEnv, DOOM_AVAILABLE
from .agents import RandomAgent, ScriptedExplorer, HumanAgent, CuriosityDrivenAgent
from .session import SessionRunner
from .exporter import export


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark v4 — Multi-Detector Vision Novelty + Coverage"
    )
    parser.add_argument("-s", "--scenario", default="defend_the_center",
                        choices=list(BUILTIN_SCENARIOS.keys()),
                        help="VizDoom scenario name")
    parser.add_argument("-n", "--steps", type=int, default=DEFAULT_MAX_STEPS,
                        help=f"Max steps per episode (default: {DEFAULT_MAX_STEPS})")
    parser.add_argument("-e", "--episodes", type=int, default=1,
                        help="Number of episodes")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--agent", default="scripted_explorer",
                        choices=["random", "scripted_explorer", "human", "curiosity"],
                        help="Agent type")
    parser.add_argument("--detectors", default=",".join(DEFAULT_DETECTORS),
                        help=f"Comma-separated detector names: {','.join(DETECTOR_NAMES)}")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--window", action="store_true",
                        help="Show VizDoom window")
    parser.add_argument("--grid-size", type=int, default=GRID_CELL_SIZE,
                        help=f"Grid cell size for coverage (default: {GRID_CELL_SIZE})")
    parser.add_argument("--resolution", default="160x120",
                        choices=["160x120", "320x240", "640x480"])
    parser.add_argument("--save-frames", action="store_true",
                        help="Save novel/context frame screenshots as PNG")
    return parser


def main(argv: List[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if not DOOM_AVAILABLE:
        print("Error: vizdoom not installed. Run: pip install vizdoom")
        sys.exit(1)

    # 解析检测器列表
    detector_names = [d.strip() for d in args.detectors.split(",") if d.strip()]
    for d in detector_names:
        if d not in DETECTOR_NAMES:
            print(f"Error: unknown detector '{d}'. Available: {DETECTOR_NAMES}")
            sys.exit(1)

    human_mode = (args.agent == "human")
    if human_mode and not args.window:
        args.window = True
        print("Human mode: forcing window visible")

    print(f"Benchmark v4 (Multi-Detector Vision Novelty)")
    print(f"Scenario: {args.scenario} | Steps: {args.steps} | Agent: {args.agent}")
    print(f"Detectors: {detector_names}")
    if args.save_frames:
        print("Frame saving: ON")
    print()

    env = DoomEnv(
        scenario=args.scenario,
        window=args.window,
        timeout=args.steps,
        seed=args.seed,
        human_mode=human_mode,
        resolution=args.resolution,
    )

    agent_map = {
        "random": lambda: RandomAgent(env.action_dim, env.action_labels),
        "scripted_explorer": lambda: ScriptedExplorer(env.action_dim, env.action_labels),
        "human": lambda: HumanAgent(env.action_dim, env.action_labels),
        "curiosity": lambda: CuriosityDrivenAgent(env.action_dim, env.action_labels),
    }
    agent = agent_map[args.agent]()

    for ep in range(args.episodes):
        if args.episodes > 1:
            print(f"\n--- Episode {ep + 1}/{args.episodes} ---")
        if human_mode:
            print("Play in the VizDoom window! Use arrow keys + mouse to move, Ctrl to shoot.")

        runner = SessionRunner(
            env=env,
            agent=agent,
            detector_names=detector_names,
            max_steps=args.steps,
            grid_cell_size=args.grid_size,
            save_frames=args.save_frames,
            output_dir=args.output,
        )
        result = runner.run()
        export(result, args.output)

    env.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
