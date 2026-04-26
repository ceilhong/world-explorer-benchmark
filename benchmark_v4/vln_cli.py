#!/usr/bin/env python3
"""VLN Benchmark CLI — 命令行入口

用法:
  # 1. 生成模拟数据并测试
  python -m benchmark_v4.vln_cli mock

  # 2. 下载真实 R2R 数据
  python -m benchmark_v4.data.vln_download download

  # 3. 运行标准导航评测
  python -m benchmark_v4.vln_cli run --agent random --split val_unseen --episodes 10

  # 4. 运行先探索再导航评测
  python -m benchmark_v4.vln_cli explore --explore-steps 50 --episodes 5

  # 5. 列出可用 agent
  python -m benchmark_v4.vln_cli agents
"""

import argparse
import json
import os
import sys
import time

# 将项目根目录加入 path
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmark_v4.envs.vln_env import VLNEnv, VLNExploreEnv, R2RDataset
from benchmark_v4.agents.vln_agents import (
    RandomVLNAgent,
    OracleVLNAgent,
    ShortestPathAgent,
    FrontierVLNAgent,
)
from benchmark_v4.vln_session import VLNSessionRunner, ExploreNavigateRunner
from benchmark_v4.vln_config import (
    VLN_DEFAULT_MAX_STEPS,
    VLN_DEFAULT_OUTPUT_DIR,
    VLN_DATA_DIR,
)


AGENT_REGISTRY = {
    "random": RandomVLNAgent,
    "oracle": OracleVLNAgent,
    "shortest_path": ShortestPathAgent,
    "frontier": FrontierVLNAgent,
}


def cmd_mock(args):
    """生成模拟数据并运行端到端测试。"""
    print("=== 生成模拟数据 ===")
    from benchmark_v4.data.vln_download import generate_mock_data
    generate_mock_data()

    print("\n=== 端到端测试：标准导航 ===")
    for agent_name in ["random", "oracle", "frontier"]:
        print(f"\n--- Agent: {agent_name} ---")
        try:
            dataset = R2RDataset(split="val_unseen")
            env = VLNEnv(dataset=dataset, max_steps=args.steps)
            agent_cls = AGENT_REGISTRY[agent_name]
            agent = agent_cls(action_dim=env.action_dim)

            runner = VLNSessionRunner(
                env=env, agent=agent,
                max_steps=args.steps,
                num_episodes=args.episodes,
                verbose=True,
            )
            result = runner.run()

            # 保存结果
            os.makedirs(args.output, exist_ok=True)
            out_path = os.path.join(args.output, f"mock_{agent_name}.json")
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"  结果已保存: {out_path}")

            env.close()
        except Exception as e:
            print(f"  [错误] {e}")
            import traceback
            traceback.print_exc()

    print("\n=== 端到端测试：先探索再导航 ===")
    try:
        dataset = R2RDataset(split="val_unseen")
        nav_env = VLNEnv(dataset=dataset, max_steps=args.steps)
        explore_agent = FrontierVLNAgent(action_dim=nav_env.action_dim, seed=42)
        nav_agent = RandomVLNAgent(action_dim=nav_env.action_dim, seed=123)

        runner = ExploreNavigateRunner(
            nav_env=nav_env,
            explore_agent=explore_agent,
            nav_agent=nav_agent,
            explore_steps=20,
            nav_max_steps=args.steps,
            num_episodes=min(args.episodes, 3),
            verbose=True,
        )
        result = runner.run()

        out_path = os.path.join(args.output, "mock_explore_navigate.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"  结果已保存: {out_path}")

        nav_env.close()
    except Exception as e:
        print(f"  [错误] {e}")
        import traceback
        traceback.print_exc()


def cmd_run(args):
    """运行标准 VLN 导航评测。"""
    print(f"=== VLN 导航评测 ===")
    print(f"  Split: {args.split}")
    print(f"  Agent: {args.agent}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Max steps: {args.steps}")

    dataset = R2RDataset(split=args.split)
    env = VLNEnv(dataset=dataset, max_steps=args.steps)

    agent_cls = AGENT_REGISTRY[args.agent]
    agent = agent_cls(action_dim=env.action_dim)

    runner = VLNSessionRunner(
        env=env, agent=agent,
        max_steps=args.steps,
        num_episodes=args.episodes,
        verbose=True,
        output_dir=args.output,
    )
    result = runner.run()

    # 保存
    os.makedirs(args.output, exist_ok=True)
    ts = int(time.time())
    out_path = os.path.join(args.output, f"vln_{args.agent}_{args.split}_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n结果已保存: {out_path}")

    env.close()


def cmd_explore(args):
    """运行先探索再导航评测。"""
    print(f"=== VLN 先探索再导航评测 ===")
    print(f"  Split: {args.split}")
    print(f"  Explore steps: {args.explore_steps}")
    print(f"  Nav max steps: {args.steps}")

    dataset = R2RDataset(split=args.split)
    nav_env = VLNEnv(dataset=dataset, max_steps=args.steps)

    explore_agent = FrontierVLNAgent(action_dim=nav_env.action_dim, seed=42)
    nav_agent_cls = AGENT_REGISTRY[args.agent]
    nav_agent = nav_agent_cls(action_dim=nav_env.action_dim)

    runner = ExploreNavigateRunner(
        nav_env=nav_env,
        explore_agent=explore_agent,
        nav_agent=nav_agent,
        explore_steps=args.explore_steps,
        nav_max_steps=args.steps,
        num_episodes=args.episodes,
        verbose=True,
        output_dir=args.output,
    )
    result = runner.run()

    os.makedirs(args.output, exist_ok=True)
    ts = int(time.time())
    out_path = os.path.join(args.output, f"vln_explore_{args.agent}_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n结果已保存: {out_path}")

    nav_env.close()


def cmd_agents(args):
    """列出可用 agent。"""
    print("可用 VLN Agents:")
    for name, cls in AGENT_REGISTRY.items():
        agent = cls(action_dim=16)
        info = agent.info()
        print(f"  {name:20s} — {info.get('name', cls.__name__)}")


def main():
    parser = argparse.ArgumentParser(description="VLN Benchmark CLI")
    sub = parser.add_subparsers(dest="command", help="子命令")

    # mock
    p_mock = sub.add_parser("mock", help="生成模拟数据并运行端到端测试")
    p_mock.add_argument("--steps", type=int, default=15, help="每 episode 最大步数")
    p_mock.add_argument("--episodes", type=int, default=3, help="测试 episode 数")
    p_mock.add_argument("--output", default=VLN_DEFAULT_OUTPUT_DIR)
    p_mock.set_defaults(func=cmd_mock)

    # run
    p_run = sub.add_parser("run", help="运行标准 VLN 导航评测")
    p_run.add_argument("--agent", choices=list(AGENT_REGISTRY.keys()),
                       default="random", help="Agent 类型")
    p_run.add_argument("--split", default="val_unseen", help="数据集 split")
    p_run.add_argument("--steps", type=int, default=VLN_DEFAULT_MAX_STEPS)
    p_run.add_argument("--episodes", type=int, default=-1,
                       help="评测 episode 数 (-1=全部)")
    p_run.add_argument("--output", default=VLN_DEFAULT_OUTPUT_DIR)
    p_run.set_defaults(func=cmd_run)

    # explore
    p_exp = sub.add_parser("explore", help="先探索再导航评测")
    p_exp.add_argument("--agent", choices=list(AGENT_REGISTRY.keys()),
                       default="random", help="导航 Agent")
    p_exp.add_argument("--split", default="val_unseen")
    p_exp.add_argument("--explore-steps", type=int, default=50)
    p_exp.add_argument("--steps", type=int, default=VLN_DEFAULT_MAX_STEPS)
    p_exp.add_argument("--episodes", type=int, default=5)
    p_exp.add_argument("--output", default=VLN_DEFAULT_OUTPUT_DIR)
    p_exp.set_defaults(func=cmd_explore)

    # agents
    p_agents = sub.add_parser("agents", help="列出可用 Agent")
    p_agents.set_defaults(func=cmd_agents)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
