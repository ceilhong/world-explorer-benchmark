"""
VizDoom World Explorer Benchmark - 真实环境数据采集

改进要点：
1. 正确连接 VizDoom 引擎，使用真实的 GameVariable API
2. 新增 ForwardDynamicsModel 计算预测误差（Prediction Error Novelty）
3. 完整的探索/发现/行为新颖性评分体系
4. 支持自定义 Agent 和人类录制模式
5. 导出标准 JSON + Markdown 报告 + 热力图
"""

import os
import sys
import json
import time
import math
import hashlib
import argparse
from datetime import datetime
from typing import Dict, List, Set, Tuple, Any, Optional
from dataclasses import dataclass, field
from collections import Counter

import numpy as np

# ============================================================================
# VizDoom 导入
# ============================================================================
try:
    import vizdoom as vzd
    DOOM_AVAILABLE = True
except ImportError:
    DOOM_AVAILABLE = False
    print("Warning: vizdoom not installed. Install with: pip install vizdoom")

# ============================================================================
# PyTorch 导入（用于 Forward Dynamics Model）
# ============================================================================
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: torch not installed. Forward Dynamics Model will use numpy fallback.")

# ============================================================================
# 常量
# ============================================================================

# VizDoom 自带场景路径（自动检测）
VIZDOOM_SCENARIOS_DIR = None
if DOOM_AVAILABLE:
    import importlib
    _vd_path = os.path.dirname(importlib.util.find_spec("vizdoom").origin)
    _candidate = os.path.join(_vd_path, "scenarios")
    if os.path.isdir(_candidate):
        VIZDOOM_SCENARIOS_DIR = _candidate

# 内置场景列表及其对应的 wad 文件
BUILTIN_SCENARIOS = {
    "basic":              {"cfg": "basic.cfg",              "wad": "basic.wad"},
    "deadly_corridor":    {"cfg": "deadly_corridor.cfg",    "wad": "deadly_corridor.wad"},
    "deathmatch":         {"cfg": "deathmatch.cfg",         "wad": "deathmatch.wad"},
    "defend_the_center":  {"cfg": "defend_the_center.cfg",  "wad": "defend_the_center.wad"},
    "defend_the_line":    {"cfg": "defend_the_line.cfg",    "wad": "defend_the_line.wad"},
    "health_gathering":   {"cfg": "health_gathering.cfg",   "wad": "health_gathering.wad"},
    "my_way_home":        {"cfg": "my_way_home.cfg",        "wad": "my_way_home.wad"},
    "predict_position":   {"cfg": "predict_position.cfg",   "wad": "predict_position.wad"},
    "take_cover":         {"cfg": "take_cover.cfg",         "wad": "take_cover.wad"},
}


# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class GameSnapshot:
    """一帧游戏状态快照"""
    step: int
    timestamp: float
    position: Dict[str, float]      # {x, y, z}
    angle: float
    health: float
    armor: float
    selected_weapon: float
    selected_weapon_ammo: float
    ammo: Dict[str, float]          # 各武器弹药
    kill_count: float
    item_count: float
    secret_count: float
    damage_count: float
    death_count: float
    hit_count: float
    # 画面特征（可选，用于更精确的新颖性计算）
    screen_feature: Optional[np.ndarray] = None


# ============================================================================
# Forward Dynamics Model - 预测误差新颖性
# ============================================================================

class ForwardDynamicsModel:
    """
    前向动力学模型：预测 state_{t+1} = f(state_t, action_t)
    
    新颖性 = ||predicted - actual||
    
    核心思想：
    - 如果 Agent 经常在某个区域活动，模型会学好该区域的转移规律，预测误差小
    - 当 Agent 到达新区域或做出新行为时，模型预测不准，误差大 → 新颖
    
    提供两种实现：
    1. PyTorch MLP（推荐，精度高）
    2. NumPy KNN fallback（无 torch 时自动使用）
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # 历史数据缓存
        self.state_history: List[np.ndarray] = []
        self.action_history: List[np.ndarray] = []
        self.next_state_history: List[np.ndarray] = []
        self.prediction_errors: List[float] = []

        if TORCH_AVAILABLE:
            self._init_torch_model()
        else:
            self._init_numpy_model()

    # ---------- PyTorch 实现 ----------

    def _init_torch_model(self):
        class MLP(nn.Module):
            def __init__(self, state_dim, action_dim, hidden_dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(state_dim + action_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, state_dim),
                )

            def forward(self, state, action):
                x = torch.cat([state, action], dim=-1)
                return self.net(x)

        self.model = MLP(self.state_dim, self.action_dim, self.hidden_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.loss_fn = nn.MSELoss()
        self.use_torch = True
        self._train_buffer: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # ---------- NumPy KNN fallback ----------

    def _init_numpy_model(self):
        self.use_torch = False
        # KNN 预测：找到最近的 (state, action) 对，用其 next_state 作为预测
        self._buffer_states: List[np.ndarray] = []
        self._buffer_actions: List[np.ndarray] = []
        self._buffer_next_states: List[np.ndarray] = []
        self._k = 5  # KNN 的 k

    def _state_to_vector(self, snapshot: GameSnapshot) -> np.ndarray:
        """将游戏状态转为向量"""
        return np.array([
            snapshot.position["x"],
            snapshot.position["y"],
            snapshot.position["z"],
            snapshot.angle / 360.0,  # 归一化角度
            snapshot.health / 100.0,  # 归一化
            snapshot.armor / 200.0,
        ], dtype=np.float32)

    def update(self, state_snapshot: GameSnapshot, action: List[int],
               next_snapshot: GameSnapshot) -> float:
        """
        记录一个 (state, action, next_state) 转移，训练模型，返回预测误差
        
        Returns:
            prediction_error: 预测误差（越大越新颖）
        """
        state_vec = self._state_to_vector(state_snapshot)
        action_vec = np.array(action, dtype=np.float32)
        next_vec = self._state_to_vector(next_snapshot)

        prediction_error = 0.0

        if self.use_torch:
            # PyTorch 实现
            prediction_error = self._update_torch(state_vec, action_vec, next_vec)
        else:
            # NumPy KNN 实现
            prediction_error = self._update_numpy(state_vec, action_vec, next_vec)

        self.prediction_errors.append(prediction_error)
        return prediction_error

    def _update_torch(self, state_vec, action_vec, next_vec) -> float:
        state_t = torch.FloatTensor(state_vec).unsqueeze(0)
        action_t = torch.FloatTensor(action_vec).unsqueeze(0)
        next_t = torch.FloatTensor(next_vec).unsqueeze(0)

        # 预测
        self.model.eval()
        with torch.no_grad():
            pred = self.model(state_t, action_t)
            error = torch.mean((pred - next_t) ** 2).item()
            prediction_error = float(error ** 0.5)  # RMSE

        # 存入训练缓冲区
        self._train_buffer.append((state_vec, action_vec, next_vec))

        # 定期在线训练
        if len(self._train_buffer) >= 32 and len(self._train_buffer) % 16 == 0:
            self._train_torch_batch()

        return prediction_error

    def _train_torch_batch(self, batch_size: int = 32):
        """从缓冲区采样训练"""
        self.model.train()
        indices = np.random.choice(len(self._train_buffer),
                                   min(batch_size, len(self._train_buffer)),
                                   replace=False)
        batch = [self._train_buffer[i] for i in indices]

        states = torch.FloatTensor(np.array([b[0] for b in batch]))
        actions = torch.FloatTensor(np.array([b[1] for b in batch]))
        nexts = torch.FloatTensor(np.array([b[2] for b in batch]))

        self.optimizer.zero_grad()
        pred = self.model(states, actions)
        loss = self.loss_fn(pred, nexts)
        loss.backward()
        self.optimizer.step()

    def _update_numpy(self, state_vec, action_vec, next_vec) -> float:
        """NumPy KNN 预测"""
        combined = np.concatenate([state_vec, action_vec])
        self._buffer_states.append(state_vec)
        self._buffer_actions.append(action_vec)
        self._buffer_next_states.append(next_vec)

        if len(self._buffer_states) < 3:
            return 1.0  # 初始阶段默认高新颖性

        # 计算 KNN
        combined_all = np.array([
            np.concatenate([s, a])
            for s, a in zip(self._buffer_states[:-1], self._buffer_actions[:-1])
        ])
        diffs = np.abs(combined_all - combined)
        distances = np.sqrt(np.sum(diffs ** 2, axis=1))

        k = min(self._k, len(distances))
        nearest_idx = np.argpartition(distances, k)[:k]

        predicted = np.mean([self._buffer_next_states[i] for i in nearest_idx], axis=0)
        error = float(np.sqrt(np.mean((predicted - next_vec) ** 2)))

        return error

    def get_stats(self) -> Dict:
        """获取预测误差统计"""
        if not self.prediction_errors:
            return {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0, "trend": "stable"}

        errors = np.array(self.prediction_errors)
        # 计算趋势：后半段平均 vs 前半段平均
        mid = len(errors) // 2
        first_half = np.mean(errors[:mid]) if mid > 0 else errors[0]
        second_half = np.mean(errors[mid:]) if mid > 0 else errors[0]

        if second_half < first_half * 0.7:
            trend = "decreasing"  # 误差递减：Agent 在学习环境，行为趋向熟悉
        elif second_half > first_half * 1.3:
            trend = "increasing"  # 误差递增：Agent 在持续探索新区域
        else:
            trend = "stable"

        return {
            "mean": float(np.mean(errors)),
            "std": float(np.std(errors)),
            "max": float(np.max(errors)),
            "min": float(np.min(errors)),
            "current": float(errors[-1]),
            "trend": trend,
            "num_samples": len(errors),
        }

    def get_novelty_score(self) -> float:
        """返回归一化的新颖性分数 [0, 1]"""
        stats = self.get_stats()
        # 用平均误差归一化
        # 状态向量包含 x, y, z, angle/360, health/100, armor/200
        # x/z 的变化范围可达几百个单位，所以 RMSE 可以很大
        # 使用自适应归一化：基于 max 误差
        if stats["max"] > 0:
            normalized = stats["mean"] / max(stats["max"], stats["mean"])
            return float(min(1.0, normalized))
        return 0.0


# ============================================================================
# 新颖性追踪器（改进版）
# ============================================================================

class NoveltyTracker:
    """
    新颖性追踪与评分 - 改进版
    
    评分维度：
    1. 空间探索（客观）：覆盖率、区域发现、秘密发现、路径多样性
    2. 物品发现（客观）：武器、物品、隐藏区域
    3. 行为新颖性（基于模型）：预测误差、动作多样性
    4. 首次发现时间线（客观）：每个新发现的时间步分布
    """

    def __init__(self, total_secrets: int = 0, total_zones: int = 0,
                 estimated_total_cells: int = 100):
        # --- 空间探索追踪 ---
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.position_history: List[Tuple[float, float, float]] = []
        self.total_cells_estimate = estimated_total_cells

        # --- 区域与秘密 ---
        self.visited_zones: Set[str] = set()
        self.secrets_found: Set[int] = set()
        self.total_secrets = total_secrets
        self.total_zones = total_zones

        # --- 物品发现 ---
        self.items_discovered: Set[str] = set()
        self.weapons_found: Set[int] = set()
        self.hidden_areas_reached: Set[str] = set()

        # --- 行为追踪 ---
        self.action_counts: Counter = Counter()
        self.action_sequence_history: List[str] = []
        self.state_hashes: List[str] = []
        self.unique_action_sequences: Set[str] = set()

        # --- 首次发现时间线 ---
        self.discovery_timeline: List[Dict] = []
        self._discovered_set: Set[str] = set()  # 用于判断"首次"

        # --- 前向动力学模型 ---
        self.forward_model: Optional[ForwardDynamicsModel] = None

    def init_forward_model(self, action_dim: int):
        """初始化前向动力学模型"""
        # state 维度: [x, y, z, angle/360, health/100, armor/200]
        self.forward_model = ForwardDynamicsModel(state_dim=6, action_dim=action_dim)

    def update_spatial(self, snapshot: GameSnapshot):
        """更新空间追踪"""
        x, z = snapshot.position["x"], snapshot.position["z"]
        # 将连续坐标离散化为格子（每 10 单位一个格子）
        cell = (int(x) // 10, int(z) // 10)
        self.visited_cells.add(cell)
        self.position_history.append((x, snapshot.position["y"], z))

        # 状态哈希（用于熵计算）
        state_hash = hashlib.md5(
            f"{x:.1f},{z:.1f},{snapshot.angle:.1f},{snapshot.health:.0f}".encode()
        ).hexdigest()[:8]
        self.state_hashes.append(state_hash)

    def update_items(self, old_snapshot: GameSnapshot, new_snapshot: GameSnapshot, step: int):
        """检测物品变化"""
        # 物品获取
        if new_snapshot.item_count > old_snapshot.item_count:
            item_key = f"item_{int(new_snapshot.item_count)}"
            if item_key not in self._discovered_set:
                self._discovered_set.add(item_key)
                self.discovery_timeline.append({
                    "step": step,
                    "type": "item_picked",
                    "detail": item_key,
                })

        # 秘密发现
        if new_snapshot.secret_count > old_snapshot.secret_count:
            secret_idx = int(new_snapshot.secret_count)
            if secret_idx not in self.secrets_found:
                self.secrets_found.add(secret_idx)
                key = f"secret_{secret_idx}"
                if key not in self._discovered_set:
                    self._discovered_set.add(key)
                    self.discovery_timeline.append({
                        "step": step,
                        "type": "secret_found",
                        "detail": f"Secret #{secret_idx}",
                    })

    def update_actions(self, action: List[int], step: int):
        """更新行为追踪"""
        # 动作计数
        action_key = ",".join(str(int(a)) for a in action)
        self.action_counts[action_key] += 1

        # 动作序列（窗口 = 3）
        self.action_sequence_history.append(action_key)
        if len(self.action_sequence_history) >= 3:
            seq = "|".join(self.action_sequence_history[-3:])
            self.unique_action_sequences.add(seq)

    # ---------- 评分计算 ----------

    def calculate_exploration_score(self) -> Dict:
        """空间探索分数"""
        n_cells = len(self.visited_cells)

        # 覆盖率（基于估计的总格子数）
        coverage = n_cells / self.total_cells_estimate if self.total_cells_estimate > 0 else 0

        # 路径多样性（基于状态哈希的熵）
        entropy = self._calculate_entropy(self.state_hashes)
        # 归一化：哈希值有 8 个 hex 字符 = 32 bits = 最大熵 5.0
        # 但实际中很少有那么多唯一状态，用经验值上限
        path_diversity = min(entropy / 5.0, 1.0)

        # 区域发现率
        zone_ratio = len(self.visited_zones) / self.total_zones if self.total_zones > 0 else 0

        # 秘密发现率
        secret_ratio = len(self.secrets_found) / self.total_secrets if self.total_secrets > 0 else 0

        total = (
            coverage * 0.35
            + zone_ratio * 0.25
            + secret_ratio * 0.25
            + path_diversity * 0.15
        )

        return {
            "total": float(total),
            "components": {
                "area_coverage": {
                    "score": float(coverage),
                    "cells_visited": n_cells,
                    "total_cells_estimate": self.total_cells_estimate,
                    "coverage_pct": f"{coverage:.1%}",
                },
                "zone_discovery": {
                    "score": float(zone_ratio),
                    "zones_visited": len(self.visited_zones),
                    "total_zones": self.total_zones,
                },
                "secret_discovery": {
                    "score": float(secret_ratio),
                    "secrets_found": len(self.secrets_found),
                    "total_secrets": self.total_secrets,
                },
                "path_diversity": {
                    "score": float(path_diversity),
                    "entropy": float(entropy),
                },
            },
            "weight": 0.3,
        }

    def calculate_discovery_score(self) -> Dict:
        """物品发现分数"""
        # 物品发现率（基于 item_count 变化次数）
        n_items = len(self.discovery_timeline) if self.discovery_timeline else 0
        item_score = min(n_items / 10, 1.0)  # 10 个物品为满分

        # 秘密发现
        secret_score = (len(self.secrets_found) / self.total_secrets
                        if self.total_secrets > 0 else 0)

        # 武器发现
        weapon_score = min(len(self.weapons_found) / 5, 1.0)  # 5 种武器为满分

        total = item_score * 0.4 + secret_score * 0.3 + weapon_score * 0.3

        return {
            "total": float(total),
            "components": {
                "items_discovered": {
                    "score": float(item_score),
                    "count": n_items,
                },
                "secrets_found": {
                    "score": float(secret_score),
                    "found": len(self.secrets_found),
                    "total": self.total_secrets,
                },
                "weapons_found": {
                    "score": float(weapon_score),
                    "found": len(self.weapons_found),
                },
            },
            "weight": 0.25,
        }

    def calculate_behavioral_novelty(self) -> Dict:
        """行为新颖性分数"""
        # 动作多样性（唯一动作类型 / 总动作类型）
        n_unique_actions = len(self.action_counts)
        total_action_types = 2 ** 7  # 7 个按钮的最大组合数（理论值）
        # 更合理的基准：实际使用的按钮数
        used_buttons = set()
        for action_key in self.action_counts:
            bits = action_key.split(",")
            for i, b in enumerate(bits):
                if int(b) == 1:
                    used_buttons.add(i)
        action_diversity = len(used_buttons) / 7.0  # 7 个按钮

        # 动作序列多样性
        seq_diversity = min(len(self.unique_action_sequences) / 20, 1.0)

        # 预测误差新颖性
        if self.forward_model:
            pe_stats = self.forward_model.get_stats()
            # 自适应归一化：mean / max，避免绝对值导致分数不准
            if pe_stats["max"] > 0:
                pe_score = min(pe_stats["mean"] / max(pe_stats["max"], 0.01), 1.0)
            else:
                pe_score = 0.0
            pe_detail = pe_stats
        else:
            pe_score = 0.0
            pe_detail = {"mean": 0.0, "trend": "unavailable"}

        total = action_diversity * 0.3 + seq_diversity * 0.3 + pe_score * 0.4

        return {
            "total": float(total),
            "components": {
                "action_diversity": {
                    "score": float(action_diversity),
                    "buttons_used": sorted(used_buttons),
                    "total_buttons": 7,
                },
                "sequence_diversity": {
                    "score": float(seq_diversity),
                    "unique_sequences": len(self.unique_action_sequences),
                },
                "prediction_error_novelty": {
                    "score": float(pe_score),
                    "detail": pe_detail,
                },
            },
            "weight": 0.3,
        }

    def calculate_efficiency_score(self, total_steps: int) -> Dict:
        """探索效率分数（首次发现时间线）"""
        if not self.discovery_timeline or total_steps == 0:
            return {"total": 0.0, "components": {}, "weight": 0.15}

        # 每个发现的时间步
        discovery_steps = [d["step"] for d in self.discovery_timeline]
        n_discoveries = len(discovery_steps)

        # 平均发现间隔
        if n_discoveries > 1:
            intervals = [discovery_steps[i] - discovery_steps[i-1]
                         for i in range(1, n_discoveries)]
            avg_interval = np.mean(intervals)
            # 标准差（越小越稳定）
            std_interval = np.std(intervals)
            consistency = max(0, 1.0 - std_interval / (avg_interval + 1))
        else:
            avg_interval = discovery_steps[0]
            consistency = 0.5

        # 发现密度（每 100 步的发现数）
        density = (n_discoveries / total_steps) * 100
        density_score = min(density / 5, 1.0)  # 5次/100步为满分

        total = density_score * 0.6 + consistency * 0.4

        return {
            "total": float(total),
            "components": {
                "discovery_density": {
                    "score": float(density_score),
                    "discoveries_per_100_steps": float(density),
                    "total_discoveries": n_discoveries,
                },
                "discovery_consistency": {
                    "score": float(consistency),
                    "avg_interval": float(avg_interval),
                },
            },
            "discovery_timeline": self.discovery_timeline,
            "weight": 0.15,
        }

    def analyze(self, total_steps: int) -> Dict:
        """生成完整的新颖性分析"""
        exploration = self.calculate_exploration_score()
        discovery = self.calculate_discovery_score()
        behavioral = self.calculate_behavioral_novelty()
        efficiency = self.calculate_efficiency_score(total_steps)

        overall = (
            exploration["total"] * exploration["weight"]
            + discovery["total"] * discovery["weight"]
            + behavioral["total"] * behavioral["weight"]
            + efficiency["total"] * efficiency["weight"]
        )

        return {
            "overall_novelty_score": float(overall),
            "exploration_score": exploration,
            "discovery_score": discovery,
            "behavioral_novelty": behavioral,
            "efficiency_score": efficiency,
        }

    @staticmethod
    def _calculate_entropy(items: List[str]) -> float:
        if not items:
            return 0.0
        counts = Counter(items)
        total = len(items)
        entropy = 0.0
        for count in counts.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy


# ============================================================================
# VizDoom 环境管理器
# ============================================================================

class DoomEnv:
    """
    VizDoom 环境封装
    
    自动处理场景配置，暴露干净的接口：
    - reset() -> 初始化/重开一局
    - step(action) -> (reward, done, snapshot)
    - get_action_dim() -> 动作维度
    """

    # 标准按钮集（用于自定义配置）
    STANDARD_BUTTONS = [
        vzd.Button.MOVE_FORWARD,
        vzd.Button.MOVE_BACKWARD,
        vzd.Button.MOVE_LEFT,
        vzd.Button.MOVE_RIGHT,
        vzd.Button.TURN_LEFT,
        vzd.Button.TURN_RIGHT,
        vzd.Button.ATTACK,
    ]

    # 标准游戏变量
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
        vzd.GameVariable.DEATHCOUNT,
        vzd.GameVariable.HITCOUNT,
    ]

    def __init__(self, scenario_name: str = "defend_the_center",
                 config_path: Optional[str] = None,
                 wad_path: Optional[str] = None,
                 window_visible: bool = False,
                 episode_timeout: int = 2100,  # ~35 seconds at 60fps
                 screen_resolution: str = "RES_320X240",
                 seed: Optional[int] = None):
        """
        初始化 VizDoom 环境
        
        Args:
            scenario_name: 内置场景名（basic, deathmatch, my_way_home 等）
            config_path: 自定义 cfg 配置路径（优先级高于 scenario_name）
            wad_path: 自定义 wad 地图路径
            window_visible: 是否显示游戏窗口
            episode_timeout: 每局最大步数
            screen_resolution: 画面分辨率
            seed: 随机种子
        """
        if not DOOM_AVAILABLE:
            raise RuntimeError("VizDoom not installed. Run: pip install vizdoom")

        self.scenario_name = scenario_name
        self.window_visible = window_visible
        self.seed = seed
        self._action_dim = len(self.STANDARD_BUTTONS)
        self._var_names = [v.name for v in self.STANDARD_VARIABLES]

        # 确定场景路径
        if config_path and os.path.exists(config_path):
            self.config_path = config_path
        elif scenario_name in BUILTIN_SCENARIOS and VIZDOOM_SCENARIOS_DIR:
            self.config_path = os.path.join(
                VIZDOOM_SCENARIOS_DIR,
                BUILTIN_SCENARIOS[scenario_name]["cfg"]
            )
        else:
            raise FileNotFoundError(
                f"Cannot find scenario '{scenario_name}'. "
                f"Available: {list(BUILTIN_SCENARIOS.keys())}"
            )

        # 初始化游戏
        self.game = vzd.DoomGame()
        self.game.load_config(self.config_path)

        # 自定义 wad
        if wad_path and os.path.exists(wad_path):
            self.game.set_doom_scenario_path(wad_path)

        # 覆盖/补充按钮（确保所有标准按钮都可用）
        for btn in self.STANDARD_BUTTONS:
            self.game.add_available_button(btn)

        # 覆盖/补充游戏变量（确保所有标准变量都可用）
        for var in self.STANDARD_VARIABLES:
            self.game.add_available_game_variable(var)

        # 画面设置
        res_map = {
            "RES_160X120": vzd.ScreenResolution.RES_160X120,
            "RES_200X150": vzd.ScreenResolution.RES_200X150,
            "RES_256X192": vzd.ScreenResolution.RES_256X192,
            "RES_320X240": vzd.ScreenResolution.RES_320X240,
            "RES_400X300": vzd.ScreenResolution.RES_400X300,
            "RES_640X480": vzd.ScreenResolution.RES_640X480,
        }
        self.game.set_screen_resolution(res_map.get(screen_resolution, vzd.ScreenResolution.RES_320X240))

        # 窗口
        self.game.set_window_visible(window_visible)

        # 超时
        self.game.set_episode_timeout(episode_timeout)

        # 随机种子
        if seed is not None:
            self.game.set_seed(seed)

        # 不自动重启
        self.game.set_mode(vzd.Mode.PLAYER)

        self.game.init()
        self._step_count = 0

    def reset(self) -> GameSnapshot:
        """重开一局，返回初始状态快照"""
        self.game.new_episode()
        self._step_count = 0
        return self._make_snapshot(0)

    def step(self, action: List[int]) -> Tuple[float, bool, GameSnapshot]:
        """
        执行一步动作
        
        Args:
            action: 动作向量，长度 = action_dim，每个元素为 0 或 1
            
        Returns:
            (reward, done, snapshot)
        """
        reward = self.game.make_action(action)
        self._step_count += 1
        done = self.game.is_episode_finished()

        if done:
            # 返回最终状态
            snapshot = self._make_snapshot(self._step_count, final=True)
        else:
            snapshot = self._make_snapshot(self._step_count)

        return float(reward), done, snapshot

    def get_action_dim(self) -> int:
        return self._action_dim

    def get_available_buttons(self) -> List[str]:
        return [btn.name for btn in self.game.get_available_buttons()]

    def _make_snapshot(self, step: int, final: bool = False) -> GameSnapshot:
        """从当前游戏状态创建快照"""
        gs = self.game.get_state() if not final else self.game.get_state()

        if gs is None:
            # episode 结束后可能没有状态
            return GameSnapshot(
                step=step, timestamp=time.time(),
                position={"x": 0, "y": 0, "z": 0},
                angle=0, health=0, armor=0,
                selected_weapon=0, selected_weapon_ammo=0,
                ammo={}, kill_count=0, item_count=0,
                secret_count=0, damage_count=0, death_count=0,
                hit_count=0,
            )

        vars = self.game

        return GameSnapshot(
            step=step,
            timestamp=time.time(),
            position={
                "x": float(vars.get_game_variable(vzd.GameVariable.POSITION_X)),
                "y": float(vars.get_game_variable(vzd.GameVariable.POSITION_Y)),
                "z": float(vars.get_game_variable(vzd.GameVariable.POSITION_Z)),
            },
            angle=float(vars.get_game_variable(vzd.GameVariable.ANGLE)),
            health=float(vars.get_game_variable(vzd.GameVariable.HEALTH)),
            armor=float(vars.get_game_variable(vzd.GameVariable.ARMOR)),
            selected_weapon=float(vars.get_game_variable(vzd.GameVariable.SELECTED_WEAPON)),
            selected_weapon_ammo=float(vars.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO)),
            ammo={
                "pistol": float(vars.get_game_variable(vzd.GameVariable.AMMO2) if hasattr(vzd.GameVariable, 'AMMO2') else 0),
                "shotgun": float(vars.get_game_variable(vzd.GameVariable.AMMO3) if hasattr(vzd.GameVariable, 'AMMO3') else 0),
                "chaingun": float(vars.get_game_variable(vzd.GameVariable.AMMO4) if hasattr(vzd.GameVariable, 'AMMO4') else 0),
                "rocket": float(vars.get_game_variable(vzd.GameVariable.AMMO5) if hasattr(vzd.GameVariable, 'AMMO5') else 0),
            },
            kill_count=float(vars.get_game_variable(vzd.GameVariable.KILLCOUNT)),
            item_count=float(vars.get_game_variable(vzd.GameVariable.ITEMCOUNT)),
            secret_count=float(vars.get_game_variable(vzd.GameVariable.SECRETCOUNT)),
            damage_count=float(vars.get_game_variable(vzd.GameVariable.DAMAGECOUNT)),
            death_count=float(vars.get_game_variable(vzd.GameVariable.DEATHCOUNT)),
            hit_count=float(vars.get_game_variable(vzd.GameVariable.HITCOUNT)),
        )

    def close(self):
        self.game.close()


# ============================================================================
# 探索会话管理器
# ============================================================================

class ExplorationSession:
    """
    探索会话管理器
    
    核心流程：
    1. 初始化环境 + Agent
    2. 循环：Agent 决策 → 环境执行 → 记录状态 → 计算新颖性
    3. 导出数据
    """

    def __init__(self, env: DoomEnv, agent, session_name: str = "",
                 total_secrets: int = 0, total_zones: int = 0):
        self.env = env
        self.agent = agent
        self.session_id = self._gen_session_id(session_name)

        # 新颖性追踪器
        self.tracker = NoveltyTracker(
            total_secrets=total_secrets,
            total_zones=total_zones,
            estimated_total_cells=150,  # 可根据场景调整
        )
        self.tracker.init_forward_model(env.get_action_dim())

        # 会话数据
        self.start_time = datetime.now()
        self.events: List[Dict] = []
        self.snapshots: List[Dict] = []
        self.trajectory_path: List[Dict] = []
        self.step_count = 0

        # 上一帧快照
        self.prev_snapshot: Optional[GameSnapshot] = None

    def _gen_session_id(self, name: str) -> str:
        ts = int(time.time() * 1000)
        rand = hashlib.md5(os.urandom(4)).hexdigest()[:8]
        if name:
            return f"session_{ts}_{rand}_{name}"
        return f"session_{ts}_{rand}"

    def run(self, max_steps: int = 2100, snapshot_interval: int = 10,
            verbose: bool = True) -> Dict:
        """
        运行探索会话
        
        Args:
            max_steps: 最大步数
            snapshot_interval: 每隔多少步保存一次状态快照
            verbose: 是否打印进度
        """
        if verbose:
            print(f"Session: {self.session_id}")
            print(f"Scenario: {self.env.scenario_name}")
            print(f"Max steps: {max_steps}")
            print(f"Action dim: {self.env.get_action_dim()}")
            print()

        # 重置环境
        current = self.env.reset()
        self.prev_snapshot = current

        for step in range(max_steps):
            self.step_count = step

            # Agent 决策
            action = self.agent.decide(current)

            # 确保 action 是 List[int] 格式
            if isinstance(action, np.ndarray):
                action = action.tolist()
            if isinstance(action, list):
                action = [int(a) for a in action]

            # 执行动作
            reward, done, next_snap = self.env.step(action)

            # --- 更新追踪器 ---

            # 空间追踪
            if not done:
                self.tracker.update_spatial(next_snap)

            # 物品追踪
            self.tracker.update_items(current, next_snap, step)

            # 行为追踪
            self.tracker.update_actions(action, step)

            # 前向模型
            if not done and self.prev_snapshot:
                self.tracker.forward_model.update(self.prev_snapshot, action, next_snap)

            # --- 记录轨迹 ---
            if not done:
                self.trajectory_path.append({
                    "step": step,
                    "x": next_snap.position["x"],
                    "y": next_snap.position["y"],
                    "z": next_snap.position["z"],
                    "angle": next_snap.angle,
                    "health": next_snap.health,
                })

            # --- 记录事件 ---
            # 物品获取事件
            if next_snap.item_count > current.item_count:
                self.events.append({
                    "step": step,
                    "type": "item_picked",
                    "item_count": next_snap.item_count,
                    "position": next_snap.position,
                })

            # 秘密发现事件
            if next_snap.secret_count > current.secret_count:
                self.events.append({
                    "step": step,
                    "type": "secret_found",
                    "secret_index": int(next_snap.secret_count),
                    "position": next_snap.position,
                })

            # 击杀事件
            if next_snap.kill_count > current.kill_count:
                self.events.append({
                    "step": step,
                    "type": "enemy_killed",
                    "kill_count": int(next_snap.kill_count),
                    "position": next_snap.position,
                })

            # --- 定期保存快照 ---
            if step % snapshot_interval == 0:
                self.snapshots.append(self._snapshot_to_dict(next_snap, step))

            # --- 更新前一帧 ---
            if not done:
                self.prev_snapshot = current
                current = next_snap

            # 进度
            if verbose and step % 500 == 0 and step > 0:
                pe = self.tracker.forward_model.get_stats() if self.tracker.forward_model else {}
                print(f"  Step {step}/{max_steps} | "
                      f"Cells: {len(self.tracker.visited_cells)} | "
                      f"Items: {next_snap.item_count:.0f} | "
                      f"Kills: {next_snap.kill_count:.0f} | "
                      f"PE: {pe.get('mean', 0):.4f}")

            if done:
                if verbose:
                    print(f"  Episode ended at step {step}")
                break

        # --- 最终分析 ---
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()

        novelty_analysis = self.tracker.analyze(self.step_count)

        result = {
            "exportVersion": "2.0.0",
            "exportTime": datetime.now().isoformat(),
            "environment": {
                "scenario": self.env.scenario_name,
                "config_path": self.env.config_path,
                "action_dim": self.env.get_action_dim(),
                "buttons": self.env.get_available_buttons(),
            },
            "session": {
                "id": self.session_id,
                "startTime": self.start_time.isoformat(),
                "endTime": end_time.isoformat(),
                "totalSteps": self.step_count,
                "duration_sec": round(duration, 3),
                "fps": round(self.step_count / duration, 2) if duration > 0 else 0,
            },
            "agent_info": self.agent.get_info() if hasattr(self.agent, "get_info") else {},
            "novelty_analysis": novelty_analysis,
            "events": self.events,
            "snapshots": self.snapshots,
            "trajectory": {
                "path": self.trajectory_path,
                "total_points": len(self.trajectory_path),
                "unique_cells": len(self.tracker.visited_cells),
                "heat_map": self._generate_heatmap(),
            },
            "prediction_error_stats": (
                self.tracker.forward_model.get_stats()
                if self.tracker.forward_model else {}
            ),
            "rating": self._get_rating(novelty_analysis["overall_novelty_score"]),
        }

        if verbose:
            self._print_summary(result)

        return result

    def _snapshot_to_dict(self, snap: GameSnapshot, step: int) -> Dict:
        return {
            "step": step,
            "position": snap.position,
            "angle": snap.angle,
            "health": snap.health,
            "armor": snap.armor,
            "weapon": int(snap.selected_weapon),
            "ammo": snap.ammo,
            "kill_count": snap.kill_count,
            "item_count": snap.item_count,
            "secret_count": snap.secret_count,
            "damage_count": snap.damage_count,
            "death_count": snap.death_count,
            "hit_count": snap.hit_count,
        }

    def _generate_heatmap(self) -> Dict:
        if not self.tracker.visited_cells:
            return {"grid": [], "max_visits": 0, "rows": 0, "cols": 0}

        # 计算边界
        xs = [c[0] for c in self.tracker.visited_cells]
        zs = [c[1] for c in self.tracker.visited_cells]
        min_x, max_x = min(xs), max(xs)
        min_z, max_z = min(zs), max(zs)

        rows = max_z - min_z + 1
        cols = max_x - min_x + 1
        grid = [[0] * cols for _ in range(rows)]

        for x, z in self.tracker.visited_cells:
            r = z - min_z
            c = x - min_x
            grid[r][c] += 1

        max_visits = max(max(row) for row in grid)

        return {
            "grid": grid,
            "max_visits": max_visits,
            "rows": rows,
            "cols": cols,
            "offset": {"x": min_x, "z": min_z},
        }

    @staticmethod
    def _get_rating(score: float) -> str:
        if score >= 0.95: return "S"
        if score >= 0.85: return "A"
        if score >= 0.70: return "B"
        if score >= 0.50: return "C"
        if score >= 0.30: return "D"
        return "F"

    @staticmethod
    def _print_summary(result: Dict):
        na = result["novelty_analysis"]
        print()
        print("=" * 60)
        print(f"Session: {result['session']['id']}")
        print(f"Steps: {result['session']['totalSteps']} | "
              f"Duration: {result['session']['duration_sec']:.1f}s | "
              f"FPS: {result['session']['fps']:.0f}")
        print()
        print(f"Overall Novelty Score: {na['overall_novelty_score']:.3f} "
              f"({ExplorationSession._get_rating(na['overall_novelty_score'])})")
        print()
        print(f"  Exploration:    {na['exploration_score']['total']:.3f}")
        ec = na['exploration_score']['components']
        print(f"    Coverage:     {ec['area_coverage']['score']:.3f} "
              f"({ec['area_coverage']['coverage_pct']})")
        print(f"    Path Div.:    {ec['path_diversity']['score']:.3f}")
        print()
        print(f"  Discovery:      {na['discovery_score']['total']:.3f}")
        dc = na['discovery_score']['components']
        print(f"    Items:        {dc['items_discovered']['count']}")
        print(f"    Secrets:      {dc['secrets_found']['found']}/{dc['secrets_found']['total']}")
        print()
        print(f"  Behavioral:     {na['behavioral_novelty']['total']:.3f}")
        bc = na['behavioral_novelty']['components']
        pe = bc['prediction_error_novelty']['detail']
        print(f"    Action Div.:  {bc['action_diversity']['score']:.3f}")
        print(f"    Pred Error:   {bc['prediction_error_novelty']['score']:.3f} "
              f"(mean={pe.get('mean', 0):.4f}, trend={pe.get('trend', 'N/A')})")
        print()
        print(f"  Efficiency:     {na['efficiency_score']['total']:.3f}")
        print("=" * 60)


# ============================================================================
# 内置 Agent
# ============================================================================

class RandomAgent:
    """随机探索 Agent"""
    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def decide(self, state: GameSnapshot) -> List[int]:
        action = [0] * self.action_dim
        # 随机选 1-2 个按钮
        n_press = np.random.randint(1, 3)
        indices = np.random.choice(self.action_dim, n_press, replace=False)
        for i in indices:
            action[i] = 1
        return action

    def get_info(self) -> Dict:
        return {"name": "RandomAgent", "type": "random"}


class ForwardOnlyAgent:
    """只会往前走的 Agent（测试用）"""
    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def decide(self, state: GameSnapshot) -> List[int]:
        action = [0] * self.action_dim
        action[0] = 1  # MOVE_FORWARD
        # 偶尔转一下
        if np.random.random() < 0.1:
            action[4] = 1 if np.random.random() < 0.5 else 5  # TURN_LEFT or TURN_RIGHT
        return action

    def get_info(self) -> Dict:
        return {"name": "ForwardOnlyAgent", "type": " scripted"}


# ============================================================================
# 报告生成
# ============================================================================

def generate_markdown_report(result: Dict) -> str:
    """生成 Markdown 格式的分析报告"""
    s = result["session"]
    na = result["novelty_analysis"]
    rating = result["rating"]

    lines = [
        "# World Explorer Benchmark Report\n",
        "## Session Information\n",
        f"| Property | Value |",
        f"|----------|-------|",
        f"| **Session ID** | {s['id']} |",
        f"| **Scenario** | {result['environment']['scenario']} |",
        f"| **Start Time** | {s['startTime']} |",
        f"| **Duration** | {s['duration_sec']:.1f}s |",
        f"| **Total Steps** | {s['totalSteps']} |",
        f"| **FPS** | {s['fps']:.0f} |",
        "",
    ]

    # Agent 信息
    agent = result.get("agent_info", {})
    if agent:
        lines += [
            "## Agent Information\n",
            f"- **Name**: {agent.get('name', 'Unknown')}",
            f"- **Type**: {agent.get('type', 'Unknown')}",
            "",
        ]

    # 新颖性分析
    lines += [
        "---\n",
        "## Novelty Analysis\n",
        f"### Overall Score: **{na['overall_novelty_score']:.3f}** ({rating})\n",
    ]

    # 探索分数
    exp = na["exploration_score"]
    ec = exp["components"]
    lines += [
        f"### Exploration Score: {exp['total']:.3f}\n",
        "| Metric | Score | Detail |",
        "|--------|-------|--------|",
        f"| Area Coverage | {ec['area_coverage']['score']:.3f} | {ec['area_coverage']['coverage_pct']} |",
        f"| Zone Discovery | {ec['zone_discovery']['score']:.3f} | {ec['zone_discovery']['zones_visited']}/{ec['zone_discovery']['total_zones']} |",
        f"| Secret Discovery | {ec['secret_discovery']['score']:.3f} | {ec['secret_discovery']['secrets_found']}/{ec['secret_discovery']['total_secrets']} |",
        f"| Path Diversity | {ec['path_diversity']['score']:.3f} | entropy={ec['path_diversity']['entropy']:.2f} |",
        "",
    ]

    # 发现分数
    disc = na["discovery_score"]
    dc = disc["components"]
    lines += [
        f"### Discovery Score: {disc['total']:.3f}\n",
        f"- Items discovered: {dc['items_discovered']['count']}",
        f"- Secrets found: {dc['secrets_found']['found']}/{dc['secrets_found']['total']}",
        f"- Weapons found: {dc['weapons_found']['found']}",
        "",
    ]

    # 行为新颖性
    beh = na["behavioral_novelty"]
    bc = beh["components"]
    pe = bc["prediction_error_novelty"]["detail"]
    lines += [
        f"### Behavioral Novelty: {beh['total']:.3f}\n",
        f"- Action diversity: {bc['action_diversity']['score']:.3f} (buttons: {bc['action_diversity']['buttons_used']})",
        f"- Sequence diversity: {bc['sequence_diversity']['score']:.3f} ({bc['sequence_diversity']['unique_sequences']} unique)",
        f"- Prediction error: {bc['prediction_error_novelty']['score']:.3f} (mean={pe.get('mean', 0):.4f}, trend={pe.get('trend', 'N/A')})",
        "",
    ]

    # 效率分数
    eff = na["efficiency_score"]
    if eff.get("components"):
        efc = eff["components"]
        lines += [
            f"### Efficiency Score: {eff['total']:.3f}\n",
            f"- Discovery density: {efc.get('discovery_density', {}).get('discoveries_per_100_steps', 0):.1f}/100 steps",
            "",
        ]

    # 首次发现时间线
    timeline = eff.get("discovery_timeline", [])
    if timeline:
        lines += [
            "### Discovery Timeline\n",
            "| Step | Type | Detail |",
            "|------|------|--------|",
        ]
        for t in timeline[:20]:  # 最多显示 20 条
            lines.append(f"| {t['step']} | {t['type']} | {t['detail']} |")
        lines.append("")

    # 事件统计
    events = result.get("events", [])
    if events:
        event_types = Counter(e["type"] for e in events)
        lines += [
            "---\n",
            "## Event Statistics\n",
            "| Event Type | Count |",
            "|------------|-------|",
        ]
        for etype, count in event_types.most_common():
            lines.append(f"| {etype} | {count} |")
        lines.append("")

    lines.append(f"\n---\n*Report generated at {datetime.now().isoformat()}*\n")
    return "\n".join(lines)


# ============================================================================
# 导出
# ============================================================================

def export_result(result: Dict, output_dir: str):
    """导出 JSON + Markdown 报告"""
    os.makedirs(output_dir, exist_ok=True)
    session_id = result["session"]["id"]

    # JSON
    json_path = os.path.join(output_dir, f"{session_id}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(f"  JSON: {json_path}")

    # Markdown 报告
    md_path = os.path.join(output_dir, f"{session_id}_report.md")
    report = generate_markdown_report(result)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report: {md_path}")

    return json_path, md_path


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="VizDoom World Explorer Benchmark - Real Environment Data Collection"
    )
    parser.add_argument("--scenario", "-s", default="defend_the_center",
                        choices=list(BUILTIN_SCENARIOS.keys()),
                        help="VizDoom scenario name")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Custom scenario config path (.cfg)")
    parser.add_argument("--wad", "-w", type=str, default=None,
                        help="Custom WAD map path")
    parser.add_argument("--steps", "-n", type=int, default=2100,
                        help="Max steps per episode")
    parser.add_argument("--episodes", "-e", type=int, default=1,
                        help="Number of episodes to run")
    parser.add_argument("--output", "-o", default="outputs",
                        help="Output directory")
    parser.add_argument("--window", action="store_true",
                        help="Show VizDoom window (for human observation)")
    parser.add_argument("--agent", default="random",
                        choices=["random", "forward_only"],
                        help="Agent type")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--snapshot-interval", type=int, default=10,
                        help="Save state snapshot every N steps")
    parser.add_argument("--secrets", type=int, default=0,
                        help="Total secrets in map (for scoring)")
    parser.add_argument("--zones", type=int, default=6,
                        help="Total zones in map (for scoring)")

    args = parser.parse_args()

    print("=" * 60)
    print("VizDoom World Explorer Benchmark")
    print("Real Environment Data Collection")
    print("=" * 60)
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

    # 创建 Agent
    action_dim = env.get_action_dim()
    if args.agent == "random":
        agent = RandomAgent(action_dim)
    elif args.agent == "forward_only":
        agent = ForwardOnlyAgent(action_dim)
    else:
        agent = RandomAgent(action_dim)

    # 运行多个 episode
    all_results = []
    for ep in range(args.episodes):
        if args.episodes > 1:
            print(f"\n--- Episode {ep + 1}/{args.episodes} ---\n")

        session = ExplorationSession(
            env=env,
            agent=agent,
            session_name=f"{args.scenario}_ep{ep}",
            total_secrets=args.secrets,
            total_zones=args.zones,
        )

        result = session.run(
            max_steps=args.steps,
            snapshot_interval=args.snapshot_interval,
            verbose=True,
        )

        all_results.append(result)

        # 导出
        json_path, md_path = export_result(result, args.output)
        print(f"\n  Saved to: {json_path}")

    # 汇总
    if len(all_results) > 1:
        scores = [r["novelty_analysis"]["overall_novelty_score"] for r in all_results]
        print(f"\n{'=' * 60}")
        print(f"All episodes done. Scores: {[f'{s:.3f}' for s in scores]}")
        print(f"Average: {np.mean(scores):.3f}")
        print(f"{'=' * 60}")

    env.close()


if __name__ == "__main__":
    main()
