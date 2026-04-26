"""状态新颖性 ground-truth 追踪（从 v3 重构）"""

from typing import Dict, List, Set, Tuple

from ..envs.base_env import Observation
from ..config import GRID_CELL_SIZE


class StateNoveltyTracker:
    """基于游戏状态变量的新颖性检测（作为 ground-truth label）"""

    def __init__(self, grid_cell_size: int = GRID_CELL_SIZE):
        self.grid_cell_size = grid_cell_size
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.seen_weapons: Set[int] = set()
        self.prev_kill = 0
        self.prev_item = 0
        self.prev_secret = 0

    def init(self, obs: Observation):
        m = obs.metadata
        cell = self._to_cell(m)
        self.visited_cells.add(cell)
        self.seen_weapons.add(m.get("weapon", 0))
        self.prev_kill = m.get("kill_count", 0)
        self.prev_item = m.get("item_count", 0)
        self.prev_secret = m.get("secret_count", 0)

    def check(self, obs: Observation) -> Tuple[bool, List[str]]:
        m = obs.metadata
        reasons: List[str] = []

        cell = self._to_cell(m)
        if cell not in self.visited_cells:
            self.visited_cells.add(cell)
            reasons.append("new_area")

        weapon = m.get("weapon", 0)
        if weapon not in self.seen_weapons:
            self.seen_weapons.add(weapon)
            reasons.append("new_weapon")

        item_count = m.get("item_count", 0)
        if item_count > self.prev_item:
            reasons.append("item_picked")
        self.prev_item = item_count

        secret_count = m.get("secret_count", 0)
        if secret_count > self.prev_secret:
            reasons.append("secret_found")
        self.prev_secret = secret_count

        kill_count = m.get("kill_count", 0)
        if kill_count > self.prev_kill:
            reasons.append("enemy_killed")
        self.prev_kill = kill_count

        return (len(reasons) > 0, reasons)

    def _to_cell(self, metadata: Dict) -> Tuple[int, int]:
        pos = metadata.get("position", {})
        return (
            int(pos.get("x", 0)) // self.grid_cell_size,
            int(pos.get("y", 0)) // self.grid_cell_size,
        )

    def get_stats(self) -> Dict:
        return {
            "unique_cells": len(self.visited_cells),
            "weapons_seen": sorted(self.seen_weapons),
        }
