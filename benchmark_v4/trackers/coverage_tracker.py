"""覆盖率统计追踪器"""

from typing import Dict, List, Set, Tuple

from ..envs.base_env import Observation
from ..config import GRID_CELL_SIZE


class CoverageTracker:
    """追踪探索覆盖率统计。"""

    def __init__(self, grid_cell_size: int = GRID_CELL_SIZE):
        self.grid_cell_size = grid_cell_size
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.total_steps = 0
        self.new_cell_steps: List[int] = []  # 发现新格子的步数

    def update(self, obs: Observation, step: int):
        self.total_steps = step + 1
        pos = obs.metadata.get("position", {})
        cell = (
            int(pos.get("x", 0)) // self.grid_cell_size,
            int(pos.get("y", 0)) // self.grid_cell_size,
        )
        if cell not in self.visited_cells:
            self.visited_cells.add(cell)
            self.new_cell_steps.append(step)

    def get_stats(self) -> Dict:
        n_cells = len(self.visited_cells)
        return {
            "unique_cells": n_cells,
            "total_steps": self.total_steps,
            "cells_per_100_steps": round(n_cells / max(self.total_steps, 1) * 100, 2),
            "discovery_timeline": self.new_cell_steps[-20:] if self.new_cell_steps else [],
        }
