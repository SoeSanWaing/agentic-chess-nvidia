"""Episodic memory for a chess agent.

Stores past positions, the move chosen, and how effective it turned out to be
(filled in later by reflection once the next position's eval is known). Mirrors
the soccer agent's EpisodicMemory but with chess fields.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional


@dataclass
class Episode:
    """One recorded decision."""

    ply: int
    fen_before: str
    move_uci: str
    rationale: str
    eval_before_cp: Optional[int] = None   # White POV, cp
    eval_after_cp: Optional[int] = None    # White POV, cp
    effectiveness: Optional[float] = None  # 0..1, filled by reflection


class EpisodicMemory:
    """Bounded FIFO store of recent episodes."""

    def __init__(self, capacity: int = 50) -> None:
        self._episodes: Deque[Episode] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._episodes)

    def add(self, episode: Episode) -> None:
        self._episodes.append(episode)

    def get_recent(self, n: int) -> List[Episode]:
        """Return up to the last ``n`` episodes, most recent last."""
        if n <= 0:
            return []
        return list(self._episodes)[-n:]

    def all(self) -> List[Episode]:
        return list(self._episodes)
