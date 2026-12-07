"""Opponent-adaptation tracker.

Observes the opponent's moves and surfaces simple, honest adaptation hints
(e.g. "opponent plays aggressively - watch for sacrifices"). Mirrors the
soccer StrategyTracker's role of turning observed opponent behavior into
prompt hints. Kept deliberately simple and rule-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import chess


@dataclass
class OpponentProfile:
    """Running tally of observed opponent tendencies."""

    captures: int = 0
    checks: int = 0
    queen_moves: int = 0
    castled: bool = False
    total: int = 0

    def hints(self) -> List[str]:
        out: List[str] = []
        if self.total == 0:
            return out
        if self.captures / self.total > 0.4:
            out.append("Opponent trades/captures often - watch piece safety before capturing back.")
        if self.checks / max(1, self.total) > 0.25:
            out.append("Opponent gives frequent checks - keep your king safe and avoid loose pieces.")
        if self.queen_moves / self.total > 0.3:
            out.append("Opponent moves the queen early/often - look to develop with tempo against it.")
        if not self.castled and self.total >= 8:
            out.append("Opponent hasn't castled - consider opening lines toward their king.")
        return out


class StrategyTracker:
    """Builds an OpponentProfile from the opponent's moves on a board."""

    def __init__(self) -> None:
        self.profile = OpponentProfile()

    def observe(self, board_before: chess.Board, move: chess.Move) -> None:
        """Record one opponent move (evaluated on the position before it)."""
        self.profile.total += 1
        if board_before.is_capture(move):
            self.profile.captures += 1
        piece = board_before.piece_at(move.from_square)
        if piece is not None and piece.piece_type == chess.QUEEN:
            self.profile.queen_moves += 1
        if board_before.is_castling(move):
            self.profile.castled = True
        # Does the move give check? Test on a copy.
        tmp = board_before.copy(stack=False)
        tmp.push(move)
        if tmp.is_check():
            self.profile.checks += 1

    def get_hints(self) -> List[str]:
        return self.profile.hints()
