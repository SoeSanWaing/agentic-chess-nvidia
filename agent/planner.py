"""Lightweight strategic planner for a chess agent.

A "plan" here is a high-level intent for the current phase of the game
(e.g. "develop pieces and castle", "create a passed pawn"). It is derived
from the position + opening and is used only to enrich the LLM prompt. This
mirrors the soccer planner's role (sub-goals that bias behavior) without
pretending to be a real search engine - Stockfish handles tactics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import chess

from chess_server.state import GamePhase, classify_phase


@dataclass
class Plan:
    """A phase-appropriate strategic intent."""

    description: str
    phase: GamePhase


class Planner:
    """Produces a phase-appropriate plan from the position."""

    def evaluate(self, board: chess.Board, opening_name: Optional[str] = None) -> Plan:
        phase = classify_phase(board)
        if phase == GamePhase.OPENING:
            if opening_name:
                desc = f"Follow {opening_name}: develop minor pieces, control the center, castle early."
            else:
                desc = "Develop minor pieces, control the center, and castle early."
        elif phase == GamePhase.MIDDLEGAME:
            desc = "Improve your worst piece, create threats, and look for tactics while keeping your king safe."
        else:  # ENDGAME
            desc = "Activate your king, push passed pawns, and convert any material edge."
        return Plan(description=desc, phase=phase)
