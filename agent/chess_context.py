"""Position context builder for the LLM prompt (replaces soccer's spatial.py).

Summarizes the current position in plain text so the LLM has useful grounding:
material balance, phase, whether in check, the opening (if known), the current
plan, opponent-adaptation hints, and a short memory summary. Kept within a
small token budget.
"""

from __future__ import annotations

from typing import List, Optional

import chess

from agent.episodic_memory import EpisodicMemory
from chess_server.state import classify_phase

_PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}


def material_balance(board: chess.Board) -> int:
    """Material in pawns from White's perspective (positive = White ahead)."""
    total = 0
    for piece in board.piece_map().values():
        v = _PIECE_VALUES[piece.piece_type]
        total += v if piece.color == chess.WHITE else -v
    return total


def summarize_memory(memory: EpisodicMemory, n: int = 3) -> str:
    recent = memory.get_recent(n)
    if not recent:
        return ""
    parts = []
    for ep in recent:
        eff = f"{ep.effectiveness:.0%}" if ep.effectiveness is not None else "n/a"
        parts.append(f"ply {ep.ply}: {ep.move_uci} (effectiveness {eff})")
    return "Recent moves — " + "; ".join(parts)


def build_context(
    board: chess.Board,
    *,
    opening_name: Optional[str],
    plan_description: Optional[str],
    adaptation_hints: Optional[List[str]] = None,
    memory_summary: str = "",
    engine_hint: Optional[str] = None,
    recent_sans: Optional[List[str]] = None,
) -> str:
    """Assemble the agentic context string for the prompt.

    Args:
        engine_hint: Optional SAN/UCI of a strong candidate move (from
            Stockfish) the model should consider but may override.
        recent_sans: Recent moves by THIS side, used to warn against shuffling
            the same piece back and forth / repeating the position.
    """
    mb = material_balance(board)
    mb_text = (
        "even material" if mb == 0
        else f"White is up {mb}" if mb > 0
        else f"Black is up {-mb}"
    )
    lines = [
        "POSITION SUMMARY:",
        f"- Phase: {classify_phase(board).value}",
        f"- Material: {mb_text} (pawns, White's perspective)",
        f"- In check: {'yes' if board.is_check() else 'no'}",
    ]
    if opening_name:
        lines.append(f"- Opening: {opening_name}")
    if plan_description:
        lines.append(f"PLAN: {plan_description}")
    if engine_hint:
        lines.append(
            f"ENGINE SUGGESTION: a strong candidate move is {engine_hint}. "
            "Consider it; play it unless you see something clearly better."
        )
    if recent_sans:
        lines.append(
            "YOUR RECENT MOVES: " + ", ".join(recent_sans) + ". "
            "Do NOT shuffle the same piece back and forth or repeat the "
            "position — make progress with a different, purposeful move."
        )
    if adaptation_hints:
        lines.append("ADAPTATION:")
        for h in adaptation_hints:
            lines.append(f"- {h}")
    if memory_summary:
        lines.append(memory_summary)
    return "\n".join(lines)


DEFAULT_SYSTEM_PROMPT = (
    "You are a strong chess player. You are given a FEN position, the side to "
    "move, and the list of legal moves in UCI notation.\n"
    "First THINK step by step about the best move: check captures, checks, and "
    "threats; keep your king safe; develop toward active squares; and look for "
    "the move that most improves your position.\n"
    "Play purposefully: develop pieces, control the center, and create threats "
    "or attack the opponent's king. Do NOT move the same piece back and forth "
    "and do NOT repeat the same position — that wastes the game and risks a "
    "draw by repetition. Each move should make real progress.\n"
    "If an ENGINE SUGGESTION is provided, treat it as a strong candidate and "
    "prefer it unless you clearly see a better move.\n"
    "Then choose exactly ONE move from the legal list. Reply with the move on "
    "its own line as 'MOVE: <uci>' (e.g. MOVE: e2e4, or MOVE: e7e8q to "
    "promote), optionally followed by 'WHY: <one short sentence>'. "
    "Never pick a move that is not in the legal list."
)
