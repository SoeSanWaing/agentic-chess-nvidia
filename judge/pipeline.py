"""Per-move judge feedback pipeline.

Combines the four judge components into a single ``MoveFeedback`` for each move:

    engine (Stockfish)  -> objective eval before/after + best move
    classifier          -> label (Excellent/.../Blunder)  [the ONLY source of the label]
    opening_book        -> opening name + in-book flag
    reviewer            -> one-sentence human reason (LLM or template)

Key invariant: the numeric label comes solely from the classifier, which is fed
only engine numbers. The reviewer writes prose but never changes the label.

Usage:
    with JudgeEngine() as eng:
        judge = MoveJudge(engine=eng, reviewer=Reviewer())
        fb = judge.judge_move(fen_before, played_uci)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import chess

from judge.classifier import Classification, Label, classify_move
from judge.engine import JudgeEngine
from judge.opening_book import lookup_opening
from judge.reviewer import Reviewer

logger = logging.getLogger("judge")


@dataclass
class MoveFeedback:
    """Complete feedback for one played move."""

    ply: int
    color: str                    # "White" or "Black"
    san: str
    uci: str
    label: str                    # from the classifier only
    centipawn_loss: Optional[int]
    best_move_uci: Optional[str]
    best_move_san: Optional[str]
    opening: Optional[str]
    in_book: bool
    phase: str
    reason: str
    reduced_accuracy: bool        # True if engine was in heuristic mode

    def to_api_dict(self) -> dict:
        """Shape for POST /api/feedback (FeedbackItem)."""
        return {
            "ply": self.ply,
            "label": self.label,
            "centipawn_loss": self.centipawn_loss,
            "best_move": self.best_move_san or self.best_move_uci,
            "opening": self.opening,
            "reason": self.reason,
        }


class MoveJudge:
    """Produces MoveFeedback for a move, grounding prose in engine numbers."""

    def __init__(self, engine: JudgeEngine, reviewer: Optional[Reviewer] = None):
        self.engine = engine
        self.reviewer = reviewer or Reviewer()

    def judge_move(
        self,
        fen_before: str,
        played_uci: str,
        ply: int = 0,
        san_history: Optional[list] = None,
    ) -> MoveFeedback:
        """Judge a single move played from ``fen_before``.

        Args:
            fen_before: FEN of the position BEFORE the move.
            played_uci: The move that was played, in UCI.
            ply: 1-based half-move number (for ordering in the UI).
            san_history: Optional SAN move list from the start up to and
                INCLUDING this move. When provided, opening recognition works
                even though ``fen_before`` carries no move stack. When omitted,
                opening is inferred from this single move only.
        """
        board = chess.Board(fen_before)
        mover_is_white = board.turn == chess.WHITE
        color = "White" if mover_is_white else "Black"

        from chess_server.state import classify_phase

        phase = classify_phase(board).value

        # Engine eval of the BEFORE position (best play) + best move.
        ev_before = self.engine.evaluate(board)
        best_uci = ev_before.best_move
        best_san = self._safe_san(board, best_uci)

        # Apply the played move and evaluate AFTER.
        move = chess.Move.from_uci(played_uci)
        played_san = self._safe_san(board, played_uci)
        only_legal = board.legal_moves.count() == 1
        board.push(move)
        ev_after = self.engine.evaluate(board)

        # Opening context for the line reached AFTER this move. Use the full
        # SAN history if supplied; otherwise fall back to just the played SAN.
        sans = san_history if san_history is not None else [played_san]
        opening_info = lookup_opening(board, san_sequence=sans)

        # Classify using ONLY engine numbers.
        classification: Classification = classify_move(
            eval_before_white=ev_before.score_cp,
            eval_after_white=ev_after.score_cp,
            mover_is_white=mover_is_white,
            played_uci=played_uci,
            best_uci=best_uci,
            in_book=opening_info.in_book,
            only_legal_move=only_legal,
            mate_before=ev_before.mate,
            mate_after=ev_after.mate,
        )

        # Prose reason (LLM or template) - does NOT change the label.
        reason = self.reviewer.reason_for_move(
            san=played_san,
            label=classification.label.value,
            centipawn_loss=classification.centipawn_loss,
            best_move_san=best_san,
            opening=opening_info.name,
            phase=phase,
        )

        reduced = ev_before.reduced_accuracy or ev_after.reduced_accuracy

        return MoveFeedback(
            ply=ply,
            color=color,
            san=played_san,
            uci=played_uci,
            label=classification.label.value,
            centipawn_loss=classification.centipawn_loss,
            best_move_uci=best_uci,
            best_move_san=best_san,
            opening=opening_info.name,
            in_book=opening_info.in_book,
            phase=phase,
            reason=reason,
            reduced_accuracy=reduced,
        )

    @staticmethod
    def _safe_san(board: chess.Board, uci: Optional[str]) -> Optional[str]:
        if not uci:
            return None
        try:
            return board.san(chess.Move.from_uci(uci))
        except Exception:
            return uci
