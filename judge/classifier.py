"""Move classification (Excellent / Good / Mistake / Blunder ...).

This module is PURE and DETERMINISTIC. It takes objective evaluations from the
engine (``judge/engine.py``) and maps the loss caused by a move to a label.
It never calls an LLM - the LLM only writes prose later, it does not decide the
label. That separation is what keeps the grading trustworthy.

How grading works (same idea as chess.com / Lichess)
----------------------------------------------------
For the move actually played by a side:
    loss = eval_before(best for mover) - eval_after(actual, from mover's POV)
where both evals are taken from the MOVER's point of view (higher = better for
the mover). A large positive loss means the move threw away advantage.

Thresholds (centipawns of loss):
    loss <= 10   and move == engine best -> BEST
    loss <= 20                           -> EXCELLENT
    loss <= 50                           -> GOOD
    loss <= 100                          -> INACCURACY
    loss <= 200                          -> MISTAKE
    loss >  200                          -> BLUNDER

Special cases:
    - "book" moves (still in opening theory) are labelled BOOK.
    - If the position before the move had only one legal move, label FORCED.
    - Mate handling: losing a forced mate, or walking into one, is a BLUNDER;
      finding/continuing a mate counts as BEST.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from judge.engine import MATE_SCORE


class Label(str, Enum):
    BEST = "Best"
    EXCELLENT = "Excellent"
    GOOD = "Good"
    INACCURACY = "Inaccuracy"
    MISTAKE = "Mistake"
    BLUNDER = "Blunder"
    BOOK = "Book"
    FORCED = "Forced"


# Loss thresholds in centipawns (upper bound inclusive for each label).
THRESHOLD_BEST = 10
THRESHOLD_EXCELLENT = 20
THRESHOLD_GOOD = 50
THRESHOLD_INACCURACY = 100
THRESHOLD_MISTAKE = 200
# anything above THRESHOLD_MISTAKE is a Blunder


@dataclass
class Classification:
    """Outcome of classifying one move.

    Attributes:
        label: One of the Label values.
        centipawn_loss: How much the move lost vs. the best move (>= 0),
            clamped; None when not applicable (book/forced/mate-only context).
        is_best: True if the played move equals the engine's best move.
    """

    label: Label
    centipawn_loss: Optional[int]
    is_best: bool


def _mover_pov(score_cp_white: int, mover_is_white: bool) -> int:
    """Convert a White-perspective score to the mover's perspective."""
    return score_cp_white if mover_is_white else -score_cp_white


def classify_move(
    eval_before_white: int,
    eval_after_white: int,
    mover_is_white: bool,
    played_uci: str,
    best_uci: Optional[str],
    *,
    in_book: bool = False,
    only_legal_move: bool = False,
    mate_before: Optional[int] = None,
    mate_after: Optional[int] = None,
) -> Classification:
    """Classify a single move from objective engine evaluations.

    Args:
        eval_before_white: Engine eval (White POV, cp) of the position BEFORE
            the move, assuming best play (i.e. the value of the position for
            the side to move if they play the engine's best move).
        eval_after_white: Engine eval (White POV, cp) of the position AFTER the
            move actually played.
        mover_is_white: True if White made this move.
        played_uci: The move actually played (UCI).
        best_uci: The engine's recommended best move (UCI) in the BEFORE
            position, or None if unknown.
        in_book: True if this move is still within opening-book theory.
        only_legal_move: True if the mover had exactly one legal move.
        mate_before: Mate distance (mover POV sign via White POV) before, or None.
        mate_after: Mate distance after, or None.

    Returns:
        A Classification. The numeric label is decided ONLY here.
    """
    is_best = bool(best_uci) and played_uci == best_uci

    # Book and forced moves are not "mistakes" regardless of eval swing.
    if in_book:
        return Classification(Label.BOOK, 0 if is_best else None, is_best)
    if only_legal_move:
        return Classification(Label.FORCED, 0, is_best)

    before_mover = _mover_pov(eval_before_white, mover_is_white)
    after_mover = _mover_pov(eval_after_white, mover_is_white)

    # --- Mate-aware handling -------------------------------------------------
    # If the mover HAD a forced mate (before favored them strongly) but AFTER
    # they no longer do, that's throwing away a win -> Blunder.
    had_mate = before_mover >= MATE_SCORE - 1000
    has_mate = after_mover >= MATE_SCORE - 1000
    walked_into_mate = after_mover <= -(MATE_SCORE - 1000)

    if walked_into_mate and not (before_mover <= -(MATE_SCORE - 1000)):
        # Allowed the opponent a forced mate that wasn't already unavoidable.
        return Classification(Label.BLUNDER, None, is_best)
    if had_mate and not has_mate:
        return Classification(Label.BLUNDER, None, is_best)
    if has_mate and is_best:
        return Classification(Label.BEST, 0, True)

    # --- Centipawn-loss classification --------------------------------------
    # Loss = how much worse the actual position is vs. best play, mover POV.
    loss = before_mover - after_mover
    # A move can't "gain" beyond best; clamp tiny negatives (engine noise) to 0.
    if loss < 0:
        loss = 0

    if is_best and loss <= THRESHOLD_BEST:
        return Classification(Label.BEST, loss, True)
    if loss <= THRESHOLD_EXCELLENT:
        # Not the engine's top choice (or a hair off), but near-perfect.
        return Classification(Label.EXCELLENT, loss, is_best)
    if loss <= THRESHOLD_GOOD:
        return Classification(Label.GOOD, loss, is_best)
    if loss <= THRESHOLD_INACCURACY:
        return Classification(Label.INACCURACY, loss, is_best)
    if loss <= THRESHOLD_MISTAKE:
        return Classification(Label.MISTAKE, loss, is_best)
    return Classification(Label.BLUNDER, loss, is_best)
