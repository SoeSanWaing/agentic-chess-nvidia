"""Reflection engine: evaluate how good the agent's last move turned out.

After a move, once we know the engine eval before and after (from the agent's
own perspective), we can score effectiveness in [0, 1]. This mirrors the
soccer reflection engine (did the action improve my situation?). The result
is attached to the most recent episode and can nudge the planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ReflectionResult:
    """Outcome of reflecting on a move.

    Attributes:
        effectiveness_score: 0 (terrible) .. 1 (excellent), from the mover's POV.
        eval_delta_cp: Change in eval from the mover's POV (positive = improved).
        note: Short human-readable note.
    """

    effectiveness_score: float
    eval_delta_cp: int
    note: str


class ReflectionEngine:
    """Scores a move by the centipawn swing it caused (mover's perspective)."""

    def evaluate(
        self,
        eval_before_white: Optional[int],
        eval_after_white: Optional[int],
        mover_is_white: bool,
    ) -> Optional[ReflectionResult]:
        """Return a ReflectionResult, or None if evals are unavailable."""
        if eval_before_white is None or eval_after_white is None:
            return None

        before = eval_before_white if mover_is_white else -eval_before_white
        after = eval_after_white if mover_is_white else -eval_after_white
        delta = after - before  # positive = the move improved the mover's eval

        # Map delta (cp) to [0, 1] with a smooth-ish piecewise scale.
        # delta >= +50  -> >= 0.8 (clearly good / kept advantage)
        # delta ~ 0      -> ~0.6  (held steady; expected best play loses ~0)
        # delta <= -200  -> ~0.0  (blundered)
        if delta >= 50:
            score = 0.9
        elif delta >= 0:
            score = 0.6 + 0.3 * (delta / 50.0)
        elif delta > -200:
            score = 0.6 * (1.0 + delta / 200.0)  # linear down to 0 at -200
        else:
            score = 0.0
        score = max(0.0, min(1.0, score))

        if delta >= 0:
            note = "Move held or improved the position."
        elif delta > -100:
            note = "Move lost a little; acceptable."
        else:
            note = "Move worsened the position significantly."

        return ReflectionResult(effectiveness_score=score, eval_delta_cp=int(delta), note=note)
