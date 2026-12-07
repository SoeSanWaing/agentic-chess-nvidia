"""End-of-game review builder.

Aggregates the per-move feedback already produced during the game into a
detailed per-side review: opening, move-quality counts, accuracy %, average
centipawn loss, the biggest blunder (with the engine's better move), key
turning points, and concrete improvement advice. It also produces a per-side
centipawn-loss series for the evaluation chart.

Everything here is derived from OBJECTIVE engine numbers. The Reviewer turns
the aggregates into prose (LLM if available, else a template); it never invents
facts and never changes a label.

``build_game_review`` accepts any sequence of move objects exposing (duck-typed
for both AnnotatedMove and MoveFeedback): ``ply``, ``color``, ``san``,
``label``, ``centipawn_loss``, ``best_move_san``, ``opening``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from judge.reviewer import Reviewer

_GOOD_LABELS = ("Best", "Excellent", "Good", "Book", "Forced")
# Centipawn loss above which a move is a "turning point" worth highlighting.
_TURNING_POINT_CP = 150


def _getattr(obj: Any, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _accuracy_from_avg_loss(avg_loss: Optional[float]) -> Optional[float]:
    """Map average centipawn loss to an accuracy percentage (0-100).

    Uses a smooth exponential curve similar in spirit to popular chess sites:
    0 cp loss -> 100%, larger average loss -> lower accuracy. This is a
    readable summary metric, not an official rating.
    """
    if avg_loss is None:
        return None
    # 100 * exp(-avg_loss / 190), clamped to [0, 100]. ~0cp->100, ~50cp->77,
    # ~100cp->59, ~200cp->35.
    acc = 100.0 * math.exp(-max(0.0, avg_loss) / 190.0)
    return round(max(0.0, min(100.0, acc)), 1)


def _side_stats(moves: List[Any], side: str) -> Dict[str, Any]:
    side_moves = [m for m in moves if _getattr(m, "color") == side]

    counts = {k: 0 for k in ("Best", "Excellent", "Good", "Inaccuracy", "Mistake", "Blunder", "Book", "Forced")}
    for m in side_moves:
        lbl = _getattr(m, "label")
        if lbl in counts:
            counts[lbl] += 1

    losses = [
        _getattr(m, "centipawn_loss") or 0
        for m in side_moves
        if _getattr(m, "centipawn_loss") is not None
    ]
    avg_loss: Optional[float] = (sum(losses) / len(losses)) if losses else None
    accuracy = _accuracy_from_avg_loss(avg_loss)

    # Costliest move = largest centipawn loss.
    worst = None
    worst_loss = -1
    for m in side_moves:
        cl = _getattr(m, "centipawn_loss")
        if cl is not None and cl > worst_loss:
            worst_loss = cl
            worst = m

    # Turning points: moves that lost a lot of evaluation.
    turning_points = []
    for m in side_moves:
        cl = _getattr(m, "centipawn_loss")
        if cl is not None and cl >= _TURNING_POINT_CP:
            move_no = (_getattr(m, "ply", 0) + 1) // 2
            turning_points.append({
                "move_no": move_no,
                "san": _getattr(m, "san"),
                "label": _getattr(m, "label"),
                "centipawn_loss": cl,
                "better_move": _getattr(m, "best_move_san"),
            })
    turning_points.sort(key=lambda t: t["centipawn_loss"], reverse=True)

    opening = None
    for m in moves:
        name = _getattr(m, "opening")
        if name:
            opening = name
            break

    return {
        "side": side,
        "opening": opening,
        "counts": counts,
        "blunders": counts["Blunder"],
        "mistakes": counts["Mistake"],
        "inaccuracies": counts["Inaccuracy"],
        "good_moves": counts["Best"] + counts["Excellent"] + counts["Good"],
        "best_moves": counts["Best"],
        "avg_loss": round(avg_loss, 1) if avg_loss is not None else None,
        "accuracy": accuracy,
        "worst_move_san": _getattr(worst, "san") if worst is not None else None,
        "worst_label": _getattr(worst, "label") if worst is not None else None,
        "worst_loss": worst_loss if worst is not None else None,
        "worst_better_move": _getattr(worst, "best_move_san") if worst is not None else None,
        "turning_points": turning_points[:3],
        "move_count": len(side_moves),
    }


def _advice(stats: Dict[str, Any]) -> List[str]:
    advice: List[str] = []
    if stats["blunders"] > 0:
        advice.append("before each move, check for hanging pieces and opponent threats (checks, captures)")
    if stats["mistakes"] + stats["inaccuracies"] >= 3:
        advice.append("slow down in sharp positions and compare at least two candidate moves")
    if stats["avg_loss"] is not None and stats["avg_loss"] > 80:
        advice.append("prioritise safe, active moves and aim for the engine's top choices")
    if stats["opening"]:
        advice.append(f"study the main ideas of the {stats['opening']} to start the game more smoothly")
    if not advice:
        advice.append("keep playing principled moves; this side stayed close to best play")
    return advice


def loss_series(moves: List[Any], side: str, cap: int = 500) -> Dict[str, List[int]]:
    """Per-side centipawn-loss series for the chart.

    Returns {"move_no": [...], "loss": [...]} where loss is clamped to ``cap``
    so a single huge blunder doesn't flatten the rest of the chart.
    """
    xs: List[int] = []
    ys: List[int] = []
    for m in moves:
        if _getattr(m, "color") != side:
            continue
        cl = _getattr(m, "centipawn_loss")
        move_no = (_getattr(m, "ply", 0) + 1) // 2
        xs.append(move_no)
        ys.append(min(int(cl), cap) if cl is not None else 0)
    return {"move_no": xs, "loss": ys}


def build_game_review(
    moves: List[Any],
    final_snapshot: Optional[dict] = None,
    reviewer: Optional[Reviewer] = None,
) -> Dict[str, Any]:
    """Build a detailed per-side review dict.

    Returns:
        {
          "result": <result string or None>,
          "White": {"summary", "stats", "advice", "series"},
          "Black": {"summary", "stats", "advice", "series"},
        }
    """
    reviewer = reviewer or Reviewer()
    result = (final_snapshot or {}).get("result")

    review: Dict[str, Any] = {"result": result}
    for side in ("White", "Black"):
        stats = _side_stats(moves, side)
        advice = _advice(stats)
        summary = reviewer.summarize_side(
            side=side,
            opening=stats["opening"],
            worst_label=stats["worst_label"],
            worst_move_san=stats["worst_move_san"],
            blunders=stats["blunders"],
            mistakes=stats["mistakes"],
            avg_loss=stats["avg_loss"],
            advice_points=advice,
        )
        review[side] = {
            "summary": summary,
            "stats": stats,
            "advice": advice,
            "series": loss_series(moves, side),
        }
    return review
