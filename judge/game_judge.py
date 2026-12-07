"""Game-level judging: walk a move history and produce feedback per ply.

Reads the game history (list of records with fen_before + uci), judges each
move with ``MoveJudge``, and returns the list of ``MoveFeedback``. Optionally
posts each feedback item to the server's POST /api/feedback endpoint so the
dashboard can display annotations.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional

import requests

import config
from judge.engine import JudgeEngine
from judge.pipeline import MoveFeedback, MoveJudge
from judge.reviewer import Reviewer

logger = logging.getLogger("judge")


def judge_history(
    history: List[dict],
    *,
    engine: Optional[JudgeEngine] = None,
    reviewer: Optional[Reviewer] = None,
    on_feedback: Optional[Callable[[MoveFeedback], None]] = None,
) -> List[MoveFeedback]:
    """Judge every move in ``history``.

    Each history item must contain at least ``fen_before`` and ``uci`` and
    (optionally) ``ply`` and ``color``. Returns the feedback list in order.

    If ``engine`` is None, a JudgeEngine is created and closed internally.
    """
    own_engine = engine is None
    eng = engine or JudgeEngine().open()
    judge = MoveJudge(engine=eng, reviewer=reviewer or Reviewer())

    out: List[MoveFeedback] = []
    san_history: List[str] = []
    try:
        for idx, rec in enumerate(history, start=1):
            fen_before = rec.get("fen_before")
            uci = rec.get("uci")
            if not fen_before or not uci:
                continue
            ply = int(rec.get("ply", idx))
            # Build the running SAN sequence so opening lookup works.
            san = rec.get("san")
            if san:
                san_history.append(san)
            fb = judge.judge_move(fen_before, uci, ply=ply, san_history=list(san_history))
            # Prefer the recorded color if present.
            if rec.get("color"):
                fb.color = rec["color"]
            out.append(fb)
            if on_feedback is not None:
                on_feedback(fb)
    finally:
        if own_engine:
            eng.close()
    return out


def post_feedback(server_ip: str, feedback: MoveFeedback) -> bool:
    """POST one feedback item to the server. Returns True on success."""
    url = config.build_url(server_ip, "feedback")
    try:
        resp = requests.post(url, json=feedback.to_api_dict(), timeout=config.REQUEST_TIMEOUT)
        return 200 <= resp.status_code < 300
    except requests.RequestException as e:
        logger.warning("post_feedback failed: %s", e)
        return False
