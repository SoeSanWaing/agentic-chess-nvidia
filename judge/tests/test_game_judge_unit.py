"""Tests for judging an entire game history."""

import chess

from judge.engine import JudgeEngine
from judge.game_judge import judge_history
from judge.pipeline import MoveFeedback
from judge.reviewer import Reviewer


def _build_history(san_moves):
    """Turn a list of SAN moves into history records (fen_before, uci, color, ply)."""
    board = chess.Board()
    history = []
    for i, san in enumerate(san_moves, start=1):
        fen_before = board.fen()
        move = board.parse_san(san)
        color = "White" if board.turn == chess.WHITE else "Black"
        history.append({
            "ply": i,
            "color": color,
            "san": san,
            "uci": move.uci(),
            "fen_before": fen_before,
        })
        board.push(move)
    return history


def test_judge_history_opening_moves_are_book():
    history = _build_history(["e4", "e5", "Nf3", "Nc6"])
    engine = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    fbs = judge_history(history, engine=engine, reviewer=Reviewer(api_key=""))
    engine.close()

    assert len(fbs) == 4
    assert all(isinstance(f, MoveFeedback) for f in fbs)
    # Early mainline moves are recognized as book.
    assert fbs[0].label == "Book"
    assert fbs[0].opening is not None
    # Colors alternate W, B, W, B.
    assert [f.color for f in fbs] == ["White", "Black", "White", "Black"]
    # Every feedback has a non-empty reason.
    assert all(f.reason for f in fbs)


def test_judge_history_skips_incomplete_records():
    history = [
        {"ply": 1, "uci": "e2e4", "fen_before": chess.Board().fen(), "color": "White"},
        {"ply": 2, "uci": "", "fen_before": "", "color": "Black"},  # incomplete
    ]
    engine = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    fbs = judge_history(history, engine=engine, reviewer=Reviewer(api_key=""))
    engine.close()
    assert len(fbs) == 1
    assert fbs[0].ply == 1


def test_on_feedback_callback_invoked():
    history = _build_history(["e4", "e5"])
    engine = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    seen = []
    judge_history(history, engine=engine, reviewer=Reviewer(api_key=""), on_feedback=seen.append)
    engine.close()
    assert len(seen) == 2
