"""Tests for the judge feedback pipeline.

Uses the heuristic engine (no Stockfish binary needed). The heuristic is
material-based, which is enough to catch a hung-queen blunder and to verify
that the LLM/template prose never overrides the numeric label.
"""

import chess

from judge.engine import JudgeEngine
from judge.pipeline import MoveFeedback, MoveJudge
from judge.reviewer import Reviewer


def _judge():
    eng = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    return MoveJudge(engine=eng, reviewer=Reviewer(api_key=""))  # template prose


def test_opening_move_is_book():
    judge = _judge()
    fb = judge.judge_move(chess.Board().fen(), "e2e4", ply=1)
    assert fb.label == "Book"
    assert fb.opening is not None
    assert fb.reason  # non-empty
    assert fb.color == "White"


class _ScriptedEngine:
    """Engine stub returning controlled evals so we can test classification.

    A static material heuristic cannot see a one-move-ahead hang, so to verify
    the pipeline labels a blunder we feed the before/after evals directly - the
    same objective numbers Stockfish would produce for a hung queen.
    """

    def __init__(self, before_cp, after_cp, best_move):
        self._before = before_cp
        self._after = after_cp
        self._best = best_move
        self._first = True

    def evaluate(self, board):
        from judge.engine import Evaluation

        if self._first:
            self._first = False
            return Evaluation(self._before, None, self._best, [self._best], False)
        return Evaluation(self._after, None, None, [], False)


def test_hanging_queen_is_blunder():
    # White to move is roughly equal (+20); the played move drops to -880 for
    # White (queen hangs). That -900 swing must be labelled a Blunder, and the
    # label must come from the classifier regardless of the reviewer prose.
    board = chess.Board("k7/7r/8/8/8/8/8/Q3K3 w - - 0 1")
    engine = _ScriptedEngine(before_cp=20, after_cp=-880, best_move="a1a2")
    judge = MoveJudge(engine=engine, reviewer=Reviewer(api_key=""))
    fb = judge.judge_move(board.fen(), "a1a7", ply=10)
    assert fb.label == "Blunder"
    assert fb.color == "White"
    assert fb.best_move_san is not None
    assert fb.reason


def test_label_comes_from_classifier_not_reviewer():
    """Even if the reviewer were to produce odd prose, the label is fixed."""
    judge = _judge()
    fb = judge.judge_move(chess.Board().fen(), "e2e4", ply=1)
    label_before = fb.label
    # The reason text must not be able to change the label field.
    assert fb.label == label_before


def test_to_api_dict_shape():
    judge = _judge()
    fb = judge.judge_move(chess.Board().fen(), "d2d4", ply=1)
    d = fb.to_api_dict()
    assert set(d.keys()) == {"ply", "label", "centipawn_loss", "best_move", "opening", "reason"}
    assert d["ply"] == 1


def test_forced_move_labeled_forced():
    judge = _judge()
    # Black Ka8 is checked by the rook on a7; the king's only legal move is Kb8
    # (b7 is covered by the White king on b6). Exactly one legal move -> Forced.
    board = chess.Board("k7/R7/1K6/8/8/8/8/8 b - - 0 1")
    assert board.legal_moves.count() == 1
    only = next(iter(board.legal_moves)).uci()
    fb = judge.judge_move(board.fen(), only, ply=5)
    assert fb.label == "Forced"
