"""Unit tests for the JudgeEngine (heuristic path + mocked Stockfish path)."""

import chess
import chess.engine
import pytest

from judge.engine import Evaluation, JudgeEngine, MATE_SCORE


# ---------------------------------------------------------------------------
# Heuristic fallback (no Stockfish binary)
# ---------------------------------------------------------------------------
def test_heuristic_mode_when_no_engine():
    je = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    assert je.available() is False
    assert je.judge_mode == "heuristic"
    je.close()


def test_heuristic_start_position_is_roughly_balanced():
    je = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    ev = je.evaluate(chess.Board())
    # Material equal; only mobility term remains (20 for White to move).
    assert ev.reduced_accuracy is True
    assert abs(ev.score_cp) <= 40
    je.close()


def test_heuristic_detects_material_advantage():
    je = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    # White is up a full queen (Black has no queen).
    board = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    ev = je.evaluate(board)
    assert ev.score_cp > 800  # ~900 for the queen, minus small mobility noise
    je.close()


def test_heuristic_greedy_best_move_takes_free_queen():
    je = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    # White rook on a1, Black queen on a8, open a-file: Rxa8 wins the queen.
    board = chess.Board("q6k/8/8/8/8/8/8/R6K w - - 0 1")
    ev = je.evaluate(board)
    assert ev.best_move == "a1a8"
    je.close()


def test_terminal_checkmate_scored_heuristic():
    je = JudgeEngine(stockfish_path="does-not-exist.exe").open()
    # Fool's mate position: White is checkmated, Black to... actually White mated.
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert board.is_checkmate()
    ev = je.evaluate(board)
    # White is checkmated -> score strongly negative (Black wins).
    assert ev.score_cp == -MATE_SCORE
    assert ev.mate == 0
    je.close()


# ---------------------------------------------------------------------------
# Mocked Stockfish path (no real binary)
# ---------------------------------------------------------------------------
class _FakeEngine:
    """Minimal stand-in for chess.engine.SimpleEngine."""

    def __init__(self, info):
        self._info = info
        self.quit_called = False

    def configure(self, options):
        pass

    def analyse(self, board, limit):
        return self._info

    def quit(self):
        self.quit_called = True


def test_stockfish_path_parses_centipawns(monkeypatch):
    je = JudgeEngine(stockfish_path="x")
    # Simulate a usable engine returning +150cp for White, best move e2e4.
    pov = chess.engine.PovScore(chess.engine.Cp(150), chess.WHITE)
    info = {"score": pov, "pv": [chess.Move.from_uci("e2e4")]}
    je._engine = _FakeEngine(info)

    ev = je.evaluate(chess.Board())
    assert ev.reduced_accuracy is False
    assert ev.score_cp == 150
    assert ev.mate is None
    assert ev.best_move == "e2e4"
    assert ev.pv == ["e2e4"]


def test_stockfish_path_parses_mate(monkeypatch):
    je = JudgeEngine(stockfish_path="x")
    pov = chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE)  # White mates in 3
    info = {"score": pov, "pv": [chess.Move.from_uci("d1h5")]}
    je._engine = _FakeEngine(info)

    ev = je.evaluate(chess.Board())
    assert ev.mate == 3
    assert ev.score_cp == MATE_SCORE
    assert ev.best_move == "d1h5"


def test_engine_failure_during_eval_degrades(monkeypatch):
    je = JudgeEngine(stockfish_path="x")

    class _Boom(_FakeEngine):
        def analyse(self, board, limit):
            raise RuntimeError("engine crashed")

    je._engine = _Boom({})
    ev = je.evaluate(chess.Board())
    # Should fall back to heuristic and mark reduced accuracy.
    assert ev.reduced_accuracy is True
    assert je._engine is None


def test_context_manager_closes_engine():
    je = JudgeEngine(stockfish_path="x")
    fake = _FakeEngine({"score": chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE), "pv": []})
    je._engine = fake
    with je:
        pass
    assert fake.quit_called is True
