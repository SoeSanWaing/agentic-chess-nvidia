"""Tests for the agentic modules: memory, planner, reflection, strategy."""

import chess

from agent.episodic_memory import Episode, EpisodicMemory
from agent.planner import Planner
from agent.reflection import ReflectionEngine
from agent.strategy_tracker import StrategyTracker
from chess_server.state import GamePhase


# -- memory ------------------------------------------------------------------
def test_memory_bounded_and_recent():
    mem = EpisodicMemory(capacity=3)
    for i in range(5):
        mem.add(Episode(ply=i, fen_before="x", move_uci="e2e4", rationale=""))
    assert len(mem) == 3
    recent = mem.get_recent(2)
    assert [e.ply for e in recent] == [3, 4]


# -- planner -----------------------------------------------------------------
def test_planner_opening_plan():
    plan = Planner().evaluate(chess.Board(), opening_name="Sicilian Defense")
    assert plan.phase == GamePhase.OPENING
    assert "Sicilian Defense" in plan.description


def test_planner_endgame_plan():
    board = chess.Board("8/8/8/4k3/8/4P3/4K3/8 w - - 0 40")
    plan = Planner().evaluate(board)
    assert plan.phase == GamePhase.ENDGAME
    assert "king" in plan.description.lower()


# -- reflection --------------------------------------------------------------
def test_reflection_none_without_evals():
    r = ReflectionEngine().evaluate(None, 10, True)
    assert r is None


def test_reflection_improvement_scores_high():
    # White improved from +0 to +100 -> delta +100 -> high score.
    r = ReflectionEngine().evaluate(0, 100, True)
    assert r is not None
    assert r.eval_delta_cp == 100
    assert r.effectiveness_score >= 0.8


def test_reflection_blunder_scores_low():
    # White dropped from +50 to -250 -> delta -300 -> score 0.
    r = ReflectionEngine().evaluate(50, -250, True)
    assert r.effectiveness_score == 0.0
    assert r.eval_delta_cp == -300


def test_reflection_black_perspective():
    # White eval goes -100 -> -200 means Black improved by 100 (mover=Black).
    r = ReflectionEngine().evaluate(-100, -200, mover_is_white=False)
    assert r.eval_delta_cp == 100
    assert r.effectiveness_score >= 0.8


# -- strategy tracker --------------------------------------------------------
def test_strategy_tracks_captures():
    tracker = StrategyTracker()
    board = chess.Board()
    # Make a sequence with a capture by "opponent".
    board.push_san("e4")
    board.push_san("d5")
    before = board.copy(stack=False)
    move = board.parse_san("exd5")  # capture
    tracker.observe(before, move)
    assert tracker.profile.captures == 1
    assert tracker.profile.total == 1


def test_strategy_hints_empty_initially():
    assert StrategyTracker().get_hints() == []
