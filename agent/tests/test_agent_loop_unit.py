"""Tests for ChessAgentLoop: legality retry, fallback, memory/reflection.

The server is mocked with requests-mock; the move provider is a simple stub.
"""

import threading

import chess
import pytest

from agent.agent_loop import ChessAgentLoop, CycleResult
from agent.llm_client import MoveDecision


class _StubProvider:
    """Returns a fixed move; records calls."""

    def __init__(self, move_uci, source="nim", rationale="stub"):
        self.move_uci = move_uci
        self.source = source
        self.rationale = rationale
        self.calls = 0

    def choose_move(self, board, system_prompt, context=""):
        self.calls += 1
        return MoveDecision(move_uci=self.move_uci, rationale=self.rationale, source=self.source)


START_FEN = chess.Board().fen()


def _state(fen=START_FEN, turn="White", over=False, history=None):
    return {
        "fen": fen,
        "turn": turn,
        "is_game_over": over,
        "result": None,
        "history": history or [],
    }


def _loop(provider, side="White"):
    return ChessAgentLoop(
        server_ip="localhost",
        side=side,
        move_provider=provider,
        stop_event=threading.Event(),
        agent_name="Tester",
    )


def test_cycle_waits_when_not_our_turn(requests_mock):
    requests_mock.get("http://localhost:8000/api/state", json=_state(turn="Black"))
    loop = _loop(_StubProvider("e2e4"), side="White")
    result = loop._run_cycle()
    assert result.acted is False
    assert "waiting" in result.note


def test_cycle_game_over(requests_mock):
    requests_mock.get("http://localhost:8000/api/state", json=_state(over=True))
    loop = _loop(_StubProvider("e2e4"))
    result = loop._run_cycle()
    assert result.acted is False
    assert result.note == "game over"


def test_cycle_legal_move_accepted(requests_mock):
    requests_mock.get("http://localhost:8000/api/state", json=_state())
    requests_mock.post("http://localhost:8000/api/move", json={"status": "ok"}, status_code=200)
    provider = _StubProvider("e2e4")
    loop = _loop(provider)
    result = loop._run_cycle()
    assert result.acted is True
    assert result.move_uci == "e2e4"
    assert provider.calls == 1
    # Memory recorded the move.
    assert len(loop.memory) == 1


def test_illegal_then_fallback(requests_mock):
    requests_mock.get("http://localhost:8000/api/state", json=_state())

    # First POST (the provider's move) returns illegal; subsequent ones ok.
    responses = [
        {"json": {"error": "illegal", "kind": "illegal"}, "status_code": 400},
        {"json": {"status": "ok"}, "status_code": 200},
        {"json": {"status": "ok"}, "status_code": 200},
    ]
    requests_mock.post("http://localhost:8000/api/move", responses)

    # Provider proposes an illegal move string (server rejects it); the loop
    # should retry with a real legal alternative and succeed.
    provider = _StubProvider("e2e5")  # illegal in start position
    loop = _loop(provider)
    result = loop._run_cycle()
    assert result.acted is True
    # The accepted move must be a legal one (not the rejected e2e5).
    assert result.move_uci != "e2e5"
    assert result.move_uci in [m.uci() for m in chess.Board().legal_moves]


def test_all_rejected_reports_failure(requests_mock):
    requests_mock.get("http://localhost:8000/api/state", json=_state())
    requests_mock.post(
        "http://localhost:8000/api/move",
        json={"error": "illegal", "kind": "illegal"},
        status_code=400,
    )
    loop = _loop(_StubProvider("e2e4"))
    result = loop._run_cycle()
    assert result.acted is False
    assert "rejected" in result.note


def test_observe_opponent_moves_updates_strategy(requests_mock):
    # History where Black (opponent of White agent) captured.
    board = chess.Board()
    board.push_san("e4")
    fen_before_capture = None
    board.push_san("d5")
    # White plays exd5 would be White; we want an opponent (Black) capture.
    # Build: 1.e4 d5 2.Nf3 dxe4 (Black captures on e4).
    board = chess.Board()
    board.push_san("e4")
    board.push_san("d5")
    board.push_san("Nf3")
    fen_before_capture = board.fen()
    cap_move = board.parse_san("dxe4")
    history = [
        {"color": "White", "uci": "e2e4", "fen_before": chess.Board().fen()},
        {"color": "Black", "uci": "d7d5", "fen_before": "x"},
        {"color": "White", "uci": "g1f3", "fen_before": "x"},
        {"color": "Black", "uci": cap_move.uci(), "fen_before": fen_before_capture},
    ]
    requests_mock.get(
        "http://localhost:8000/api/state",
        json=_state(turn="Black", history=history),  # not our turn -> just observe
    )
    loop = _loop(_StubProvider("e2e4"), side="White")
    loop._run_cycle()
    # The Black capture (dxe4) should have been observed.
    assert loop.strategy.profile.captures == 1
