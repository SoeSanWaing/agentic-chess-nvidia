"""Tests for MoveProvider: NIM path (mocked), fallback path, legality guard."""

import random

import chess
import pytest

from agent.llm_client import MoveDecision, MoveProvider


# ---------------------------------------------------------------------------
# Fallback mode (no API key)
# ---------------------------------------------------------------------------
def test_fallback_mode_when_no_key(monkeypatch):
    monkeypatch.setattr("config.NVIDIA_API_KEY", None, raising=False)
    mp = MoveProvider(api_key=None)
    assert mp.llm_mode == "fallback"


def test_fallback_random_legal_move():
    mp = MoveProvider(api_key="", engine=None, rng=random.Random(0))
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "fallback"
    assert decision.move_uci in [m.uci() for m in board.legal_moves]


def test_fallback_uses_engine_best_move():
    class _Engine:
        def evaluate(self, board):
            class _Ev:
                best_move = "e2e4"
            return _Ev()

    mp = MoveProvider(api_key="", engine=_Engine())
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.move_uci == "e2e4"
    assert "best move" in decision.rationale.lower()


def test_fallback_ignores_illegal_engine_move():
    class _Engine:
        def evaluate(self, board):
            class _Ev:
                best_move = "e2e5"  # illegal
            return _Ev()

    mp = MoveProvider(api_key="", engine=_Engine(), rng=random.Random(1))
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    # Falls back to a random legal move since engine's suggestion is illegal.
    assert decision.move_uci in [m.uci() for m in board.legal_moves]


# ---------------------------------------------------------------------------
# NIM path (mocked chat client returning plain-text answers)
# ---------------------------------------------------------------------------
class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Completion:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _FakeCompletions:
    def __init__(self, content):
        self._content = content

    def create(self, **kwargs):
        return _Completion(self._content)


class _FakeChat:
    def __init__(self, content):
        self.completions = _FakeCompletions(content)


class _FakeClient:
    """Mimics the OpenAI SDK surface: client.chat.completions.create(...)."""

    def __init__(self, content):
        self.chat = _FakeChat(content)


def _make_nim_provider(content):
    mp = MoveProvider(api_key="dummy-key")
    mp._use_nim = True
    mp._client = _FakeClient(content)
    return mp


def test_nim_move_line_accepted():
    mp = _make_nim_provider("MOVE: e2e4\nWHY: Control the center")
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "nim"
    assert decision.move_uci == "e2e4"
    assert "center" in decision.rationale.lower()


def test_nim_reasoning_block_stripped():
    # Reasoning models may inline <think>...</think>; it must be ignored.
    content = "<think>Hmm, e2e4 vs d2d4... I'll develop.</think>\nMOVE: g1f3\nWHY: Develop the knight"
    mp = _make_nim_provider(content)
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "nim"
    assert decision.move_uci == "g1f3"


def test_nim_bare_uci_in_prose_accepted():
    mp = _make_nim_provider("I think the best move here is e2e4 to take the center.")
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "nim"
    assert decision.move_uci == "e2e4"


def test_nim_san_answer_parsed():
    mp = _make_nim_provider("MOVE: Nf3")
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "nim"
    assert decision.move_uci == "g1f3"


def test_nim_illegal_move_falls_back():
    # Answer names an illegal move and no legal alternative appears in text.
    mp = _make_nim_provider("MOVE: e2e5")
    mp.engine = None
    mp._rng = random.Random(2)
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "fallback"
    assert decision.move_uci in [m.uci() for m in board.legal_moves]


def test_nim_unparseable_answer_falls_back():
    mp = _make_nim_provider("I am not sure, let me think about it.")
    mp.engine = None
    mp._rng = random.Random(7)
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "fallback"


def test_nim_timeout_falls_back():
    class _SlowCompletions:
        def create(self, **kwargs):
            import time
            time.sleep(2)
            return _Completion("MOVE: e2e4")

    class _SlowChat:
        completions = _SlowCompletions()

    class _SlowClient:
        chat = _SlowChat()

    mp = MoveProvider(api_key="dummy-key", timeout=0.05)
    mp._use_nim = True
    mp._client = _SlowClient()
    mp._rng = random.Random(3)
    board = chess.Board()
    decision = mp.choose_move(board, "system")
    assert decision.source == "fallback"


def test_no_legal_moves_raises():
    mp = MoveProvider(api_key="")
    # Checkmated position: no legal moves.
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    with pytest.raises(ValueError):
        mp.choose_move(board, "system")
