"""Integration test: two agents play a full game in-process to a terminal state."""

import random

import chess

from agent.llm_client import MoveProvider
from agent.match import InProcessMoveResult, play_in_process
from chess_server.state import BoardStateManager


def test_full_game_reaches_terminal_state():
    # Two fallback providers with fixed seeds -> deterministic, legal game.
    # Random legal play can run long before the 75-move rule forces a draw, so
    # we allow a generous ply budget; the game is guaranteed to terminate.
    white = MoveProvider(api_key="", engine=None, rng=random.Random(1))
    black = MoveProvider(api_key="", engine=None, rng=random.Random(2))

    moves = []
    final = play_in_process(
        white, black, max_plies=1200, on_move=lambda m: moves.append(m)
    )

    # Game must end in a real terminal state within the ply budget.
    assert final["is_game_over"] is True
    assert final["result"] is not None
    assert len(moves) >= 1
    assert isinstance(moves[0], InProcessMoveResult)

    # Every recorded move must have been legal: replay them on a fresh board.
    board = chess.Board()
    for m in moves:
        legal = {mv.uci() for mv in board.legal_moves}
        assert m.uci in legal, f"illegal move {m.uci} at ply {m.ply}"
        board.push_uci(m.uci)
    # The replayed board is terminal under our rules, which also count
    # CLAIMABLE draws (threefold repetition / 50-move), not just the automatic
    # fivefold / 75-move draws that board.is_game_over() reports.
    assert (board.is_game_over() or board.can_claim_draw()) == final["is_game_over"]


def test_moves_alternate_sides():
    white = MoveProvider(api_key="", engine=None, rng=random.Random(10))
    black = MoveProvider(api_key="", engine=None, rng=random.Random(20))
    moves = []
    play_in_process(white, black, max_plies=20, on_move=lambda m: moves.append(m))
    # Sides must alternate White, Black, White, ...
    for i, m in enumerate(moves):
        expected = "White" if i % 2 == 0 else "Black"
        assert m.side == expected


def test_shared_state_manager_used():
    mgr = BoardStateManager()
    white = MoveProvider(api_key="", engine=None, rng=random.Random(5))
    black = MoveProvider(api_key="", engine=None, rng=random.Random(6))
    play_in_process(white, black, state_manager=mgr, max_plies=6)
    snap = mgr.read_snapshot()
    assert len(snap["history"]) >= 1
