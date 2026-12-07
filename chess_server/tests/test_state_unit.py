"""Unit tests for the chess board state model."""

import chess
import pytest

from chess_server.state import (
    BoardStateManager,
    GamePhase,
    IllegalMoveError,
    NotYourTurnError,
    classify_phase,
)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_initial_snapshot_is_start_position():
    mgr = BoardStateManager()
    snap = mgr.read_snapshot()
    assert snap["fen"] == START_FEN
    assert snap["turn"] == "White"
    assert snap["is_game_over"] is False
    assert snap["result"] is None
    assert snap["phase"] == GamePhase.OPENING.value
    # 20 legal moves from the start position.
    assert len(snap["legal_moves"]["uci"]) == 20
    assert len(snap["legal_moves"]["san"]) == 20


def test_legal_move_applies_and_advances_turn():
    mgr = BoardStateManager()
    record = mgr.apply_move("White", "e2e4")
    assert record.uci == "e2e4"
    assert record.san == "e4"
    assert record.color == "White"
    assert record.ply == 1
    snap = mgr.read_snapshot()
    assert snap["turn"] == "Black"
    assert len(snap["history"]) == 1


def test_san_move_is_accepted():
    mgr = BoardStateManager()
    record = mgr.apply_move("White", "Nf3")
    assert record.uci == "g1f3"
    assert record.san == "Nf3"


def test_illegal_move_rejected():
    mgr = BoardStateManager()
    with pytest.raises(IllegalMoveError):
        mgr.apply_move("White", "e2e5")  # pawn can't jump 3


def test_unparseable_move_rejected():
    mgr = BoardStateManager()
    with pytest.raises(IllegalMoveError):
        mgr.apply_move("White", "banana")


def test_out_of_turn_rejected():
    mgr = BoardStateManager()
    with pytest.raises(NotYourTurnError):
        mgr.apply_move("Black", "e7e5")  # White moves first


def test_reset_restores_start():
    mgr = BoardStateManager()
    mgr.apply_move("White", "e2e4")
    mgr.apply_move("Black", "e7e5")
    mgr.reset()
    snap = mgr.read_snapshot()
    assert snap["fen"] == START_FEN
    assert snap["history"] == []


def test_scholars_mate_reaches_checkmate():
    """Play Scholar's mate and assert White wins by checkmate."""
    mgr = BoardStateManager()
    moves = [
        ("White", "e2e4"),
        ("Black", "e7e5"),
        ("White", "f1c4"),
        ("Black", "b8c6"),
        ("White", "d1h5"),
        ("Black", "g8f6"),
        ("White", "h5f7"),  # Qxf7#
    ]
    for side, mv in moves:
        mgr.apply_move(side, mv)

    snap = mgr.read_snapshot()
    assert snap["is_game_over"] is True
    assert snap["result"] == "Checkmate - White wins"
    assert len(snap["history"]) == 7


def test_cannot_move_after_game_over():
    mgr = BoardStateManager()
    for side, mv in [
        ("White", "e2e4"),
        ("Black", "e7e5"),
        ("White", "f1c4"),
        ("Black", "b8c6"),
        ("White", "d1h5"),
        ("Black", "g8f6"),
        ("White", "h5f7"),
    ]:
        mgr.apply_move(side, mv)
    with pytest.raises(RuntimeError):
        mgr.apply_move("Black", "e8e7")


def test_stalemate_detected():
    """A known stalemate position: Black to move, no legal move, not in check."""
    mgr = BoardStateManager()
    # Set up a classic stalemate directly on the board.
    mgr.state.board.set_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    snap = mgr.read_snapshot()
    assert snap["is_game_over"] is True
    assert snap["result"] == "Stalemate - Draw"


def test_insufficient_material_draw():
    mgr = BoardStateManager()
    mgr.state.board.set_fen("8/8/8/4k3/8/8/4K3/8 w - - 0 1")  # K vs K
    snap = mgr.read_snapshot()
    assert snap["is_game_over"] is True
    assert snap["result"] == "Draw - insufficient material"


def test_phase_classification():
    assert classify_phase(chess.Board()) == GamePhase.OPENING
    endgame = chess.Board("8/8/8/4k3/8/4P3/4K3/8 w - - 0 40")
    assert classify_phase(endgame) == GamePhase.ENDGAME


def test_snapshot_is_json_serializable():
    import json

    mgr = BoardStateManager()
    mgr.apply_move("White", "e2e4")
    snap = mgr.read_snapshot()
    # Should not raise.
    text = json.dumps(snap)
    assert "fen" in text


def test_threefold_repetition_ends_game():
    """Shuffling a knight back and forth repeats the start position 3x -> draw."""
    mgr = BoardStateManager()
    seq = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    for i, mv in enumerate(seq):
        side = "White" if i % 2 == 0 else "Black"
        mgr.apply_move(side, mv)
    snap = mgr.read_snapshot()
    assert snap["is_game_over"] is True
    assert snap["result"] == "Draw - threefold repetition"
