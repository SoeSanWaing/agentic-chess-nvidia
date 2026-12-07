"""Unit tests for the chess server REST API."""

import pytest
from fastapi.testclient import TestClient

from chess_server import api
from chess_server.state import BoardStateManager


@pytest.fixture()
def client():
    """Fresh state manager + test client for each test."""
    api.state_manager = BoardStateManager()
    api._feedback_by_ply.clear()
    return TestClient(api.app)


def test_get_state_initial(client):
    resp = client.get("/api/state")
    assert resp.status_code == 200
    data = resp.json()
    assert data["turn"] == "White"
    assert data["is_game_over"] is False
    assert len(data["legal_moves"]["uci"]) == 20


def test_post_move_legal(client):
    resp = client.post("/api/move", json={"side": "White", "move": "e2e4"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["san"] == "e4"
    assert data["turn"] == "Black"

    # State reflects the move.
    state = client.get("/api/state").json()
    assert state["turn"] == "Black"
    assert len(state["history"]) == 1


def test_post_move_san(client):
    resp = client.post("/api/move", json={"side": "White", "move": "Nf3"})
    assert resp.status_code == 200
    assert resp.json()["uci"] == "g1f3"


def test_post_move_illegal_returns_400(client):
    resp = client.post("/api/move", json={"side": "White", "move": "e2e5"})
    assert resp.status_code == 400
    assert resp.json()["kind"] == "illegal"


def test_post_move_out_of_turn_returns_400(client):
    resp = client.post("/api/move", json={"side": "Black", "move": "e7e5"})
    assert resp.status_code == 400
    assert resp.json()["kind"] == "turn"


def test_post_move_invalid_side_returns_400(client):
    resp = client.post("/api/move", json={"side": "Green", "move": "e2e4"})
    assert resp.status_code == 400


def test_reset(client):
    client.post("/api/move", json={"side": "White", "move": "e2e4"})
    resp = client.post("/api/reset")
    assert resp.status_code == 200
    state = client.get("/api/state").json()
    assert state["history"] == []
    assert state["turn"] == "White"


def test_move_after_game_over_returns_409(client):
    moves = [
        ("White", "e2e4"), ("Black", "e7e5"),
        ("White", "f1c4"), ("Black", "b8c6"),
        ("White", "d1h5"), ("Black", "g8f6"),
        ("White", "h5f7"),
    ]
    for side, mv in moves:
        r = client.post("/api/move", json={"side": side, "move": mv})
        assert r.status_code == 200
    # Game is over now.
    r = client.post("/api/move", json={"side": "Black", "move": "e8e7"})
    assert r.status_code == 409
    assert r.json()["kind"] == "game_over"


def test_feedback_store_and_retrieve(client):
    client.post("/api/feedback", json={
        "ply": 1, "label": "Best", "centipawn_loss": 0,
        "best_move": "e2e4", "opening": "King's Pawn", "reason": "Standard center move",
    })
    client.post("/api/feedback", json={
        "ply": 2, "label": "Blunder", "centipawn_loss": 300, "reason": "Hangs a piece",
    })
    resp = client.get("/api/feedback")
    assert resp.status_code == 200
    items = resp.json()["feedback"]
    assert len(items) == 2
    assert items[0]["ply"] == 1
    assert items[1]["label"] == "Blunder"


def test_reset_clears_feedback(client):
    client.post("/api/feedback", json={"ply": 1, "label": "Good", "reason": "ok"})
    client.post("/api/reset")
    resp = client.get("/api/feedback")
    assert resp.json()["feedback"] == []
