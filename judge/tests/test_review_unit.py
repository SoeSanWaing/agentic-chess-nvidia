"""Tests for the end-of-game review builder."""

from dataclasses import dataclass
from typing import Optional

from judge.review import build_game_review
from judge.reviewer import Reviewer


@dataclass
class _Move:
    color: str
    san: str
    label: str
    centipawn_loss: Optional[int] = None
    opening: Optional[str] = None


def _reviewer():
    # Force template prose (no network) for deterministic assertions.
    return Reviewer(api_key="")


def _sample_game():
    return [
        _Move("White", "e4", "Book", 0, opening="King's Pawn Opening"),
        _Move("Black", "c5", "Book", 0, opening="Sicilian Defense"),
        _Move("White", "Nf3", "Good", 30),
        _Move("Black", "d6", "Inaccuracy", 70),
        _Move("White", "Bc4", "Mistake", 140),
        _Move("Black", "Qa5", "Blunder", 350),   # Black's costliest
        _Move("White", "Qh5", "Blunder", 500),   # White's costliest
        _Move("Black", "Nf6", "Good", 20),
    ]


def test_review_has_both_sides():
    review = build_game_review(_sample_game(), {"result": "Checkmate - White wins"}, _reviewer())
    assert "White" in review and "Black" in review
    assert review["result"] == "Checkmate - White wins"


def test_identifies_largest_blunder_per_side():
    review = build_game_review(_sample_game(), {}, _reviewer())
    assert review["White"]["stats"]["worst_move_san"] == "Qh5"
    assert review["White"]["stats"]["worst_loss"] == 500
    assert review["Black"]["stats"]["worst_move_san"] == "Qa5"
    assert review["Black"]["stats"]["worst_loss"] == 350


def test_counts_labels():
    review = build_game_review(_sample_game(), {}, _reviewer())
    w = review["White"]["stats"]
    assert w["blunders"] == 1
    assert w["mistakes"] == 1
    b = review["Black"]["stats"]
    assert b["blunders"] == 1
    assert b["inaccuracies"] == 1


def test_summaries_non_empty():
    review = build_game_review(_sample_game(), {}, _reviewer())
    assert review["White"]["summary"].strip() != ""
    assert review["Black"]["summary"].strip() != ""
    # Costliest move surfaced in the template summary.
    assert "Qh5" in review["White"]["summary"]


def test_advice_present_when_blunders():
    review = build_game_review(_sample_game(), {}, _reviewer())
    assert any("hanging" in a for a in review["White"]["advice"])


def test_clean_game_advice_positive():
    clean = [
        _Move("White", "e4", "Book", 0),
        _Move("Black", "e5", "Book", 0),
        _Move("White", "Nf3", "Best", 0),
        _Move("Black", "Nc6", "Best", 0),
    ]
    review = build_game_review(clean, {}, _reviewer())
    assert review["White"]["stats"]["blunders"] == 0
    assert any("principled" in a or "close to best" in a for a in review["White"]["advice"])


def test_opening_picked_up():
    review = build_game_review(_sample_game(), {}, _reviewer())
    # First opening name in the move list is used.
    assert review["White"]["stats"]["opening"] == "King's Pawn Opening"


def test_works_with_dict_moves():
    moves = [
        {"color": "White", "san": "e4", "label": "Book", "centipawn_loss": 0, "opening": "King's Pawn Opening"},
        {"color": "Black", "san": "Qh4", "label": "Blunder", "centipawn_loss": 400, "opening": None},
    ]
    review = build_game_review(moves, {}, _reviewer())
    assert review["Black"]["stats"]["worst_move_san"] == "Qh4"
