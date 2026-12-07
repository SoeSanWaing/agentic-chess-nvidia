"""Table-driven tests for the move classifier."""

import pytest

from judge.classifier import Classification, Label, classify_move
from judge.engine import MATE_SCORE


# Each row: (name, before_white, after_white, mover_is_white, played, best, expected_label)
# Evals are White-perspective centipawns.
CASES = [
    # White to move, keeps the eval -> plays the best move -> Best.
    ("white_best", 30, 30, True, "e2e4", "e2e4", Label.BEST),
    # White plays a non-best move losing ~15cp -> Excellent.
    ("white_excellent", 30, 15, True, "d2d4", "e2e4", Label.EXCELLENT),
    # Loses ~40cp -> Good.
    ("white_good", 50, 10, True, "a2a3", "e2e4", Label.GOOD),
    # Loses ~80cp -> Inaccuracy.
    ("white_inaccuracy", 100, 20, True, "h2h4", "e2e4", Label.INACCURACY),
    # Loses ~150cp -> Mistake.
    ("white_mistake", 150, 0, True, "b1a3", "e2e4", Label.MISTAKE),
    # Loses a whole piece (~300cp) -> Blunder.
    ("white_blunder", 50, -250, True, "c1h6", "e2e4", Label.BLUNDER),
    # Black to move: evals flip. Black had +250 (white -250), drops to even
    # -> loss 250 (> 200) -> Blunder.
    ("black_blunder", -250, 0, False, "d8h4", "c7c5", Label.BLUNDER),
    ("black_best", -50, -50, False, "c7c5", "c7c5", Label.BEST),
]


@pytest.mark.parametrize("name,before,after,white,played,best,expected", CASES)
def test_classification_table(name, before, after, white, played, best, expected):
    result = classify_move(
        eval_before_white=before,
        eval_after_white=after,
        mover_is_white=white,
        played_uci=played,
        best_uci=best,
    )
    assert result.label == expected, f"{name}: got {result.label}"


def test_book_move_labelled_book():
    r = classify_move(30, 10, True, "e2e4", "e2e4", in_book=True)
    assert r.label == Label.BOOK


def test_only_legal_move_is_forced():
    r = classify_move(0, -500, True, "e1e2", "e1e2", only_legal_move=True)
    assert r.label == Label.FORCED


def test_walking_into_mate_is_blunder():
    # After the move, opponent has forced mate against the mover.
    r = classify_move(
        eval_before_white=0,
        eval_after_white=-MATE_SCORE,  # White to move; now Black mates
        mover_is_white=True,
        played_uci="g1f3",
        best_uci="e2e4",
    )
    assert r.label == Label.BLUNDER


def test_throwing_away_forced_mate_is_blunder():
    # White had mate (very high), after the move no longer does.
    r = classify_move(
        eval_before_white=MATE_SCORE,
        eval_after_white=50,
        mover_is_white=True,
        played_uci="a2a3",
        best_uci="d1h5",
    )
    assert r.label == Label.BLUNDER


def test_continuing_mate_is_best():
    r = classify_move(
        eval_before_white=MATE_SCORE,
        eval_after_white=MATE_SCORE,
        mover_is_white=True,
        played_uci="d1h5",
        best_uci="d1h5",
    )
    assert r.label == Label.BEST


def test_engine_noise_negative_loss_clamped():
    # after slightly "better" than before due to engine noise -> loss clamped to 0.
    r = classify_move(20, 25, True, "e2e4", "e2e4")
    assert r.centipawn_loss == 0
    assert r.label == Label.BEST


def test_non_best_but_equal_eval_is_excellent():
    # Different move from engine best but no measurable loss -> Excellent.
    r = classify_move(30, 30, True, "d2d4", "e2e4")
    assert r.label == Label.EXCELLENT
    assert r.is_best is False
