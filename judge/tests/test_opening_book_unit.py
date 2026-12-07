"""Tests for opening recognition (built-in table; book is optional)."""

import chess

from judge.opening_book import OpeningInfo, lookup_opening


def _board_from_sans(*sans: str) -> chess.Board:
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


def test_start_position_unknown():
    info = lookup_opening(chess.Board())
    assert info.name is None
    assert info.matched_plies == 0


def test_kings_pawn_named():
    info = lookup_opening(_board_from_sans("e4"))
    assert info.name == "King's Pawn Opening"
    assert info.eco == "B00"
    assert info.in_book is True


def test_sicilian_named():
    info = lookup_opening(_board_from_sans("e4", "c5"))
    assert info.name == "Sicilian Defense"
    assert info.in_book is True


def test_sicilian_alapin_longest_prefix_wins():
    info = lookup_opening(_board_from_sans("e4", "c5", "c3"))
    assert info.name == "Sicilian Defense: Alapin Variation"
    assert info.matched_plies == 3


def test_ruy_lopez_deep_line():
    info = lookup_opening(_board_from_sans("e4", "e5", "Nf3", "Nc6", "Bb5"))
    assert "Ruy Lopez" in info.name
    assert info.eco == "C60"


def test_italian_giuoco_piano():
    info = lookup_opening(_board_from_sans("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"))
    assert info.name == "Italian Game: Giuoco Piano"


def test_queens_gambit():
    info = lookup_opening(_board_from_sans("d4", "d5", "c4"))
    assert info.name == "Queen's Gambit"


def test_nimzo_indian():
    info = lookup_opening(_board_from_sans("d4", "Nf6", "c4", "e6", "Nc3", "Bb4"))
    assert info.name == "Nimzo-Indian Defense"


def test_english_opening():
    info = lookup_opening(_board_from_sans("c4"))
    assert info.name == "English Opening"


def test_out_of_book_past_known_line():
    # Play a known short line then an obscure continuation not in the table.
    # Without a Polyglot book present, the position should be reported out of book.
    board = _board_from_sans("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O", "f6")
    info = lookup_opening(board)
    # It still carries the deepest known name (Ruy Lopez), but in_book reflects
    # that we've gone past the table and (absent a .bin) out of theory.
    assert info.name is not None
    assert info.in_book is False


def test_returns_opening_info_type():
    info = lookup_opening(_board_from_sans("e4"))
    assert isinstance(info, OpeningInfo)
