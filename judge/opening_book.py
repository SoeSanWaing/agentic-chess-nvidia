"""Opening recognition for the Judge.

Two layers, both offline:

1. A built-in SAN-sequence table (``openings_data.py``) names the opening even
   with no external files. Longest-prefix match wins, so the most specific
   known line is reported.

2. An optional Polyglot ``.bin`` book (if present at ``OPENING_BOOK_PATH``) is
   used to decide whether the current position is *still in book* - i.e.
   whether the position appears in opening theory. This drives the "Book"
   move label in the classifier.

If neither the table nor the book recognizes the line, the opening is reported
as unknown and the game is treated as out of book.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import chess

try:
    import chess.polyglot
    _HAS_POLYGLOT = True
except Exception:  # pragma: no cover
    _HAS_POLYGLOT = False

import config
from judge.openings_data import MAX_OPENING_PLIES, OPENINGS

logger = logging.getLogger("judge")


@dataclass
class OpeningInfo:
    """Recognized opening information for a position.

    Attributes:
        eco: ECO code (e.g. "C60"), or None if unknown.
        name: Opening name (e.g. "Ruy Lopez"), or None if unknown.
        in_book: True if the current position is still within opening theory
            (per the built-in table and/or the Polyglot book).
        matched_plies: How many plies matched the known line (0 if none).
    """

    eco: Optional[str]
    name: Optional[str]
    in_book: bool
    matched_plies: int


def _san_sequence(board: chess.Board) -> List[str]:
    """Reconstruct the SAN move list from the board's move stack.

    Replays the moves on a fresh board so each SAN is generated in its correct
    position (SAN depends on the position it is played in).
    """
    replay = chess.Board()
    sans: List[str] = []
    for move in board.move_stack:
        sans.append(replay.san(move))
        replay.push(move)
    return sans


def lookup_opening(board: chess.Board, san_sequence: Optional[List[str]] = None) -> OpeningInfo:
    """Return opening information for the position reached on ``board``.

    Uses the longest matching prefix of the game's SAN sequence against the
    built-in table. Falls back to the Polyglot book (if available) to decide
    whether an unnamed-but-theoretical position is still in book.

    Args:
        board: The current position. Its ``move_stack`` is used to rebuild the
            SAN sequence unless ``san_sequence`` is given.
        san_sequence: Optional explicit SAN move list (from the start) when the
            board was created from a FEN and has no move stack of its own.
    """
    sans = san_sequence if san_sequence is not None else _san_sequence(board)

    # Longest-prefix match against the built-in table.
    best: Optional[OpeningInfo] = None
    upper = min(len(sans), MAX_OPENING_PLIES)
    for length in range(upper, 0, -1):
        key = tuple(sans[:length])
        if key in OPENINGS:
            eco, name = OPENINGS[key]
            best = OpeningInfo(eco=eco, name=name, in_book=True, matched_plies=length)
            break

    # If the table named it AND the game is still at or before that line's
    # depth, it's in book. If we've played past the known line, consult the
    # Polyglot book to see whether we're still in theory.
    still_in_book = False
    if best is not None and len(sans) <= best.matched_plies:
        still_in_book = True
    else:
        still_in_book = _position_in_polyglot(board)

    if best is not None:
        best.in_book = still_in_book or len(sans) <= best.matched_plies
        return best

    # Not in the table. Maybe still a theoretical position per the book.
    return OpeningInfo(eco=None, name=None, in_book=_position_in_polyglot(board), matched_plies=0)


def _position_in_polyglot(board: chess.Board) -> bool:
    """Return True if the position appears in the Polyglot book (if available)."""
    if not _HAS_POLYGLOT:
        return False
    path = config.OPENING_BOOK_PATH
    if not config.opening_book_available(path):
        return False
    try:
        with chess.polyglot.open_reader(path) as reader:
            try:
                next(iter(reader.find_all(board)))
                return True
            except StopIteration:
                return False
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Polyglot lookup failed: %s", e)
        return False
