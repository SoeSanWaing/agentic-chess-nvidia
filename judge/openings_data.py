"""A compact, offline opening table keyed by the SAN move sequence.

This is intentionally small but covers the most common openings so the judge
can name lines without any external file. Longer / more specific lines are
listed before their parents so the longest match wins.

Each entry maps a tuple of SAN moves (from the start position) to an
(ECO, name) pair. SAN uses standard notation: "e4", "Nf3", "O-O", etc.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Ordered from most-specific (longest) to least-specific is handled at lookup
# time by trying the longest prefix first, so order here does not matter.
OPENINGS: Dict[Tuple[str, ...], Tuple[str, str]] = {
    # --- 1.e4 ---------------------------------------------------------------
    ("e4",): ("B00", "King's Pawn Opening"),
    ("e4", "e5"): ("C20", "Open Game"),
    ("e4", "e5", "Nf3"): ("C40", "King's Knight Opening"),
    ("e4", "e5", "Nf3", "Nc6"): ("C44", "King's Knight: Normal Variation"),
    ("e4", "e5", "Nf3", "Nc6", "Bb5"): ("C60", "Ruy Lopez (Spanish Opening)"),
    ("e4", "e5", "Nf3", "Nc6", "Bc4"): ("C50", "Italian Game"),
    ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"): ("C50", "Italian Game: Giuoco Piano"),
    ("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6"): ("C55", "Italian Game: Two Knights Defense"),
    ("e4", "e5", "Nf3", "Nc6", "d4"): ("C44", "Scotch Game"),
    ("e4", "e5", "Nf3", "Nf6"): ("C42", "Petrov's Defense"),
    ("e4", "e5", "Nf3", "d6"): ("C41", "Philidor Defense"),
    ("e4", "e5", "Bc4"): ("C23", "Bishop's Opening"),
    ("e4", "e5", "f4"): ("C30", "King's Gambit"),
    ("e4", "e5", "Nc3"): ("C25", "Vienna Game"),
    ("e4", "c5"): ("B20", "Sicilian Defense"),
    ("e4", "c5", "Nf3"): ("B27", "Sicilian Defense"),
    ("e4", "c5", "Nf3", "d6"): ("B50", "Sicilian Defense"),
    ("e4", "c5", "Nf3", "Nc6"): ("B30", "Sicilian Defense: Old Sicilian"),
    ("e4", "c5", "Nf3", "e6"): ("B40", "Sicilian Defense: French Variation"),
    ("e4", "c5", "c3"): ("B22", "Sicilian Defense: Alapin Variation"),
    ("e4", "c5", "Nc3"): ("B23", "Sicilian Defense: Closed"),
    ("e4", "e6"): ("C00", "French Defense"),
    ("e4", "e6", "d4", "d5"): ("C01", "French Defense: Normal Variation"),
    ("e4", "c6"): ("B10", "Caro-Kann Defense"),
    ("e4", "c6", "d4", "d5"): ("B12", "Caro-Kann Defense: Main Line"),
    ("e4", "d5"): ("B01", "Scandinavian Defense"),
    ("e4", "d6"): ("B07", "Pirc Defense"),
    ("e4", "g6"): ("B06", "Modern Defense"),
    ("e4", "Nf6"): ("B02", "Alekhine's Defense"),
    # --- 1.d4 ---------------------------------------------------------------
    ("d4",): ("A40", "Queen's Pawn Opening"),
    ("d4", "d5"): ("D00", "Queen's Pawn Game"),
    ("d4", "d5", "c4"): ("D06", "Queen's Gambit"),
    ("d4", "d5", "c4", "e6"): ("D30", "Queen's Gambit Declined"),
    ("d4", "d5", "c4", "c6"): ("D10", "Slav Defense"),
    ("d4", "d5", "c4", "dxc4"): ("D20", "Queen's Gambit Accepted"),
    ("d4", "Nf6"): ("A45", "Indian Defense"),
    ("d4", "Nf6", "c4"): ("A50", "Indian Game"),
    ("d4", "Nf6", "c4", "e6"): ("E00", "Indian Game: East Indian"),
    ("d4", "Nf6", "c4", "g6"): ("E60", "King's Indian Defense"),
    ("d4", "Nf6", "c4", "e6", "Nc3", "Bb4"): ("E20", "Nimzo-Indian Defense"),
    ("d4", "Nf6", "c4", "e6", "Nf3", "b6"): ("E12", "Queen's Indian Defense"),
    ("d4", "Nf6", "c4", "c5"): ("A56", "Benoni Defense"),
    ("d4", "f5"): ("A80", "Dutch Defense"),
    # --- Other first moves --------------------------------------------------
    ("c4",): ("A10", "English Opening"),
    ("Nf3",): ("A04", "Reti Opening"),
    ("g3",): ("A00", "Hungarian/King's Fianchetto Opening"),
    ("b3",): ("A01", "Nimzo-Larsen Attack"),
    ("f4",): ("A02", "Bird's Opening"),
    ("Nc3",): ("A00", "Dunst Opening"),
    ("b4",): ("A00", "Polish (Sokolsky) Opening"),
}

# The number of plies of the longest known line (used to bound lookups).
MAX_OPENING_PLIES = max((len(k) for k in OPENINGS), default=0)
