# engines/

Drop two optional (but recommended) files here:

## 1. Stockfish (chess engine) — for accurate move grading

- Download the free binary from https://stockfishchess.org/download/
  (CPU only, **no GPU needed**).
- On Windows, rename/save it as `stockfish.exe` in this folder, or point
  `STOCKFISH_PATH` in your `.env` at wherever you saved it.
- Without it, the judge still works but uses reduced-accuracy heuristics and
  the dashboard shows an amber "Heuristic" badge.

## 2. Polyglot opening book — for opening names

- A free Polyglot `.bin` book (e.g. a "gm" or "Perfect" book).
- Save it here as `book.bin`, or set `OPENING_BOOK_PATH` in your `.env`.
- Without it, the game still runs; opening names are simply unavailable.

These files are intentionally **not** committed (see `.gitignore`).
