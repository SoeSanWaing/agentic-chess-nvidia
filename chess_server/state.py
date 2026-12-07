"""Board state module for the Chess server.

Mirrors the role of the soccer project's ``pitch/state.py``: a thread-safe
manager wrapping the game state. Here the state is a chess position rather
than a soccer pitch, so instead of physics we wrap a ``chess.Board`` and
expose legal-move validation, move application, history, and result/game-over
detection.

Design notes
------------
- ``python-chess`` is the single source of truth for legality. The server
  never trusts an agent's claim that a move is legal.
- All mutation goes through ``BoardStateManager`` under a lock so the API
  thread and any readers see a consistent snapshot.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import chess


class GamePhase(str, Enum):
    """Coarse game phase, used for feedback context."""

    OPENING = "Opening"
    MIDDLEGAME = "Middlegame"
    ENDGAME = "Endgame"


@dataclass
class MoveRecord:
    """A single played move with both notations and who played it."""

    ply: int                 # 1-based half-move number
    color: str               # "White" or "Black"
    san: str                 # Standard Algebraic Notation, e.g. "Nf3"
    uci: str                 # UCI notation, e.g. "g1f3"
    fen_before: str          # FEN before the move was applied
    fen_after: str           # FEN after the move was applied
    agent_name: str = ""     # optional display name of the agent


class IllegalMoveError(ValueError):
    """Raised when a move is not legal in the current position."""


class NotYourTurnError(ValueError):
    """Raised when a side tries to move out of turn."""


def classify_phase(board: chess.Board) -> GamePhase:
    """Classify the game phase from the current position.

    Heuristic (kept simple and deterministic):
    - Opening: fewer than 10 full moves AND most major/minor pieces still on.
    - Endgame: few non-pawn, non-king pieces remain (<= 6 total).
    - Otherwise: middlegame.
    """
    # Count non-king, non-pawn pieces (the usual "material" that defines endgames).
    piece_map = board.piece_map()
    heavy_light = 0
    for piece in piece_map.values():
        if piece.piece_type not in (chess.KING, chess.PAWN):
            heavy_light += 1

    if heavy_light <= 6:
        return GamePhase.ENDGAME
    if board.fullmove_number < 10:
        return GamePhase.OPENING
    return GamePhase.MIDDLEGAME


@dataclass
class GameState:
    """Complete chess game state."""

    board: chess.Board = field(default_factory=chess.Board)
    history: List[MoveRecord] = field(default_factory=list)

    @property
    def turn_color(self) -> str:
        """Return whose turn it is: 'White' or 'Black'."""
        return "White" if self.board.turn == chess.WHITE else "Black"

    @property
    def is_game_over(self) -> bool:
        # Treat CLAIMABLE draws (threefold repetition, 50-move rule) as ending
        # the game, not just the automatic fivefold / 75-move draws. This
        # matches practical play and stops two weak bots from shuffling forever.
        return self.board.is_game_over() or self.board.can_claim_draw()

    def result_string(self) -> Optional[str]:
        """Return a human-readable result, or None if the game is ongoing.

        Examples: "Checkmate - White wins", "Stalemate - Draw",
        "Draw - threefold repetition".
        """
        if not self.is_game_over:
            return None
        if self.board.is_checkmate():
            # The side to move is checkmated, so the OTHER side won.
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            return f"Checkmate - {winner} wins"
        if self.board.is_stalemate():
            return "Stalemate - Draw"
        if self.board.is_insufficient_material():
            return "Draw - insufficient material"
        if self.board.is_fivefold_repetition() or self.board.can_claim_threefold_repetition():
            return "Draw - threefold repetition"
        if self.board.is_seventyfive_moves() or self.board.can_claim_fifty_moves():
            return "Draw - fifty-move rule"
        # Fallback: use python-chess's own result token.
        return f"Game over - result {self.board.result(claim_draw=True)}"


class BoardStateManager:
    """Thread-safe wrapper around a chess ``GameState``.

    All access should go through this manager so concurrent readers (the API
    thread, the dashboard poller) and the writer see consistent state.
    """

    def __init__(self) -> None:
        self._state = GameState()
        self._lock = threading.Lock()

    # -- locking helpers (mirrors the soccer StateManager API) ---------------
    def acquire(self, timeout: float = 5.0) -> bool:
        return self._lock.acquire(timeout=timeout)

    def release(self) -> None:
        self._lock.release()

    @property
    def state(self) -> GameState:
        """Direct access to state (caller must hold the lock)."""
        return self._state

    # -- parsing / validation ------------------------------------------------
    def _parse_move(self, board: chess.Board, move_str: str) -> chess.Move:
        """Parse a move given in UCI or SAN against ``board``.

        Raises IllegalMoveError if the string cannot be parsed or is not a
        legal move in the current position.
        """
        move_str = (move_str or "").strip()
        if not move_str:
            raise IllegalMoveError("Empty move string")

        move: Optional[chess.Move] = None
        # Try UCI first (e.g. "e2e4", "e7e8q").
        try:
            candidate = chess.Move.from_uci(move_str)
            if candidate in board.legal_moves:
                move = candidate
        except ValueError:
            move = None

        # Fall back to SAN (e.g. "Nf3", "O-O", "exd5").
        if move is None:
            try:
                move = board.parse_san(move_str)
            except (ValueError, chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError):
                move = None

        if move is None or move not in board.legal_moves:
            raise IllegalMoveError(f"Illegal move '{move_str}' in position {board.fen()}")
        return move

    # -- mutation ------------------------------------------------------------
    def apply_move(self, side: str, move_str: str, agent_name: str = "") -> MoveRecord:
        """Validate and apply a move for ``side`` ('White' or 'Black').

        Raises:
            NotYourTurnError: if it is not ``side``'s turn.
            IllegalMoveError: if the move is illegal.
            RuntimeError: if the game is already over.

        Returns the recorded move.
        """
        if side not in ("White", "Black"):
            raise ValueError(f"side must be 'White' or 'Black', got {side!r}")

        acquired = self.acquire()
        if not acquired:
            raise TimeoutError("Could not acquire board lock")
        try:
            board = self._state.board
            if board.is_game_over():
                raise RuntimeError("Game is already over")

            if side != self._state.turn_color:
                raise NotYourTurnError(
                    f"It is {self._state.turn_color}'s turn, not {side}'s"
                )

            move = self._parse_move(board, move_str)

            fen_before = board.fen()
            san = board.san(move)
            uci = move.uci()
            board.push(move)
            fen_after = board.fen()

            record = MoveRecord(
                ply=len(self._state.history) + 1,
                color=side,
                san=san,
                uci=uci,
                fen_before=fen_before,
                fen_after=fen_after,
                agent_name=agent_name or "",
            )
            self._state.history.append(record)
            return record
        finally:
            self.release()

    def reset(self) -> None:
        """Reset to the standard starting position and clear history."""
        acquired = self.acquire()
        if not acquired:
            raise TimeoutError("Could not acquire board lock")
        try:
            self._state = GameState()
        finally:
            self.release()

    # -- read-only snapshot --------------------------------------------------
    def legal_moves(self) -> dict:
        """Return legal moves in both SAN and UCI (caller need not hold lock)."""
        acquired = self.acquire()
        if not acquired:
            raise TimeoutError("Could not acquire board lock")
        try:
            board = self._state.board
            san_moves = []
            uci_moves = []
            for m in board.legal_moves:
                san_moves.append(board.san(m))
                uci_moves.append(m.uci())
            return {"san": san_moves, "uci": uci_moves}
        finally:
            self.release()

    def read_snapshot(self) -> dict:
        """Return a JSON-serializable snapshot of the current game state."""
        acquired = self.acquire()
        if not acquired:
            raise TimeoutError("Could not acquire board lock")
        try:
            state = self._state
            board = state.board
            legal_san = []
            legal_uci = []
            for m in board.legal_moves:
                legal_san.append(board.san(m))
                legal_uci.append(m.uci())

            return {
                "fen": board.fen(),
                "turn": state.turn_color,
                "fullmove_number": board.fullmove_number,
                "phase": classify_phase(board).value,
                "is_check": board.is_check(),
                "is_game_over": state.is_game_over,
                "result": state.result_string(),
                "legal_moves": {"san": legal_san, "uci": legal_uci},
                "history": [
                    {
                        "ply": r.ply,
                        "color": r.color,
                        "san": r.san,
                        "uci": r.uci,
                        "fen_before": r.fen_before,
                        "fen_after": r.fen_after,
                        "agent_name": r.agent_name,
                    }
                    for r in state.history
                ],
            }
        finally:
            self.release()
