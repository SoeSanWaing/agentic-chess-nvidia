"""Position evaluation for the Judge.

Primary path: Stockfish (UCI) via ``python-chess``. Stockfish is the strongest
open-source engine; it runs on CPU (no GPU) with a tiny fixed think-time, and
is exactly what chess.com/Lichess use to grade moves. This module turns a
position into an objective score.

Fallback path: if no Stockfish binary is available, a simple material +
mobility heuristic is used instead, and ``reduced_accuracy`` is set True so the
UI can warn the user. The game still runs; only grading precision drops.

The numeric score always uses WHITE'S perspective in centipawns:
positive = good for White, negative = good for Black. Callers that want a
particular side's perspective should flip the sign for Black.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import chess

try:  # chess.engine is optional at import time; only needed for Stockfish.
    import chess.engine  # noqa: F401
    _HAS_ENGINE_MODULE = True
except Exception:  # pragma: no cover
    _HAS_ENGINE_MODULE = False

import config

logger = logging.getLogger("judge")

# A mate is represented as a very large centipawn magnitude so comparisons and
# classification work without special-casing everywhere. The actual mate
# distance is carried separately in Evaluation.mate.
MATE_SCORE = 100_000

# Standard piece values in centipawns (used by the heuristic fallback).
_PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


@dataclass
class Evaluation:
    """Result of evaluating a position.

    Attributes:
        score_cp: Centipawn score from White's perspective. For a forced mate,
            this is +/- MATE_SCORE (sign indicates who is mating).
        mate: Mate-in-N (positive = White mates in N, negative = Black mates in
            N). None if there is no forced mate found.
        best_move: Engine's best move in UCI, or None.
        pv: Principal variation as a list of UCI moves (may be empty).
        reduced_accuracy: True when produced by the heuristic fallback.
    """

    score_cp: int
    mate: Optional[int]
    best_move: Optional[str]
    pv: List[str]
    reduced_accuracy: bool


class JudgeEngine:
    """Evaluator that prefers Stockfish and degrades to a heuristic.

    Use as a context manager so the Stockfish subprocess is always closed:

        with JudgeEngine() as je:
            ev = je.evaluate(board)
    """

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        limit_seconds: Optional[float] = None,
        threads: Optional[int] = None,
        hash_mb: Optional[int] = None,
    ) -> None:
        self.stockfish_path = stockfish_path if stockfish_path is not None else config.STOCKFISH_PATH
        self.limit_seconds = limit_seconds if limit_seconds is not None else config.STOCKFISH_LIMIT_SECONDS
        self.threads = threads if threads is not None else config.STOCKFISH_THREADS
        self.hash_mb = hash_mb if hash_mb is not None else config.STOCKFISH_HASH_MB
        self._engine = None  # chess.engine.SimpleEngine when active

    # -- mode reporting ------------------------------------------------------
    @property
    def judge_mode(self) -> str:
        """Return 'stockfish' if the engine is usable, else 'heuristic'."""
        return "stockfish" if self._engine is not None else "heuristic"

    def available(self) -> bool:
        return self._engine is not None

    # -- lifecycle -----------------------------------------------------------
    def open(self) -> "JudgeEngine":
        """Try to start Stockfish. Silently stays in heuristic mode on failure."""
        if self._engine is not None:
            return self
        if not _HAS_ENGINE_MODULE:
            logger.warning("chess.engine unavailable; using heuristic judge")
            return self
        if not config.stockfish_available(self.stockfish_path):
            logger.warning(
                "Stockfish not found at %s; using heuristic judge", self.stockfish_path
            )
            return self
        try:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
            # Apply safe resource limits.
            try:
                self._engine.configure({"Threads": self.threads, "Hash": self.hash_mb})
            except Exception:  # not all builds accept every option
                logger.debug("Could not configure engine options; continuing")
            logger.info("Stockfish engine started (%s)", self.stockfish_path)
        except Exception as e:
            logger.warning("Failed to start Stockfish (%s); using heuristic judge", e)
            self._engine = None
        return self

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:  # pragma: no cover - defensive
                pass
            self._engine = None

    def __enter__(self) -> "JudgeEngine":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- evaluation ----------------------------------------------------------
    def evaluate(self, board: chess.Board) -> Evaluation:
        """Evaluate ``board`` from White's perspective."""
        if board.is_game_over():
            return self._terminal_evaluation(board)
        if self._engine is not None:
            try:
                return self._evaluate_stockfish(board)
            except Exception as e:  # engine died mid-game: degrade gracefully
                logger.warning("Stockfish evaluate failed (%s); falling back", e)
                self._engine = None
        return self._evaluate_heuristic(board)

    def _terminal_evaluation(self, board: chess.Board) -> Evaluation:
        """Score a finished position (checkmate / draw)."""
        reduced = self._engine is None
        if board.is_checkmate():
            # Side to move is mated -> the other side wins.
            score = -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
            mate = 0
            return Evaluation(score, mate, None, [], reduced)
        # Any kind of draw.
        return Evaluation(0, None, None, [], reduced)

    def _evaluate_stockfish(self, board: chess.Board) -> Evaluation:
        limit = chess.engine.Limit(time=self.limit_seconds)
        info = self._engine.analyse(board, limit)

        pov_score = info["score"]  # PovScore relative to side to move
        white_score = pov_score.white()

        mate = white_score.mate()  # int or None
        if mate is not None:
            score_cp = MATE_SCORE if mate > 0 else -MATE_SCORE
        else:
            score_cp = int(white_score.score(mate_score=MATE_SCORE))

        pv_moves = info.get("pv", []) or []
        pv = [m.uci() for m in pv_moves]
        best_move = pv[0] if pv else None

        return Evaluation(
            score_cp=score_cp,
            mate=mate,
            best_move=best_move,
            pv=pv,
            reduced_accuracy=False,
        )

    def _evaluate_heuristic(self, board: chess.Board) -> Evaluation:
        """Material + light mobility heuristic (White's perspective).

        Not tactically aware - intentionally simple. Used only when Stockfish
        is unavailable, with reduced_accuracy=True so the UI flags it.
        """
        material = 0
        for _square, piece in board.piece_map().items():
            value = _PIECE_VALUES[piece.piece_type]
            material += value if piece.color == chess.WHITE else -value

        # Small mobility term: number of legal moves for the side to move,
        # signed by whose move it is. Scaled down so it never dominates material.
        mobility = board.legal_moves.count()
        mobility_term = mobility if board.turn == chess.WHITE else -mobility
        score = material + mobility_term  # mobility weight = 1 cp per move

        # Offer a "best move" so fallback move-pickers have something to use:
        # pick the legal move that maximizes material for the side to move.
        best_move = self._greedy_best_move(board)
        pv = [best_move] if best_move else []

        return Evaluation(
            score_cp=int(score),
            mate=None,
            best_move=best_move,
            pv=pv,
            reduced_accuracy=True,
        )

    @staticmethod
    def _greedy_best_move(board: chess.Board) -> Optional[str]:
        """Pick a legal move greedily by immediate material gain (heuristic)."""
        best = None
        best_gain = None
        side = board.turn
        for move in board.legal_moves:
            gain = 0
            if board.is_capture(move):
                captured = board.piece_at(move.to_square)
                # En passant: captured square is empty but a pawn is taken.
                if captured is None and board.is_en_passant(move):
                    gain = _PIECE_VALUES[chess.PAWN]
                elif captured is not None:
                    gain = _PIECE_VALUES[captured.piece_type]
            # Prefer giving check as a mild tiebreaker.
            board.push(move)
            if board.is_checkmate():
                board.pop()
                return move.uci()
            if board.is_check():
                gain += 1
            board.pop()
            if best_gain is None or gain > best_gain:
                best_gain = gain
                best = move
        _ = side
        return best.uci() if best else None
