"""In-process game controller for the Streamlit dashboard.

Runs a full White-vs-Black game in a background thread against an internal
BoardStateManager, judging every move as it is played. The dashboard reads a
thread-safe snapshot (board FEN + annotated move list + modes + final review)
and renders it.

Why in-process (no separate server)?
- One `streamlit run app.py` command starts everything - simplest for a demo.
- No ports, no second terminal, no race with a uvicorn process.
- The SAME agent/judge/state code is used; only the transport differs
  (direct calls instead of HTTP). The HTTP server still exists for the
  REST-style demo via `python -m chess_server.main` + `python -m agent.main`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import chess

import config
from agent.chess_context import DEFAULT_SYSTEM_PROMPT, build_context
from agent.llm_client import MoveProvider
from agent.planner import Planner
from chess_server.state import BoardStateManager
from judge.engine import JudgeEngine
from judge.pipeline import MoveFeedback, MoveJudge
from judge.reviewer import Reviewer


@dataclass
class AnnotatedMove:
    """A played move plus its judge feedback, for display."""

    ply: int
    color: str
    san: str
    uci: str
    label: str
    centipawn_loss: Optional[int]
    best_move_san: Optional[str]
    opening: Optional[str]
    reason: str
    rationale: str          # the agent's own stated reason
    source: str             # "nim" / "fallback"


@dataclass
class GameSnapshot:
    """Thread-safe view the dashboard renders each rerun."""

    fen: str = chess.Board().fen()
    turn: str = "White"
    is_game_over: bool = False
    result: Optional[str] = None
    moves: List[AnnotatedMove] = field(default_factory=list)
    llm_mode: str = "fallback"
    llm_reason: str = ""
    judge_mode: str = "heuristic"
    judge_reason: str = ""
    review: Optional[dict] = None   # filled at end of game (Task 11)
    running: bool = False
    error: Optional[str] = None


class GameController:
    """Owns the game thread, state manager, agents, and judge."""

    def __init__(self, move_delay: Optional[float] = None) -> None:
        self.move_delay = move_delay if move_delay is not None else config.MIN_SECONDS_BETWEEN_MOVES
        self._lock = threading.Lock()
        self._snapshot = GameSnapshot()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- snapshot access -----------------------------------------------------
    def get_snapshot(self) -> GameSnapshot:
        with self._lock:
            # Shallow copy is enough; dashboard only reads.
            s = self._snapshot
            return GameSnapshot(
                fen=s.fen, turn=s.turn, is_game_over=s.is_game_over, result=s.result,
                moves=list(s.moves), llm_mode=s.llm_mode, llm_reason=s.llm_reason,
                judge_mode=s.judge_mode, judge_reason=s.judge_reason,
                review=s.review, running=s.running, error=s.error,
            )

    def _update(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self._snapshot, k, v)

    def _append_move(self, move: AnnotatedMove) -> None:
        with self._lock:
            self._snapshot.moves.append(move)

    # -- lifecycle -----------------------------------------------------------
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running():
            return
        self._stop.clear()
        with self._lock:
            self._snapshot = GameSnapshot(running=True)
        self._thread = threading.Thread(target=self._run_game, daemon=True, name="chess-game")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._update(running=False)

    # -- the game thread -----------------------------------------------------
    def _run_game(self) -> None:
        engine = JudgeEngine().open()
        reviewer = Reviewer()
        judge = MoveJudge(engine=engine, reviewer=reviewer)
        planner = Planner()

        white = MoveProvider(engine=engine)
        black = MoveProvider(engine=engine)
        mgr = BoardStateManager()

        # Publish detected modes up front.
        self._update(
            llm_mode=white.llm_mode, llm_reason=white.llm_reason,
            judge_mode=engine.judge_mode,
            judge_reason=("Stockfish active" if engine.judge_mode == "stockfish"
                          else "Stockfish not found - heuristic eval"),
        )

        try:
            snap = mgr.read_snapshot()
            self._update(fen=snap["fen"], turn=snap["turn"])

            san_history: list = []
            max_plies = 400
            for _ in range(max_plies):
                if self._stop.is_set():
                    break
                snap = mgr.read_snapshot()
                if snap["is_game_over"]:
                    break

                side = snap["turn"]
                board = chess.Board(snap["fen"])
                provider = white if side == "White" else black

                opening_name = self._opening_name(board)
                plan = planner.evaluate(board, opening_name)

                # Stockfish best-move hint (SAN) so the agent "thinks" with a
                # strong candidate in view.
                engine_hint = None
                try:
                    ev = engine.evaluate(board)
                    if ev.best_move:
                        mv = chess.Move.from_uci(ev.best_move)
                        if mv in board.legal_moves:
                            engine_hint = board.san(mv)
                except Exception:
                    engine_hint = None

                # Recent moves by this side (from the annotated history), to
                # discourage repetition/shuffling. Last 4 of this side, in order.
                played = self.get_snapshot().moves
                side_sans = [am.san for am in played if am.color == side]
                recent_sans = side_sans[-4:] or None

                context = build_context(
                    board,
                    opening_name=opening_name,
                    plan_description=plan.description,
                    engine_hint=engine_hint,
                    recent_sans=recent_sans,
                )

                decision = provider.choose_move(board, DEFAULT_SYSTEM_PROMPT, context)

                fen_before = board.fen()
                record = mgr.apply_move(side, decision.move_uci, agent_name=provider.llm_mode)
                san_history.append(record.san)

                # Judge the move just played (full SAN history for opening ID).
                fb: MoveFeedback = judge.judge_move(
                    fen_before, record.uci, ply=record.ply, san_history=list(san_history)
                )

                self._append_move(AnnotatedMove(
                    ply=record.ply, color=side, san=record.san, uci=record.uci,
                    label=fb.label, centipawn_loss=fb.centipawn_loss,
                    best_move_san=fb.best_move_san, opening=fb.opening,
                    reason=fb.reason, rationale=decision.rationale, source=decision.source,
                ))

                new_snap = mgr.read_snapshot()
                self._update(
                    fen=new_snap["fen"], turn=new_snap["turn"],
                    is_game_over=new_snap["is_game_over"], result=new_snap["result"],
                )

                self._stop.wait(self.move_delay)

            # End-of-game review (Task 11 fills this in).
            try:
                from judge.review import build_game_review

                moves = self.get_snapshot().moves
                review = build_game_review(moves, mgr.read_snapshot(), reviewer)
                self._update(review=review)
            except Exception:
                pass

        except Exception as e:  # never crash the thread silently
            self._update(error=str(e))
        finally:
            engine.close()
            self._update(running=False)

    def _opening_name(self, board: chess.Board) -> Optional[str]:
        try:
            from judge.opening_book import lookup_opening

            return lookup_opening(board).name
        except Exception:
            return None
