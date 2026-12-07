"""Agent Look-Think-Act loop for a chess player.

Runs in a background thread. Each cycle:

1. LOOK  : GET /api/state. If the game is over or it's not our turn, idle.
2. THINK : assemble agentic context (opening, plan, adaptation, memory),
           then make ONE move decision via the MoveProvider.
3. ACT   : POST /api/move. If the server rejects it as illegal (race or
           coercion gap), retry up to MAX_ILLEGAL_RETRIES, feeding the error
           back; if still failing, submit a guaranteed-legal fallback move.
4. REFLECT: once we can compare eval before/after, score the previous move and
           update memory.

Mirrors the soccer AgentLoop (background thread, interruptible sleep, one
decision per cycle, agentic modules) but for turn-based chess over HTTP.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import chess
import requests

import config
from agent.chess_context import DEFAULT_SYSTEM_PROMPT, build_context, summarize_memory
from agent.episodic_memory import Episode, EpisodicMemory
from agent.llm_client import MoveProvider
from agent.planner import Planner
from agent.reflection import ReflectionEngine
from agent.strategy_tracker import StrategyTracker

logger = logging.getLogger("agent")


@dataclass
class CycleResult:
    """Observable result of one loop cycle (for the dashboard)."""

    acted: bool = False
    move_uci: Optional[str] = None
    rationale: str = ""
    source: str = ""                       # "nim" / "fallback"
    note: str = ""                         # status / error note
    fen: Optional[str] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).astimezone().isoformat()
    )


class ChessAgentLoop:
    """Continuous Look-Think-Act loop for one side (White or Black)."""

    def __init__(
        self,
        server_ip: str,
        side: str,
        move_provider: MoveProvider,
        stop_event: threading.Event,
        agent_name: str = "",
        judge_engine=None,
        get_system_prompt: Optional[Callable[[], str]] = None,
        on_cycle: Optional[Callable[[CycleResult], None]] = None,
        loop_delay: Optional[float] = None,
    ) -> None:
        if not server_ip or not server_ip.strip():
            raise ValueError("server_ip must not be empty")
        if side not in ("White", "Black"):
            raise ValueError(f"side must be 'White' or 'Black', got {side!r}")

        self.server_ip = server_ip
        self.side = side
        self.move_provider = move_provider
        self.stop_event = stop_event
        self.agent_name = agent_name
        self.judge_engine = judge_engine
        self.get_system_prompt = get_system_prompt or (lambda: DEFAULT_SYSTEM_PROMPT)
        self.on_cycle = on_cycle or (lambda r: None)
        self.loop_delay = loop_delay if loop_delay is not None else config.MIN_SECONDS_BETWEEN_MOVES

        # Agentic modules.
        self.memory = EpisodicMemory()
        self.planner = Planner()
        self.reflection = ReflectionEngine()
        self.strategy = StrategyTracker()

        self._last_seen_ply = 0

    # -- public ---------------------------------------------------------------
    def run(self) -> None:
        logger.info("Chess agent loop started (side=%s)", self.side)
        while not self.stop_event.is_set():
            try:
                result = self._run_cycle()
            except Exception as e:  # never let the thread die
                logger.error("Cycle error: %s", e)
                result = CycleResult(note=f"error: {e}")
            self.on_cycle(result)
            self.stop_event.wait(self.loop_delay)
        logger.info("Chess agent loop stopped (side=%s)", self.side)

    # -- one cycle ------------------------------------------------------------
    def _run_cycle(self) -> CycleResult:
        state = self._look()
        if state is None:
            return CycleResult(note="could not read state")

        if state.get("is_game_over"):
            return CycleResult(note="game over", fen=state.get("fen"))

        # Observe any opponent moves that appeared since our last cycle.
        self._observe_new_opponent_moves(state)

        if state.get("turn") != self.side:
            return CycleResult(note=f"waiting ({state.get('turn')} to move)", fen=state.get("fen"))

        board = chess.Board(state["fen"])

        # THINK: context + single decision.
        context = self._assemble_context(board)
        system_prompt = self.get_system_prompt()
        try:
            decision = self.move_provider.choose_move(board, system_prompt, context)
        except ValueError:
            return CycleResult(note="no legal moves", fen=board.fen())

        # Eval before (for reflection + memory), best-effort.
        eval_before = self._eval_white(board)

        # ACT with legality retry.
        acted, final_uci, note = self._act_with_retry(board, decision.move_uci)

        # Record episode + reflect.
        if acted:
            self._record_and_reflect(board, final_uci, decision.rationale, eval_before)

        return CycleResult(
            acted=acted,
            move_uci=final_uci,
            rationale=decision.rationale,
            source=decision.source,
            note=note,
            fen=board.fen(),
        )

    # -- LOOK -----------------------------------------------------------------
    def _look(self) -> Optional[dict]:
        url = config.build_url(self.server_ip, "state")
        try:
            resp = requests.get(url, timeout=config.REQUEST_TIMEOUT)
            if resp.status_code == 200:
                return resp.json()
            logger.warning("Look failed: HTTP %s", resp.status_code)
            return None
        except requests.RequestException as e:
            logger.warning("Look failed: %s", e)
            return None

    # -- THINK helpers --------------------------------------------------------
    def _assemble_context(self, board: chess.Board) -> str:
        # Opening + plan.
        opening_name = None
        try:
            from judge.opening_book import lookup_opening

            info = lookup_opening(board)
            opening_name = info.name
        except Exception:
            opening_name = None

        plan = self.planner.evaluate(board, opening_name)
        hints = self.strategy.get_hints()
        mem = summarize_memory(self.memory)

        # Stockfish best move as a hint (in SAN for readability), if available.
        engine_hint = None
        if self.judge_engine is not None:
            try:
                ev = self.judge_engine.evaluate(board)
                if ev.best_move:
                    mv = chess.Move.from_uci(ev.best_move)
                    if mv in board.legal_moves:
                        engine_hint = board.san(mv)
            except Exception:
                engine_hint = None

        # This side's recent SAN moves, to discourage shuffling/repetition.
        recent_sans = [ep.move_uci for ep in self.memory.get_recent(4)]

        return build_context(
            board,
            opening_name=opening_name,
            plan_description=plan.description,
            adaptation_hints=hints,
            memory_summary=mem,
            engine_hint=engine_hint,
            recent_sans=recent_sans or None,
        )

    # -- ACT ------------------------------------------------------------------
    def _act_with_retry(self, board: chess.Board, move_uci: str):
        """POST the move; retry on illegal; else submit a legal fallback.

        Returns (acted: bool, final_uci: str, note: str).
        """
        url = config.build_url(self.server_ip, "move")
        attempt_uci = move_uci
        tried = set()

        for attempt in range(config.MAX_ILLEGAL_RETRIES + 1):
            ok, kind, err = self._post_move(url, attempt_uci)
            if ok:
                return True, attempt_uci, f"ok (attempt {attempt + 1})"
            tried.add(attempt_uci)

            if kind == "game_over":
                return False, attempt_uci, "game over"
            if kind == "turn":
                return False, attempt_uci, "not our turn"

            # Illegal (or other): pick a different legal move to try next.
            logger.info("Move '%s' rejected (%s); retrying", attempt_uci, kind)
            alt = self._pick_legal_alternative(board, tried)
            if alt is None:
                break
            attempt_uci = alt

        # Last resort: any legal move not yet tried.
        fallback = self._pick_legal_alternative(board, tried)
        if fallback is not None:
            ok, _, _ = self._post_move(url, fallback)
            if ok:
                return True, fallback, "fallback legal move after retries"
        return False, move_uci, "all move attempts rejected"

    def _post_move(self, url: str, move_uci: str):
        """POST one move. Returns (ok, kind, error_text)."""
        payload = {"side": self.side, "move": move_uci, "agent_name": self.agent_name}
        try:
            resp = requests.post(url, json=payload, timeout=config.REQUEST_TIMEOUT)
        except requests.RequestException as e:
            return False, "network", str(e)
        if 200 <= resp.status_code < 300:
            return True, "ok", ""
        try:
            body = resp.json()
        except Exception:
            body = {}
        return False, body.get("kind", "error"), body.get("error", f"HTTP {resp.status_code}")

    def _pick_legal_alternative(self, board: chess.Board, exclude: set) -> Optional[str]:
        """Pick a legal move (engine best if available) not in ``exclude``."""
        # Prefer the engine's best move if we have an engine and it's unused.
        if self.judge_engine is not None:
            try:
                ev = self.judge_engine.evaluate(board)
                if ev.best_move and ev.best_move not in exclude and \
                        ev.best_move in (m.uci() for m in board.legal_moves):
                    return ev.best_move
            except Exception:
                pass
        for m in board.legal_moves:
            if m.uci() not in exclude:
                return m.uci()
        return None

    # -- REFLECT --------------------------------------------------------------
    def _record_and_reflect(self, board_before, move_uci, rationale, eval_before):
        # Compute eval after by applying the move on a copy.
        after_board = board_before.copy(stack=False)
        try:
            after_board.push_uci(move_uci)
        except Exception:
            after_board = None
        eval_after = self._eval_white(after_board) if after_board is not None else None

        episode = Episode(
            ply=len(self.memory) + 1,
            fen_before=board_before.fen(),
            move_uci=move_uci,
            rationale=rationale,
            eval_before_cp=eval_before,
            eval_after_cp=eval_after,
        )

        reflection = self.reflection.evaluate(
            eval_before_white=eval_before,
            eval_after_white=eval_after,
            mover_is_white=(self.side == "White"),
        )
        if reflection is not None:
            episode.effectiveness = reflection.effectiveness_score

        self.memory.add(episode)

    # -- helpers --------------------------------------------------------------
    def _eval_white(self, board) -> Optional[int]:
        if board is None or self.judge_engine is None:
            return None
        try:
            ev = self.judge_engine.evaluate(board)
            return ev.score_cp
        except Exception:
            return None

    def _observe_new_opponent_moves(self, state: dict) -> None:
        """Feed any opponent moves since last cycle into the strategy tracker."""
        history = state.get("history", [])
        if len(history) <= self._last_seen_ply:
            self._last_seen_ply = len(history)
            return
        opponent = "Black" if self.side == "White" else "White"
        for rec in history[self._last_seen_ply:]:
            if rec.get("color") == opponent:
                try:
                    board_before = chess.Board(rec["fen_before"])
                    move = chess.Move.from_uci(rec["uci"])
                    self.strategy.observe(board_before, move)
                except Exception:
                    pass
        self._last_seen_ply = len(history)
