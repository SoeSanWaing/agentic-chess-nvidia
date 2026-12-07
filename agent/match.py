"""Orchestration for a full White-vs-Black game.

Two ways to run a game:

- ``run_threaded_match(...)``: starts two ChessAgentLoop background threads
  (White and Black) that talk to a running chess server over HTTP. This is the
  production path used by the CLI and dashboard - the same loop/agent code that
  a single agent uses, just two of them, each only moving on its own turn.

- ``play_in_process(...)``: drives a game directly against a BoardStateManager
  using two MoveProviders, with no server and no threads. Deterministic and
  fast - used by the integration test and handy for quick local demos.

Both guarantee legal play (the server / state manager validate every move) and
terminate at a real game-over state.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional

import chess

import config
from agent.agent_loop import ChessAgentLoop, CycleResult
from agent.chess_context import DEFAULT_SYSTEM_PROMPT, build_context
from agent.llm_client import MoveProvider
from agent.planner import Planner
from chess_server.state import BoardStateManager

logger = logging.getLogger("agent")


# ---------------------------------------------------------------------------
# Threaded match (HTTP, production path)
# ---------------------------------------------------------------------------
@dataclass
class MatchHandles:
    """Handles for a running threaded match so the caller can stop it."""

    stop_event: threading.Event
    threads: List[threading.Thread]

    def stop(self, join_timeout: float = 10.0) -> None:
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=join_timeout)


def run_threaded_match(
    server_ip: str,
    white_provider: MoveProvider,
    black_provider: MoveProvider,
    *,
    white_name: str = "White",
    black_name: str = "Black",
    judge_engine=None,
    on_white_cycle: Optional[Callable[[CycleResult], None]] = None,
    on_black_cycle: Optional[Callable[[CycleResult], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> MatchHandles:
    """Start White and Black agent loops as background threads.

    Returns MatchHandles; call ``.stop()`` to end the match.
    """
    stop_event = stop_event or threading.Event()

    white = ChessAgentLoop(
        server_ip=server_ip, side="White", move_provider=white_provider,
        stop_event=stop_event, agent_name=white_name, judge_engine=judge_engine,
        on_cycle=on_white_cycle or (lambda r: None),
    )
    black = ChessAgentLoop(
        server_ip=server_ip, side="Black", move_provider=black_provider,
        stop_event=stop_event, agent_name=black_name, judge_engine=judge_engine,
        on_cycle=on_black_cycle or (lambda r: None),
    )

    t_white = threading.Thread(target=white.run, daemon=True, name="white-agent")
    t_black = threading.Thread(target=black.run, daemon=True, name="black-agent")
    t_white.start()
    t_black.start()
    logger.info("Threaded match started (White=%s, Black=%s)", white_name, black_name)
    return MatchHandles(stop_event=stop_event, threads=[t_white, t_black])


# ---------------------------------------------------------------------------
# In-process match (no server, deterministic) - used by tests and quick demos
# ---------------------------------------------------------------------------
@dataclass
class InProcessMoveResult:
    """One move produced by the in-process driver."""

    ply: int
    side: str
    uci: str
    san: str
    rationale: str
    source: str


def play_in_process(
    white_provider: MoveProvider,
    black_provider: MoveProvider,
    *,
    state_manager: Optional[BoardStateManager] = None,
    max_plies: int = 200,
    on_move: Optional[Callable[[InProcessMoveResult], None]] = None,
) -> dict:
    """Play a full game directly against a BoardStateManager.

    Each side's MoveProvider chooses a move; the state manager validates and
    applies it (guaranteeing legality and turn order). Stops at game over or
    after ``max_plies`` (safety bound).

    Returns the final state snapshot.
    """
    mgr = state_manager or BoardStateManager()
    planner = Planner()

    for _ in range(max_plies):
        snap = mgr.read_snapshot()
        if snap["is_game_over"]:
            break

        side = snap["turn"]
        board = chess.Board(snap["fen"])
        provider = white_provider if side == "White" else black_provider

        # Minimal context (opening + plan) - no engine needed here.
        opening_name = None
        try:
            from judge.opening_book import lookup_opening

            opening_name = lookup_opening(board).name
        except Exception:
            opening_name = None
        plan = planner.evaluate(board, opening_name)
        context = build_context(
            board, opening_name=opening_name, plan_description=plan.description
        )

        decision = provider.choose_move(board, DEFAULT_SYSTEM_PROMPT, context)
        record = mgr.apply_move(side, decision.move_uci, agent_name=provider.llm_mode)

        if on_move is not None:
            on_move(
                InProcessMoveResult(
                    ply=record.ply, side=side, uci=record.uci, san=record.san,
                    rationale=decision.rationale, source=decision.source,
                )
            )

    return mgr.read_snapshot()
