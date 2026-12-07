"""FastAPI application for the Chess server.

Mirrors the soccer ``pitch/api.py`` but for a turn-based board game:

- ``GET  /api/state``  : JSON snapshot (FEN, turn, legal moves, history, result)
- ``POST /api/move``   : submit a move (validated for legality + turn order)
- ``POST /api/reset``  : reset to the starting position
- ``GET  /api/feedback``: per-move judge feedback (populated by the judge pipeline)

The module-level ``state_manager`` is set by ``main.py`` before uvicorn starts.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from chess_server.state import (
    BoardStateManager,
    IllegalMoveError,
    NotYourTurnError,
)

# Set by main.py before the server starts.
state_manager: BoardStateManager = None  # type: ignore

# Judge feedback, keyed by ply (1-based). Populated out-of-band by the judge
# pipeline (Task 9). The API just stores and serves it so the dashboard can
# read annotations without coupling the server to Stockfish.
_feedback_by_ply: dict[int, dict] = {}


app = FastAPI(title="Agentic Chess", description="Turn-based chess game server for AI agents")


class MoveRequest(BaseModel):
    """Request body for POST /api/move."""

    side: str                       # "White" or "Black"
    move: str                       # UCI ("e2e4") or SAN ("Nf3")
    agent_name: Optional[str] = ""


class FeedbackItem(BaseModel):
    """One ply's judge feedback (submitted by the judge pipeline)."""

    ply: int
    label: str                      # e.g. "Blunder", "Best"
    centipawn_loss: Optional[int] = None
    best_move: Optional[str] = None
    opening: Optional[str] = None
    reason: str = ""


@app.get("/api/state")
async def get_state() -> JSONResponse:
    """Return a JSON snapshot of the current game state."""
    try:
        snapshot = state_manager.read_snapshot()
        return JSONResponse(status_code=200, content=snapshot)
    except TimeoutError:
        return JSONResponse(
            status_code=503,
            content={"error": "Server busy - could not read state"},
        )
    except Exception as e:  # pragma: no cover - defensive
        return JSONResponse(status_code=500, content={"error": f"Internal error: {e}"})


@app.post("/api/move")
async def post_move(req: MoveRequest) -> JSONResponse:
    """Validate and apply a move. 200 on success, 400 on illegal/out-of-turn."""
    if req.side not in ("White", "Black"):
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid side: must be 'White' or 'Black'"},
        )

    try:
        record = state_manager.apply_move(
            side=req.side,
            move_str=req.move,
            agent_name=req.agent_name or "",
        )
    except NotYourTurnError as e:
        return JSONResponse(status_code=400, content={"error": str(e), "kind": "turn"})
    except IllegalMoveError as e:
        return JSONResponse(status_code=400, content={"error": str(e), "kind": "illegal"})
    except RuntimeError as e:
        # Game already over.
        return JSONResponse(status_code=409, content={"error": str(e), "kind": "game_over"})
    except TimeoutError:
        return JSONResponse(status_code=503, content={"error": "Server busy"})
    except Exception as e:  # pragma: no cover - defensive
        return JSONResponse(status_code=500, content={"error": f"Internal error: {e}"})

    snapshot = state_manager.read_snapshot()
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "ply": record.ply,
            "san": record.san,
            "uci": record.uci,
            "turn": snapshot["turn"],
            "is_game_over": snapshot["is_game_over"],
            "result": snapshot["result"],
        },
    )


@app.post("/api/reset")
async def post_reset() -> JSONResponse:
    """Reset the game to the starting position and clear feedback."""
    try:
        state_manager.reset()
        _feedback_by_ply.clear()
        return JSONResponse(status_code=200, content={"status": "reset"})
    except TimeoutError:
        return JSONResponse(status_code=503, content={"error": "Server busy"})


@app.post("/api/feedback")
async def post_feedback(item: FeedbackItem) -> JSONResponse:
    """Store judge feedback for a ply (called by the judge pipeline)."""
    _feedback_by_ply[item.ply] = item.model_dump()
    return JSONResponse(status_code=200, content={"status": "stored", "ply": item.ply})


@app.get("/api/feedback")
async def get_feedback() -> JSONResponse:
    """Return all stored per-ply feedback, ordered by ply."""
    items: List[dict] = [_feedback_by_ply[k] for k in sorted(_feedback_by_ply)]
    return JSONResponse(status_code=200, content={"feedback": items})
