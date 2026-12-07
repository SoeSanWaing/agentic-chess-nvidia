"""Entry point for the Chess server.

Wires the thread-safe BoardStateManager into the FastAPI app and starts
uvicorn. Run with:

    python -m chess_server.main
"""

from __future__ import annotations

import uvicorn

from chess_server import api
from chess_server.config import HOST, PORT
from chess_server.logging_config import setup_logging
from chess_server.state import BoardStateManager


def build_app():
    """Create the state manager, attach it to the API module, return the app."""
    logger = setup_logging()
    api.state_manager = BoardStateManager()
    logger.info("Chess server initialized - host=%s port=%s", HOST, PORT)
    return api.app


def main() -> None:
    app = build_app()
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
