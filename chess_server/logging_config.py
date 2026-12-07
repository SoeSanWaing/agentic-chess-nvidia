"""Logging setup for the chess server (mirrors the soccer logging_config)."""

import logging
import os

_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chess_server.log")
_configured = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the 'chess_server' logger (idempotent)."""
    global _configured
    logger = logging.getLogger("chess_server")
    if _configured:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_handler = logging.FileHandler(_LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    _configured = True
    return logger
