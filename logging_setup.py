"""Shared logging setup for agent + dashboard processes."""

import logging

_configured = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging once; return the 'agent' logger."""
    global _configured
    if not _configured:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
        _configured = True
    return logging.getLogger("agent")
