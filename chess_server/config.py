"""Server-local configuration shim.

Re-exports the relevant values from the project-level ``config.py`` so server
modules can ``from chess_server.config import HOST, PORT`` without reaching
across the package, while keeping a single source of truth at the root.
"""

import os
import sys

# Make the project root importable so we can reuse the central config.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config as _root_config  # noqa: E402

HOST = _root_config.HOST
PORT = _root_config.PORT
