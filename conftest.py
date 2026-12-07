"""Pytest configuration: ensure the project root is importable.

Lets tests use imports like ``from chess_server.state import ...`` and
``import config`` regardless of the directory pytest is invoked from.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
