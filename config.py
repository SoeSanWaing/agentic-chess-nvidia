"""Central configuration for Agentic Chess.

Holds safe, documented resource limits and the single source of truth for
runtime "mode" detection (LLM mode and Judge mode) that the UI reads to show
its status banner.

Why these defaults are safe for your laptop
--------------------------------------------
- The LLM runs REMOTELY on NVIDIA's servers (NVIDIA NIM cloud API). Your
  machine only sends/receives text over HTTPS - no GPU, no local model.
- Stockfish runs locally on the CPU but with a tiny fixed think-time
  (0.1s per move), a single thread, and a small hash table, so it uses a
  sliver of one core for a fraction of a second per move and then stops.
- The game is turn-based and idle between moves. There is no 60Hz physics
  loop like the soccer project, so this is LIGHTER than the soccer app.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from a .env file sitting next to this config.
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)
# Also load from current working directory as a fallback.
load_dotenv()


def _get(name: str, default=None):
    """Read a setting from the environment, falling back to Streamlit secrets.

    Locally, values come from ``.env`` / the environment. On Streamlit Cloud
    there is no ``.env``; secrets entered in the app's Secrets box are read via
    ``st.secrets``. This helper checks the environment first, then secrets, so
    the same code works in both places.
    """
    val = os.environ.get(name)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st  # optional; only present in the dashboard

        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return default


# ---------------------------------------------------------------------------
# Server connection
# ---------------------------------------------------------------------------
DEFAULT_SERVER_IP = "localhost"
SERVER_PORT = 8000
HOST = os.environ.get("CHESS_HOST", "0.0.0.0")
PORT = int(os.environ.get("CHESS_PORT", SERVER_PORT))
REQUEST_TIMEOUT = 5  # seconds for HTTP calls between agent and server


# ---------------------------------------------------------------------------
# Resource guardrails (keep the machine safe)
# ---------------------------------------------------------------------------
# Stockfish: small fixed budget per analysis call.
STOCKFISH_LIMIT_SECONDS = float(_get("STOCKFISH_LIMIT_SECONDS", "0.1"))
STOCKFISH_THREADS = int(_get("STOCKFISH_THREADS", "1"))
STOCKFISH_HASH_MB = int(_get("STOCKFISH_HASH_MB", "32"))

# LLM: hard timeout so a slow/hung cloud call never blocks forever. Reasoning
# models think before answering, so default generously (override via secret).
LLM_TIMEOUT = float(_get("LLM_TIMEOUT", "45"))

# Loop pacing: minimum seconds between an agent's moves. ~2.5s keeps request
# rate under the NVIDIA free-tier limit (40 rpm) and idles between turns.
MIN_SECONDS_BETWEEN_MOVES = float(_get("MIN_SECONDS_BETWEEN_MOVES", "2.5"))

# How many times an agent retries after an illegal-move rejection before it
# falls back to a guaranteed-legal move.
MAX_ILLEGAL_RETRIES = int(os.environ.get("MAX_ILLEGAL_RETRIES", "2"))


# ---------------------------------------------------------------------------
# Paths (API key, Stockfish binary, opening book)
# ---------------------------------------------------------------------------
NVIDIA_API_KEY: Optional[str] = _get("NVIDIA_API_KEY")

# Default model. Any NVIDIA-hosted chat/reasoning model works; the move is
# parsed from plain text, so the model does NOT need structured-output support.
LLM_MODEL = _get("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")

# Sampling / reasoning options (used when supported by the model).
LLM_TEMPERATURE = float(_get("LLM_TEMPERATURE", "0.6"))
LLM_TOP_P = float(_get("LLM_TOP_P", "0.95"))
# Reasoning models emit a "thinking" stream; this bounds it. 0 disables.
LLM_REASONING_BUDGET = int(_get("LLM_REASONING_BUDGET", "512"))
# Upper bound on generated tokens (answer, excluding reasoning on most models).
LLM_MAX_TOKENS = int(_get("LLM_MAX_TOKENS", "1024"))

# Judge reason prose source: "template" (no LLM calls, saves API requests) or
# "llm" (one extra request per move for natural-language reasons). The move
# LABEL always comes from Stockfish regardless, so accuracy is unaffected.
JUDGE_REASON_MODE = str(_get("JUDGE_REASON_MODE", "template")).strip().lower()

# Let the agent model REASON before answering (reasoning models only). On =
# better moves but slower; uses LLM_REASONING_BUDGET tokens of "thinking".
LLM_ENABLE_THINKING = str(_get("LLM_ENABLE_THINKING", "true")).strip().lower() in (
    "1", "true", "yes", "on"
)

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENGINES_DIR = _PROJECT_ROOT / "engines"


def _resolve_stockfish() -> str:
    """Find a Stockfish binary.

    Priority:
    1. Explicit STOCKFISH_PATH (env or secret) if it exists.
    2. Local engines/stockfish.exe (Windows dev).
    3. A system 'stockfish' on PATH (Linux / Streamlit Cloud via packages.txt).
    Returns the best candidate path (may not exist; callers check existence).
    """
    import shutil

    explicit = _get("STOCKFISH_PATH")
    if explicit and Path(explicit).is_file():
        return explicit

    local_exe = _ENGINES_DIR / "stockfish.exe"
    if local_exe.is_file():
        return str(local_exe)

    on_path = shutil.which("stockfish")
    if on_path:
        return on_path

    # The Debian/Ubuntu 'stockfish' apt package (used by Streamlit Cloud via
    # packages.txt) installs to /usr/games/stockfish, which is often NOT on the
    # PATH of the app process. Probe the known locations directly.
    for cand in (
        "/usr/games/stockfish",
        "/usr/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/bin/stockfish",
    ):
        if Path(cand).is_file():
            return cand

    # Fall back to the explicit value (even if missing) or the local default,
    # so the "not found" path is handled gracefully downstream.
    return explicit or str(local_exe)


STOCKFISH_PATH = _resolve_stockfish()
OPENING_BOOK_PATH = _get("OPENING_BOOK_PATH", str(_ENGINES_DIR / "book.bin"))


# ---------------------------------------------------------------------------
# Mode detection (single source of truth for the UI banner)
# ---------------------------------------------------------------------------
def api_key_is_valid(api_key: Optional[str] = None) -> bool:
    """Return True if an NVIDIA API key looks usable (non-empty, non-whitespace)."""
    key = api_key if api_key is not None else NVIDIA_API_KEY
    return isinstance(key, str) and key.strip() != ""


def stockfish_available(path: Optional[str] = None) -> bool:
    """Return True if a Stockfish binary exists at the configured path."""
    p = path if path is not None else STOCKFISH_PATH
    try:
        return bool(p) and Path(p).is_file()
    except OSError:
        return False


def opening_book_available(path: Optional[str] = None) -> bool:
    """Return True if a Polyglot opening book file exists at the configured path."""
    p = path if path is not None else OPENING_BOOK_PATH
    try:
        return bool(p) and Path(p).is_file()
    except OSError:
        return False


@dataclass(frozen=True)
class ModeStatus:
    """Snapshot of which backend each subsystem is using.

    Attributes:
        llm_mode: "nim" (cloud model) or "fallback" (offline legal-move picker).
        judge_mode: "stockfish" (full accuracy) or "heuristic" (reduced accuracy).
        llm_reason: Short human-readable reason for the current llm_mode.
        judge_reason: Short human-readable reason for the current judge_mode.
    """

    llm_mode: str
    judge_mode: str
    llm_reason: str
    judge_reason: str

    @property
    def llm_is_main(self) -> bool:
        return self.llm_mode == "nim"

    @property
    def judge_is_main(self) -> bool:
        return self.judge_mode == "stockfish"


def detect_modes() -> ModeStatus:
    """Detect the active LLM and Judge modes from the environment.

    This reflects REAL availability (API key present? Stockfish binary present?)
    so the UI banner shows the truth rather than an assumption.
    """
    if api_key_is_valid():
        llm_mode, llm_reason = "nim", "NVIDIA_API_KEY detected"
    else:
        llm_mode, llm_reason = "fallback", "NVIDIA_API_KEY not set"

    if stockfish_available():
        judge_mode, judge_reason = "stockfish", "Stockfish binary found"
    else:
        judge_mode, judge_reason = "heuristic", "Stockfish binary not found"

    return ModeStatus(
        llm_mode=llm_mode,
        judge_mode=judge_mode,
        llm_reason=llm_reason,
        judge_reason=judge_reason,
    )


def build_url(server_ip: str, endpoint: str) -> str:
    """Construct a full API URL, e.g. http://localhost:8000/api/state."""
    return f"http://{server_ip}:{SERVER_PORT}/api/{endpoint}"
