"""LLM client for chess move selection (NVIDIA NIM cloud) + offline fallback.

Mirrors the soccer ``player/llm_client.py`` but is designed to work with
NVIDIA *reasoning* models (e.g. ``nemotron-3-nano-omni-...-reasoning``) as well
as plain instruct models:

- Calls ``ChatNVIDIA(...).invoke(...)`` for a plain-text answer and PARSES the
  move out of it. This avoids depending on ``.with_structured_output()``, which
  reasoning models can break by wrapping JSON inside their thinking tokens.
- Reasoning "thinking" (``reasoning_content`` / ``<think>...</think>``) is
  stripped before parsing, so only the final answer is used.
- Enforces a hard timeout with a ThreadPoolExecutor.
- Inference runs on NVIDIA's servers (no local GPU).

Fallback path (no API key / no network / bad answer): moves are chosen locally
(engine best move, else a random legal move) so a full game always completes.
The active mode is reported via ``MoveProvider.llm_mode`` ("nim"/"fallback").
"""

from __future__ import annotations

import concurrent.futures
import logging
import random
import re
from typing import List, Optional

import chess
from pydantic import BaseModel

import config

logger = logging.getLogger("agent")

# Pull "MOVE: e2e4" (UCI) out of the answer. UCI is a from-square, a to-square,
# and an optional promotion piece.
_MOVE_LINE_RE = re.compile(r"MOVE\s*[:=]\s*([a-h][1-8][a-h][1-8][qrbn]?)", re.IGNORECASE)
_ANY_UCI_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b")
# Strip a <think>...</think> block that some reasoning models inline in content.
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


# The cloud client is the OpenAI SDK pointed at NVIDIA's endpoint
# (https://integrate.api.nvidia.com/v1). This is the transport NVIDIA documents
# for its models and gives direct control over reasoning options via
# ``extra_body``. Its absence forces fallback mode.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
try:
    from openai import OpenAI  # type: ignore
    _HAS_OPENAI = True
except Exception:  # pragma: no cover - library optional for offline/tests
    OpenAI = None  # type: ignore
    _HAS_OPENAI = False


class MoveDecision(BaseModel):
    """What the agent loop receives back from the provider."""

    move_uci: str
    rationale: str
    source: str  # "nim" or "fallback"


def _answer_text(response) -> str:
    """Extract the final answer text from an OpenAI-style chat completion.

    Reads ``choices[0].message.content`` and strips any inline
    ``<think>...</think>`` block a reasoning model might include.
    """
    try:
        content = response.choices[0].message.content or ""
    except Exception:
        content = str(response)
    text = _THINK_RE.sub(" ", str(content))
    return text.strip()


class MoveProvider:
    """Chooses chess moves via NVIDIA NIM when possible, else a local fallback.

    Args:
        model: NIM model identifier (ignored in fallback mode).
        api_key: Optional explicit key; defaults to config.NVIDIA_API_KEY.
        timeout: Hard timeout (seconds) for an LLM call.
        engine: Optional JudgeEngine used by the fallback to pick the best
            legal move. If None, the fallback picks a random legal move.
        rng: Optional seeded Random for deterministic fallback in tests.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        engine=None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.model = model or config.LLM_MODEL
        self.api_key = api_key if api_key is not None else config.NVIDIA_API_KEY
        self.timeout = timeout if timeout is not None else config.LLM_TIMEOUT
        self.engine = engine
        self._rng = rng or random.Random()
        self._client = None  # lazily created chat client

        self._use_nim = _HAS_OPENAI and config.api_key_is_valid(self.api_key)
        if self._use_nim:
            try:
                self._client = self._create_client()
            except Exception as e:  # creation failed -> fall back
                logger.warning("Could not create NVIDIA OpenAI client (%s); using fallback", e)
                self._use_nim = False

    @property
    def llm_mode(self) -> str:
        return "nim" if self._use_nim else "fallback"

    @property
    def llm_reason(self) -> str:
        if self._use_nim:
            return f"NVIDIA NIM active ({self.model})"
        if not _HAS_OPENAI:
            return "openai package not installed"
        if not config.api_key_is_valid(self.api_key):
            return "NVIDIA_API_KEY not set"
        return "NIM client unavailable"

    # -- client creation (separated for monkeypatching) ----------------------
    def _create_client(self):
        # OpenAI SDK pointed at NVIDIA's endpoint.
        return OpenAI(base_url=NVIDIA_BASE_URL, api_key=self.api_key)

    # -- main entry ----------------------------------------------------------
    def choose_move(
        self,
        board: chess.Board,
        system_prompt: str,
        context: str = "",
    ) -> MoveDecision:
        """Return a legal move for ``board``. The result is ALWAYS legal.

        Tries the LLM (if active); if it fails, times out, or returns an
        illegal/unparseable move, falls back to a locally chosen legal move.
        """
        legal_ucis = [m.uci() for m in board.legal_moves]
        if not legal_ucis:
            raise ValueError("No legal moves available (game is over)")

        if self._use_nim:
            decision = self._try_llm(board, system_prompt, context, legal_ucis)
            if decision is not None:
                return decision
            logger.info("LLM move unusable; using local fallback for this move")

        return self._fallback_decision(board, legal_ucis)

    # -- LLM path ------------------------------------------------------------
    def _try_llm(
        self,
        board: chess.Board,
        system_prompt: str,
        context: str,
        legal_ucis: List[str],
    ) -> Optional[MoveDecision]:
        user_content = self._build_user_message(board, context, legal_ucis)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            response = self._invoke_with_timeout(messages)
        except Exception as e:
            logger.warning("LLM invocation failed: %s", e)
            return None
        if response is None:
            return None

        text = _answer_text(response)
        move_uci = self._parse_move(board, text, legal_ucis)
        if move_uci is None:
            logger.info("Could not parse a legal move from LLM answer: %r", text[:120])
            return None

        rationale = self._parse_rationale(text) or "Chosen by NVIDIA NIM model."
        return MoveDecision(move_uci=move_uci, rationale=rationale, source="nim")

    def _invoke_with_timeout(self, messages):
        # Reasoning options via extra_body. With thinking ON the model reasons
        # about the best move before answering (better play, a bit slower).
        # Non-reasoning models simply ignore these extras.
        extra_body = {
            "chat_template_kwargs": {"enable_thinking": config.LLM_ENABLE_THINKING},
            "reasoning_budget": config.LLM_REASONING_BUDGET,
        }

        def _call():
            return self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=config.LLM_TEMPERATURE,
                top_p=config.LLM_TOP_P,
                max_tokens=config.LLM_MAX_TOKENS,
                extra_body=extra_body,
                stream=False,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_call)
            try:
                return future.result(timeout=self.timeout)
            except concurrent.futures.TimeoutError:
                future.cancel()
                raise TimeoutError(f"LLM timed out after {self.timeout}s")

    @staticmethod
    def _parse_move(board: chess.Board, text: str, legal_ucis: List[str]) -> Optional[str]:
        """Find a legal move in the model's answer.

        Order of attempts:
        1. An explicit ``MOVE: <uci>`` line that is legal.
        2. Any bare UCI token in the text that is legal.
        3. Any SAN token (e.g. "Nf3", "O-O") that parses to a legal move.
        """
        legal = set(legal_ucis)

        m = _MOVE_LINE_RE.search(text)
        if m and m.group(1).lower() in legal:
            return m.group(1).lower()

        for cand in _ANY_UCI_RE.findall(text):
            if cand.lower() in legal:
                return cand.lower()

        # SAN fallback: scan word-like tokens and try to parse each as SAN.
        for token in re.findall(r"[A-Za-z][A-Za-z0-9+#=\-]*", text):
            try:
                mv = board.parse_san(token)
            except Exception:
                continue
            if mv.uci() in legal:
                return mv.uci()
        return None

    @staticmethod
    def _parse_rationale(text: str) -> str:
        """Pull a short rationale if the model provided one (optional)."""
        m = re.search(r"(?:WHY|REASON|RATIONALE)\s*[:=]\s*(.+)", text, re.IGNORECASE)
        if m:
            return m.group(1).strip().split("\n")[0][:200]
        # Otherwise use the first non-empty, non-MOVE line as a loose rationale.
        for line in text.splitlines():
            line = line.strip()
            if line and not _MOVE_LINE_RE.match(line):
                return line[:200]
        return ""

    @staticmethod
    def _build_user_message(board: chess.Board, context: str, legal_ucis: List[str]) -> str:
        parts = [
            f"FEN: {board.fen()}",
            f"Side to move: {'White' if board.turn == chess.WHITE else 'Black'}",
            f"Legal moves (UCI): {', '.join(legal_ucis)}",
            "",
            "Pick exactly ONE move from the legal list above.",
            "Reply with the move on its own line in this exact format:",
            "MOVE: <uci>",
            "then optionally a second line:",
            "WHY: <one short sentence>",
            "Use UCI notation (e.g. e2e4, g1f3, e7e8q for promotion).",
        ]
        if context:
            parts.append("")
            parts.append(context)
        return "\n".join(parts)

    # -- fallback path -------------------------------------------------------
    def _fallback_decision(self, board: chess.Board, legal_ucis: List[str]) -> MoveDecision:
        best: Optional[str] = None
        if self.engine is not None:
            try:
                ev = self.engine.evaluate(board)
                if ev.best_move and ev.best_move in legal_ucis:
                    best = ev.best_move
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("Fallback engine eval failed: %s", e)

        if best is None:
            best = self._rng.choice(legal_ucis)
            rationale = "Fallback: random legal move (no engine/LLM available)."
        else:
            rationale = "Fallback: engine's best move (LLM unavailable)."

        return MoveDecision(move_uci=best, rationale=rationale, source="fallback")
