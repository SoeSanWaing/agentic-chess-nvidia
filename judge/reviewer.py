"""Prose generation for the Judge (reasons + reviews).

IMPORTANT: this module turns OBJECTIVE numbers (already decided by the engine
and the classifier) into readable sentences. It does NOT decide labels or
scores. If an LLM is available it writes nicer prose; otherwise a rule-based
template is used. Either way the numeric label is unchanged.
"""

from __future__ import annotations

import concurrent.futures
import logging
from typing import List, Optional

import config

logger = logging.getLogger("judge")

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
try:
    from openai import OpenAI  # type: ignore
    _HAS_OPENAI = True
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore
    _HAS_OPENAI = False


_SYSTEM = (
    "You are a concise chess coach. You are given OBJECTIVE facts about a move "
    "that were computed by a chess engine (the label, centipawn loss, the "
    "engine's best move, and the opening name). Write ONE short sentence (max "
    "25 words) explaining the move to a learner. Do NOT contradict the given "
    "label or numbers. Do NOT invent variations."
)


class Reviewer:
    """Writes per-move reasons and end-of-game summaries.

    Args:
        api_key: NVIDIA key (defaults to config). If absent, rule-based prose.
        model: NIM model id.
        timeout: hard timeout for an LLM call.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        reason_mode: Optional[str] = None,
    ):
        self.api_key = api_key if api_key is not None else config.NVIDIA_API_KEY
        self.model = model or config.LLM_MODEL
        self.timeout = timeout if timeout is not None else config.LLM_TIMEOUT
        # "template" => per-move reasons never call the LLM (saves API requests).
        # The end-of-game summary may still use the LLM (only ~2 requests total).
        self.reason_mode = (reason_mode or config.JUDGE_REASON_MODE or "template").lower()
        self._client = None
        self._use_nim = _HAS_OPENAI and config.api_key_is_valid(self.api_key)
        if self._use_nim:
            try:
                self._client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=self.api_key)
            except Exception as e:  # pragma: no cover
                logger.warning("Reviewer LLM init failed (%s); using templates", e)
                self._use_nim = False

    @property
    def mode(self) -> str:
        return "nim" if self._use_nim else "template"

    # -- per-move reason -----------------------------------------------------
    def reason_for_move(
        self,
        *,
        san: str,
        label: str,
        centipawn_loss: Optional[int],
        best_move_san: Optional[str],
        opening: Optional[str],
        phase: str,
    ) -> str:
        """Return a one-sentence reason.

        Uses the LLM only when ``reason_mode == 'llm'`` AND a NIM client is
        available; otherwise a template (no API request). The move LABEL is
        unaffected either way - it comes from Stockfish, not from here.
        """
        if self._use_nim and self.reason_mode == "llm":
            prose = self._llm_reason(san, label, centipawn_loss, best_move_san, opening, phase)
            if prose:
                return prose
        return self._template_reason(san, label, centipawn_loss, best_move_san, opening)

    def _template_reason(self, san, label, cp_loss, best_san, opening) -> str:
        label_l = label.lower()
        if label == "Book":
            return f"{san} is a known opening move{f' in the {opening}' if opening else ''}."
        if label == "Forced":
            return f"{san} was the only legal move."
        if label in ("Best", "Excellent"):
            return f"{san} is {label_l} — it matches or nearly matches the engine's top choice."
        if label == "Good":
            return f"{san} is a reasonable move with only a small loss."
        # Inaccuracy / Mistake / Blunder
        loss_txt = f" (about {cp_loss} centipawns worse)" if cp_loss is not None else ""
        better = f" The engine preferred {best_san}." if best_san else ""
        return f"{san} is a {label_l}{loss_txt}.{better}"

    def _llm_reason(self, san, label, cp_loss, best_san, opening, phase) -> Optional[str]:
        facts = [
            f"Move: {san}",
            f"Label: {label}",
            f"Centipawn loss: {cp_loss if cp_loss is not None else 'n/a'}",
            f"Engine best move: {best_san or 'n/a'}",
            f"Opening: {opening or 'n/a'}",
            f"Phase: {phase}",
        ]
        try:
            text = self._chat(_SYSTEM, "\n".join(facts))
            return text.strip().split("\n")[0][:300] if text else None
        except Exception as e:
            logger.info("Reviewer LLM reason failed (%s); using template", e)
            return None

    def _chat(self, system: str, user: str) -> Optional[str]:
        """One OpenAI-SDK chat call against NVIDIA, with a hard timeout."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        def _call():
            return self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=config.LLM_TEMPERATURE,
                top_p=config.LLM_TOP_P,
                max_tokens=config.LLM_MAX_TOKENS,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                    "reasoning_budget": config.LLM_REASONING_BUDGET,
                },
                stream=False,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(_call)
            resp = future.result(timeout=self.timeout)
        try:
            return resp.choices[0].message.content or ""
        except Exception:
            return None

    # -- end-of-game summary -------------------------------------------------
    def summarize_side(
        self,
        *,
        side: str,
        opening: Optional[str],
        worst_label: Optional[str],
        worst_move_san: Optional[str],
        blunders: int,
        mistakes: int,
        avg_loss: Optional[float],
        advice_points: List[str],
    ) -> str:
        """Return a short multi-sentence review for one side."""
        if self._use_nim:
            prose = self._llm_summary(
                side, opening, worst_label, worst_move_san, blunders, mistakes, avg_loss, advice_points
            )
            if prose:
                return prose
        return self._template_summary(
            side, opening, worst_move_san, blunders, mistakes, avg_loss, advice_points
        )

    def _template_summary(self, side, opening, worst_san, blunders, mistakes, avg_loss, advice) -> str:
        parts = []
        if opening:
            parts.append(f"{side} played the {opening}.")
        parts.append(f"{side} made {blunders} blunder(s) and {mistakes} mistake(s).")
        if worst_san:
            parts.append(f"The costliest move was {worst_san}.")
        if avg_loss is not None:
            parts.append(f"Average centipawn loss was about {avg_loss:.0f}.")
        if advice:
            parts.append("To improve: " + "; ".join(advice) + ".")
        return " ".join(parts)

    def _llm_summary(self, side, opening, worst_label, worst_san, blunders, mistakes, avg_loss, advice) -> Optional[str]:
        facts = [
            f"Side: {side}",
            f"Opening: {opening or 'n/a'}",
            f"Blunders: {blunders}",
            f"Mistakes: {mistakes}",
            f"Costliest move: {worst_san or 'n/a'} ({worst_label or 'n/a'})",
            f"Average centipawn loss: {avg_loss if avg_loss is not None else 'n/a'}",
            "Candidate advice points: " + ("; ".join(advice) if advice else "n/a"),
        ]
        system = (
            "You are a chess coach. Using ONLY the engine-computed facts given, "
            "write a short 2-3 sentence review of this side's play with concrete, "
            "accurate improvement advice. Do not invent moves or variations."
        )
        try:
            text = self._chat(system, "\n".join(facts))
            return text.strip()[:800] if text else None
        except Exception as e:
            logger.info("Reviewer LLM summary failed (%s); using template", e)
            return None
