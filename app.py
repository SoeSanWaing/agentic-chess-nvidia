"""Streamlit dashboard for Agentic Chess.

Views (single page, switched via session_state — robust across Streamlit
versions, no st.navigation needed):
- "play"   : board (right) + latest move pair (left), live.
- "review" : after game over — White & Black reviews SIDE BY SIDE (no board).
- "moves"  : full annotated move list.
- "chart"  : two-line centipawn-loss chart (White=red, Black=blue).

Run (use the project's venv Python):
    .venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import time

import streamlit as st

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config
from game_controller import GameController
from ui_helpers import (
    LABEL_COLORS,
    render_board,
    render_eval_chart,
    render_eval_chart_altair,
    render_move_row,
)

st.set_page_config(page_title="Agentic Chess", layout="wide", page_icon="♟️")

# ---------------------------------------------------------------------------
# A little styling to make the UI more engaging.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; }
      .ac-card { background: #ffffff; border: 1px solid #e6e8eb; border-radius: 14px;
                 padding: 18px 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
      .ac-card.white { border-top: 5px solid #d1495b; }
      .ac-card.black { border-top: 5px solid #2e5eaa; }
      .ac-acc { font-size: 2.4rem; font-weight: 800; line-height: 1; }
      .ac-sub { color: #6e7781; font-size: 0.85rem; }
      .ac-chip { display:inline-block; padding:2px 9px; border-radius:11px;
                 font-size:0.78rem; font-weight:600; margin:2px 4px 2px 0; color:#fff; }
      .ac-result { font-size: 1.3rem; font-weight: 800; text-align:center;
                   padding: 12px; border-radius: 12px; background:#f0f3f6; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "controller" not in st.session_state:
    st.session_state.controller = GameController()
if "view" not in st.session_state:
    st.session_state.view = "play"

controller: GameController = st.session_state.controller


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _mode_badge(label: str, mode: str, is_main: bool, reason: str) -> str:
    color = "#1a7f37" if is_main else "#bf8700"
    icon = "🟢" if is_main else "🟠"
    return (
        f"<span title='{reason}' style='background:{color};color:white;"
        f"padding:4px 10px;border-radius:12px;font-size:0.85rem;margin-right:8px;'>"
        f"{icon} {label}: {mode}</span>"
    )


def _acc_color(acc) -> str:
    if acc is None:
        return "#6e7781"
    if acc >= 80:
        return "#1a7f37"
    if acc >= 60:
        return "#1f6feb"
    if acc >= 40:
        return "#bf8700"
    return "#cf222e"


def _quality_chips(counts: dict) -> str:
    order = ["Best", "Excellent", "Good", "Book", "Forced",
             "Inaccuracy", "Mistake", "Blunder"]
    chips = []
    for k in order:
        n = counts.get(k, 0)
        if n:
            c = LABEL_COLORS.get(k, "#6e7781")
            chips.append(f"<span class='ac-chip' style='background:{c}'>{k} {n}</span>")
    return "".join(chips)


def _review_card(side: str, data: dict) -> None:
    stats = data.get("stats", {})
    acc = stats.get("accuracy")
    css = "white" if side == "White" else "black"
    icon = "♔" if side == "White" else "♚"

    st.markdown(f"<div class='ac-card {css}'>", unsafe_allow_html=True)
    st.markdown(f"#### {icon} {side}")
    st.markdown(
        f"<div class='ac-acc' style='color:{_acc_color(acc)}'>"
        f"{acc if acc is not None else '—'}<span style='font-size:1rem'>%</span></div>"
        f"<div class='ac-sub'>accuracy</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg loss", f"{stats.get('avg_loss', '—')} cp")
    c2.metric("Blunders", stats.get("blunders", 0))
    c3.metric("Mistakes", stats.get("mistakes", 0))

    if stats.get("opening"):
        st.caption(f"Opening: **{stats['opening']}**")

    chips = _quality_chips(stats.get("counts", {}))
    if chips:
        st.markdown(chips, unsafe_allow_html=True)

    st.write(data.get("summary", "—"))

    worst = stats.get("worst_move_san")
    if worst and stats.get("worst_loss"):
        better = stats.get("worst_better_move")
        btxt = f" · better: **{better}**" if better else ""
        st.markdown(
            f"🔻 **Biggest mistake:** {worst} "
            f"(−{stats.get('worst_loss')} cp){btxt}"
        )

    tps = stats.get("turning_points") or []
    if tps:
        with st.expander(f"Turning points ({len(tps)})"):
            for t in tps:
                bt = f" → better: {t['better_move']}" if t.get("better_move") else ""
                st.markdown(
                    f"- **Move {t['move_no']}**: {t['san']} "
                    f"({t['label']}, −{t['centipawn_loss']} cp){bt}"
                )

    advice = data.get("advice") or []
    if advice:
        st.markdown("**How to improve**")
        for a in advice:
            st.markdown(f"- {a}")

    st.markdown("</div>", unsafe_allow_html=True)


def _review_markdown(review: dict, result: str | None) -> str:
    lines = ["# Agentic Chess — Game Review", ""]
    if result:
        lines.append(f"**Result:** {result}\n")
    for side in ("White", "Black"):
        data = review.get(side, {}) if review else {}
        stats = data.get("stats", {})
        lines.append(f"## {side}")
        if stats.get("accuracy") is not None:
            lines.append(
                f"- Accuracy: {stats['accuracy']}% · Avg loss: {stats.get('avg_loss')} cp · "
                f"Blunders: {stats.get('blunders', 0)}, Mistakes: {stats.get('mistakes', 0)}, "
                f"Inaccuracies: {stats.get('inaccuracies', 0)}"
            )
        if stats.get("opening"):
            lines.append(f"- Opening: {stats['opening']}")
        lines.append("")
        lines.append(data.get("summary", "_No summary available._"))
        if stats.get("worst_move_san"):
            lines.append(
                f"- Biggest mistake: {stats['worst_move_san']} (−{stats.get('worst_loss')} cp); "
                f"better was {stats.get('worst_better_move') or 'n/a'}."
            )
        for a in data.get("advice") or []:
            lines.append(f"- Improve: {a}")
        lines.append("")
    return "\n".join(lines)


def _go(view: str) -> None:
    st.session_state.view = view
    st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Controls")
    st.caption(
        "Two AI agents (White & Black) play; a Stockfish-backed judge grades "
        "every move. No GPU needed — the model runs on NVIDIA's cloud."
    )
    running = controller.is_running()
    if not running:
        if st.button("▶ Start game", type="primary", use_container_width=True):
            st.session_state.view = "play"
            controller.start()
            st.rerun()
    else:
        if st.button("⏹ Stop", use_container_width=True):
            controller.stop()
            st.rerun()

    st.divider()
    st.caption(f"Move pacing: {config.MIN_SECONDS_BETWEEN_MOVES}s between moves")
    st.caption(f"Stockfish think time: {config.STOCKFISH_LIMIT_SECONDS}s/move")


# ---------------------------------------------------------------------------
# Header + mode banner
# ---------------------------------------------------------------------------
st.title("♟️ Agentic Chess")

snap = controller.get_snapshot()

agents_badge = _mode_badge(
    "Agents",
    "NVIDIA NIM (cloud)" if snap.llm_mode == "nim" else "Fallback (offline moves)",
    snap.llm_mode == "nim",
    snap.llm_reason or "",
)
judge_badge = _mode_badge(
    "Judge",
    "Stockfish (full accuracy)" if snap.judge_mode == "stockfish" else "Heuristic (reduced accuracy)",
    snap.judge_mode == "stockfish",
    snap.judge_reason or "",
)
st.markdown(agents_badge + judge_badge, unsafe_allow_html=True)

if snap.error:
    st.error(f"Game error: {snap.error}")

game_over = snap.is_game_over
# Force the play view while a game is running or not yet finished.
view = st.session_state.view if game_over else "play"


# ---------------------------------------------------------------------------
# VIEW: play (board right, latest pair left)
# ---------------------------------------------------------------------------
if view == "play":
    col_left, col_board = st.columns([1, 1])
    with col_board:
        st.subheader("Board")
        last_uci = snap.moves[-1].uci if snap.moves else None
        st.markdown(render_board(snap.fen, last_uci), unsafe_allow_html=True)
        st.info(f"**{snap.turn} to move**" if not game_over else f"**{snap.result}**")
    with col_left:
        if not snap.moves:
            st.subheader("Moves & Feedback")
            st.write("No moves yet. Click **Start game** in the sidebar.")
        else:
            st.subheader("Latest move")
            lw = next((m for m in reversed(snap.moves) if m.color == "White"), None)
            lb = next((m for m in reversed(snap.moves) if m.color == "Black"), None)
            for m in sorted([x for x in (lw, lb) if x], key=lambda m: m.ply):
                render_move_row(m)
            st.caption("The full review and tools appear when the game ends.")


# ---------------------------------------------------------------------------
# VIEW: review (side-by-side cards, no board)
# ---------------------------------------------------------------------------
elif view == "review":
    result = snap.result or "Game over"
    # Winner highlight.
    banner = result
    if "White wins" in result:
        banner = "🏆 " + result
    elif "Black wins" in result:
        banner = "🏆 " + result
    elif "Draw" in result:
        banner = "🤝 " + result
    st.markdown(f"<div class='ac-result'>{banner}</div>", unsafe_allow_html=True)
    st.write("")

    if snap.review:
        cw, cb = st.columns(2)
        with cw:
            _review_card("White", snap.review.get("White", {}))
        with cb:
            _review_card("Black", snap.review.get("Black", {}))

        st.write("")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("📜 View all moves & feedback", use_container_width=True):
                _go("moves")
        with b2:
            if st.button("📈 View evaluation chart", use_container_width=True):
                _go("chart")
        with b3:
            st.download_button(
                "⬇ Download review (Markdown)",
                data=_review_markdown(snap.review, snap.result),
                file_name="chess_game_review.md",
                mime="text/markdown",
                use_container_width=True,
            )
    else:
        st.info("Review is being generated…")


# ---------------------------------------------------------------------------
# VIEW: moves (full annotated list)
# ---------------------------------------------------------------------------
elif view == "moves":
    if st.button("⟵ Back to review"):
        _go("review")
    st.subheader("All moves & feedback")
    st.caption(f"Result: {snap.result} · {len(snap.moves)} moves")
    for m in snap.moves:
        render_move_row(m)


# ---------------------------------------------------------------------------
# VIEW: chart (two-line centipawn-loss chart)
# ---------------------------------------------------------------------------
elif view == "chart":
    if st.button("⟵ Back to review"):
        _go("review")
    st.subheader("📈 Evaluation chart — centipawn loss per move")
    st.caption(
        "Lower is better (0 = the engine's best move). Taller spikes = bigger "
        "mistakes. **Red = White, Blue = Black.** Hover a point to see the move "
        "and its centipawn loss. Capped at 500 cp for readability."
    )
    chart = render_eval_chart_altair(snap.moves)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)
    else:
        # Fallback to the static matplotlib chart if Altair is unavailable.
        fig = render_eval_chart(snap.moves)
        if fig is not None:
            st.pyplot(fig)
        else:
            st.info("Not enough data to chart yet.")

    if snap.review:
        c1, c2 = st.columns(2)
        ws = snap.review.get("White", {}).get("stats", {})
        bs = snap.review.get("Black", {}).get("stats", {})
        c1.metric("White accuracy", f"{ws.get('accuracy', '—')}%",
                  help=f"Avg loss {ws.get('avg_loss','—')} cp · {ws.get('blunders',0)} blunders")
        c2.metric("Black accuracy", f"{bs.get('accuracy', '—')}%",
                  help=f"Avg loss {bs.get('avg_loss','—')} cp · {bs.get('blunders',0)} blunders")


# ---------------------------------------------------------------------------
# After the game just ended, jump to the review once (so the user lands there).
# ---------------------------------------------------------------------------
if game_over and st.session_state.view == "play":
    st.session_state.view = "review"
    st.rerun()


# ---------------------------------------------------------------------------
# Auto-refresh while the game runs
# ---------------------------------------------------------------------------
if controller.is_running():
    time.sleep(1.0)
    st.rerun()
