"""Shared Streamlit UI helpers used by app.py and the pages/ views."""

from __future__ import annotations

import chess
import chess.svg
import streamlit as st

# Color per move-quality label (used across the dashboard and pages).
LABEL_COLORS = {
    "Best": "#1a7f37",
    "Excellent": "#1a7f37",
    "Good": "#1f6feb",
    "Book": "#8250df",
    "Forced": "#6e7781",
    "Inaccuracy": "#bf8700",
    "Mistake": "#d1770a",
    "Blunder": "#cf222e",
}

# Side colors for the evaluation chart.
WHITE_COLOR = "#d1495b"  # red line = White
BLACK_COLOR = "#2e5eaa"  # blue line = Black


def get_controller():
    """Return the shared GameController from session state, or None.

    The controller is created in app.py; pages read the same instance because
    st.session_state is shared across a Streamlit multipage app.
    """
    return st.session_state.get("controller")


def render_move_row(m) -> None:
    """Render one annotated move: number, side, SAN, color-coded label, reason."""
    color = LABEL_COLORS.get(m.label, "#6e7781")
    move_no = (m.ply + 1) // 2
    prefix = f"{move_no}." if m.color == "White" else f"{move_no}…"
    loss = f" ({m.centipawn_loss}cp)" if m.centipawn_loss else ""
    opening = f" · _{m.opening}_" if m.opening and m.label == "Book" else ""
    st.markdown(
        f"<div style='margin-bottom:6px;'>"
        f"<b>{prefix} {m.color[0]} {m.san}</b> "
        f"<span style='color:{color};font-weight:600;'>[{m.label}{loss}]</span>"
        f"{opening}<br>"
        f"<span style='font-size:0.85rem;color:#444;'>{m.reason}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_board(fen: str, last_uci, size: int = 440) -> str:
    """Return an SVG string for the board, highlighting the last move + check."""
    board = chess.Board(fen)
    lastmove = None
    if last_uci:
        try:
            lastmove = chess.Move.from_uci(last_uci)
        except Exception:
            lastmove = None
    check_sq = board.king(board.turn) if board.is_check() else None
    return chess.svg.board(
        board=board, size=size, lastmove=lastmove, check=check_sq, coordinates=True
    )


def eval_chart_dataframe(moves):
    """Return a tidy DataFrame of per-move centipawn loss for both sides.

    Columns: move_no (int), side ("White"/"Black"), loss (int, capped),
    san (str), label (str). One row per move. Used by the interactive chart.
    """
    import pandas as pd

    rows = []
    for m in moves:
        side = getattr(m, "color", None)
        if side not in ("White", "Black"):
            continue
        cl = getattr(m, "centipawn_loss", None)
        rows.append({
            "move_no": (getattr(m, "ply", 0) + 1) // 2,
            "side": side,
            "loss": min(int(cl), 500) if cl is not None else 0,
            "san": getattr(m, "san", ""),
            "label": getattr(m, "label", ""),
        })
    return pd.DataFrame(rows)


def render_eval_chart_altair(moves):
    """Build an INTERACTIVE Altair chart with hover tooltips.

    Two lines (White=red, Black=blue), points on each move. Hovering a point
    shows side, move number, the move (SAN), its label, and centipawn loss.
    Returns an Altair chart, or None if Altair/data is unavailable.
    """
    if not moves:
        return None
    try:
        import altair as alt

        df = eval_chart_dataframe(moves)
        if df.empty:
            return None

        color_scale = alt.Scale(
            domain=["White", "Black"], range=[WHITE_COLOR, BLACK_COLOR]
        )

        base = alt.Chart(df).encode(
            x=alt.X("move_no:Q", title="Move number"),
            y=alt.Y("loss:Q", title="Centipawn loss (lower is better)"),
            color=alt.Color("side:N", scale=color_scale, title="Side"),
        )

        lines = base.mark_line(interpolate="monotone")

        # A selection that highlights the nearest point on hover.
        hover = alt.selection_point(
            fields=["move_no", "side"], nearest=True, on="mouseover",
            empty=False, clear="mouseout",
        )
        points = base.mark_circle(size=70).encode(
            opacity=alt.condition(hover, alt.value(1.0), alt.value(0.45)),
            tooltip=[
                alt.Tooltip("side:N", title="Side"),
                alt.Tooltip("move_no:Q", title="Move"),
                alt.Tooltip("san:N", title="Played"),
                alt.Tooltip("label:N", title="Quality"),
                alt.Tooltip("loss:Q", title="Centipawn loss"),
            ],
        ).add_params(hover)

        return (lines + points).properties(height=380).interactive()
    except Exception:
        return None


def render_eval_chart(moves):
    """matplotlib fallback: static two-line chart. Returns a Figure or None."""
    from judge.review import loss_series

    if not moves:
        return None
    white = loss_series(moves, "White")
    black = loss_series(moves, "Black")
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.plot(white["move_no"], white["loss"], color=WHITE_COLOR, marker="o",
                markersize=3, linewidth=1.8, label="White")
        ax.plot(black["move_no"], black["loss"], color=BLACK_COLOR, marker="o",
                markersize=3, linewidth=1.8, label="Black")
        ax.set_xlabel("Move number")
        ax.set_ylabel("Centipawn loss")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        return fig
    except Exception:
        return None
