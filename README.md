# Agentic Chess

Two AI agents (White and Black) play a full, legal game of chess while a
Stockfish-backed **Judge** grades every move (Best / Excellent / Good /
Inaccuracy / Mistake / Blunder / Book / Forced), names the opening, and writes
an end-of-game review per side.

Built on the same pattern as the course soccer project
(`MiniProject-2/the_soccer_pitch-main`): a game **server** with a REST API, a
**Streamlit dashboard**, and autonomous **LLM agents** with memory, planning,
and reflection — but with chess rules instead of soccer physics.

## How it stays accurate (and why there's no cheating on grading)

Responsibilities are split so each part does what it's best at:

| Concern | Who decides it |
|--------|----------------|
| Move **legality** | `python-chess` (the server rejects illegal moves) |
| Move **quality / label** | **Stockfish** eval → centipawn-loss classifier (numbers only) |
| **Opening** name | offline opening table (+ optional Polyglot book) |
| **Prose** (reasons, review) | the LLM — but it may **never** change the label |

So the labels come from objective engine numbers; the language model only turns
those numbers into readable sentences.

## No GPU required

The agents use **NVIDIA NIM**, a *cloud* API reached through the OpenAI SDK
pointed at `https://integrate.api.nvidia.com/v1`. Your machine sends text to
NVIDIA's servers over HTTPS and gets a move back — there is **no local model
and no GPU**. You only need a free API key from <https://build.nvidia.com/>.

Set `LLM_MODEL` in `.env` to any **live** NVIDIA model (models retire over
time). This project was last verified with
`nvidia/nemotron-3.5-lightning-30b-a3b`. The move is parsed from plain text,
so the model does **not** need structured-output support, and reasoning models
work too (their "thinking" is stripped before parsing).

If the key is missing, or a chosen model is retired (HTTP 410) or rate-limited
(HTTP 429), everything still runs in **fallback mode** (legal moves chosen
locally) so you can always demo. The dashboard shows which mode you're in.

## Will it crash my laptop? No.

Chess here is lighter than the soccer app (turn-based, idle between moves, no
60 Hz physics loop). The only local compute is Stockfish, capped at
`0.1s` per move on a single thread. See `config.py` for all limits.

## Layout

```
agentic_chess/
├── config.py          # central resource limits + mode detection
├── smoke_check.py     # prints limits + detected modes (no network/engine)
├── chess_server/      # FastAPI board server (state + REST API)
├── judge/             # Stockfish engine, classifier, opening book, reviewer, review
├── agent/             # Look-Think-Act LLM agents + memory/planner/reflection/strategy
├── game_controller.py # in-process game driver used by the dashboard
├── app.py             # Streamlit dashboard (board right, feedback left, mode banner)
├── engines/           # (you provide) Stockfish binary + opening book
├── requirements.txt
└── .env.example
```

## Setup (Windows PowerShell)

```powershell
cd "MiniProject-2\agentic_chess"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env     # then edit .env (see below)
python smoke_check.py      # confirm limits + which mode you're in
```

### Configure `.env`

- `NVIDIA_API_KEY` — paste your free key from <https://build.nvidia.com/>.
  Leave blank to run in offline fallback mode.
- `STOCKFISH_PATH` — download Stockfish (free, CPU) from
  <https://stockfishchess.org/download/> and save it as `engines\stockfish.exe`
  (or point this at wherever you saved it). Leave as-is if you don't have it;
  the judge falls back to reduced-accuracy heuristics.
- `OPENING_BOOK_PATH` — optional Polyglot `.bin` book in `engines\book.bin`
  for richer "still in book" detection. Opening names work without it.

## Running

### Option A — Dashboard (recommended for a demo)

One command runs the server logic, both agents, and the judge in-process:

```powershell
streamlit run app.py
```

Click **Start game**. Watch the board (right) update move by move while the
left panel fills with color-coded labels, reasons, and the opening name. When
the game ends, a per-side review appears with a Markdown download button. The
mode banner at the top shows **Agents: NIM/Fallback** and
**Judge: Stockfish/Heuristic** (green = full, amber = fallback).

### Option B — REST server + two agents (mirrors the soccer project)

In one terminal:

```powershell
python -m chess_server.main        # starts FastAPI on :8000
```

In a second terminal (same `.venv` activated):

```powershell
python -m agent.main --server localhost --reset
```

The agents read `GET /api/state` and submit `POST /api/move`; illegal moves are
rejected and retried. Watch the console for each move and its source
(`nim`/`fallback`).

## Reading the mode banner

| Badge | Meaning |
|-------|---------|
| 🟢 Agents: NVIDIA NIM (cloud) | Real LLM is choosing moves |
| 🟠 Agents: Fallback (offline moves) | No API key / no network — local legal moves |
| 🟢 Judge: Stockfish (full accuracy) | Move grading uses Stockfish |
| 🟠 Judge: Heuristic (reduced accuracy) | No Stockfish binary — material heuristic |

Hover a badge to see *why* it's in that mode.

## Tests

```powershell
python -m pytest -q
```

101 tests cover the board model, REST API, engine wrapper (mocked + heuristic),
classifier thresholds, opening recognition, LLM client (NIM mock + fallback),
the agent loop, a full in-process game, the judge pipeline, and the review
builder. No API key or Stockfish binary is needed to run them.

## Troubleshooting

- **"It didn't work when I used NVIDIA last time."** Almost always a missing
  `NVIDIA_API_KEY`. NIM is a cloud API, not a local GPU model. Set the key in
  `.env` and re-run `python smoke_check.py` — the LLM badge should turn green.
- **Judge badge is amber.** You haven't placed a Stockfish binary at
  `STOCKFISH_PATH`. The game still runs with reduced-accuracy grading.
- **Agents play weird moves in fallback mode.** Expected — without an API key
  moves are random/greedy legal moves, so openings aren't followed. Add the key
  for principled play and "Book" labels.
```
