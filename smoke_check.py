"""One-line smoke check: prints active resource limits and detected modes.

Run after activating the .venv:

    python smoke_check.py

It makes NO network calls and starts NO engine - it only reads configuration
and checks for the presence of the API key / Stockfish binary / opening book,
so you can confirm the setup is safe and see which mode you'll run in.
"""

import config


def main() -> None:
    modes = config.detect_modes()
    print("=== Agentic Chess - smoke check ===")
    print("Resource limits:")
    print(f"  Stockfish think time : {config.STOCKFISH_LIMIT_SECONDS}s per move")
    print(f"  Stockfish threads    : {config.STOCKFISH_THREADS}")
    print(f"  Stockfish hash       : {config.STOCKFISH_HASH_MB} MB")
    print(f"  LLM timeout          : {config.LLM_TIMEOUT}s")
    print(f"  Min sec between moves : {config.MIN_SECONDS_BETWEEN_MOVES}s")
    print(f"  Max illegal retries  : {config.MAX_ILLEGAL_RETRIES}")
    print("Detected modes:")
    llm_tag = "MAIN" if modes.llm_is_main else "FALLBACK"
    judge_tag = "MAIN" if modes.judge_is_main else "FALLBACK"
    print(f"  LLM   : {modes.llm_mode:9s} [{llm_tag}]  ({modes.llm_reason})")
    print(f"  Judge : {modes.judge_mode:9s} [{judge_tag}]  ({modes.judge_reason})")
    print("Paths:")
    print(f"  Stockfish path    : {config.STOCKFISH_PATH}")
    print(f"  Opening book path : {config.OPENING_BOOK_PATH}")


if __name__ == "__main__":
    main()
