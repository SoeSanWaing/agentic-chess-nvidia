"""CLI entry: run two chess agents (White + Black) against a running server.

Usage (after starting the server with `python -m chess_server.main`):

    python -m agent.main --server localhost

Both agents use NVIDIA NIM when NVIDIA_API_KEY is set, otherwise they run in
offline fallback mode. A JudgeEngine (Stockfish if available) is shared so the
fallback can pick strong moves and so agents can reflect on eval swings.

Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import logging
import time

import requests

import config
from agent.llm_client import MoveProvider
from agent.match import run_threaded_match
from judge.engine import JudgeEngine
from logging_setup import setup_logging


def _print_cycle(tag):
    def _cb(result):
        if result.acted:
            print(f"[{tag}] {result.move_uci}  ({result.source})  {result.rationale}")
        elif result.note and result.note not in ("waiting (Black to move)", "waiting (White to move)"):
            print(f"[{tag}] … {result.note}")
    return _cb


def main() -> None:
    parser = argparse.ArgumentParser(description="Run White + Black chess agents")
    parser.add_argument("--server", default=config.DEFAULT_SERVER_IP, help="Server IP/hostname")
    parser.add_argument("--white-name", default="WhiteBot")
    parser.add_argument("--black-name", default="BlackBot")
    parser.add_argument("--reset", action="store_true", help="Reset the game before starting")
    args = parser.parse_args()

    setup_logging()
    logging.getLogger("agent").info("Starting two-agent match vs %s", args.server)

    if args.reset:
        try:
            requests.post(config.build_url(args.server, "reset"), timeout=config.REQUEST_TIMEOUT)
        except requests.RequestException as e:
            print(f"Could not reset: {e}")

    judge = JudgeEngine().open()
    white = MoveProvider(engine=judge)
    black = MoveProvider(engine=judge)

    print(f"White agent mode: {white.llm_mode} ({white.llm_reason})")
    print(f"Black agent mode: {black.llm_mode} ({black.llm_reason})")
    print(f"Judge mode: {judge.judge_mode}")

    handles = run_threaded_match(
        server_ip=args.server,
        white_provider=white,
        black_provider=black,
        white_name=args.white_name,
        black_name=args.black_name,
        judge_engine=judge,
        on_white_cycle=_print_cycle("White"),
        on_black_cycle=_print_cycle("Black"),
    )

    try:
        while True:
            time.sleep(1)
            try:
                state = requests.get(
                    config.build_url(args.server, "state"), timeout=config.REQUEST_TIMEOUT
                ).json()
                if state.get("is_game_over"):
                    print(f"Game over: {state.get('result')}")
                    break
            except requests.RequestException:
                pass
    except KeyboardInterrupt:
        print("Stopping…")
    finally:
        handles.stop()
        judge.close()


if __name__ == "__main__":
    main()
