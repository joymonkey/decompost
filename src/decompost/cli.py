"""Pinokio-ready CLI launcher for DECOMPOST Studio."""
from __future__ import annotations

import argparse
import logging
import sys

import uvicorn


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="decompost",
        description="Launch DECOMPOST — Modular Audio Decompilation & Stem Refinement Studio.",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7870, help="Bind port (default: 7870)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    url = f"http://{args.host}:{args.port}"
    print(f"DECOMPOST Studio running at {url}", flush=True)
    uvicorn.run("decompost.api.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
