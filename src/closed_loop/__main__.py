"""CLI: python -m src.closed_loop {serve|run|resume|prepare-pcb}."""
from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.closed_loop")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="start the Perceptron website")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8600)
    serve.add_argument("--device", default="auto", help="default compute device (auto, cpu, mps, cuda)")
    for name in ("run", "resume"):
        sub.add_parser(name, help=f"{name} a closed-loop run (used by the website)").add_argument("--run-id",
                                                                                                    required=True)
    sub.add_parser("prepare-pcb", help="convert data/raw/pcb/DeepPCB_public into data/processed/pcb")
    args = parser.parse_args()
    if args.command == "serve":
        from src.closed_loop.server import serve as start
        start(args.host, args.port, device=args.device)
    elif args.command == "run":
        from src.closed_loop.runner import execute
        execute(args.run_id)
    elif args.command == "resume":
        from src.closed_loop.runner import resume
        resume(args.run_id)
    elif args.command == "prepare-pcb":
        from src.closed_loop.data_prep import convert_deeppcb
        print(json.dumps(convert_deeppcb(), indent=2))


if __name__ == "__main__":
    main()
