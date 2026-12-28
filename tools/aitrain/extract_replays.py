#!/usr/bin/env python3
"""Run the patched spring-headless over one or more replays.

Example:
    python tools/aitrain/extract_replays.py --out dataset \
        replay1.sdfz replay2.sdfz
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", nargs="+", help="One or more .sdfz replay files")
    parser.add_argument("--out", required=True, help="Output dataset directory")
    parser.add_argument(
        "--engine",
        default=str(Path(__file__).resolve().parents[2] / "build" / "spring-headless"),
        help="Path to patched spring-headless (default: <repo>/build/spring-headless)",
    )
    parser.add_argument("--stride", type=int, default=15, help="Sample every N simulation frames")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N simulation frames (0 = all)")
    parser.add_argument("--no-max-speed", action="store_true", help="Keep real-time replay speed")
    parser.add_argument("--all-players", action="store_true", help="Extract losing players too (default: winning ally team only)")
    parser.add_argument("--no-only-local", action="store_true", help="Allow network sockets while replaying")
    parser.add_argument("--engine-arg", action="append", default=[], help="Extra argument forwarded to spring-headless")
    args = parser.parse_args(argv)

    engine = Path(args.engine)
    if not engine.is_file():
        print(f"error: patched engine not found: {engine}", file=sys.stderr)
        return 2

    for replay in args.replays:
        if not Path(replay).is_file():
            print(f"error: replay not found: {replay}", file=sys.stderr)
            return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [str(engine)]
    if not args.no_only_local:
        cmd.append("--only-local")
    cmd += [
        "--ai-extract-out", str(out_dir),
        f"--ai_extract_stride={args.stride}",
        f"--ai_extract_max_frames={args.max_frames}",
        f"--ai-extract-max-speed={'false' if args.no_max_speed else 'true'}",
    ]
    if args.all_players:
        cmd.append("--ai-extract-all-players")
    cmd += args.engine_arg
    cmd += [str(Path(r).resolve()) for r in args.replays]

    print("[aitrain] running:", " ".join(cmd))
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
