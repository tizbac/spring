#!/usr/bin/env python3
"""Generate and launch a 1v1 start script against RecoilNeuralAI.

Example:
    python tools/aitrain/play_vs_ai.py \
        --game "Tech Annihilation test-12131-a6a3284" \
        --map "Epic_Black_Dragon_Island_x40_V3.1" \
        --model checkpoints/aitrain/onnx/model.onnx

The human hosts on team 0 (ally team 0); RecoilNeuralAI controls team 1
(ally team 1) on the same machine. Use --write-only to generate the script
without launching the engine.
"""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence


def tdf_escape(value: str) -> str:
    return value.replace("\n", " ").replace("\r", " ")


def build_script(args: argparse.Namespace) -> str:
    print_name = tdf_escape(args.player_name)
    game = tdf_escape(args.game)
    map_name = tdf_escape(args.map)
    side = tdf_escape(args.side)
    enemy_side = tdf_escape(args.enemy_side)
    model_path = tdf_escape(args.model_path)
    meta_path = tdf_escape(args.meta_path)

    return f"""[GAME]
{{
\tIsHost=1;
\tMyPlayerName={print_name};
\tMapName={map_name};
\tGametype={game};
\tHostIP=127.0.0.1;
\tHostPort={args.host_port};
\tStartPosType=0;
\tRecordDemo=0;
\t[modoptions]
\t{{
\t\tmaxspeed=3;
\t\tminspeed=0.3;
\t\tstartenergy=1000;
\t\tstartmetal=1000;
\t}}
\tNumRestrictions=0;
\t[RESTRICT]
\t{{
\t}}
\t[PLAYER0]
\t{{
\t\tName={print_name};
\t\tSpectator=0;
\t\tTeam=0;
\t\tIsFromDemo=0;
\t}}
\t[AI0]
\t{{
\t\tName=NeuralBot;
\t\tShortName=RecoilNeuralAI;
\t\tVersion=0.1;
\t\tTeam=1;
\t\tIsFromDemo=0;
\t\tHost=0;
\t\t[Options]
\t\t{{
\t\t\tmodelpath={model_path};
\t\t\tmetapath={meta_path};
\t\t\tdecisioninterval={args.decision_interval};
\t\t\tmaxunits={args.max_units};
\t\t\tdebug={'1' if args.debug else '0'};
\t\t}}
\t}}
\t[TEAM0]
\t{{
\t\tTeamLeader=0;
\t\tAllyTeam=0;
\t\tSide={side};
\t}}
\t[TEAM1]
\t{{
\t\tTeamLeader=0;
\t\tAllyTeam=1;
\t\tSide={enemy_side};
\t}}
\t[ALLYTEAM0]
\t{{
\t\tNumAllies=0;
\t}}
\t[ALLYTEAM1]
\t{{
\t\tNumAllies=0;
\t}}
}}
"""


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="Game/mod archive name as shown in the lobby")
    parser.add_argument("--map", required=True, help="Map archive name as shown in the lobby")
    parser.add_argument("--player-name", default=os.environ.get("USER") or getpass.getuser(), help="Human player name")
    parser.add_argument("--side", default="ARM", help="Human faction/side (default: ARM)")
    parser.add_argument("--enemy-side", default="ARM", help="AI faction/side (default: ARM)")
    parser.add_argument("--host-port", type=int, default=8452, help="Local host port (default: 8452)")
    parser.add_argument("--decision-interval", type=int, default=15, help="AI decision interval in sim frames (default: 15)")
    parser.add_argument("--max-units", type=int, default=256, help="AI max encoded units (default: 256)")
    parser.add_argument("--debug", action="store_true", help="Enable RecoilNeuralAI debug logging")
    parser.add_argument("--model-path", default="models/aitrain/model.onnx", help="Model path inside game VFS")
    parser.add_argument("--meta-path", default="models/aitrain/model_meta.txt", help="Metadata path inside game VFS")
    parser.add_argument(
        "--model",
        default="",
        help="Quick-test host ONNX file path; sets RECOIL_NEURAL_ONNX for the engine",
    )
    parser.add_argument(
        "--meta",
        default="",
        help="Quick-test host metadata file path; sets RECOIL_NEURAL_META for the engine",
    )
    parser.add_argument(
        "--engine",
        default="",
        help="Engine executable (default: build/spring, or build/spring-headless if missing)",
    )
    parser.add_argument("--headless", action="store_true", help="Use build/spring-headless instead of build/spring")
    parser.add_argument(
        "--script-out",
        default="",
        help="Where to write the generated start script (default: <cwd>/aitrain_1v1_script.txt)",
    )
    parser.add_argument("--write-only", action="store_true", help="Only write the start script; do not launch the game")
    parser.add_argument("--engine-arg", action="append", default=[], help="Extra argument forwarded to the engine")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]

    if args.engine:
        engine = Path(args.engine).expanduser().resolve()
    elif args.headless:
        engine = (repo_root / "build" / "spring-headless").resolve()
    else:
        interactive = (repo_root / "build" / "spring").resolve()
        engine = interactive if interactive.is_file() else (repo_root / "build" / "spring-headless").resolve()

    script_path = (
        Path(args.script_out).expanduser().resolve()
        if args.script_out
        else (Path.cwd() / "aitrain_1v1_script.txt").resolve()
    )
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(build_script(args), encoding="utf-8")

    env = os.environ.copy()
    if args.model:
        env["RECOIL_NEURAL_ONNX"] = str(Path(args.model).expanduser().resolve())
    if args.meta:
        env["RECOIL_NEURAL_META"] = str(Path(args.meta).expanduser().resolve())

    print(f"[aitrain] wrote start script: {script_path}")
    if args.model:
        print(f"[aitrain] using ONNX model: {env['RECOIL_NEURAL_ONNX']}")
    if args.meta:
        print(f"[aitrain] using metadata: {env['RECOIL_NEURAL_META']}")

    if args.write_only:
        return 0

    if not engine.is_file():
        print(f"error: engine executable not found: {engine}", file=sys.stderr)
        print("build it first, e.g. cmake --build build --target engine-legacy", file=sys.stderr)
        return 2

    cmd = [str(engine), *args.engine_arg, str(script_path)]
    print("[aitrain] launching:", " ".join(cmd))
    return subprocess.run(cmd, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
