#!/usr/bin/env python3
"""Extract datasets from every replay in a directory, concurrently and idempotently.

Example:
    python tools/aitrain/extract_dir.py ~/.spring/demos --out dataset -j 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

GAME_SPEED = 30
SAMPLE_MAGIC = b"AITRAIN1"
SAMPLE_HEADER_SIZE = 44
UNIT_RECORD_SIZE_V1 = 64
UNIT_RECORD_SIZE_V2 = 96
COMMAND_FIXED_SIZE = 60
EXTRACT_MARKER_FORMAT = "aitrain-extract-done-v2"
FRAME_RE = re.compile(rb"\[f=(\d+)\]")


def sanitize_name(name: str) -> str:
    """Must match CAIDataset::SanitizeName in rts/Game/AIDataset.cpp."""
    out = "".join(c if (c.isascii() and (c.isalnum() or c in "_-.")) else "_" for c in name)
    if not out:
        out = "unnamed"
    return out[:80]


def game_dir_for(out_root: Path, replay: Path) -> Path:
    return out_root / sanitize_name(replay.stem)


def replay_total_frames(replay: Path) -> int:
    """Read the demo header's gameTime to estimate extraction progress frames."""
    try:
        try:
            opener = gzip.open(replay, "rb")
            with opener as f:
                header = f.read(352)
        except OSError:
            with replay.open("rb") as f:
                header = f.read(352)
        if len(header) < 352 or header[:16] != b"spring demofile\x00":
            return 0
        values = struct.unpack_from("<16sii256s16sQ12i", header, 0)
        game_time = int(values[8])
        return max(0, game_time * GAME_SPEED)
    except Exception:
        return 0


def validate_samples_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 16:
        return False
    try:
        with path.open("rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                if mm[:8] != SAMPLE_MAGIC:
                    return False
                version, _stride = struct.unpack_from("<II", mm, 8)
                if version == 1:
                    unit_record_size = UNIT_RECORD_SIZE_V1
                elif version == 2:
                    unit_record_size = UNIT_RECORD_SIZE_V2
                else:
                    return False
                size = len(mm)
                pos = 16
                while pos < size:
                    if pos + SAMPLE_HEADER_SIZE > size:
                        return False
                    _frame, num_units, num_commands = struct.unpack_from("<iII", mm, pos)
                    p = pos + SAMPLE_HEADER_SIZE + int(num_units) * unit_record_size
                    if p > size:
                        return False
                    for _ in range(int(num_commands)):
                        if p + COMMAND_FIXED_SIZE > size:
                            return False
                        unpacked = struct.unpack_from("<iBBH8fi3fI", mm, p)
                        p += COMMAND_FIXED_SIZE + 4 * int(unpacked[-1])
                        if p > size:
                            return False
                    pos = p
                return pos == size
            finally:
                mm.close()
    except Exception:
        return False


def extraction_is_complete(out_root: Path, replay: Path, all_players: bool = False) -> bool:
    game_dir = game_dir_for(out_root, replay)
    marker = game_dir / ".extract_done.json"

    if marker.is_file():
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            if (
                info.get("format") == EXTRACT_MARKER_FORMAT
                and Path(info.get("replay", "")) == replay.resolve()
                and bool(info.get("all_players", False)) == all_players
            ):
                return True
        except Exception:
            pass

    # Legacy/imported extraction directory without a marker: validate every
    # player's samples.bin reaches the exact end of the file.
    meta_path = game_dir / "meta.json"
    if not meta_path.is_file():
        # Engine completed with no winners: empty directory is still a done game.
        if game_dir.is_dir() and not any(game_dir.iterdir()):
            write_marker(out_root, replay, all_players)
            return True
        return False

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False

    map_info = meta.get("map", {})
    map_file = map_info.get("file")
    if not map_file or not (game_dir / map_file).is_file():
        return False

    players = meta.get("players", [])
    for player in players:
        samples_file = player.get("samples_file")
        if not samples_file:
            return False
        if not validate_samples_file(game_dir / samples_file):
            return False

    write_marker(out_root, replay, all_players)
    return True


def write_marker(out_root: Path, replay: Path, all_players: bool = False) -> None:
    game_dir = game_dir_for(out_root, replay)
    game_dir.mkdir(parents=True, exist_ok=True)
    st = replay.stat()
    info = {
        "format": EXTRACT_MARKER_FORMAT,
        "replay": str(replay.resolve()),
        "all_players": bool(all_players),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "completed_at": time.time(),
    }
    tmp = game_dir / ".extract_done.json.tmp"
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    os.replace(tmp, game_dir / ".extract_done.json")


def ensure_symlink(dst: Path, src: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and not dst.exists():
            dst.unlink()
        else:
            return
    dst.symlink_to(src)


def prepare_runtime_dir(engine: Path, out_root: Path, args: argparse.Namespace) -> Optional[Path]:
    if args.no_isolation:
        return None

    runtime = Path(args.isolation_dir).expanduser().resolve() if args.isolation_dir else (out_root / ".aitrain_engine_data")
    runtime.mkdir(parents=True, exist_ok=True)

    if args.isolation_dir:
        return runtime

    spring_data = Path(args.spring_data).expanduser() if args.spring_data else (Path.home() / ".spring")

    base_candidates = [
        engine.resolve().parent / "base",
        Path.home() / "RecoilEngine" / "build" / "base",
        Path.cwd() / "build" / "base",
    ]
    base_src = next((p for p in base_candidates if p.is_dir()), None)
    if base_src is not None:
        ensure_symlink(runtime / "base", base_src)

    for sub in ("maps", "games", "packages", "pool", "rapid", "luaui", "LuaUI"):
        src = spring_data / sub
        if src.exists():
            ensure_symlink(runtime / sub, src)

    (runtime / "cache").mkdir(exist_ok=True)
    cfg = runtime / "springsettings.cfg"
    if not cfg.exists():
        cfg.write_text("", encoding="utf-8")
    return runtime


def build_engine_cmd(
    engine: Path,
    out_root: Path,
    replay: Path,
    runtime_dir: Optional[Path],
    args: argparse.Namespace,
) -> List[str]:
    cmd: List[str] = [str(engine)]
    if not args.no_only_local:
        cmd.append("--only-local")
    if runtime_dir is not None:
        cmd += [
            "--isolation",
            "--isolation-dir", str(runtime_dir),
            "--write-dir", str(runtime_dir),
        ]
    cmd += [
        "--ai-extract-out", str(out_root),
        f"--ai_extract_stride={args.stride}",
        f"--ai_extract_max_frames={args.max_frames}",
        f"--ai-extract-max-speed={'false' if args.no_max_speed else 'true'}",
    ]
    if args.all_players:
        cmd.append("--ai-extract-all-players")
    cmd += args.engine_arg
    cmd.append(str(replay.resolve()))
    return cmd


def shorten(text: str, width: int) -> str:
    if len(text) <= width:
        return text.ljust(width)
    return text[: width - 1] + "…"


def render_bar(fraction: float, width: int = 30) -> str:
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(fraction * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def find_replays(root: Path, extensions: Sequence[str], recursive: bool) -> List[Path]:
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in extensions}
    iterator = root.rglob("*") if recursive else root.iterdir()
    replays = [p for p in iterator if p.is_file() and p.suffix.lower() in exts]
    return sorted(replays, key=lambda p: str(p).lower())


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("replay_dir", help="Directory containing replay files")
    parser.add_argument("--out", default=None, help="Dataset output directory (default: <replay_dir>/aitrain_dataset)")
    parser.add_argument("-j", "--workers", type=int, default=2, help="Number of replays to extract concurrently (default: 2)")
    parser.add_argument("--stride", type=int, default=15, help="Sample every N simulation frames (default: 15)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop each replay after N frames (0 = full replay)")
    parser.add_argument("--no-max-speed", action="store_true", help="Keep real-time replay speed")
    parser.add_argument("--all-players", action="store_true", help="Extract losing players too (default: winning ally team only)")
    parser.add_argument("--no-only-local", action="store_true", help="Do not pass --only-local to the engine")
    parser.add_argument(
        "--extensions",
        default=".sdfz",
        help="Comma-separated replay extensions (default: .sdfz)",
    )
    parser.add_argument("-r", "--recursive", action="store_true", help="Search subdirectories too")
    parser.add_argument(
        "--engine",
        default=str(Path(__file__).resolve().parents[2] / "build" / "spring-headless"),
        help="Path to patched spring-headless",
    )
    parser.add_argument(
        "--isolation-dir",
        default=None,
        help="Prepared isolation/data directory to pass to the engine (default: auto runtime dir under --out)",
    )
    parser.add_argument(
        "--spring-data",
        default=None,
        help="Source .spring data directory for auto-isolation symlinks (default: ~/.spring)",
    )
    parser.add_argument(
        "--no-isolation",
        action="store_true",
        help="Run engine without --isolation/--isolation-dir/--write-dir",
    )
    parser.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        help="Extra argument forwarded to spring-headless (repeatable)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    replay_dir = Path(args.replay_dir).expanduser().resolve()
    if not replay_dir.is_dir():
        print(f"error: replay directory not found: {replay_dir}", file=sys.stderr)
        return 2

    out_root = Path(args.out).expanduser().resolve() if args.out else (replay_dir / "aitrain_dataset")
    out_root.mkdir(parents=True, exist_ok=True)

    engine = Path(args.engine).expanduser().resolve()
    if not engine.is_file():
        print(f"error: patched engine not found: {engine}", file=sys.stderr)
        return 2

    extensions = [e.strip() for e in args.extensions.split(",") if e.strip()]
    replays = find_replays(replay_dir, extensions, args.recursive)
    if not replays:
        print(f"error: no replay files ({', '.join(extensions)}) found in {replay_dir}", file=sys.stderr)
        return 2

    # Detect basename collisions because the engine derives the output game
    # folder from the replay filename stem.
    by_stem: Dict[str, Path] = {}
    for replay in replays:
        stem = sanitize_name(replay.stem)
        if stem in by_stem:
            print(f"error: replay filename collision for output folder '{stem}': "
                  f"{by_stem[stem]} and {replay}", file=sys.stderr)
            return 2
        by_stem[stem] = replay

    skipped: List[Path] = []
    pending: List[Path] = []
    for replay in replays:
        if extraction_is_complete(out_root, replay, args.all_players):
            skipped.append(replay)
        else:
            pending.append(replay)

    print(f"[aitrain] replays={len(replays)} already_done={len(skipped)} pending={len(pending)} "
          f"workers={max(1, args.workers)} out={out_root}")

    if not pending:
        print("[aitrain] nothing to do; all replays are already extracted")
        return 0

    runtime_dir = prepare_runtime_dir(engine, out_root, args)

    logs_dir = out_root / ".logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    total_frames_by_replay: Dict[Path, int] = {r: replay_total_frames(r) for r in pending}
    log_paths: Dict[Path, Path] = {
        r: logs_dir / f"{sanitize_name(r.stem)}.log"
        for r in pending
    }
    states: Dict[Path, dict] = {
        r: {
            "log_path": log_paths[r],
            "log_pos": 0,
            "log_tail": b"",
            "frame": 0,
            "total": total_frames_by_replay[r],
            "status": "queued",
            "started": 0.0,
            "spinner": 0,
        }
        for r in pending
    }

    procs_lock = threading.Lock()
    active_procs: Dict[Path, subprocess.Popen] = {}
    state_lock = threading.Lock()

    def worker(replay: Path) -> Tuple[Path, int, str]:
        with state_lock:
            states[replay]["status"] = "running"
            states[replay]["started"] = time.time()

        log_path = log_paths[replay]
        cmd = build_engine_cmd(engine, out_root, replay, runtime_dir, args)
        line = f"[aitrain] starting {replay.name}: {' '.join(cmd)}\n"
        with log_path.open("w", encoding="utf-8") as log_f:
            log_f.write(line)
            log_f.flush()
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )
            except Exception as exc:
                return replay, 127, str(exc)
            with procs_lock:
                active_procs[replay] = proc
            rc = proc.wait()
            with procs_lock:
                active_procs.pop(replay, None)

        if rc == 0:
            write_marker(out_root, replay, args.all_players)
        return replay, rc, ""

    def update_state(replay: Path) -> None:
        st = states[replay]
        log_path: Path = st["log_path"]
        try:
            with log_path.open("rb") as f:
                f.seek(st["log_pos"])
                chunk = f.read()
                st["log_pos"] = f.tell()
        except FileNotFoundError:
            return
        if not chunk:
            return
        data = st["log_tail"] + chunk
        matches = FRAME_RE.findall(data)
        if matches:
            frame = int(matches[-1])
            if frame >= st["frame"]:
                st["frame"] = frame
        # Keep a small tail in case a log token was split across polls.
        st["log_tail"] = data[-64:]

    def progress_fraction(replay: Path) -> float:
        st = states[replay]
        if st["status"] in ("done", "failed"):
            return 1.0
        total = st["total"]
        if total <= 0:
            return 0.0
        return min(0.995, max(0.0, st["frame"] / float(total)))

    is_tty = sys.stdout.isatty()
    use_color = is_tty and not os.environ.get("NO_COLOR")

    RESET = "\033[0m" if use_color else ""
    BOLD = "\033[1m" if use_color else ""
    DIM = "\033[2m" if use_color else ""
    CYAN = "\033[36m" if use_color else ""
    GREEN = "\033[32m" if use_color else ""
    YELLOW = "\033[33m" if use_color else ""
    BLUE = "\033[34m" if use_color else ""
    MAGENTA = "\033[35m" if use_color else ""
    RED = "\033[31m" if use_color else ""

    def paint(text: str, color: str, bold: bool = False) -> str:
        if not use_color:
            return text
        return f"{BOLD if bold else ''}{color}{text}{RESET}"

    def colored_bar(fraction: float, width: int, plain: bool = False) -> str:
        fraction = max(0.0, min(1.0, fraction))
        filled = int(round(fraction * width))
        if plain or not use_color:
            return "[" + "#" * filled + "-" * (width - filled) + "]"
        color = GREEN if fraction >= 0.99 else (BLUE if fraction >= 0.5 else CYAN)
        return "[" + paint("█" * filled, color) + paint("░" * (width - filled), DIM + BLUE) + "]"

    def format_elapsed(seconds: float) -> str:
        seconds = max(0, int(seconds))
        if seconds >= 3600:
            return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"
        return f"{seconds // 60}:{seconds % 60:02d}"

    panel_state = {"lines": 0}
    last_event = [""]
    render_last_print = [0.0]

    def status_stats():
        done_ok = len(skipped) + sum(1 for r in pending if states[r]["status"] == "done")
        failed_count = sum(1 for r in pending if states[r]["status"] == "failed")
        running = [r for r in pending if states[r]["status"] == "running"]
        queued = sum(1 for r in pending if states[r]["status"] in ("queued", "starting"))
        progress = float(done_ok + failed_count)
        for replay in pending:
            status = states[replay]["status"]
            if status == "running":
                progress += progress_fraction(replay)
        overall = progress / max(1, len(replays))
        return overall, done_ok, failed_count, running, queued

    def draw_panel(lines: List[str]) -> None:
        out: List[str] = []
        prev = panel_state["lines"]
        if prev:
            out.append(f"\033[{prev}A")
        out.append("\r")
        for line in lines:
            out.append("\033[2K" + line + "\n")
        out.append("\033[J")
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        panel_state["lines"] = len(lines)

    def render() -> None:
        overall, done_ok, failed_count, running, queued = status_stats()
        elapsed = time.time() - t0
        if is_tty:
            cols = shutil.get_terminal_size((100, 30)).columns
            header = (
                f"{paint('[aitrain]', CYAN, bold=True)} "
                f"{colored_bar(overall, 28)} {paint(f'{overall * 100:5.1f}%', GREEN if overall >= 1.0 else CYAN, bold=True)} "
                f"| {paint(f'done {done_ok}/{len(replays)}', GREEN)} "
                f"| {paint(f'running {len(running)}/{max(1, args.workers)}', YELLOW)} "
                f"| {DIM}queued {queued}{RESET} "
                f"| {paint(f'failed {failed_count}', RED if failed_count else DIM)} "
                f"| {DIM}elapsed {format_elapsed(elapsed)}{RESET}"
            )
            lines = [header]
            name_width = max(14, min(42, cols - 72))
            for replay in running:
                st = states[replay]
                frac = progress_fraction(replay)
                spinner = "◐◓◑◒"[st["spinner"] % 4] if use_color else "|/-\\"[st["spinner"] % 4]
                st["spinner"] += 1
                total = st["total"]
                if total > 0:
                    progress_text = f"{paint(colored_bar(frac, 16), CYAN)} {frac * 100:5.1f}% {st['frame']:>7d}/{total:<7d}"
                else:
                    progress_text = f"{paint(colored_bar(0.0, 16), CYAN)} {DIM}frame {st['frame']:>7d}{RESET}"
                job_elapsed = time.time() - st["started"]
                lines.append(
                    f"  {paint(spinner, CYAN, bold=True)} {paint(shorten(replay.stem, name_width), BOLD)} "
                    f"{progress_text} {DIM}{format_elapsed(job_elapsed)}{RESET}"
                )
            if not running and queued == 0:
                if failed_count:
                    lines.append(f"  {paint('✗', RED, bold=True)} {paint(f'{failed_count} replay(s) failed', RED)}")
                else:
                    lines.append(f"  {paint('✓', GREEN, bold=True)} {paint('all replays complete', GREEN)}")
            elif last_event[0]:
                lines.append(f"  {DIM}{last_event[0]}{RESET}")
            draw_panel(lines)
        else:
            now = time.time()
            if now - render_last_print[0] >= 10.0:
                line = (
                    f"[aitrain] {colored_bar(overall, 24, plain=True)} {overall * 100:5.1f}% "
                    f"done={done_ok}/{len(replays)} running={len(running)}/{max(1, args.workers)} "
                    f"queued={queued} failed={failed_count} elapsed={format_elapsed(elapsed)}"
                )
                print(line, flush=True)
                render_last_print[0] = now

    failed: List[Tuple[Path, int, str]] = []
    done_count = 0
    t0 = time.time()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures: Dict[concurrent.futures.Future, Path] = {}

    def handle_completion(replay: Path, rc: int, err: str) -> None:
        nonlocal done_count
        st = states[replay]
        if rc == 0:
            st["status"] = "done"
            st["frame"] = st["total"]
            done_count += 1
            last_event[0] = f"last: done {replay.name}"
            if not is_tty:
                print(f"[aitrain] done {replay.name} ({done_count}/{len(pending)} pending, "
                      f"{time.time() - t0:.1f}s total)", flush=True)
        else:
            st["status"] = "failed"
            failed.append((replay, rc, err))
            last_event[0] = f"last: FAILED {replay.name} rc={rc}"
            if not is_tty:
                print(f"[aitrain] FAILED {replay.name} rc={rc} {err}", flush=True)
                log_path = log_paths[replay]
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                    for line in tail:
                        print(f"  {line}", flush=True)
                except Exception:
                    pass

    try:
        for replay in pending:
            states[replay]["status"] = "queued"
            futures[executor.submit(worker, replay)] = replay

        render()
        while futures:
            timeout = 0.2 if is_tty else 0.5
            done, _ = concurrent.futures.wait(
                futures.keys(), timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for replay in pending:
                if states[replay]["status"] == "running":
                    update_state(replay)
            for fut in done:
                replay = futures.pop(fut)
                try:
                    _replay, rc, err = fut.result()
                except Exception as exc:
                    rc, err = 1, str(exc)
                handle_completion(replay, rc, err)
                render()
            if not done:
                render()
    except KeyboardInterrupt:
        if is_tty:
            sys.stdout.write("\n")
        print("[aitrain] interrupted; stopping active engine processes...", file=sys.stderr)
        with procs_lock:
            for proc in active_procs.values():
                try:
                    proc.terminate()
                except Exception:
                    pass
        executor.shutdown(wait=False, cancel_futures=True)
        return 130
    finally:
        executor.shutdown(wait=True)

    if not is_tty:
        render_last_print[0] = 0.0
        render()

    elapsed = time.time() - t0
    print(f"[aitrain] finished: extracted={done_count} skipped={len(skipped)} failed={len(failed)} "
          f"in {elapsed:.1f}s")
    if failed:
        for replay, rc, err in failed:
            print(f"  failed: {replay} (rc={rc}) {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
