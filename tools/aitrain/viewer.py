#!/usr/bin/env python3
"""Interactive browser GUI viewer for extracted AITRAIN datasets.

Example:
    python tools/aitrain/viewer.py --data /home/tiziano/aitrain_datasets_v3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import (
    GameMeta,
    PlayerInfo,
    SampleIndex,
    command_token,
    discover_games,
    load_game_map,
    read_sample,
    scan_samples_file,
)

STANDARD_COMMAND_NAMES: Dict[int, str] = {
    0: "Stop",
    1: "Insert",
    2: "Remove",
    5: "Wait",
    6: "TimeWait",
    7: "DeathWait",
    8: "SquadWait",
    9: "GatherWait",
    10: "Move",
    15: "Patrol",
    16: "Fight",
    20: "Attack",
    21: "Area Attack",
    25: "Guard",
    35: "Group Select",
    36: "Group Add",
    37: "Group Clear",
    40: "Repair",
    45: "Fire State",
    50: "Move State",
    55: "Set Base",
    60: "Internal",
    65: "Self Destruct",
    75: "Load Units",
    76: "Load Onto",
    80: "Unload Units",
    81: "Unload Unit",
    85: "On/Off",
    90: "Reclaim",
    95: "Cloak",
    100: "Stockpile",
    105: "Manual Fire",
    110: "Restore",
    115: "Repeat",
    120: "Trajectory",
    125: "Resurrect",
    130: "Capture",
    135: "Auto Repair Level",
    145: "Idle Mode",
    150: "Failed",
}

RELATION_NAMES = ["own", "ally", "enemy", "neutral"]


def _command_name(game: GameMeta, cmd_id: int) -> str:
    if cmd_id in game.command_names:
        return game.command_names[cmd_id]
    return STANDARD_COMMAND_NAMES.get(cmd_id, "")


def _command_label(game: GameMeta, cmd_id: int, flags: int) -> tuple[str, str]:
    token = command_token(cmd_id, game, flags)
    if token == "build":
        ud = game.unit_defs.get(-cmd_id)
        if ud is not None:
            label = ud.name
            if ud.human_name and ud.human_name != ud.name:
                label = f"{ud.human_name} [{ud.name}]"
            return token, f"Build {label}"
        return token, f"Build def {-cmd_id}"
    if token == "morph":
        return token, "Morph"
    if token.startswith("cmd:"):
        cid = int(token[4:])
        name = _command_name(game, cid)
        return token, name or token
    return token, token


def _downsample_2d(arr: np.ndarray, out_rows: int, out_cols: int, mode: str) -> np.ndarray:
    rows, cols = arr.shape
    result = np.zeros((out_rows, out_cols), dtype=np.float32)
    for r in range(out_rows):
        r0 = min(rows - 1, int(math.floor(r * rows / out_rows)))
        r1 = min(rows, max(r0 + 1, int(math.ceil((r + 1) * rows / out_rows))))
        for c in range(out_cols):
            c0 = min(cols - 1, int(math.floor(c * cols / out_cols)))
            c1 = min(cols, max(c0 + 1, int(math.ceil((c + 1) * cols / out_cols))))
            cell = arr[r0:r1, c0:c1]
            if cell.size == 0:
                continue
            result[r, c] = float(cell.max() if mode == "max" else cell.mean())
    return result


class ViewerDatabase:
    def __init__(self, data_roots: Sequence[str]):
        self.data_roots = [Path(p).expanduser().resolve() for p in data_roots]
        self.lock = threading.RLock()
        self.games: List[dict] = []
        self.map_previews: Dict[str, Optional[dict]] = {}
        self.reload(at_start=True)

    def reload(self, at_start: bool = False) -> None:
        try:
            metas = discover_games(self.data_roots)
        except Exception as exc:
            if at_start:
                print(f"[aitrain-viewer] warning: {exc}", file=sys.stderr)
            with self.lock:
                self.games = []
            return

        loaded: List[dict] = []
        for game in metas:
            players = []
            for player in game.players:
                path = game.game_dir / player.samples_file
                if not path.is_file():
                    continue
                indices, _seen = scan_samples_file(path, game)
                command_indices = [
                    i for i, sample in enumerate(indices)
                    if any(bool(token) for token in sample.command_tokens)
                ]
                command_count = sum(
                    sum(1 for token in sample.command_tokens if token)
                    for sample in indices
                )
                players.append({
                    "info": player,
                    "path": path,
                    "indices": indices,
                    "command_indices": command_indices,
                    "command_count": command_count,
                })
            loaded.append({"meta": game, "players": players})

        with self.lock:
            self.games = loaded
            self.map_previews.clear()

    def games_summary(self) -> dict:
        with self.lock:
            games = list(self.games)
        result = []
        for gi, entry in enumerate(games):
            game: GameMeta = entry["meta"]
            players = []
            for pi, pentry in enumerate(entry["players"]):
                player: PlayerInfo = pentry["info"]
                players.append({
                    "player_index": pi,
                    "num": player.num,
                    "name": player.name,
                    "team": player.team,
                    "ally_team": player.ally_team,
                    "won": player.won,
                    "samples": len(pentry["indices"]),
                    "command_samples": len(pentry["command_indices"]),
                    "commands": pentry["command_count"],
                })
            result.append({
                "game_index": gi,
                "name": game.name,
                "replay": game.replay,
                "map_width": game.map_width,
                "map_height": game.map_height,
                "stride": game.stride,
                "has_map": bool(load_game_map(game) is not None),
                "players": players,
            })
        return {"dataset": [str(p) for p in self.data_roots], "games": result}

    def _map_preview(self, game: GameMeta) -> Optional[dict]:
        key = str(game.game_dir)
        if key in self.map_previews:
            return self.map_previews[key]
        map_data = load_game_map(game)
        if map_data is None or map_data.heights.size == 0:
            self.map_previews[key] = None
            return None
        hh, hw = map_data.heights.shape
        max_dim = 160
        scale = min(1.0, max_dim / float(max(hh, hw)))
        rows = max(1, int(round(hh * scale)))
        cols = max(1, int(round(hw * scale)))
        h_range = max(1e-6, map_data.max_height - map_data.min_height)
        height_grid = np.clip((map_data.heights - map_data.min_height) / h_range, 0.0, 1.0)
        height_small = _downsample_2d(height_grid, rows, cols, "mean")
        metal_small = np.zeros((rows, cols), dtype=np.float32)
        if map_data.metal.size and map_data.metal_width and map_data.metal_height:
            metal_small = _downsample_2d(
                map_data.metal.astype(np.float32) / 255.0, rows, cols, "max"
            )
        preview = {
            "cols": cols,
            "rows": rows,
            "height": np.round(height_small, 4).ravel().tolist(),
            "metal": np.round(metal_small, 4).ravel().tolist(),
        }
        self.map_previews[key] = preview
        return preview

    def game_info(self, game_index: int) -> Optional[dict]:
        with self.lock:
            if game_index < 0 or game_index >= len(self.games):
                return None
            entry = self.games[game_index]
        game: GameMeta = entry["meta"]
        players = []
        for pi, pentry in enumerate(entry["players"]):
            player: PlayerInfo = pentry["info"]
            players.append({
                "player_index": pi,
                "num": player.num,
                "name": player.name,
                "team": player.team,
                "ally_team": player.ally_team,
                "won": player.won,
                "samples": len(pentry["indices"]),
                "command_samples": len(pentry["command_indices"]),
                "commands": pentry["command_count"],
                "command_indices": pentry["command_indices"],
            })
        return {
            "game_index": game_index,
            "name": game.name,
            "replay": game.replay,
            "map_width": game.map_width,
            "map_height": game.map_height,
            "stride": game.stride,
            "map": self._map_preview(game),
            "players": players,
        }

    def sample_payload(self, game_index: int, player_index: int, sample_pos: int) -> Optional[dict]:
        with self.lock:
            if game_index < 0 or game_index >= len(self.games):
                return None
            entry = self.games[game_index]
            if player_index < 0 or player_index >= len(entry["players"]):
                return None
            pentry = entry["players"][player_index]
            indices: List[SampleIndex] = pentry["indices"]
            if sample_pos < 0 or sample_pos >= len(indices):
                return None
            sample_index = indices[sample_pos]
            game: GameMeta = entry["meta"]
            player: PlayerInfo = pentry["info"]

        raw = read_sample(sample_index)
        # Decode raw command records.
        command_tokens = sample_index.command_tokens
        commands = []
        for ci, command in enumerate(raw["commands"]):
            cmd_id = int(command["cmd_id"])
            flags = int(command.get("flags", 0))
            token = command_tokens[ci] if ci < len(command_tokens) and command_tokens[ci] else command_token(cmd_id, game, flags)
            token, label = _command_label(game, cmd_id, flags)
            target_unit_id = int(command["target_unit_id"])
            target_unit_name = ""
            if target_unit_id >= 0:
                target_unit_name = f"unit#{target_unit_id}"
                for unit in raw["units"]:
                    if int(unit["unit_id"]) == target_unit_id:
                        ud = game.unit_defs.get(int(unit["unit_def_id"]))
                        if ud is not None:
                            target_unit_name = f"{ud.name}#{target_unit_id}"
                        break
            build_def = game.unit_defs.get(-cmd_id) if cmd_id < 0 else None
            commands.append({
                "index": ci,
                "cmd_id": cmd_id,
                "token": token,
                "label": label,
                "options": int(command["options"]),
                "num_params": int(command["num_params"]),
                "params": [float(x) for x in command["params"]],
                "target_unit_id": target_unit_id,
                "target_unit_name": target_unit_name,
                "target_pos": [float(x) for x in command["target_pos"]],
                "selected_unit_ids": [int(x) for x in command["selected_unit_ids"]],
                "flags": flags,
                "is_morph": bool(flags & 1),
                "is_build": cmd_id < 0,
                "build_def_name": build_def.name if build_def is not None else "",
            })

        units = []
        for unit in raw["units"]:
            def_id = int(unit["unit_def_id"])
            ud = game.unit_defs.get(def_id)
            relation = int(unit["relation"])
            flags = int(unit["flags"])
            order_count = int(unit["order_queue_count"]) if "order_queue_count" in unit.dtype.names else 0
            order_cmds = []
            if "order_cmd_ids" in unit.dtype.names:
                max_slots = min(order_count, len(unit["order_cmd_ids"]))
                for slot in range(max_slots):
                    cmd_id = int(unit["order_cmd_ids"][slot])
                    slot_flags = int(unit["order_slot_flags"][slot])
                    token, label = _command_label(game, cmd_id, slot_flags)
                    order_cmds.append({"cmd_id": cmd_id, "token": token, "label": label})
            units.append({
                "id": int(unit["unit_id"]),
                "def_id": def_id,
                "def_name": ud.name if ud is not None else f"def_{def_id}",
                "human_name": ud.human_name if ud is not None else "",
                "is_commander": bool(ud.is_commander) if ud is not None else False,
                "is_builder": bool(ud.builder) if ud is not None else False,
                "relation": relation,
                "relation_name": RELATION_NAMES[relation] if 0 <= relation < len(RELATION_NAMES) else "?",
                "flags": flags,
                "selected": bool(flags & 1),
                "x": float(unit["x"]),
                "y": float(unit["y"]),
                "z": float(unit["z"]),
                "vx": float(unit["vx"]),
                "vy": float(unit["vy"]),
                "vz": float(unit["vz"]),
                "health": float(unit["health"]),
                "max_health": float(unit["max_health"]),
                "health_ratio": float(unit["health_ratio"]),
                "build_progress": float(unit["build_progress"]),
                "attack_range": float(unit["attack_range"]),
                "attack_power": float(unit["attack_power"]),
                "build_power": float(unit["build_power"]),
                "order_queue_count": order_count,
                "order_commands": order_cmds,
                "order_target_kind": int(unit["order_target_kind"]) if "order_target_kind" in unit.dtype.names else 0,
                "order_target_x": float(unit["order_target_x"]) if "order_target_x" in unit.dtype.names else 0.0,
                "order_target_z": float(unit["order_target_z"]) if "order_target_z" in unit.dtype.names else 0.0,
            })

        return {
            "game_index": game_index,
            "player_index": player_index,
            "player_name": player.name,
            "player_won": player.won,
            "sample_pos": sample_pos,
            "total_samples": len(indices),
            "frame": int(raw["frame"]),
            "resources": [float(x) for x in raw["resources"]],
            "units": units,
            "commands": commands,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Recoil Training Data Viewer</title>
<style>
:root {
  color-scheme: dark;
  --bg: #070b13;
  --panel: #0f172a;
  --panel2: #111c32;
  --border: #23314d;
  --text: #dbe7ff;
  --muted: #7f90b0;
  --cyan: #38bdf8;
  --green: #22c55e;
  --yellow: #fbbf24;
  --red: #f87171;
  --violet: #c084fc;
  --gold: #fbbf24;
}
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text); font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; font-size: 13px; }
button, select, input { font: inherit; }
button { background: #17243d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; cursor: pointer; }
button:hover { border-color: var(--cyan); color: #fff; }
button:disabled { opacity: .4; cursor: default; }
select, input[type="text"] { background: #0b1425; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 7px; outline: none; }
select:focus, input:focus { border-color: var(--cyan); }
input[type="range"] { width: 100%; accent-color: var(--cyan); }
#app { display: grid; grid-template-columns: 300px minmax(0, 1fr) 380px; grid-template-rows: 100vh; height: 100vh; }
aside { background: var(--panel); border-right: 1px solid var(--border); overflow-y: auto; min-width: 0; padding: 12px; }
aside.right { border-right: 0; border-left: 1px solid var(--border); }
main { display: flex; flex-direction: column; min-width: 0; min-height: 0; background: radial-gradient(circle at 50% 0%, #101b31, #050810 70%); }
.side-title { font-weight: 700; color: var(--cyan); letter-spacing: .04em; text-transform: uppercase; font-size: 11px; margin: 14px 0 6px; }
.side-title:first-child { margin-top: 0; }
.brand { font-size: 16px; font-weight: 800; color: #fff; margin-bottom: 2px; }
.subtle { color: var(--muted); font-size: 11px; word-break: break-all; }
.row { display: flex; align-items: center; gap: 8px; margin: 6px 0; }
.row.wrap { flex-wrap: wrap; }
.grow { flex: 1; min-width: 0; }
.btn-group { display: flex; gap: 6px; }
.player-item, .game-item { padding: 7px 8px; border: 1px solid transparent; border-radius: 6px; cursor: pointer; margin-bottom: 4px; background: #0b1425; }
.player-item:hover, .game-item:hover { border-color: #3b5687; }
.player-item.active { border-color: var(--cyan); background: #10233f; }
.player-name { font-weight: 650; display: flex; align-items: center; gap: 6px; }
.badge { font-size: 10px; padding: 1px 5px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); }
.badge.win { color: var(--green); border-color: #166534; }
.badge.loss { color: var(--red); border-color: #7f1d1d; }
.meta-line { color: var(--muted); font-size: 11px; margin-top: 2px; }
.topbar { display: flex; align-items: center; gap: 12px; padding: 10px 14px; border-bottom: 1px solid var(--border); background: rgba(10,17,32,.86); min-height: 48px; }
.topbar .title { font-size: 15px; font-weight: 750; color: #fff; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.topbar .meta { color: var(--muted); font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.canvas-wrap { position: relative; flex: 1; min-height: 0; overflow: hidden; }
#mapCanvas { display: block; width: 100%; height: 100%; cursor: crosshair; }
#tooltip { position: absolute; pointer-events: none; background: rgba(7,12,24,.94); border: 1px solid #3b5687; border-radius: 6px; padding: 7px 9px; font-size: 11px; line-height: 1.45; max-width: 320px; display: none; z-index: 5; box-shadow: 0 8px 28px rgba(0,0,0,.5); }
.legend { position: absolute; left: 12px; bottom: 12px; background: rgba(7,12,24,.82); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; display: flex; gap: 12px; flex-wrap: wrap; font-size: 11px; pointer-events: none; }
.legend .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; margin-right: 4px; vertical-align: -1px; }
.section { background: #0b1425; border: 1px solid #1b2943; border-radius: 8px; padding: 9px 10px; margin-bottom: 10px; }
.section h3 { margin: 0 0 7px 0; font-size: 11px; color: var(--cyan); text-transform: uppercase; letter-spacing: .04em; }
.kv { display: grid; grid-template-columns: 92px minmax(0, 1fr); gap: 3px 8px; font-size: 12px; }
.kv .k { color: var(--muted); }
.resource-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4px; margin-top: 8px; }
.resource-chip { background: #0f1c33; border: 1px solid #1c2c49; border-radius: 5px; padding: 4px 6px; font-size: 11px; }
.resource-chip b { color: var(--cyan); display: block; font-size: 12px; }
.cmd-list, .unit-list { display: flex; flex-direction: column; gap: 5px; max-height: 30vh; overflow-y: auto; padding-right: 2px; }
.cmd-card { border: 1px solid #1f2f4c; border-left: 3px solid var(--cyan); border-radius: 5px; padding: 6px 7px; background: #0d1830; cursor: pointer; }
.cmd-card:hover, .cmd-card.active { border-color: var(--cyan); background: #11233f; }
.cmd-card .cmd-head { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
.cmd-card .cmd-label { font-weight: 700; color: #fff; }
.cmd-card .cmd-token { color: var(--muted); font-size: 10px; }
.cmd-card .cmd-detail { color: var(--muted); font-size: 11px; margin-top: 3px; }
.unit-row { display: flex; align-items: center; gap: 6px; padding: 4px 5px; border-radius: 4px; cursor: pointer; background: #0d1830; }
.unit-row:hover, .unit-row.active { background: #132544; }
.unit-row .rel-dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
.unit-row .u-name { font-weight: 650; flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.unit-row .u-meta { color: var(--muted); font-size: 10px; flex: none; }
.hint { color: var(--muted); font-size: 11px; line-height: 1.45; }
.toggle { display: flex; align-items: center; gap: 6px; margin: 5px 0; color: #c5d5f0; cursor: pointer; }
.toggle input { accent-color: var(--cyan); }
#errorBanner { display:none; background:#3b0d15; border:1px solid #b91c1c; color:#fecaca; padding:8px 12px; }
.mono { font-variant-numeric: tabular-nums; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: #263958; border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }
@media (max-width: 1150px) {
  #app { grid-template-columns: 250px minmax(0, 1fr) 310px; }
}
</style>
</head>
<body>
<div id="errorBanner"></div>
<div id="app">
  <aside>
    <div class="brand">Recoil Training Viewer</div>
    <div id="datasetPath" class="subtle"></div>

    <div class="side-title">Game</div>
    <select id="gameSelect" class="grow" style="width:100%"></select>
    <div id="gameList" style="margin-top:6px"></div>

    <div class="side-title">Players</div>
    <div id="playerList"></div>

    <div class="side-title">Sample timeline</div>
    <div class="section">
      <div class="row">
        <button id="prevBtn" title="Previous sample (Left)">◀</button>
        <span id="samplePos" class="mono grow" style="text-align:center">0 / 0</span>
        <button id="nextBtn" title="Next sample (Right)">▶</button>
      </div>
      <input id="sampleRange" type="range" min="0" max="0" value="0"/>
      <div class="row">
        <button id="playBtn">▶ Play</button>
        <select id="speedSelect">
          <option value="1000">0.5x</option>
          <option value="500" selected>1x</option>
          <option value="250">2x</option>
          <option value="100">4x</option>
        </select>
        <button id="firstCmdBtn" title="Jump to first command-bearing sample">⏮ Cmd</button>
        <button id="refreshBtn" title="Rescan dataset directory">⟳ Reload</button>
      </div>
      <label class="toggle"><input id="onlyCmdCheck" type="checkbox"/> Step only command-bearing samples</label>
    </div>

    <div class="side-title">Layers</div>
    <div class="section">
      <label class="toggle"><input id="showMetalCheck" type="checkbox" checked/> Metal map overlay</label>
      <label class="toggle"><input id="showUnitsCheck" type="checkbox" checked/> Units</label>
      <label class="toggle"><input id="showOrdersCheck" type="checkbox" checked/> Active unit orders</label>
      <label class="toggle"><input id="showCommandsCheck" type="checkbox" checked/> Command targets / arrows</label>
      <label class="toggle"><input id="hideFightCheck" type="checkbox" checked/> Hide automated Fight (cmd:16)</label>
    </div>
    <div class="hint">
      Left/Right arrows step samples. Click a unit to pin it. Click a command card to highlight its arrow.
    </div>
  </aside>

  <main>
    <div class="topbar">
      <div class="grow">
        <div id="gameTitle" class="title">No dataset loaded</div>
        <div id="gameSubtitle" class="meta"></div>
      </div>
      <div id="frameInfo" class="mono subtle"></div>
    </div>
    <div class="canvas-wrap" id="canvasWrap">
      <canvas id="mapCanvas"></canvas>
      <div id="tooltip"></div>
      <div class="legend">
        <span><span class="dot" style="background:#22c55e"></span>own</span>
        <span><span class="dot" style="background:#38bdf8"></span>ally</span>
        <span><span class="dot" style="background:#ef4444"></span>enemy</span>
        <span><span class="dot" style="background:#94a3b8"></span>neutral</span>
        <span><span class="dot" style="background:#fbbf24"></span>commander</span>
        <span><span class="dot" style="background:#f59e0b"></span>build</span>
        <span><span class="dot" style="background:#c084fc"></span>morph</span>
      </div>
    </div>
  </main>

  <aside class="right">
    <div class="section">
      <h3>Sample state</h3>
      <div id="sampleSummary" class="kv"></div>
      <div id="resourceGrid" class="resource-grid"></div>
    </div>
    <div class="section">
      <h3>Commands <span id="commandCount" class="subtle"></span></h3>
      <div id="commandsList" class="cmd-list"></div>
    </div>
    <div class="section">
      <h3>Units <span id="unitCount" class="subtle"></span></h3>
      <input id="unitSearch" type="text" placeholder="Filter unit type..." style="width:100%; margin-bottom:6px"/>
      <div id="unitsList" class="unit-list"></div>
    </div>
  </aside>
</div>

<script>
const STANDARD_COMMAND_COLORS = {
  10: '#38bdf8', 15: '#22d3ee', 16: '#facc15', 20: '#f87171', 21: '#fb7185',
  25: '#f472b6', 40: '#34d399', 90: '#2dd4bf', 0: '#94a3b8', 5: '#94a3b8'
};
const RELATION_COLORS = ['#22c55e', '#38bdf8', '#ef4444', '#94a3b8'];
const HEALTH_COLORS = ['#ef4444', '#f59e0b', '#22c55e'];

const state = {
  games: [],
  gameIndex: 0,
  gameInfo: null,
  playerIndex: 0,
  playerInfo: null,
  samplePos: 0,
  sample: null,
  mapImage: null,
  playing: false,
  playTimer: null,
  selectedUnitId: null,
  hoverUnitId: null,
  highlightCommandIndex: null,
  unitSearch: '',
  view: null,
  cachedUnits: [],
  cachedCommands: [],
};

const $ = (id) => document.getElementById(id);
const canvas = $('mapCanvas');
const ctx = canvas.getContext('2d');

function showError(message) {
  const banner = $('errorBanner');
  if (!message) { banner.style.display = 'none'; return; }
  banner.textContent = message;
  banner.style.display = 'block';
}

async function api(path) {
  const response = await fetch(path, { cache: 'no-store' });
  if (!response.ok) {
    let detail = '';
    try { detail = (await response.json()).error || ''; } catch (_) {}
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return await response.json();
}

function fmtDuration(seconds) {
  if (!isFinite(seconds)) return '?';
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  const r = s % 60;
  if (m >= 60) return `${Math.floor(m/60)}h ${m%60}m ${r}s`;
  return `${m}:${String(r).padStart(2, '0')}`;
}

function relationColor(rel) { return RELATION_COLORS[rel] || '#94a3b8'; }
function healthColor(ratio) {
  const r = Math.max(0, Math.min(1, ratio || 0));
  if (r > 0.6) return HEALTH_COLORS[2];
  if (r > 0.3) return HEALTH_COLORS[1];
  return HEALTH_COLORS[0];
}

function buildMapImage(info) {
  state.mapImage = null;
  const map = info.map;
  if (!map || !map.cols || !map.rows) return;
  const off = document.createElement('canvas');
  off.width = map.cols;
  off.height = map.rows;
  const octx = off.getContext('2d');
  const img = octx.createImageData(map.cols, map.rows);
  const data = img.data;
  const hAt = (r, c) => map.height[Math.max(0, Math.min(map.rows - 1, r)) * map.cols + Math.max(0, Math.min(map.cols - 1, c))];
  const mAt = (r, c) => map.metal[Math.max(0, Math.min(map.rows - 1, r)) * map.cols + Math.max(0, Math.min(map.cols - 1, c))];
  const mix = (a, b, t) => a + (b - a) * t;
  const ramp = (h) => {
    if (h < 0.2) {
      const t = h / 0.2;
      return [mix(5, 15, t), mix(25, 64, t), mix(48, 112, t)];
    }
    const t = (h - 0.2) / 0.8;
    if (t < 0.45) {
      const u = t / 0.45;
      return [mix(27, 55, u), mix(58, 86, u), mix(42, 58, u)];
    }
    if (t < 0.8) {
      const u = (t - 0.45) / 0.35;
      return [mix(55, 128, u), mix(86, 116, u), mix(58, 82, u)];
    }
    const u = (t - 0.8) / 0.2;
    return [mix(128, 205, u), mix(116, 201, u), mix(82, 190, u)];
  };
  for (let r = 0; r < map.rows; r++) {
    for (let c = 0; c < map.cols; c++) {
      const idx = r * map.cols + c;
      const h = hAt(r, c);
      let [rr, gg, bb] = ramp(h);
      // Simple hillshade from the height gradient.
      const dx = hAt(r, Math.min(map.cols - 1, c + 1)) - hAt(r, Math.max(0, c - 1));
      const dz = hAt(Math.min(map.rows - 1, r + 1), c) - hAt(Math.max(0, r - 1), c);
      const shade = Math.max(0.62, Math.min(1.38, 1.0 - dx * 2.8 - dz * 2.8));
      rr *= shade; gg *= shade; bb *= shade;
      if ($('showMetalCheck').checked) {
        const metal = mAt(r, c);
        if (metal > 0.02) {
          const a = Math.min(0.88, 0.25 + metal * 1.15);
          rr = mix(rr, 255, a);
          gg = mix(gg, 148, a);
          bb = mix(bb, 22, a);
        }
      }
      const o = idx * 4;
      data[o] = Math.max(0, Math.min(255, rr));
      data[o+1] = Math.max(0, Math.min(255, gg));
      data[o+2] = Math.max(0, Math.min(255, bb));
      data[o+3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  state.mapImage = off;
}

function resizeCanvas() {
  const wrap = $('canvasWrap');
  const rect = wrap.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  canvas.style.width = rect.width + 'px';
  canvas.style.height = rect.height + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  state.canvasW = rect.width;
  state.canvasH = rect.height;
}

function updateView() {
  const info = state.gameInfo;
  if (!info) return null;
  const W = state.canvasW || canvas.clientWidth || 800;
  const H = state.canvasH || canvas.clientHeight || 600;
  const pad = 14;
  const mapW = Math.max(1, info.map_width);
  const mapH = Math.max(1, info.map_height);
  const scale = Math.min((W - pad * 2) / mapW, (H - pad * 2) / mapH);
  const drawW = mapW * scale;
  const drawH = mapH * scale;
  state.view = { ox: (W - drawW) / 2, oy: (H - drawH) / 2, w: drawW, h: drawH, mapW, mapH };
  return state.view;
}

function worldToScreen(x, z) {
  const v = state.view;
  if (!v) return [0, 0];
  return [v.ox + (x / v.mapW) * v.w, v.oy + (z / v.mapH) * v.h];
}
function screenToWorld(sx, sy) {
  const v = state.view;
  if (!v) return [0, 0];
  return [((sx - v.ox) / v.w) * v.mapW, ((sy - v.oy) / v.h) * v.mapH];
}

function commandColor(cmd) {
  if (cmd.token === 'build' || cmd.is_build) return '#f59e0b';
  if (cmd.token === 'morph' || cmd.is_morph) return '#c084fc';
  return STANDARD_COMMAND_COLORS[cmd.cmd_id] || '#a78bfa';
}

function visibleCommands() {
  if (!state.sample) return [];
  const hideFight = $('hideFightCheck').checked;
  return state.sample.commands.filter(cmd => !(hideFight && cmd.cmd_id === 16));
}

function renderCanvas() {
  resizeCanvas();
  const W = state.canvasW || 800;
  const H = state.canvasH || 600;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#050810';
  ctx.fillRect(0, 0, W, H);
  const info = state.gameInfo;
  const view = updateView();
  if (!info || !view) return;

  if (state.mapImage) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(state.mapImage, view.ox, view.oy, view.w, view.h);
  } else {
    ctx.fillStyle = '#0b1425';
    ctx.fillRect(view.ox, view.oy, view.w, view.h);
  }
  ctx.strokeStyle = '#2b446d';
  ctx.lineWidth = 1;
  ctx.strokeRect(view.ox + 0.5, view.oy + 0.5, view.w - 1, view.h - 1);
  ctx.save();
  ctx.beginPath();
  ctx.rect(view.ox, view.oy, view.w, view.h);
  ctx.clip();

  const sample = state.sample;
  if (!sample) { ctx.restore(); return; }
  const units = sample.units || [];
  const byId = new Map(units.map(u => [u.id, u]));

  if ($('showOrdersCheck').checked) {
    for (const unit of units) {
      if (!unit.order_target_kind || unit.order_queue_count <= 0) continue;
      if (units.length > 250 && !unit.selected && !unit.is_commander) continue;
      const [x1, y1] = worldToScreen(unit.x, unit.z);
      const [x2, y2] = worldToScreen(unit.order_target_x, unit.order_target_z);
      ctx.save();
      ctx.strokeStyle = 'rgba(56,189,248,0.38)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(56,189,248,0.55)';
      ctx.beginPath();
      ctx.arc(x2, y2, 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  if ($('showCommandsCheck').checked) {
    const commands = visibleCommands();
    const maxDraw = 250;
    const shown = commands.slice(0, maxDraw);
    for (const cmd of shown) {
      const targetUnit = cmd.target_unit_id >= 0 ? byId.get(cmd.target_unit_id) : null;
      let tx = targetUnit ? targetUnit.x : cmd.target_pos[0];
      let tz = targetUnit ? targetUnit.z : cmd.target_pos[2];
      const hasPos = cmd.num_params >= 3 || targetUnit;
      if (!hasPos) continue;
      const anchorUnits = cmd.selected_unit_ids.map(id => byId.get(id)).filter(Boolean);
      let ax = null, az = null;
      if (anchorUnits.length) {
        ax = 0; az = 0;
        for (const u of anchorUnits) { ax += u.x; az += u.z; }
        ax /= anchorUnits.length; az /= anchorUnits.length;
      }
      const [sx, sy] = worldToScreen(tx, tz);
      const color = commandColor(cmd);
      const active = state.highlightCommandIndex === cmd.index;
      ctx.save();
      if (ax !== null) {
        const [asx, asy] = worldToScreen(ax, az);
        ctx.strokeStyle = active ? '#ffffff' : color;
        ctx.fillStyle = active ? '#ffffff' : color;
        ctx.lineWidth = active ? 2.6 : 1.5;
        ctx.globalAlpha = active ? 1.0 : 0.78;
        drawArrow(ctx, asx, asy, sx, sy, active ? 11 : 8);
      }
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = active ? '#ffffff' : color;
      ctx.lineWidth = active ? 2.2 : 1.4;
      ctx.beginPath();
      ctx.arc(sx, sy, active ? 6 : 4, 0, Math.PI * 2);
      ctx.stroke();
      if (targetUnit) {
        ctx.beginPath();
        ctx.arc(sx, sy, 8, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (shown.length <= 80 || active) {
        const text = `${cmd.label}`;
        ctx.font = active ? '700 12px ui-sans-serif, system-ui' : '11px ui-sans-serif, system-ui';
        const padding = 3;
        const tw = ctx.measureText(text).width;
        let lx = sx + 8, ly = sy - 8;
        if (lx + tw + padding * 2 > view.ox + view.w) lx = sx - tw - padding * 2 - 8;
        if (ly < view.oy + 12) ly = sy + 16;
        ctx.fillStyle = 'rgba(5,10,20,0.78)';
        ctx.fillRect(lx - padding, ly - 11, tw + padding * 2, 15);
        ctx.fillStyle = active ? '#ffffff' : color;
        ctx.fillText(text, lx, ly);
      }
      ctx.restore();
    }
  }

  if ($('showUnitsCheck').checked) {
    const sorted = units.slice().sort((a, b) => {
      const pa = (a.relation === 0 ? 2 : a.relation === 1 ? 1 : 0) + (a.selected ? 1 : 0) + (a.is_commander ? 2 : 0);
      const pb = (b.relation === 0 ? 2 : b.relation === 1 ? 1 : 0) + (b.selected ? 1 : 0) + (b.is_commander ? 2 : 0);
      return pa - pb;
    });
    for (const unit of sorted) {
      const [sx, sy] = worldToScreen(unit.x, unit.z);
      if (sx < view.ox - 10 || sx > view.ox + view.w + 10 || sy < view.oy - 10 || sy > view.oy + view.h + 10) continue;
      const color = relationColor(unit.relation);
      const active = state.selectedUnitId === unit.id || state.hoverUnitId === unit.id;
      const radius = unit.is_commander ? 5.5 : (unit.selected ? 4.0 : 3.0);
      ctx.save();
      ctx.globalAlpha = unit.relation === 2 ? 0.9 : 1.0;
      if (unit.is_commander) {
        ctx.translate(sx, sy);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = color;
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = active ? 2.2 : 1.6;
        ctx.fillRect(-radius, -radius, radius * 2, radius * 2);
        ctx.strokeRect(-radius, -radius, radius * 2, radius * 2);
        ctx.rotate(-Math.PI / 4);
        ctx.translate(-sx, -sy);
      } else {
        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.lineWidth = active ? 2.0 : 1.0;
        ctx.strokeStyle = active ? '#ffffff' : 'rgba(7,12,24,0.85)';
        ctx.stroke();
      }
      if (unit.selected && !unit.is_commander) {
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 2.3, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(255,255,255,0.78)';
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }
      if (active) {
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 6, 0, Math.PI * 2);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.restore();
    }
  }
  ctx.restore();
}

function drawArrow(ctx2, x1, y1, x2, y2, headLen) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const len = Math.hypot(x2 - x1, y2 - y1);
  if (len < 1) return;
  ctx2.beginPath();
  ctx2.moveTo(x1, y1);
  ctx2.lineTo(x2, y2);
  ctx2.stroke();
  ctx2.beginPath();
  ctx2.moveTo(x2, y2);
  ctx2.lineTo(x2 - headLen * Math.cos(angle - Math.PI / 7), y2 - headLen * Math.sin(angle - Math.PI / 7));
  ctx2.lineTo(x2 - headLen * Math.cos(angle + Math.PI / 7), y2 - headLen * Math.sin(angle + Math.PI / 7));
  ctx2.closePath();
  ctx2.fill();
}

function updateCanvasHover(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const sx = clientX - rect.left;
  const sy = clientY - rect.top;
  const tooltip = $('tooltip');
  if (!state.sample || !state.view || !state.gameInfo) { tooltip.style.display = 'none'; return; }
  const v = state.view;
  if (sx < v.ox || sx > v.ox + v.w || sy < v.oy || sy > v.oy + v.h) {
    tooltip.style.display = 'none';
    state.hoverUnitId = null;
    return;
  }
  const [wx, wz] = screenToWorld(sx, sy);
  let best = null, bestDist = 12 * 12;
  if ($('showUnitsCheck').checked) {
    for (const unit of state.sample.units) {
      const [ux, uy] = worldToScreen(unit.x, unit.z);
      const d = (ux - sx) * (ux - sx) + (uy - sy) * (uy - sy);
      if (d < bestDist) { bestDist = d; best = unit; }
    }
  }
  if (best) {
    if (state.hoverUnitId !== best.id) { state.hoverUnitId = best.id; renderCanvas(); }
    tooltip.innerHTML =
      `<b>${escapeHtml(best.def_name)}</b> #${best.id} <span style="color:${relationColor(best.relation)}">${best.relation_name}</span>` +
      (best.is_commander ? ' <span style="color:#fbbf24">★ commander</span>' : '') +
      `<br>health ${(best.health_ratio * 100).toFixed(0)}% · pos ${best.x.toFixed(0)}, ${best.z.toFixed(0)}` +
      (best.selected ? ' · <b>selected</b>' : '') +
      (best.order_commands.length ? `<br>orders: ${best.order_commands.map(o => escapeHtml(o.label)).join(' → ')}` : '') +
      `<br><span style="color:#7f90b0">id=${best.id} def=${best.def_id}</span>`;
    tooltip.style.display = 'block';
    const wrapRect = $('canvasWrap').getBoundingClientRect();
    const tx = Math.min(clientX - wrapRect.left + 14, wrapRect.width - 330);
    const ty = Math.min(clientY - wrapRect.top + 14, wrapRect.height - 100);
    tooltip.style.left = Math.max(4, tx) + 'px';
    tooltip.style.top = Math.max(4, ty) + 'px';
  } else {
    if (state.hoverUnitId !== null) { state.hoverUnitId = null; renderCanvas(); }
    tooltip.textContent = `x ${wx.toFixed(0)}, z ${wz.toFixed(0)}`;
    tooltip.style.display = 'block';
    const wrapRect = $('canvasWrap').getBoundingClientRect();
    tooltip.style.left = (clientX - wrapRect.left + 12) + 'px';
    tooltip.style.top = (clientY - wrapRect.top + 12) + 'px';
  }
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}

function renderSamplePanels() {
  const sample = state.sample;
  if (!sample) {
    $('commandsList').innerHTML = '<div class="hint">No sample selected.</div>';
    $('unitsList').innerHTML = '';
    $('sampleSummary').innerHTML = '<div class="k">—</div><div class="v">No sample loaded</div>';
    return;
  }
  const info = state.gameInfo;
  const stride = info ? info.stride : 15;
  const seconds = sample.frame / 30.0;
  $('frameInfo').textContent = `frame ${sample.frame} · ${fmtDuration(seconds)} · ${sample.units.length} units · ${sample.commands.length} cmds`;
  $('gameTitle').textContent = info ? info.name : '';
  $('gameSubtitle').textContent = info ? `${info.replay} · map ${Math.round(info.map_width)}×${Math.round(info.map_height)} · player ${sample.player_name}${sample.player_won ? ' (winner)' : ' (loser)'}` : '';
  $('samplePos').textContent = `${sample.sample_pos + 1} / ${sample.total_samples}`;
  $('sampleRange').max = Math.max(0, sample.total_samples - 1);
  $('sampleRange').value = sample.sample_pos;

  const summary = [
    ['Player', sample.player_name],
    ['Sample', `${sample.sample_pos + 1} / ${sample.total_samples}`],
    ['Frame', `${sample.frame} (${stride}-frame stride)`],
    ['Game time', fmtDuration(seconds)],
    ['Units', String(sample.units.length)],
    ['Commands', String(sample.commands.length)],
  ];
  $('sampleSummary').innerHTML = summary.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div>`).join('');
  const resourceNames = ['Metal', 'Energy', 'Metal storage', 'Energy storage', 'Metal income', 'Energy income', 'Metal pull', 'Energy pull'];
  $('resourceGrid').innerHTML = (sample.resources || []).slice(0, 8).map((val, i) =>
    `<div class="resource-chip">${escapeHtml(resourceNames[i] || ('r' + i))}<b>${Number(val).toFixed(1)}</b></div>`
  ).join('');

  renderCommandsPanel();
  renderUnitsPanel();
  renderCanvas();
}

function renderCommandsPanel() {
  const sample = state.sample;
  if (!sample) return;
  const hideFight = $('hideFightCheck').checked;
  const all = sample.commands || [];
  const shown = hideFight ? all.filter(c => c.cmd_id !== 16) : all;
  const hidden = all.length - shown.length;
  const limit = 250;
  $('commandCount').textContent = `${shown.length}${hidden ? ` (+${hidden} Fight hidden)` : ''}`;
  const root = $('commandsList');
  if (!shown.length) {
    root.innerHTML = '<div class="hint">No commands in this sample.</div>';
    return;
  }
  const cards = shown.slice(0, limit).map(cmd => {
    const selected = cmd.selected_unit_ids.length;
    const target = cmd.target_unit_id >= 0 ? `unit ${cmd.target_unit_name || cmd.target_unit_id}` : (cmd.num_params >= 3 ? `pos ${cmd.target_pos[0].toFixed(0)}, ${cmd.target_pos[2].toFixed(0)}` : 'no target');
    const active = state.highlightCommandIndex === cmd.index ? ' active' : '';
    const color = commandColor(cmd);
    return `<div class="cmd-card${active}" data-cmd-index="${cmd.index}" style="border-left-color:${color}">
      <div class="cmd-head"><span class="cmd-label">${escapeHtml(cmd.label)}</span><span class="cmd-token">${escapeHtml(cmd.token)}${cmd.cmd_id >= 0 ? ` #${cmd.cmd_id}` : ''}</span></div>
      <div class="cmd-detail">sel ${selected} · opts ${cmd.options} · ${escapeHtml(target)}${cmd.is_morph ? ' · morph' : ''}${cmd.is_build && cmd.build_def_name ? ` · ${escapeHtml(cmd.build_def_name)}` : ''}</div>
    </div>`;
  }).join('');
  const more = shown.length > limit ? `<div class="hint">Showing first ${limit} of ${shown.length} commands.</div>` : '';
  root.innerHTML = cards + more;
  root.querySelectorAll('.cmd-card').forEach(el => {
    el.addEventListener('click', () => {
      const idx = Number(el.dataset.cmdIndex);
      state.highlightCommandIndex = state.highlightCommandIndex === idx ? null : idx;
      renderCommandsPanel();
      renderCanvas();
    });
  });
}

function renderUnitsPanel() {
  const sample = state.sample;
  if (!sample) return;
  const query = (state.unitSearch || '').trim().toLowerCase();
  let units = (sample.units || []).slice();
  if (query) {
    units = units.filter(u => u.def_name.toLowerCase().includes(query) || (u.human_name || '').toLowerCase().includes(query));
  }
  units.sort((a, b) => {
    if (a.id === state.selectedUnitId) return -1;
    if (b.id === state.selectedUnitId) return 1;
    if (a.is_commander !== b.is_commander) return a.is_commander ? -1 : 1;
    if (a.selected !== b.selected) return a.selected ? -1 : 1;
    if (a.relation !== b.relation) return a.relation - b.relation;
    return a.id - b.id;
  });
  $('unitCount').textContent = `${units.length}${query ? ` / ${sample.units.length}` : ''}`;
  const limit = 300;
  const root = $('unitsList');
  if (!units.length) {
    root.innerHTML = '<div class="hint">No units match.</div>';
    return;
  }
  root.innerHTML = units.slice(0, limit).map(unit => {
    const active = state.selectedUnitId === unit.id ? ' active' : '';
    const order = unit.order_commands.length ? ` · ${escapeHtml(unit.order_commands[0].label)}` : '';
    return `<div class="unit-row${active}" data-unit-id="${unit.id}">
      <span class="rel-dot" style="background:${relationColor(unit.relation)}"></span>
      <span class="u-name">${escapeHtml(unit.def_name)}${unit.is_commander ? ' ★' : ''}${unit.selected ? ' ◉' : ''}</span>
      <span class="u-meta">#${unit.id} · ${(unit.health_ratio * 100).toFixed(0)}%${order}</span>
    </div>`;
  }).join('');
  root.querySelectorAll('.unit-row').forEach(el => {
    el.addEventListener('click', () => {
      const id = Number(el.dataset.unitId);
      state.selectedUnitId = state.selectedUnitId === id ? null : id;
      renderUnitsPanel();
      renderCanvas();
    });
  });
}

function updatePlayerList() {
  const info = state.gameInfo;
  const root = $('playerList');
  if (!info) { root.innerHTML = ''; return; }
  root.innerHTML = info.players.map(p => `
    <div class="player-item${p.player_index === state.playerIndex ? ' active' : ''}" data-player-index="${p.player_index}">
      <div class="player-name">${escapeHtml(p.name)} <span class="badge ${p.won ? 'win' : 'loss'}">${p.won ? 'won' : 'lost'}</span></div>
      <div class="meta-line">${p.samples} samples · ${p.command_samples} cmd frames · ${p.commands} commands</div>
    </div>
  `).join('');
  root.querySelectorAll('.player-item').forEach(el => {
    el.addEventListener('click', () => {
      state.playerIndex = Number(el.dataset.playerIndex);
      state.playerInfo = info.players[state.playerIndex];
      state.selectedUnitId = null;
      state.highlightCommandIndex = null;
      updatePlayerList();
      const cmdIdx = state.playerInfo.command_indices || [];
      const start = cmdIdx.length ? cmdIdx[0] : 0;
      loadSample(start);
    });
  });
}

function updateGameList() {
  const root = $('gameList');
  const select = $('gameSelect');
  select.innerHTML = state.games.map(g => `<option value="${g.game_index}">${escapeHtml(g.name)}</option>`).join('');
  select.value = String(state.gameIndex);
  root.innerHTML = state.games.slice(0, 30).map(g => `
    <div class="game-item${g.game_index === state.gameIndex ? ' active' : ''}" data-game-index="${g.game_index}" style="${g.game_index === state.gameIndex ? 'border-color:var(--cyan);background:#10233f' : ''}">
      <div class="player-name" style="font-size:12px">${escapeHtml(g.name)}</div>
      <div class="meta-line">${g.players.length} player(s) · ${g.players.reduce((s, p) => s + p.command_samples, 0)} cmd frames</div>
    </div>
  `).join('') + (state.games.length > 30 ? `<div class="hint">… ${state.games.length - 30} more games in dropdown</div>` : '');
  root.querySelectorAll('.game-item').forEach(el => {
    el.addEventListener('click', () => loadGame(Number(el.dataset.gameIndex)));
  });
}

async function loadGame(gameIndex) {
  state.gameIndex = gameIndex;
  stopPlaying();
  try {
    const info = await api(`/api/game?game=${encodeURIComponent(gameIndex)}`);
    state.gameInfo = info;
    state.playerIndex = info.players.length ? info.players[0].player_index : 0;
    state.playerInfo = info.players.length ? info.players[0] : null;
    state.selectedUnitId = null;
    state.highlightCommandIndex = null;
    state.sample = null;
    buildMapImage(info);
    updateGameList();
    updatePlayerList();
    $('gameTitle').textContent = info.name;
    $('gameSubtitle').textContent = info.replay;
    const cmdIdx = state.playerInfo && state.playerInfo.command_indices || [];
    await loadSample(cmdIdx.length ? cmdIdx[0] : 0);
  } catch (err) {
    showError(`Failed to load game: ${err.message}`);
  }
}

async function loadSample(samplePos) {
  const info = state.gameInfo;
  if (!info || !info.players.length) return;
  try {
    const sample = await api(`/api/sample?game=${encodeURIComponent(state.gameIndex)}&player=${encodeURIComponent(state.playerIndex)}&index=${encodeURIComponent(samplePos)}`);
    state.sample = sample;
    state.samplePos = sample.sample_pos;
    state.highlightCommandIndex = null;
    state.selectedUnitId = null;
    state.hoverUnitId = null;
    showError('');
    renderSamplePanels();
  } catch (err) {
    showError(`Failed to load sample ${samplePos}: ${err.message}`);
  }
}

function commandIndices() {
  return (state.playerInfo && state.playerInfo.command_indices) || [];
}

function stepSample(delta) {
  const total = state.playerInfo ? state.playerInfo.samples : 0;
  if (!total) return;
  const onlyCmd = $('onlyCmdCheck').checked;
  let next = state.samplePos + delta;
  if (onlyCmd) {
    const list = commandIndices();
    if (!list.length) return;
    if (delta > 0) {
      next = list.find(i => i > state.samplePos);
      if (next === undefined) next = list[0];
    } else {
      for (let i = list.length - 1; i >= 0; i--) {
        if (list[i] < state.samplePos) { next = list[i]; break; }
      }
      if (next === undefined || next === null) next = list[list.length - 1];
    }
  } else {
    if (next < 0) next = total - 1;
    if (next >= total) next = 0;
  }
  loadSample(next);
}

function startPlaying() {
  if (state.playing) return;
  state.playing = true;
  $('playBtn').textContent = '❚❚ Pause';
  const interval = Number($('speedSelect').value) || 500;
  state.playTimer = setInterval(() => {
    if (!state.playing) return;
    stepSample(1);
  }, interval);
}
function stopPlaying() {
  state.playing = false;
  if (state.playTimer) clearInterval(state.playTimer);
  state.playTimer = null;
  $('playBtn').textContent = '▶ Play';
}

async function loadGames() {
  try {
    const data = await api('/api/games');
    state.games = data.games;
    $('datasetPath').textContent = (data.dataset || []).join(', ');
    updateGameList();
    if (state.games.length) {
      await loadGame(state.games[0].game_index);
    } else {
      $('gameTitle').textContent = 'No extracted games found';
      showError('No games found in the selected dataset.');
    }
  } catch (err) {
    showError(`Failed to load dataset: ${err.message}`);
  }
}

$('gameSelect').addEventListener('change', (e) => loadGame(Number(e.target.value)));
$('prevBtn').addEventListener('click', () => stepSample(-1));
$('nextBtn').addEventListener('click', () => stepSample(1));
$('sampleRange').addEventListener('change', (e) => loadSample(Number(e.target.value)));
$('playBtn').addEventListener('click', () => state.playing ? stopPlaying() : startPlaying());
$('firstCmdBtn').addEventListener('click', () => {
  const list = commandIndices();
  if (list.length) loadSample(list[0]);
});
$('refreshBtn').addEventListener('click', async () => {
  stopPlaying();
  try {
    await api('/api/reload');
    await loadGames();
  } catch (err) { showError(`Reload failed: ${err.message}`); }
});
$('unitSearch').addEventListener('input', (e) => {
  state.unitSearch = e.target.value;
  renderUnitsPanel();
});
$('hideFightCheck').addEventListener('change', () => {
  renderCommandsPanel();
  renderCanvas();
});
for (const id of ['showMetalCheck', 'showUnitsCheck', 'showOrdersCheck', 'showCommandsCheck']) {
  $(id).addEventListener('change', () => {
    if (id === 'showMetalCheck') buildMapImage(state.gameInfo);
    renderCanvas();
  });
}
$('onlyCmdCheck').addEventListener('change', () => {});
$('speedSelect').addEventListener('change', () => {
  if (state.playing) { stopPlaying(); startPlaying(); }
});
window.addEventListener('resize', () => renderCanvas());
canvas.addEventListener('mousemove', (e) => updateCanvasHover(e.clientX, e.clientY));
canvas.addEventListener('mouseleave', () => {
  $('tooltip').style.display = 'none';
  state.hoverUnitId = null;
  renderCanvas();
});
canvas.addEventListener('click', (e) => {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  if (!state.sample) return;
  let best = null, bestDist = 12 * 12;
  for (const unit of state.sample.units) {
    const [ux, uy] = worldToScreen(unit.x, unit.z);
    const d = (ux - sx) * (ux - sx) + (uy - sy) * (uy - sy);
    if (d < bestDist) { bestDist = d; best = unit; }
  }
  if (best) {
    state.selectedUnitId = state.selectedUnitId === best.id ? null : best.id;
    renderUnitsPanel();
    renderCanvas();
  }
});
window.addEventListener('keydown', (e) => {
  const tag = (document.activeElement && document.activeElement.tagName) || '';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') {
    if (e.key === 'Escape') document.activeElement.blur();
    return;
  }
  if (e.key === 'ArrowLeft') { e.preventDefault(); stepSample(-1); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); stepSample(1); }
  else if (e.key === ' ') { e.preventDefault(); state.playing ? stopPlaying() : startPlaying(); }
});
window.addEventListener('load', () => {
  loadGames();
});
</script>
</body>
</html>
"""


class ViewerHandler(BaseHTTPRequestHandler):
    server_version = "AITrainViewer/1.0"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self) -> None:
        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        db: ViewerDatabase = self.server.db  # type: ignore[attr-defined]

        def get_int(name: str, default: int = 0) -> int:
            try:
                return int(query.get(name, [str(default)])[0])
            except (TypeError, ValueError):
                return default

        try:
            if path in ("/", "/index.html"):
                self._send_html()
            elif path == "/api/games":
                self._send_json(db.games_summary())
            elif path == "/api/reload":
                db.reload()
                self._send_json(db.games_summary())
            elif path == "/api/game":
                payload = db.game_info(get_int("game", -1))
                if payload is None:
                    self._send_json({"error": "game not found"}, 404)
                else:
                    self._send_json(payload)
            elif path == "/api/sample":
                payload = db.sample_payload(
                    get_int("game", -1),
                    get_int("player", -1),
                    get_int("index", -1),
                )
                if payload is None:
                    self._send_json({"error": "sample not found"}, 404)
                else:
                    self._send_json(payload)
            else:
                self._send_json({"error": "not found"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", required=True, help="Extracted dataset directory or directories")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open the viewer URL in the default browser")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    db = ViewerDatabase(args.data)
    server = ThreadingHTTPServer((args.host, args.port), ViewerHandler)
    server.daemon_threads = True
    server.db = db  # type: ignore[attr-defined]
    url = f"http://{args.host}:{args.port}/"
    print(f"[aitrain-viewer] serving {', '.join(str(p) for p in db.data_roots)}")
    print(f"[aitrain-viewer] open {url}")
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[aitrain-viewer] stopping")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
