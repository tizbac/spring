"""Reader for the binary dataset written by the patched spring-headless.

The on-disk format is documented in tools/aitrain/README.md.  Each extracted
game has a meta.json and one samples.bin per winning-team player.  This module
indexes samples without loading every state into memory and parses one sample
on demand.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

_MMAP_CACHE: Dict[Path, mmap.mmap] = {}


def _get_mmap(path: Path) -> mmap.mmap:
    mm = _MMAP_CACHE.get(path)
    if mm is None:
        with path.open("rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        _MMAP_CACHE[path] = mm
    return mm


NOOP_TOKEN = "NOOP"
BUILD_TOKEN = "build"
MORPH_TOKEN = "morph"
UNK_UNIT_TOKEN = "<UNK>"
UNK_UNIT_INDEX = 1
PAD_UNIT_INDEX = 0

CMD_FLAG_MORPH = 1 << 0
UNIT_ORDER_SLOTS = 3
MAP_BINARY_MAGIC = b"AITMAP01"
_MAP_CACHE: Dict[Path, Optional["GameMap"]] = {}

_UNIT_FIELDS_V1 = [
    ("unit_id", "<i4"),
    ("unit_def_id", "<i4"),
    ("relation", "u1"),
    ("flags", "u1"),
    ("_pad", "<u2"),
    ("x", "<f4"),
    ("y", "<f4"),
    ("z", "<f4"),
    ("vx", "<f4"),
    ("vy", "<f4"),
    ("vz", "<f4"),
    ("health", "<f4"),
    ("max_health", "<f4"),
    ("health_ratio", "<f4"),
    ("build_progress", "<f4"),
    ("attack_range", "<f4"),
    ("attack_power", "<f4"),
    ("build_power", "<f4"),
]
UNIT_DTYPE_V1 = np.dtype(_UNIT_FIELDS_V1)
UNIT_DTYPE_V2 = np.dtype(
    _UNIT_FIELDS_V1
    + [
        ("order_cmd_ids", "<i4", (UNIT_ORDER_SLOTS,)),
        ("order_target_unit_id", "<i4"),
        ("order_target_x", "<f4"),
        ("order_target_z", "<f4"),
        ("order_slot_flags", "u1", (UNIT_ORDER_SLOTS,)),
        ("order_queue_count", "u1"),
        ("order_target_kind", "u1"),
        ("order_flags", "u1"),
        ("order_reserved", "<u2"),
    ]
)
UNIT_DTYPE = UNIT_DTYPE_V2
assert UNIT_DTYPE_V1.itemsize == 64
assert UNIT_DTYPE_V2.itemsize == 96

SAMPLE_HEADER = struct.Struct("<iII8f")  # frame, num_units, num_commands, 8 resources
SAMPLE_HEADER_SIZE = SAMPLE_HEADER.size  # 44
COMMAND_FIXED = struct.Struct("<iBBH8fi3fI")  # cmd, opts, nparams, pad, params[8], targetUnit, targetPos[3], nselected
COMMAND_FIXED_SIZE = COMMAND_FIXED.size  # 8 + 32 + 4 + 12 + 4 = 60

FLAG_SELECTED = 1 << 0
FLAG_CAN_ATTACK = 1 << 1
FLAG_BEING_BUILT = 1 << 2
FLAG_STUNNED = 1 << 3
FLAG_NEUTRAL = 1 << 4
FLAG_IN_LOS = 1 << 5
FLAG_IN_RADAR = 1 << 6
FLAG_IS_BUILDER = 1 << 7


@dataclass
class UnitDefInfo:
    id: int
    name: str
    human_name: str = ""
    health: float = 0.0
    metal_cost: float = 0.0
    energy_cost: float = 0.0
    build_time: float = 0.0
    build_power: float = 0.0
    build_speed: float = 0.0
    build_distance: float = 0.0
    builder: bool = False
    can_attack: bool = False
    power: float = 0.0
    attack_range: float = 0.0
    attack_power: float = 0.0
    xsize: int = 1
    zsize: int = 1
    can_move: bool = False
    can_fly: bool = False
    float_on_water: bool = False
    can_submerge: bool = False
    is_factory: bool = False
    is_commander: bool = False
    speed: float = 0.0


@dataclass
class PlayerInfo:
    num: int
    name: str
    team: int
    ally_team: int
    won: bool
    samples_file: str


@dataclass
class GameMeta:
    game_dir: Path
    replay: str
    game_id: str
    stride: int
    map_width: float
    map_height: float
    winning_ally_teams: List[int]
    players: List[PlayerInfo]
    unit_defs: Dict[int, UnitDefInfo]
    map_file: str = ""
    command_names: Dict[int, str] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.game_dir.name


@dataclass
class GameMap:
    heights: np.ndarray          # raw center heightmap, shape [height_height, height_width]
    metal: np.ndarray            # raw metal distribution bytes, shape [metal_height, metal_width]
    min_height: float
    max_height: float
    height_width: int
    height_height: int
    metal_width: int
    metal_height: int


@dataclass
class SampleIndex:
    game: GameMeta
    player: PlayerInfo
    path: Path
    offset: int
    frame: int
    num_units: int
    num_commands: int
    command_tokens: Tuple[str, ...] = ()
    seq_index: int = 0
    partial: bool = False
    format_version: int = 1


def load_game_meta(game_dir: Path) -> GameMeta:
    meta_path = game_dir / "meta.json"
    with meta_path.open("r", encoding="utf-8", errors="replace") as f:
        raw = json.load(f)

    unit_defs: Dict[int, UnitDefInfo] = {}
    for ud in raw.get("unit_defs", []):
        uid = int(ud["id"])
        unit_defs[uid] = UnitDefInfo(
            id=uid,
            name=str(ud.get("name", f"def_{uid}")),
            human_name=str(ud.get("human_name", "")),
            health=float(ud.get("health", 0.0)),
            metal_cost=float(ud.get("metal_cost", 0.0)),
            energy_cost=float(ud.get("energy_cost", 0.0)),
            build_time=float(ud.get("build_time", 0.0)),
            build_power=float(ud.get("build_power", 0.0)),
            build_speed=float(ud.get("build_speed", 0.0)),
            build_distance=float(ud.get("build_distance", 0.0)),
            builder=bool(ud.get("builder", False)),
            can_attack=bool(ud.get("can_attack", False)),
            power=float(ud.get("power", 0.0)),
            attack_range=float(ud.get("attack_range", 0.0)),
            attack_power=float(ud.get("attack_power", 0.0)),
            xsize=int(ud.get("xsize", 1)),
            zsize=int(ud.get("zsize", 1)),
            can_move=bool(ud.get("can_move", False)),
            can_fly=bool(ud.get("can_fly", False)),
            float_on_water=bool(ud.get("float_on_water", False)),
            can_submerge=bool(ud.get("can_submerge", False)),
            is_factory=bool(ud.get("is_factory", False)),
            is_commander=bool(ud.get("is_commander", False)),
            speed=float(ud.get("speed", 0.0)),
        )

    players = [
        PlayerInfo(
            num=int(p["num"]),
            name=str(p.get("name", f"player_{p['num']}")),
            team=int(p.get("team", 0)),
            ally_team=int(p.get("ally_team", 0)),
            won=bool(p.get("won", True)),
            samples_file=str(p["samples_file"]),
        )
        for p in raw.get("players", [])
    ]

    map_info = raw.get("map", {})
    command_names: Dict[int, str] = {}
    for cmd_id, name in raw.get("command_names", {}).items():
        try:
            command_names[int(cmd_id)] = str(name)
        except (TypeError, ValueError):
            pass
    return GameMeta(
        game_dir=game_dir,
        replay=str(raw.get("replay", "")),
        game_id=str(raw.get("game_id", "")),
        stride=int(raw.get("stride", 15)),
        map_width=float(map_info.get("width", 1.0)),
        map_height=float(map_info.get("height", 1.0)),
        winning_ally_teams=[int(x) for x in raw.get("winning_ally_teams", [])],
        players=players,
        unit_defs=unit_defs,
        map_file=str(map_info.get("file", "")),
        command_names=command_names,
        raw=raw,
    )


def discover_games(data_roots: Sequence[os.PathLike | str]) -> List[GameMeta]:
    """Find every directory containing meta.json below the given roots."""
    meta_dirs: Set[Path] = set()
    for root in data_roots:
        root_path = Path(root)
        if (root_path / "meta.json").is_file():
            meta_dirs.add(root_path.resolve())
            continue
        if not root_path.exists():
            raise FileNotFoundError(f"dataset path does not exist: {root_path}")
        for dirpath, _dirnames, filenames in os.walk(root_path):
            if "meta.json" in filenames:
                meta_dirs.add(Path(dirpath).resolve())

    games = [load_game_meta(d) for d in sorted(meta_dirs)]
    if not games:
        raise RuntimeError(f"no extracted games (meta.json) found under {list(map(str, data_roots))}")
    return games


def load_game_map(game: GameMeta) -> Optional[GameMap]:
    """Load the static map binary (heightmap + raw metal distribution)."""
    if not game.map_file:
        return None
    path = game.game_dir / game.map_file
    if path in _MAP_CACHE:
        return _MAP_CACHE[path]
    if not path.is_file():
        _MAP_CACHE[path] = None
        return None
    try:
        data = path.read_bytes()
        header_fmt = struct.Struct("<8sIIIIIff")
        if len(data) < header_fmt.size:
            _MAP_CACHE[path] = None
            return None
        magic, version, hw, hh, mw, mh, min_h, max_h = header_fmt.unpack_from(data, 0)
        if magic != MAP_BINARY_MAGIC or version != 1:
            _MAP_CACHE[path] = None
            return None
        height_bytes = int(hw) * int(hh) * 4
        metal_bytes = int(mw) * int(mh)
        if len(data) < header_fmt.size + height_bytes + metal_bytes:
            _MAP_CACHE[path] = None
            return None
        heights = np.frombuffer(
            data, dtype="<f4", count=int(hw) * int(hh),
            offset=header_fmt.size,
        ).astype(np.float32, copy=True).reshape((int(hh), int(hw)))
        metal = np.frombuffer(
            data, dtype="u1", count=int(mw) * int(mh),
            offset=header_fmt.size + height_bytes,
        ).astype(np.uint8, copy=True).reshape((int(mh), int(mw)))
        result = GameMap(
            heights=heights,
            metal=metal,
            min_height=float(min_h),
            max_height=float(max_h),
            height_width=int(hw),
            height_height=int(hh),
            metal_width=int(mw),
            metal_height=int(mh),
        )
    except Exception:
        result = None
    _MAP_CACHE[path] = result
    return result


def command_token(cmd_id: int, meta: GameMeta, flags: int = 0) -> str:
    if flags & CMD_FLAG_MORPH:
        return MORPH_TOKEN
    if cmd_id < 0:
        # All build commands collapse into one canonical class; the exact
        # build target is represented by predicted build characteristics.
        return BUILD_TOKEN
    return f"cmd:{cmd_id}"


def scan_samples_file(
    path: Path,
    meta: GameMeta,
    ignore_command_ids: Optional[Set[int]] = None,
) -> Tuple[List[SampleIndex], Set[str]]:
    """Build an offset index for a samples.bin file and collect command vocabulary."""
    if not path.is_file():
        return [], set()
    ignored = ignore_command_ids or set()

    indices: List[SampleIndex] = []
    observed_tokens: Set[str] = {NOOP_TOKEN}

    with path.open("rb") as f:
        file_size = path.stat().st_size
        if file_size < 16:
            return [], observed_tokens

        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            magic = data[:8]
            if magic != b"AITRAIN1":
                return [], observed_tokens
            version, _stride = struct.unpack_from("<II", data, 8)
            if version == 1:
                unit_dtype = UNIT_DTYPE_V1
            elif version == 2:
                unit_dtype = UNIT_DTYPE_V2
            else:
                return [], observed_tokens
            unit_size = unit_dtype.itemsize

            pos = 16
            while pos < file_size:
                # An interrupted extraction may leave a partially written final
                # sample. Read the usable bytes up to EOF instead of discarding
                # the file or the complete prefix.
                if pos + SAMPLE_HEADER_SIZE > file_size:
                    break
                seq_index = len(indices)
                frame, header_units, header_commands = struct.unpack_from("<iII", data, pos)
                units_offset = pos + SAMPLE_HEADER_SIZE
                units_bytes = int(header_units) * unit_size
                available_units_bytes = max(0, min(units_bytes, file_size - units_offset))
                complete_units = available_units_bytes // unit_size
                partial = False

                if complete_units < int(header_units):
                    # Truncated inside the unit section: keep the complete unit
                    # records that are present; no command records follow them.
                    partial = True
                    tokens: Tuple[str, ...] = ()
                    actual_units = int(complete_units)
                    actual_commands = 0
                    next_pos = units_offset + complete_units * unit_size
                else:
                    units_end = units_offset + units_bytes
                    actual_units = int(header_units)
                    # Parse as many complete command records as the file holds.
                    tokens_list: List[str] = []
                    cmd_pos = units_end
                    actual_commands = 0
                    truncated_commands = False
                    for _ in range(int(header_commands)):
                        if cmd_pos + COMMAND_FIXED_SIZE > file_size:
                            truncated_commands = True
                            break
                        cmd_id, _opts, _nparams, cmd_flags, _p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7, _target_unit, _tx, _ty, _tz, n_selected = COMMAND_FIXED.unpack_from(data, cmd_pos)
                        if n_selected < 0:
                            truncated_commands = True
                            break
                        cmd_end = cmd_pos + COMMAND_FIXED_SIZE + 4 * int(n_selected)
                        if cmd_end > file_size:
                            truncated_commands = True
                            break
                        cmd_pos = cmd_end
                        actual_commands += 1
                        if int(cmd_id) in ignored:
                            tokens_list.append("")
                        else:
                            tokens_list.append(command_token(int(cmd_id), meta, int(cmd_flags)))
                    tokens = tuple(tokens_list)
                    next_pos = cmd_pos
                    if truncated_commands or actual_commands < int(header_commands):
                        partial = True
                        # Do not attempt to parse past a truncated command record.
                        next_pos = file_size

                observed_tokens.update(t for t in tokens if t)
                player = PlayerInfo(-1, "", -1, -1, True, "")
                indices.append(
                    SampleIndex(
                        game=meta,
                        player=player,
                        path=path,
                        offset=pos,
                        frame=int(frame),
                        num_units=actual_units,
                        num_commands=actual_commands,
                        command_tokens=tokens,
                        seq_index=seq_index,
                        partial=partial,
                        format_version=version,
                    )
                )

                if partial:
                    break
                pos = next_pos
        finally:
            data.close()

    return indices, observed_tokens


def build_index(
    data_roots: Sequence[os.PathLike | str],
    include_losing: bool = False,
    ignore_command_ids: Optional[Set[int]] = None,
) -> Tuple[List[SampleIndex], Dict[str, int], List[str], List[GameMeta]]:
    """Discover all games, players and samples, building global unit/command vocabularies.

    Returns (samples, unit_vocab, command_vocab_list, games).
    """
    games = discover_games(data_roots)

    # Global unit vocabulary keyed by UnitDef name so games/mods share tokens.
    # Index 0 is padding; index 1 is the explicit unknown/unhandled unit token.
    # For Tech Annihilation these names map to its unit-def id table through
    # the checkpoint's unit_dictionary (the unit_def_id in meta.json).
    unit_names: Set[str] = set()
    for game in games:
        for ud in game.unit_defs.values():
            unit_names.add(ud.name)
    unit_vocab = {UNK_UNIT_TOKEN: UNK_UNIT_INDEX}
    for i, name in enumerate(sorted(unit_names)):
        unit_vocab[name] = i + 2

    command_tokens: Set[str] = {NOOP_TOKEN}
    samples: List[SampleIndex] = []

    for game in games:
        for player in game.players:
            if not player.won and not include_losing:
                continue
            path = game.game_dir / player.samples_file
            player_indices, seen = scan_samples_file(path, game, ignore_command_ids)
            command_tokens.update(seen)
            for idx in player_indices:
                idx.player = player
            samples.extend(player_indices)

    command_vocab_list = [NOOP_TOKEN] + sorted(t for t in command_tokens if t != NOOP_TOKEN)
    if not samples:
        raise RuntimeError("dataset contains no samples")
    return samples, unit_vocab, command_vocab_list, games


def read_sample(index: SampleIndex) -> dict:
    """Parse a single sample from disk."""
    data = _get_mmap(index.path)
    offset = index.offset
    frame, _header_units, _header_commands = struct.unpack_from("<iII", data, offset)
    num_units = int(index.num_units)
    num_commands = int(index.num_commands)
    resources = np.frombuffer(data, dtype="<f4", count=8, offset=offset + 12).copy()
    units_offset = offset + SAMPLE_HEADER_SIZE
    if index.format_version == 1:
        src = np.frombuffer(data, dtype=UNIT_DTYPE_V1, count=num_units, offset=units_offset)
        units = np.zeros(num_units, dtype=UNIT_DTYPE_V2)
        for name in UNIT_DTYPE_V1.names:
            units[name] = src[name]
        units["order_target_unit_id"] = -1
    else:
        units = np.frombuffer(data, dtype=UNIT_DTYPE_V2, count=num_units, offset=units_offset).copy()
    source_unit_size = UNIT_DTYPE_V1.itemsize if index.format_version == 1 else UNIT_DTYPE_V2.itemsize

    commands = []
    pos = units_offset + num_units * source_unit_size
    for _ in range(num_commands):
        unpacked = COMMAND_FIXED.unpack_from(data, pos)
        cmd_id = int(unpacked[0])
        options = int(unpacked[1])
        nparams = int(unpacked[2])
        cmd_flags = int(unpacked[3])
        params = list(unpacked[4:12])
        target_unit_id = int(unpacked[12])
        target_pos = [float(unpacked[13]), float(unpacked[14]), float(unpacked[15])]
        n_selected = int(unpacked[16])
        pos += COMMAND_FIXED_SIZE
        selected = list(struct.unpack_from(f"<{n_selected}i", data, pos)) if n_selected else []
        pos += 4 * n_selected
        commands.append(
            {
                "cmd_id": cmd_id,
                "options": options,
                "num_params": nparams,
                "flags": cmd_flags,
                "params": params,
                "target_unit_id": target_unit_id,
                "target_pos": target_pos,
                "selected_unit_ids": selected,
            }
        )

    return {"frame": int(frame), "resources": resources, "units": units, "commands": commands}


def iter_sample_files(
    games: Iterable[GameMeta],
    include_losing: bool = False,
) -> Iterator[Tuple[GameMeta, PlayerInfo, Path]]:
    for game in games:
        for player in game.players:
            if player.won or include_losing:
                yield game, player, game.game_dir / player.samples_file
