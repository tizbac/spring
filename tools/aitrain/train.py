#!/usr/bin/env python3
"""Train a transformer command predictor from extracted Recoil replay data.

Example:
    python tools/aitrain/extract_replays.py --out dataset replay1.sdfz replay2.sdfz
    python tools/aitrain/train.py --data dataset --out checkpoints/aitrain
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow running as `python tools/aitrain/train.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import (
    BUILD_TOKEN,
    CMD_FLAG_MORPH,
    FLAG_IS_BUILDER,
    FLAG_SELECTED,
    MORPH_TOKEN,
    NOOP_TOKEN,
    PAD_UNIT_INDEX,
    UNK_UNIT_INDEX,
    UNK_UNIT_TOKEN,
    UNIT_ORDER_SLOTS,
    GameMap,
    GameMeta,
    SampleIndex,
    UnitDefInfo,
    build_index,
    command_token,
    discover_games,
    load_game_map,
    read_sample,
)
from model import CommandTransformer, ModelConfig


UNIT_FEATURE_DIM = 43
GLOBAL_FEATURE_DIM = 8
MAP_GRID_SIZE = 16
MAP_FEATURE_DIM = 8
BUILD_FEATURE_DIM = 14
SQUARE_SIZE = 8.0


def _safe_log(value: float) -> float:
    return math.copysign(math.log1p(abs(float(value))), float(value)) / 10.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _log_norm(value: float, scale: float) -> float:
    return _clamp(math.log1p(max(0.0, float(value))) / math.log1p(scale), 0.0, 1.0)


def compute_build_features(ud: UnitDefInfo) -> np.ndarray:
    """Normalized unit-def characteristics used to generalize build commands."""
    is_mobile = bool(ud.can_move or ud.can_fly)
    is_air = bool(ud.can_fly)
    is_water = bool(ud.float_on_water or ud.can_submerge)
    is_land = bool(is_mobile and not is_air and not is_water)
    return np.asarray(
        [
            1.0 if is_mobile else 0.0,
            1.0 if is_land else 0.0,
            1.0 if is_air else 0.0,
            1.0 if is_water else 0.0,
            1.0 if ud.is_factory else 0.0,
            1.0 if ud.builder else 0.0,
            1.0 if ud.can_attack else 0.0,
            _log_norm(ud.attack_range, 3000.0),
            _log_norm(ud.attack_power, 2000.0),
            _log_norm(ud.health, 50000.0),
            _log_norm(ud.metal_cost, 50000.0),
            _log_norm(ud.energy_cost, 200000.0),
            _log_norm(ud.speed, 1000.0),
            _log_norm(ud.build_power, 100.0),
        ],
        dtype=np.float32,
    )


def _map_cell_range(cell: int, grid: int, extent: int) -> Tuple[int, int]:
    start = min(extent - 1, max(0, int(math.floor(cell * extent / grid))))
    end = min(extent, max(start + 1, int(math.ceil((cell + 1) * extent / grid))))
    return start, end


def build_map_tokens(game: GameMeta, map_data: Optional[GameMap]) -> Tuple[np.ndarray, np.ndarray]:
    """Coarse 16x16 map grid tokens (position, height, slope proxy, metal stats)."""
    cells = MAP_GRID_SIZE * MAP_GRID_SIZE
    features = np.zeros((cells, MAP_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros(cells, dtype=bool)
    if map_data is None or map_data.heights.size == 0:
        return features, mask

    heights = map_data.heights
    metal = map_data.metal
    h_range = max(1e-6, map_data.max_height - map_data.min_height)
    max_metal = int(metal.max()) if metal.size else 0
    rich_threshold = max(1, int(math.ceil(0.25 * max_metal))) if max_metal > 0 else 1
    idx = 0
    for gz in range(MAP_GRID_SIZE):
        hz0, hz1 = _map_cell_range(gz, MAP_GRID_SIZE, map_data.height_height)
        mz0, mz1 = _map_cell_range(gz, MAP_GRID_SIZE, map_data.metal_height) if map_data.metal_height else (0, 0)
        for gx in range(MAP_GRID_SIZE):
            hx0, hx1 = _map_cell_range(gx, MAP_GRID_SIZE, map_data.height_width)
            hcell = heights[hz0:hz1, hx0:hx1]
            hmean = (float(hcell.mean()) - map_data.min_height) / h_range
            hrange = float(hcell.max() - hcell.min()) / h_range if hcell.size else 0.0
            metal_mean = metal_max = metal_nonzero = metal_rich = 0.0
            if map_data.metal_width and map_data.metal_height:
                mx0, mx1 = _map_cell_range(gx, MAP_GRID_SIZE, map_data.metal_width)
                mcell = metal[mz0:mz1, mx0:mx1]
                if mcell.size:
                    metal_mean = float(mcell.mean()) / 255.0
                    metal_max = float(mcell.max()) / 255.0
                    metal_nonzero = float((mcell > 0).mean())
                    metal_rich = float((mcell >= rich_threshold).mean())
            features[idx] = [
                (gx + 0.5) / MAP_GRID_SIZE,
                (gz + 0.5) / MAP_GRID_SIZE,
                _clamp(hmean, 0.0, 1.0),
                _clamp(hrange, 0.0, 1.0),
                metal_mean,
                metal_max,
                metal_nonzero,
                metal_rich,
            ]
            mask[idx] = True
            idx += 1
    return features, mask


def build_terrain_features(units: np.ndarray, game: GameMeta, map_data: Optional[GameMap]) -> np.ndarray:
    """Per-unit height, slope, metal and local metal sampled at unit positions."""
    n = len(units)
    out = np.zeros((n, 4), dtype=np.float32)
    if n == 0 or map_data is None or map_data.heights.size == 0:
        return out
    map_w = max(game.map_width, 1.0)
    map_h = max(game.map_height, 1.0)
    x = units["x"].astype(np.float32)
    z = units["z"].astype(np.float32)
    hw, hh = map_data.height_width, map_data.height_height
    ix = np.clip(np.floor(x * hw / map_w).astype(np.int64), 0, hw - 1)
    iz = np.clip(np.floor(z * hh / map_h).astype(np.int64), 0, hh - 1)
    h = map_data.heights
    h_range = max(1e-6, map_data.max_height - map_data.min_height)
    hvals = h[iz, ix]
    out[:, 0] = np.clip((hvals - map_data.min_height) / h_range, 0.0, 1.0)
    ixm = np.clip(ix - 1, 0, hw - 1)
    ixp = np.clip(ix + 1, 0, hw - 1)
    izm = np.clip(iz - 1, 0, hh - 1)
    izp = np.clip(iz + 1, 0, hh - 1)
    gx = (h[iz, ixp] - h[iz, ixm]) / (2.0 * SQUARE_SIZE)
    gz = (h[izp, ix] - h[izm, ix]) / (2.0 * SQUARE_SIZE)
    out[:, 1] = np.tanh(np.sqrt(gx * gx + gz * gz)).astype(np.float32)

    if map_data.metal_width and map_data.metal_height:
        mw, mh = map_data.metal_width, map_data.metal_height
        mx = np.clip(np.floor(x * mw / map_w).astype(np.int64), 0, mw - 1)
        mz = np.clip(np.floor(z * mh / map_h).astype(np.int64), 0, mh - 1)
        metal = map_data.metal
        out[:, 2] = metal[mz, mx].astype(np.float32) / 255.0
        acc = np.zeros(n, dtype=np.float32)
        for dz in (-1, 0, 1):
            sz = np.clip(mz + dz, 0, mh - 1)
            for dx in (-1, 0, 1):
                sx = np.clip(mx + dx, 0, mw - 1)
                acc += metal[sz, sx].astype(np.float32)
        out[:, 3] = acc / (9.0 * 255.0)
    return out


def build_order_features(units: np.ndarray, game: GameMeta) -> np.ndarray:
    """Per-unit queue length plus active order target position flags/offsets."""
    n = len(units)
    out = np.zeros((n, 7), dtype=np.float32)
    if n == 0 or "order_queue_count" not in units.dtype.names:
        return out
    map_w = max(game.map_width, 1.0)
    map_h = max(game.map_height, 1.0)
    queue = units["order_queue_count"].astype(np.float32)
    kind = units["order_target_kind"].astype(np.int64)
    valid = kind != 0
    tx = units["order_target_x"].astype(np.float32)
    tz = units["order_target_z"].astype(np.float32)
    ux = units["x"].astype(np.float32)
    uz = units["z"].astype(np.float32)
    out[:, 0] = np.minimum(queue, 8.0) / 8.0
    out[:, 1] = valid.astype(np.float32)
    out[:, 2] = (kind == 2).astype(np.float32)
    out[:, 3] = np.where(valid, np.clip(tx / map_w, 0.0, 1.0), 0.0)
    out[:, 4] = np.where(valid, np.clip(tz / map_h, 0.0, 1.0), 0.0)
    out[:, 5] = np.where(valid, np.clip((tx - ux) / map_w, -2.0, 2.0), 0.0)
    out[:, 6] = np.where(valid, np.clip((tz - uz) / map_h, -2.0, 2.0), 0.0)
    return out


def build_order_ids(
    units: np.ndarray,
    game: GameMeta,
    command_to_id: Dict[str, int],
    ignore_command_ids: Optional[set] = None,
) -> np.ndarray:
    n = len(units)
    out = np.zeros((n, UNIT_ORDER_SLOTS), dtype=np.int64)
    ignored = ignore_command_ids or set()
    if n == 0 or "order_queue_count" not in units.dtype.names:
        return out
    for i, unit in enumerate(units):
        count = min(int(unit["order_queue_count"]), UNIT_ORDER_SLOTS)
        for slot in range(count):
            cmd_id = int(unit["order_cmd_ids"][slot])
            if cmd_id in ignored:
                continue
            flags = int(unit["order_slot_flags"][slot])
            token = command_token(cmd_id, game, flags)
            out[i, slot] = command_to_id.get(token, 0)
    return out


def _priority_sort_units(
    units: np.ndarray,
    max_units: int,
    commander_def_ids: Optional[set] = None,
) -> np.ndarray:
    if len(units) <= max_units:
        return units
    selected = (units["flags"] & FLAG_SELECTED) != 0
    relation = units["relation"]
    if commander_def_ids:
        is_commander = np.isin(units["unit_def_id"].astype(np.int64), list(commander_def_ids))
    else:
        is_commander = np.zeros(len(units), dtype=bool)
    # Commanders first, then selected units, then own/allied, then enemies/neutrals.
    key = np.where(
        is_commander, 0,
        np.where(selected, 1, np.where(relation == 0, 2, np.where(relation == 1, 3, 4))),
    )
    order = np.argsort(key, kind="stable")[:max_units]
    return units[order]


def build_unit_features(
    units: np.ndarray,
    game: GameMeta,
    static_table: Optional[np.ndarray] = None,
    map_data: Optional[GameMap] = None,
) -> np.ndarray:
    n = len(units)
    feats = np.zeros((n, UNIT_FEATURE_DIM), dtype=np.float32)
    if n == 0:
        return feats

    map_w = max(game.map_width, 1.0)
    map_h = max(game.map_height, 1.0)

    x = units["x"].astype(np.float32) / map_w
    z = units["z"].astype(np.float32) / map_h
    y = np.clip(units["y"].astype(np.float32) / 1024.0, -4.0, 4.0)
    vx = np.clip(units["vx"].astype(np.float32) / 20.0, -5.0, 5.0)
    vy = np.clip(units["vy"].astype(np.float32) / 20.0, -5.0, 5.0)
    vz = np.clip(units["vz"].astype(np.float32) / 20.0, -5.0, 5.0)

    health_ratio = np.clip(units["health_ratio"].astype(np.float32), 0.0, 2.0)
    build_progress = np.clip(units["build_progress"].astype(np.float32), 0.0, 1.0)
    attack_range = np.log1p(np.maximum(units["attack_range"].astype(np.float32), 0.0)) / 10.0
    attack_power = np.log1p(np.maximum(units["attack_power"].astype(np.float32), 0.0)) / 10.0
    build_power = np.log1p(np.maximum(units["build_power"].astype(np.float32), 0.0)) / 10.0
    health = np.log1p(np.maximum(units["health"].astype(np.float32), 0.0)) / 10.0

    relation = units["relation"].astype(np.int64)
    flags = units["flags"].astype(np.uint8)

    def bit(flag_value: int) -> np.ndarray:
        return ((flags & flag_value) != 0).astype(np.float32)

    col = 0
    feats[:, col] = x; col += 1
    feats[:, col] = y; col += 1
    feats[:, col] = z; col += 1
    feats[:, col] = vx; col += 1
    feats[:, col] = vy; col += 1
    feats[:, col] = vz; col += 1
    feats[:, col] = health_ratio; col += 1
    feats[:, col] = build_progress; col += 1
    feats[:, col] = attack_range; col += 1
    feats[:, col] = attack_power; col += 1
    feats[:, col] = build_power; col += 1
    feats[:, col] = health; col += 1

    # Relation one-hot: self, ally, enemy, neutral.
    for rel in range(4):
        feats[:, col + rel] = (relation == rel).astype(np.float32)
    col += 4

    feats[:, col] = bit(FLAG_SELECTED); col += 1
    feats[:, col] = bit(1 << 1); col += 1  # can_attack
    feats[:, col] = bit(1 << 2); col += 1  # being_built
    feats[:, col] = bit(1 << 3); col += 1  # stunned
    feats[:, col] = bit(1 << 5); col += 1  # in_los
    feats[:, col] = bit(1 << 6); col += 1  # in_radar
    feats[:, col] = bit(FLAG_IS_BUILDER); col += 1

    # Static unit-definition attributes, precomputed per game in a lookup table.
    if static_table is not None:
        def_ids = units["unit_def_id"].astype(np.int64)
        safe_ids = np.clip(def_ids, 0, static_table.shape[0] - 1)
        feats[:, col:col + 8] = static_table[safe_ids]
    else:
        def_ids = units["unit_def_id"].astype(np.int64)
        for i, def_id in enumerate(def_ids):
            ud = game.unit_defs.get(int(def_id))
            if ud is None:
                continue
            feats[i, col] = _safe_log(ud.health)
            feats[i, col + 1] = _safe_log(ud.metal_cost)
            feats[i, col + 2] = _safe_log(ud.energy_cost)
            feats[i, col + 3] = _safe_log(ud.build_power)
            feats[i, col + 4] = _safe_log(ud.attack_power)
            feats[i, col + 5] = _safe_log(ud.attack_range)
            feats[i, col + 6] = 1.0 if ud.builder else 0.0
            feats[i, col + 7] = 1.0 if ud.can_attack else 0.0
    col += 8

    # Terrain at unit position: normalized height, slope, metal, local metal.
    feats[:, col:col + 4] = build_terrain_features(units, game, map_data)
    col += 4

    # Active/queued command state: queue size + active order target.
    feats[:, col:col + 7] = build_order_features(units, game)
    col += 7

    # Commanders are always explicitly marked so they remain distinguishable.
    def_ids = units["unit_def_id"].astype(np.int64)
    for i, def_id in enumerate(def_ids):
        ud = game.unit_defs.get(int(def_id))
        feats[i, col] = 1.0 if (ud is not None and ud.is_commander) else 0.0
    col += 1

    assert col == UNIT_FEATURE_DIM
    return feats


def build_global_features(resources: np.ndarray, game: GameMeta) -> np.ndarray:
    # Keep this scale-invariant: map dimensions are deliberately not a feature,
    # because coordinates in unit/target features are already normalized by the
    # replay's map width/height and maps can differ between games.
    feats = np.zeros(GLOBAL_FEATURE_DIM, dtype=np.float32)
    for i in range(min(GLOBAL_FEATURE_DIM, len(resources))):
        feats[i] = _safe_log(float(resources[i]))
    return feats


class ReplayCommandDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[SampleIndex],
        unit_vocab: Dict[str, int],
        command_vocab: Sequence[str],
        max_units: int,
        max_commands: int,
        history_steps: int = 0,
        all_samples: Optional[Sequence[SampleIndex]] = None,
        ignore_command_ids: Optional[set] = None,
    ):
        self.samples = list(samples)
        self.unit_vocab = unit_vocab
        self.command_vocab = list(command_vocab)
        self.command_to_id = {token: i for i, token in enumerate(self.command_vocab)}
        self.max_units = max_units
        self.max_commands = max_commands
        self.history_steps = max(0, int(history_steps))
        self.ignore_command_ids = set(ignore_command_ids or ())

        self._game_table_cache: Dict[Path, Tuple[np.ndarray, np.ndarray, int]] = {}
        self._map_data_cache: Dict[Path, Optional[GameMap]] = {}
        self._map_tokens_cache: Dict[Path, Tuple[np.ndarray, np.ndarray]] = {}
        self._build_features_cache: Dict[Path, Dict[int, np.ndarray]] = {}
        self._commander_defs_cache: Dict[Path, set] = {}
        self._sequence_lookup: Dict[Path, Dict[int, SampleIndex]] = {}
        self._command_sequences: Dict[Path, List[int]] = {}
        source = all_samples if all_samples is not None else samples
        for sample in source:
            self._sequence_lookup.setdefault(sample.path, {})[sample.seq_index] = sample
            if sample_has_commands(sample):
                self._command_sequences.setdefault(sample.path, []).append(sample.seq_index)
        for seqs in self._command_sequences.values():
            seqs.sort()

    def _game_table(self, game: GameMeta) -> Tuple[np.ndarray, np.ndarray, int]:
        cached = self._game_table_cache.get(game.game_dir)
        if cached is None:
            max_def_id = max(game.unit_defs.keys(), default=0)
            vocab_table = np.full(max_def_id + 1, UNK_UNIT_INDEX, dtype=np.int64)
            static_table = np.zeros((max_def_id + 1, 8), dtype=np.float32)
            for def_id, ud in game.unit_defs.items():
                if def_id < 0 or def_id > max_def_id:
                    continue
                vocab_table[def_id] = self.unit_vocab.get(ud.name, UNK_UNIT_INDEX)
                static_table[def_id, 0] = _safe_log(ud.health)
                static_table[def_id, 1] = _safe_log(ud.metal_cost)
                static_table[def_id, 2] = _safe_log(ud.energy_cost)
                static_table[def_id, 3] = _safe_log(ud.build_power)
                static_table[def_id, 4] = _safe_log(ud.attack_power)
                static_table[def_id, 5] = _safe_log(ud.attack_range)
                static_table[def_id, 6] = 1.0 if ud.builder else 0.0
                static_table[def_id, 7] = 1.0 if ud.can_attack else 0.0
            cached = (vocab_table, static_table, max_def_id)
            self._game_table_cache[game.game_dir] = cached
        return cached

    def _map_data(self, game: GameMeta) -> Optional[GameMap]:
        key = game.game_dir
        if key not in self._map_data_cache:
            self._map_data_cache[key] = load_game_map(game)
        return self._map_data_cache[key]

    def _map_tokens(self, game: GameMeta) -> Tuple[np.ndarray, np.ndarray]:
        key = game.game_dir
        cached = self._map_tokens_cache.get(key)
        if cached is None:
            cached = build_map_tokens(game, self._map_data(game))
            self._map_tokens_cache[key] = cached
        return cached

    def _commander_defs(self, game: GameMeta) -> set:
        key = game.game_dir
        cached = self._commander_defs_cache.get(key)
        if cached is None:
            cached = {uid for uid, ud in game.unit_defs.items() if ud.is_commander}
            self._commander_defs_cache[key] = cached
        return cached

    def _build_features_for_def(self, game: GameMeta, def_id: int) -> Optional[np.ndarray]:
        key = game.game_dir
        table = self._build_features_cache.get(key)
        if table is None:
            table = {
                uid: compute_build_features(ud)
                for uid, ud in game.unit_defs.items()
            }
            self._build_features_cache[key] = table
        return table.get(int(def_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample_index = self.samples[idx]
        game = sample_index.game
        raw = read_sample(sample_index)

        map_data = self._map_data(game)
        units = _priority_sort_units(raw["units"], self.max_units, self._commander_defs(game))
        n_units = len(units)
        vocab_table, static_table, max_def_id = self._game_table(game)

        if n_units:
            raw_def_ids = units["unit_def_id"].astype(np.int64)
            safe_def_ids = np.clip(raw_def_ids, 0, max_def_id)
            unit_def_ids = vocab_table[safe_def_ids].astype(np.int64)
        else:
            unit_def_ids = np.zeros(0, dtype=np.int64)
        unit_features = build_unit_features(units, game, static_table, map_data)
        unit_order_ids = build_order_ids(units, game, self.command_to_id, self.ignore_command_ids)
        map_features, map_mask = self._map_tokens(game)
        global_features = build_global_features(raw["resources"], game)

        k = self.max_commands
        command_classes = np.zeros(k, dtype=np.int64)  # 0 = NOOP
        target_xy = np.zeros((k, 2), dtype=np.float32)
        target_xy_valid = np.zeros(k, dtype=bool)
        target_unit_index = np.zeros(k, dtype=np.int64)
        target_unit_valid = np.zeros(k, dtype=bool)
        target_build_features = np.zeros((k, BUILD_FEATURE_DIM), dtype=np.float32)
        target_build_valid = np.zeros(k, dtype=bool)

        unit_id_to_idx = {int(u["unit_id"]): i for i, u in enumerate(units)}
        map_w = max(game.map_width, 1.0)
        map_h = max(game.map_height, 1.0)

        slot = 0
        for cmd_pos, command in enumerate(raw["commands"]):
            if slot >= k:
                break
            token = sample_index.command_tokens[cmd_pos] if cmd_pos < len(sample_index.command_tokens) else NOOP_TOKEN
            if not token:
                continue  # ignored command (e.g. automated FIGHT spam)
            command_classes[slot] = self.command_to_id.get(token, 0)

            cmd_id = int(command["cmd_id"])
            if cmd_id < 0:
                build_feat = self._build_features_for_def(game, -cmd_id)
                if build_feat is not None:
                    target_build_features[slot] = build_feat
                    target_build_valid[slot] = True

            target_unit_id = int(command["target_unit_id"])
            if target_unit_id >= 0 and target_unit_id in unit_id_to_idx:
                target_unit_index[slot] = unit_id_to_idx[target_unit_id]
                target_unit_valid[slot] = True

            if target_unit_id < 0 and int(command["num_params"]) >= 3:
                tx, _ty, tz = command["target_pos"]
                target_xy[slot, 0] = _clamp(tx / map_w, 0.0, 1.0)
                target_xy[slot, 1] = _clamp(tz / map_h, 0.0, 1.0)
                target_xy_valid[slot] = True
            slot += 1

        result = {
            "unit_def_ids": torch.from_numpy(unit_def_ids),
            "unit_features": torch.from_numpy(unit_features),
            "unit_order_ids": torch.from_numpy(unit_order_ids),
            "map_features": torch.from_numpy(map_features),
            "map_mask": torch.from_numpy(map_mask),
            "global_features": torch.from_numpy(global_features),
            "command_classes": torch.from_numpy(command_classes),
            "target_xy": torch.from_numpy(target_xy),
            "target_xy_valid": torch.from_numpy(target_xy_valid),
            "target_unit_index": torch.from_numpy(target_unit_index),
            "target_unit_valid": torch.from_numpy(target_unit_valid),
            "target_build_features": torch.from_numpy(target_build_features),
            "target_build_valid": torch.from_numpy(target_build_valid),
        }

        if self.history_steps > 0:
            H = self.history_steps
            hist_ids = np.zeros((H, self.max_units), dtype=np.int64)
            hist_feats = np.zeros((H, self.max_units, UNIT_FEATURE_DIM), dtype=np.float32)
            hist_orders = np.zeros((H, self.max_units, UNIT_ORDER_SLOTS), dtype=np.int64)
            hist_mask = np.zeros((H, self.max_units), dtype=bool)
            hist_glob = np.zeros((H, GLOBAL_FEATURE_DIM), dtype=np.float32)
            hist_actions = np.zeros(H, dtype=np.int64)
            hist_xy = np.zeros((H, 2), dtype=np.float32)
            hist_valid = np.zeros(H, dtype=bool)

            lookup = self._sequence_lookup.get(sample_index.path, {})
            command_seqs = self._command_sequences.get(sample_index.path, [])
            cmd_pos = bisect.bisect_left(command_seqs, sample_index.seq_index) - 1
            prev_command_seqs = command_seqs[max(0, cmd_pos - H + 1):cmd_pos + 1] if cmd_pos >= 0 else []
            first_slot = H - len(prev_command_seqs)

            for i, prev_seq in enumerate(prev_command_seqs):
                slot = first_slot + i
                prev_idx = lookup.get(prev_seq)
                if prev_idx is None:
                    continue
                prev_raw = read_sample(prev_idx)
                prev_game = prev_idx.game
                prev_map_data = self._map_data(prev_game)
                prev_units = _priority_sort_units(prev_raw["units"], self.max_units, self._commander_defs(prev_game))
                prev_n = len(prev_units)
                if prev_n > 0:
                    prev_vocab, prev_static, prev_max_def = self._game_table(prev_game)
                    prev_def_ids = prev_units["unit_def_id"].astype(np.int64)
                    prev_safe = np.clip(prev_def_ids, 0, prev_max_def)
                    hist_ids[slot, :prev_n] = prev_vocab[prev_safe]
                    hist_feats[slot, :prev_n] = build_unit_features(prev_units, prev_game, prev_static, prev_map_data)
                    hist_orders[slot, :prev_n] = build_order_ids(prev_units, prev_game, self.command_to_id, self.ignore_command_ids)
                    hist_mask[slot, :prev_n] = True
                hist_glob[slot] = build_global_features(prev_raw["resources"], prev_game)
                first_cmd_pos = next(
                    (i for i, token in enumerate(prev_idx.command_tokens) if token),
                    None,
                )
                if first_cmd_pos is not None:
                    token = prev_idx.command_tokens[first_cmd_pos]
                    hist_actions[slot] = self.command_to_id.get(token, 0)
                    if first_cmd_pos < len(prev_raw["commands"]):
                        cmd = prev_raw["commands"][first_cmd_pos]
                        if int(cmd["target_unit_id"]) < 0 and int(cmd["num_params"]) >= 3:
                            tx, _ty, tz = cmd["target_pos"]
                            pw = max(prev_game.map_width, 1.0)
                            ph = max(prev_game.map_height, 1.0)
                            hist_xy[slot, 0] = _clamp(tx / pw, 0.0, 1.0)
                            hist_xy[slot, 1] = _clamp(tz / ph, 0.0, 1.0)
                hist_valid[slot] = True

            result.update({
                "history_unit_def_ids": torch.from_numpy(hist_ids),
                "history_unit_features": torch.from_numpy(hist_feats),
                "history_unit_order_ids": torch.from_numpy(hist_orders),
                "history_unit_mask": torch.from_numpy(hist_mask),
                "history_global_features": torch.from_numpy(hist_glob),
                "history_action_classes": torch.from_numpy(hist_actions),
                "history_action_xy": torch.from_numpy(hist_xy),
                "history_valid": torch.from_numpy(hist_valid),
            })

        return result


def collate_samples(batch: List[dict]) -> dict:
    batch_size = len(batch)
    max_units = max(int(item["unit_def_ids"].shape[0]) for item in batch)
    max_units = max(max_units, 1)

    unit_def_ids = torch.zeros((batch_size, max_units), dtype=torch.long)
    unit_features = torch.zeros((batch_size, max_units, UNIT_FEATURE_DIM), dtype=torch.float32)
    unit_order_ids = torch.zeros((batch_size, max_units, UNIT_ORDER_SLOTS), dtype=torch.long)
    unit_mask = torch.zeros((batch_size, max_units), dtype=torch.bool)

    for i, item in enumerate(batch):
        n = int(item["unit_def_ids"].shape[0])
        if n == 0:
            continue
        unit_def_ids[i, :n] = item["unit_def_ids"]
        unit_features[i, :n] = item["unit_features"]
        unit_order_ids[i, :n] = item["unit_order_ids"]
        unit_mask[i, :n] = True

    def stack(key: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.stack([item[key].to(dtype) for item in batch], dim=0)

    result = {
        "unit_def_ids": unit_def_ids,
        "unit_features": unit_features,
        "unit_mask": unit_mask,
        "unit_order_ids": unit_order_ids,
        "map_features": stack("map_features", torch.float32),
        "map_mask": stack("map_mask", torch.bool),
        "global_features": stack("global_features", torch.float32),
        "command_classes": stack("command_classes", torch.long),
        "target_xy": stack("target_xy", torch.float32),
        "target_xy_valid": stack("target_xy_valid", torch.bool),
        "target_unit_index": stack("target_unit_index", torch.long),
        "target_unit_valid": stack("target_unit_valid", torch.bool),
        "target_build_features": stack("target_build_features", torch.float32),
        "target_build_valid": stack("target_build_valid", torch.bool),
    }

    if "history_unit_def_ids" in batch[0]:
        result.update({
            "history_unit_def_ids": stack("history_unit_def_ids", torch.long),
            "history_unit_features": stack("history_unit_features", torch.float32),
            "history_unit_order_ids": stack("history_unit_order_ids", torch.long),
            "history_unit_mask": stack("history_unit_mask", torch.bool),
            "history_global_features": stack("history_global_features", torch.float32),
            "history_action_classes": stack("history_action_classes", torch.long),
            "history_action_xy": stack("history_action_xy", torch.float32),
            "history_valid": stack("history_valid", torch.bool),
        })
    return result


def split_samples(samples: Sequence[SampleIndex], val_fraction: float, seed: int) -> Tuple[List[SampleIndex], List[SampleIndex]]:
    if not samples:
        return [], []
    if val_fraction <= 0.0:
        return list(samples), []
    if val_fraction >= 1.0:
        raise ValueError("--val-fraction must be < 1")

    rng = random.Random(seed)

    def group_key(s: SampleIndex):
        return (str(s.game.game_dir), s.player.num)

    groups: Dict[Tuple[str, int], List[SampleIndex]] = {}
    for s in samples:
        groups.setdefault(group_key(s), []).append(s)

    # Prefer splitting by game so the validation set measures generalization to
    # unseen replays/players. Fall back to player, then sample-level.
    by_game: Dict[str, List[SampleIndex]] = {}
    for s in samples:
        by_game.setdefault(str(s.game.game_dir), []).append(s)

    target_val = max(1, int(round(len(samples) * val_fraction)))
    val: List[SampleIndex] = []
    train: List[SampleIndex] = []

    if len(by_game) > 1 and val_fraction <= 0.5:
        # Hold out complete games when that stays close to the requested
        # fraction (e.g. many replays); otherwise fall through to sample split.
        units = list(by_game.values())
        rng.shuffle(units)
        for group in units:
            if len(val) < target_val and len(train) + len(group) > 0:
                val.extend(group)
            else:
                train.extend(group)
        # Avoid a 50/50 split when there are only two games.
        if len(val) > target_val * 1.75 and len(by_game) <= 3:
            val.clear()
            train.clear()
    if not val or not train:
        val.clear()
        train.clear()
        shuffled = list(samples)
        rng.shuffle(shuffled)
        val = shuffled[:target_val]
        train = shuffled[target_val:]

    if not val and len(samples) > 1:
        val.append(train.pop())
    if not train:
        train, val = val[:-1], val[-1:]
    return train, val


def sample_has_commands(sample: SampleIndex) -> bool:
    return any(bool(token) for token in sample.command_tokens)


def limit_noop_samples(
    samples: Sequence[SampleIndex],
    max_noop_fraction: float,
    seed: int,
) -> Tuple[List[SampleIndex], int, int, int]:
    """Cap no-command samples while keeping every command-bearing sample.

    ``max_noop_fraction`` is the maximum share of the resulting training set
    that may contain no commands (0..1; 1 disables the limit).  Returns
    (kept_samples, command_samples, kept_noop, total_noop).
    """
    command_samples = [s for s in samples if sample_has_commands(s)]
    noop_samples = [s for s in samples if not sample_has_commands(s)]
    total_noop = len(noop_samples)
    if not noop_samples or not command_samples or max_noop_fraction >= 1.0:
        return list(samples), len(command_samples), total_noop, total_noop

    fraction = max(0.0, float(max_noop_fraction))
    max_noop = int(math.floor(len(command_samples) * fraction / max(1e-9, 1.0 - fraction)))
    max_noop = max(0, max_noop)
    if total_noop <= max_noop:
        return list(samples), len(command_samples), total_noop, total_noop

    rng = random.Random(seed)
    kept_noop_indices = list(range(total_noop))
    rng.shuffle(kept_noop_indices)
    keep_ids = {id(noop_samples[i]) for i in kept_noop_indices[:max_noop]}
    kept = [
        s for s in samples
        if sample_has_commands(s) or id(s) in keep_ids
    ]
    return kept, len(command_samples), len(keep_ids), total_noop


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def compute_losses(outputs: dict, batch: dict, args, command_weights: Optional[torch.Tensor] = None):
    cmd_logits = outputs["command_logits"]                  # [B, K, C]
    target_classes = batch["command_classes"]               # [B, K]
    bsz, slots, classes = cmd_logits.shape
    cmd_loss = F.cross_entropy(
        cmd_logits.reshape(-1, classes),
        target_classes.reshape(-1),
        weight=command_weights,
    )

    xy_pred = outputs["target_xy"]                          # [B, K, 2]
    xy_valid = batch["target_xy_valid"]
    xy_loss = xy_pred.sum() * 0.0
    if xy_valid.any():
        xy_loss = F.smooth_l1_loss(xy_pred[xy_valid], batch["target_xy"][xy_valid])

    unit_logits = outputs["target_unit_logits"]             # [B, K, N]
    unit_valid = batch["target_unit_valid"]
    unit_loss = unit_logits.sum() * 0.0
    if unit_valid.any():
        flat_logits = unit_logits[unit_valid]
        flat_targets = batch["target_unit_index"][unit_valid]
        unit_loss = F.cross_entropy(flat_logits, flat_targets)

    build_pred = outputs.get("build_features")
    build_valid = batch["target_build_valid"]
    build_loss = cmd_loss.sum() * 0.0
    if build_pred is not None and build_valid.any():
        build_loss = F.smooth_l1_loss(build_pred[build_valid], batch["target_build_features"][build_valid])

    total = (
        cmd_loss
        + args.xy_loss_weight * xy_loss
        + args.unit_loss_weight * unit_loss
        + getattr(args, "build_loss_weight", 10.0) * build_loss
    )
    return total, cmd_loss, xy_loss, unit_loss, build_loss


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds >= 3600:
        return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"
    return f"{seconds // 60}:{seconds % 60:02d}"


class BatchProgress:
    """ANSI-colored per-batch progress bar on TTYs; plain lines when redirected."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    MAGENTA = "\033[35m"
    BLUE = "\033[34m"

    def __init__(self, total: int, desc: str, width: int = 24, stream=None):
        self.total = max(0, int(total))
        self.desc = desc
        self.width = width
        self.stream = stream if stream is not None else sys.stdout
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.use_color = self.is_tty and not os.environ.get("NO_COLOR")
        self.start = time.time()
        self.last_line = ""

    def _paint(self, text: str, color: str, bold: bool = False) -> str:
        if not self.use_color:
            return text
        prefix = (self.BOLD if bold else "") + color
        return f"{prefix}{text}{self.RESET}"

    def update(self, batch: int, loss: float) -> None:
        elapsed = max(1e-6, time.time() - self.start)
        rate = batch / elapsed
        fraction = (batch / self.total) if self.total else 1.0
        fraction = max(0.0, min(1.0, fraction))
        filled = int(round(self.width * fraction))
        remaining = max(0, self.total - batch)
        eta = (remaining / rate) if rate > 0 else 0.0
        pct = f"{fraction * 100:5.1f}%"
        if self.use_color:
            fill_color = self.GREEN if fraction >= 0.99 else (self.BLUE if fraction >= 0.5 else self.CYAN)
            bar = (
                self._paint("█" * filled, fill_color)
                + self._paint("░" * (self.width - filled), self.DIM + self.BLUE)
            )
            desc = self._paint(self.desc, self.CYAN, bold=True)
            counts = self._paint(f"{batch}/{self.total}", self.YELLOW)
            pct_text = self._paint(pct, self.GREEN if fraction >= 0.99 else self.CYAN)
            loss_text = self._paint(f"loss={loss:.4f}", self.MAGENTA)
            rate_text = self._paint(f"{rate:5.1f} batch/s", self.BLUE)
            eta_text = self._paint(f"eta {_format_seconds(eta)}", self.DIM + self.CYAN)
            plain_line = (
                f"[aitrain] {self.desc} [{'#' * filled}{'-' * (self.width - filled)}] "
                f"{batch}/{self.total} {pct} loss={loss:.4f} {rate:5.1f} batch/s eta {_format_seconds(eta)}"
            )
            colored_line = (
                f"[aitrain] {desc} [{bar}] {counts} {pct_text} "
                f"{loss_text} {rate_text} {eta_text}"
            )
            self.last_line = plain_line
            display = colored_line
        else:
            plain_line = (
                f"[aitrain] {self.desc} [{'#' * filled}{'-' * (self.width - filled)}] "
                f"{batch}/{self.total} {pct} loss={loss:.4f} {rate:5.1f} batch/s eta {_format_seconds(eta)}"
            )
            self.last_line = plain_line
            display = plain_line
        if self.is_tty:
            self.stream.write("\r\033[K" + display)
        else:
            self.stream.write(display + "\n")
        self.stream.flush()

    def close(self) -> None:
        if self.is_tty:
            self.stream.write("\n")
            self.stream.flush()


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


def resolve_ignored_command_ids(games: Sequence[GameMeta], specs: Sequence[str]) -> set:
    name_to_id: Dict[str, int] = {}
    for game in games:
        for cmd_id, name in game.command_names.items():
            name_to_id.setdefault(name.strip().lower(), cmd_id)
    for cmd_id, name in STANDARD_COMMAND_NAMES.items():
        name_to_id.setdefault(name.strip().lower(), cmd_id)
    ignored: set = set()
    for spec in specs:
        raw = str(spec).strip()
        if not raw:
            continue
        value = raw[4:] if raw.lower().startswith("cmd:") else raw
        try:
            ignored.add(int(value))
            continue
        except ValueError:
            pass
        cmd_id = name_to_id.get(raw.lower())
        if cmd_id is None:
            print(f"[aitrain] warning: unknown --ignore-commands value ignored: {raw}")
        else:
            ignored.add(cmd_id)
    return ignored


def command_display_name(token: str, games: Sequence[GameMeta]) -> str:
    if token in (NOOP_TOKEN, BUILD_TOKEN, MORPH_TOKEN):
        return token
    if not token.startswith("cmd:"):
        return token
    try:
        cmd_id = int(token[4:])
    except ValueError:
        return token
    name = ""
    for game in games:
        candidate = game.command_names.get(cmd_id, "")
        if candidate:
            name = candidate
            break
    if not name:
        name = STANDARD_COMMAND_NAMES.get(cmd_id, "")
    if name and name != token:
        return f"{name} ({token})"
    return token


def print_command_table(
    samples: Sequence[SampleIndex],
    command_vocab: Sequence[str],
    max_commands: int,
    games: Sequence[GameMeta] = (),
) -> None:
    """Print the number of training command samples per command type."""
    counts: Counter = Counter()
    for sample in samples:
        seen_in_sample = 0
        for token in sample.command_tokens:
            if not token:
                continue
            if seen_in_sample >= max_commands:
                break
            counts[token] += 1
            seen_in_sample += 1

    total_slots = len(samples) * max_commands
    noop_count = max(0, total_slots - sum(counts.values()))
    rows = [
        (token, counts.get(token, 0))
        for token in command_vocab
        if token != NOOP_TOKEN
    ]
    for token, count in counts.items():
        if token != NOOP_TOKEN and token not in command_vocab:
            rows.append((token, count))
    rows.append((NOOP_TOKEN, noop_count))
    rows.sort(key=lambda item: (-item[1], item[0]))
    rows = [(command_display_name(token, games), count) for token, count in rows]

    cmd_width = max([len("Command type"), len("Total")] + [len(token) for token, _ in rows])
    count_width = max([len("Samples"), len(str(total_slots))] + [len(str(count)) for _, count in rows])
    share_width = len("Share")
    border = f"+-{'-' * cmd_width}-+-{'-' * count_width}-+-{'-' * share_width}-+"
    denom = max(1, total_slots)

    print(f"[aitrain] command type samples (max_commands={max_commands}, total slots={total_slots}):")
    print(border)
    print(f"| {'Command type':<{cmd_width}} | {'Samples':>{count_width}} | {'Share':>{share_width}} |")
    print(border)
    for token, count in rows:
        share = f"{100.0 * count / denom:.2f}%"
        print(f"| {token:<{cmd_width}} | {count:>{count_width}} | {share:>{share_width}} |")
    print(border)
    print(f"| {'Total':<{cmd_width}} | {total_slots:>{count_width}} | {'100.00%':>{share_width}} |")
    print(border)


def run_epoch(model, loader, optimizer, device, args, command_weights, train: bool, amp_dtype=None, scaler=None, desc: str = ""):
    model.train(train)
    total_loss = 0.0
    total_batches = 0
    progress_total = min(len(loader), args.max_batches) if args.max_batches else len(loader)
    progress = BatchProgress(progress_total, desc or ("train" if train else "val"))

    slot_total = 0
    slot_correct = 0
    command_slot_total = 0
    command_slot_correct = 0
    noop_correct = 0
    noop_total = 0
    command_total = 0
    command_predicted = 0
    command_true_positive = 0

    xy_abs_error = 0.0
    xy_count = 0
    unit_correct = 0
    unit_total = 0
    build_abs_error = 0.0
    build_count = 0

    for batch_index, batch in enumerate(loader):
        if args.max_batches and batch_index >= args.max_batches:
            break

        batch = move_batch(batch, device)
        with torch.set_grad_enabled(train):
            history_keys = (
                "history_unit_def_ids",
                "history_unit_features",
                "history_unit_order_ids",
                "history_unit_mask",
                "history_global_features",
                "history_action_classes",
                "history_action_xy",
                "history_valid",
            )
            history_kwargs = {key: batch[key] for key in history_keys if key in batch}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(
                    batch["unit_def_ids"],
                    batch["unit_features"],
                    batch["unit_mask"],
                    batch["global_features"],
                    unit_order_ids=batch["unit_order_ids"],
                    map_features=batch["map_features"],
                    map_mask=batch["map_mask"],
                    **history_kwargs,
                )
                loss, cmd_loss, xy_loss, unit_loss, build_loss = compute_losses(outputs, batch, args, command_weights)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

        total_loss += float(loss.detach())
        total_batches += 1
        progress.update(total_batches, total_loss / total_batches)

        with torch.no_grad():
            pred_classes = outputs["command_logits"].argmax(dim=-1)
            target_classes = batch["command_classes"]

            slot_total += target_classes.numel()
            slot_correct += int((pred_classes == target_classes).sum())
            noop_mask = target_classes == 0
            noop_total += int(noop_mask.sum())
            noop_correct += int(((pred_classes == 0) & noop_mask).sum())
            command_mask = ~noop_mask
            command_total += int(command_mask.sum())
            command_slot_total += int(command_mask.sum())
            command_slot_correct += int(((pred_classes == target_classes) & command_mask).sum())

            pred_command = pred_classes != 0
            command_predicted += int(pred_command.sum())
            command_true_positive += int((pred_command & command_mask).sum())

            xy_valid = batch["target_xy_valid"]
            if xy_valid.any():
                xy_abs_error += float((outputs["target_xy"][xy_valid] - batch["target_xy"][xy_valid]).abs().sum())
                xy_count += int(xy_valid.sum()) * 2

            unit_valid = batch["target_unit_valid"]
            if unit_valid.any():
                unit_pred = outputs["target_unit_logits"][unit_valid].argmax(dim=-1)
                unit_correct += int((unit_pred == batch["target_unit_index"][unit_valid]).sum())
                unit_total += int(unit_valid.sum())

            build_valid = batch["target_build_valid"]
            build_pred = outputs.get("build_features")
            if build_pred is not None and build_valid.any():
                build_abs_error += float((build_pred[build_valid] - batch["target_build_features"][build_valid]).abs().sum())
                build_count += int(build_valid.sum()) * BUILD_FEATURE_DIM

    progress.close()
    metrics = {
        "loss": total_loss / max(1, total_batches),
        "cmd_acc": slot_correct / max(1, slot_total),
        "noop_acc": noop_correct / max(1, noop_total),
        "cmd_type_acc": command_slot_correct / max(1, command_slot_total),
        "command_precision": command_true_positive / max(1, command_predicted),
        "command_recall": command_true_positive / max(1, command_total),
        "xy_mae": xy_abs_error / max(1, xy_count),
        "unit_acc": unit_correct / max(1, unit_total),
        "build_mae": build_abs_error / max(1, build_count),
    }
    return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="Directories produced by --ai-extract-out")
    parser.add_argument(
        "--include-losing-players",
        action="store_true",
        help="Also train on losing players present in all-players extracted datasets",
    )
    parser.add_argument(
        "--ignore-commands",
        nargs="*",
        default=["cmd:16"],
        metavar="CMD",
        help="Command ids, cmd:<id> tokens or names to drop from training "
             "(default: cmd:16 / Fight for automated LuaUI spam; pass no values to disable)",
    )
    parser.add_argument("--out", default="checkpoints/aitrain", help="Checkpoint output directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--max-noop-fraction",
        type=float,
        default=0.5,
        help="Maximum fraction of training samples allowed to be no-command samples "
             "(0..1, 1 = keep all; default: 0.5). Command samples are always kept.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-units", type=int, default=256)
    parser.add_argument("--max-commands", type=int, default=4)
    parser.add_argument("--history", type=int, default=4,
                        help="Number of previous decision states/commands fed as history (0 = stateless; default: 4)")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--decoder-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--xy-loss-weight", type=float, default=10.0)
    parser.add_argument("--unit-loss-weight", type=float, default=1.0)
    parser.add_argument("--build-loss-weight", type=float, default=10.0,
                        help="SmoothL1 loss weight for predicted build characteristics (default: 10.0)")
    parser.add_argument("--noop-weight", type=float, default=1.0,
                        help="Cross-entropy loss weight for the NOOP class (default 1.0)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes (default: 4)")
    parser.add_argument("--prefetch-factor", type=int, default=4, help="Batches prefetched per worker")
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto",
                        help="Automatic mixed precision on CUDA (default: auto bf16)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda")
    parser.add_argument("--max-batches", type=int, default=0, help="Debug: limit batches per epoch (0 = all)")
    parser.add_argument("--export-onnx", default="", help="After training, export best checkpoint to this ONNX file/directory")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from checkpoint path, or omit value for auto (last.pt, then best.pt in --out). Default: auto.",
    )
    parser.add_argument("--no-resume", action="store_true", help="Start from scratch even if --out has a checkpoint")
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=10,
        help="Keep the last N epoch checkpoints (in addition to last.pt and best.pt; default: 10)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    amp_dtype = None
    if device.type == "cuda" and args.amp != "none":
        if args.amp in ("auto", "bf16") and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif args.amp in ("auto", "fp16"):
            amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16)) if device.type == "cuda" else None
    print(f"[aitrain] device={device} amp={amp_dtype} batch_size={args.batch_size} workers={args.workers}")

    preview_games = discover_games(args.data)
    ignore_command_ids = resolve_ignored_command_ids(preview_games, args.ignore_commands)
    if ignore_command_ids:
        names = []
        for cid in sorted(ignore_command_ids):
            labels = {g.command_names.get(cid) for g in preview_games if g.command_names.get(cid)}
            labels.add(STANDARD_COMMAND_NAMES.get(cid, ""))
            name = next((label for label in labels if label), "")
            names.append(f"{cid} ({name})" if name else str(cid))
        print(f"[aitrain] ignoring command ids: {', '.join(names)}")
    samples, unit_vocab, command_vocab, games = build_index(
        args.data,
        include_losing=args.include_losing_players,
        ignore_command_ids=ignore_command_ids,
    )
    partial_count = sum(1 for s in samples if s.partial)
    print(f"[aitrain] found {len(games)} game(s), {len(samples)} sample(s), "
          f"{len(unit_vocab)} unit type token(s), {len(command_vocab)} command token(s)")
    if partial_count:
        print(f"[aitrain] warning: recovered {partial_count} partial sample(s) from truncated bin file(s)")

    # Canonical game-specific unit-definition dictionary (for Tech Annihilation
    # this is the Techa unit id table).  The command vocabulary stores build
    # commands by unit *name* ("build:armlab") so it stays stable even when
    # unit-def ids differ between replays/games; at inference time map
    # "build:<name>" back to the game's unit-def id through this dictionary.
    unit_dictionary: Dict[str, int] = {}
    unit_id_conflicts: List[str] = []
    for game in games:
        for def_id, ud in game.unit_defs.items():
            if ud.name in unit_dictionary and unit_dictionary[ud.name] != def_id:
                unit_id_conflicts.append(
                    f"{ud.name}: game {game.name} has id {def_id}, "
                    f"earlier games have id {unit_dictionary[ud.name]}"
                )
                continue
            unit_dictionary[ud.name] = def_id
    if unit_id_conflicts:
        print(f"[aitrain] warning: {len(unit_id_conflicts)} unit-def id conflict(s) across games; "
              f"keeping first seen mapping (see checkpoint unit_dictionary)")
        for line in unit_id_conflicts[:10]:
            print(f"[aitrain]   {line}")

    # State unit token -> Techa unit-def id map (for a Tech Annihilation model).
    # Index 0 is padding and index 1 is the learned unknown/unhandled token.
    unit_token_to_unit_id = [0, -1] + [
        unit_dictionary.get(name, -1)
        for name, _idx in sorted(unit_vocab.items(), key=lambda item: item[1])
        if _idx >= 2
    ]

    # Canonical build-characteristic vector per unit def name, used by the AI
    # to match a predicted build intent to the closest buildable unit.
    unit_build_features: Dict[str, List[float]] = {}
    unit_commander: Dict[str, int] = {}
    for game in games:
        for ud in game.unit_defs.values():
            if ud.name not in unit_build_features:
                unit_build_features[ud.name] = compute_build_features(ud).tolist()
                unit_commander[ud.name] = 1 if ud.is_commander else 0

    # Static 8-feature vector per unit def name (same formula as training input).
    unit_static: Dict[str, List[float]] = {}
    for game in games:
        for ud in game.unit_defs.values():
            if ud.name in unit_static:
                continue
            unit_static[ud.name] = [
                _safe_log(ud.health),
                _safe_log(ud.metal_cost),
                _safe_log(ud.energy_cost),
                _safe_log(ud.build_power),
                _safe_log(ud.attack_power),
                _safe_log(ud.attack_range),
                1.0 if ud.builder else 0.0,
                1.0 if ud.can_attack else 0.0,
            ]
    for game in games:
        selected_players = [
            p for p in game.players
            if p.won or args.include_losing_players
        ]
        players = ", ".join(f"{p.num}:{p.name}(team {p.team})" for p in selected_players)
        label = "players" if args.include_losing_players else "winning players"
        print(f"[aitrain]   game {game.name}: {label} = {players or 'none'}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resumable training: auto-load last.pt (falling back to best.pt if no
    # last.pt exists) from --out unless --no-resume is given or an explicit
    # --resume PATH is set.
    resume_ckpt = None
    resume_path: Optional[Path] = None
    if not args.no_resume:
        if args.resume not in (None, "auto"):
            resume_path = Path(args.resume).expanduser()
        else:
            for candidate in (out_dir / "last.pt", out_dir / "best.pt"):
                if candidate.is_file():
                    resume_path = candidate
                    break
        if resume_path is not None:
            if not resume_path.is_file():
                raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
            resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            ckpt_unit_vocab = resume_ckpt.get("unit_vocab")
            ckpt_command_vocab = resume_ckpt.get("command_vocab")
            if ckpt_unit_vocab is not None and ckpt_unit_vocab != unit_vocab:
                raise RuntimeError(
                    "resume checkpoint unit vocabulary differs from current dataset; "
                    "use --no-resume or the original data"
                )
            if ckpt_command_vocab is not None and list(ckpt_command_vocab) != list(command_vocab):
                raise RuntimeError(
                    "resume checkpoint command vocabulary differs from current dataset; "
                    "use --no-resume or the original data"
                )
            ckpt_config = resume_ckpt.get("model_config", {})
            if "max_commands" in ckpt_config:
                args.max_commands = int(ckpt_config["max_commands"])
            # Older checkpoints predate history and default to stateless (0).
            args.history = int(ckpt_config.get("history_steps", 0))
            print(
                f"[aitrain] resuming from {resume_path} "
                f"(checkpoint epoch={resume_ckpt.get('epoch', 0)})"
            )

    print_command_table(samples, command_vocab, args.max_commands, games)

    train_indices, val_indices = split_samples(samples, args.val_fraction, args.seed)
    print(f"[aitrain] split: train={len(train_indices)} val={len(val_indices)}")
    if args.max_noop_fraction < 0.0:
        raise ValueError("--max-noop-fraction must be >= 0")
    train_indices, command_count, kept_noop, total_noop = limit_noop_samples(
        train_indices, args.max_noop_fraction, args.seed + 1,
    )
    if kept_noop != total_noop:
        print(
            f"[aitrain] no-command sample limit: kept {kept_noop}/{total_noop} "
            f"(command samples={command_count}, train={len(train_indices)}, "
            f"max_noop_fraction={args.max_noop_fraction:.2f})"
        )

    train_dataset = ReplayCommandDataset(
        train_indices, unit_vocab, command_vocab, args.max_units, args.max_commands,
        history_steps=args.history, all_samples=samples,
        ignore_command_ids=ignore_command_ids,
    )
    val_dataset = ReplayCommandDataset(
        val_indices, unit_vocab, command_vocab, args.max_units, args.max_commands,
        history_steps=args.history, all_samples=samples,
        ignore_command_ids=ignore_command_ids,
    )

    def make_loader(dataset, shuffle: bool):
        kwargs = dict(
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=max(0, args.workers),
            collate_fn=collate_samples,
            pin_memory=(device.type == "cuda"),
        )
        if args.workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = max(2, args.prefetch_factor)
        return DataLoader(dataset, **kwargs)

    train_loader = make_loader(train_dataset, True)
    val_loader = make_loader(val_dataset, False)

    # Command-class weights: NOOP gets an explicit, tunable weight.
    command_weights = torch.ones(len(command_vocab), dtype=torch.float32, device=device)
    command_weights[0] = args.noop_weight

    if resume_ckpt is not None:
        config = ModelConfig.from_dict(resume_ckpt["model_config"])
        if config.unit_vocab_size != len(unit_vocab) + 1 or config.command_vocab_size != len(command_vocab):
            raise RuntimeError(
                "resume checkpoint model config does not match current unit/command vocabularies; "
                "use --no-resume or the original dataset"
            )
        if (
            config.unit_feature_dim != UNIT_FEATURE_DIM
            or config.global_feature_dim != GLOBAL_FEATURE_DIM
            or getattr(config, "unit_order_slots", 0) != UNIT_ORDER_SLOTS
            or getattr(config, "map_feature_dim", 0) != MAP_FEATURE_DIM
            or getattr(config, "map_grid_size", 0) != MAP_GRID_SIZE
            or getattr(config, "build_feature_dim", 0) != BUILD_FEATURE_DIM
        ):
            raise RuntimeError(
                "resume checkpoint feature dimensions do not match this training script; "
                "use --no-resume with re-extracted v2 data"
            )
        print(
            f"[aitrain] using checkpoint architecture: d_model={config.d_model} "
            f"layers={config.num_encoder_layers}/{config.num_decoder_layers} "
            f"max_commands={config.max_commands}"
        )
    else:
        config = ModelConfig(
            unit_vocab_size=len(unit_vocab) + 1,
            command_vocab_size=len(command_vocab),
            unit_feature_dim=UNIT_FEATURE_DIM,
            global_feature_dim=GLOBAL_FEATURE_DIM,
            max_commands=args.max_commands,
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=args.encoder_layers,
            num_decoder_layers=args.decoder_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            history_steps=args.history,
            unit_order_slots=UNIT_ORDER_SLOTS,
            map_feature_dim=MAP_FEATURE_DIM,
            map_grid_size=MAP_GRID_SIZE,
            build_feature_dim=BUILD_FEATURE_DIM,
        )
    model = CommandTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    start_epoch = 1
    best_val = float("inf")
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        if "best_val" in resume_ckpt:
            best_val = float(resume_ckpt["best_val"])
        elif "val_metrics" in resume_ckpt and "loss" in resume_ckpt["val_metrics"]:
            best_val = float(resume_ckpt["val_metrics"]["loss"])
        if "optimizer_state" in resume_ckpt:
            try:
                optimizer.load_state_dict(resume_ckpt["optimizer_state"])
            except Exception as exc:
                print(f"[aitrain] warning: could not restore optimizer state ({exc}); using fresh optimizer")
        else:
            print("[aitrain] checkpoint has no optimizer state (older checkpoint); using fresh optimizer")
        if "scheduler_state" in resume_ckpt:
            try:
                scheduler.load_state_dict(resume_ckpt["scheduler_state"])
            except Exception as exc:
                print(f"[aitrain] warning: could not restore scheduler state ({exc}); using fresh scheduler")
        # Checkpoints may have been created with a different --epochs horizon
        # (e.g. an old 100-epoch run resumed with --epochs 10000). Always use
        # the current target horizon so the cosine LR reaches its schedule at
        # the requested final epoch instead of oscillating on the old T_max.
        scheduler.T_max = max(1, args.epochs)
        scheduler.last_epoch = max(0, start_epoch - 1)
        base_lr = scheduler.base_lrs[0] if scheduler.base_lrs else args.lr
        progress_frac = min(max(scheduler.last_epoch, 0), scheduler.T_max) / max(1, scheduler.T_max)
        resumed_lr = scheduler.eta_min + (base_lr - scheduler.eta_min) * (1.0 + math.cos(math.pi * progress_frac)) / 2.0
        for group in optimizer.param_groups:
            group["lr"] = resumed_lr
        scheduler._last_lr = [resumed_lr for _ in optimizer.param_groups]
        print(
            f"[aitrain] resumed epoch={start_epoch - 1} best_val={best_val:.4f} "
            f"lr={resumed_lr:.6g} (T_max={scheduler.T_max}) "
            f"-> training epochs {start_epoch}..{args.epochs}"
        )

    start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_label = f"epoch {epoch:03d}/{args.epochs}"
        train_metrics = run_epoch(
            model, train_loader, optimizer, device, args, command_weights,
            train=True, amp_dtype=amp_dtype, scaler=scaler,
            desc=f"{epoch_label} train",
        )
        val_metrics = run_epoch(
            model, val_loader, optimizer, device, args, command_weights,
            train=False, amp_dtype=amp_dtype, scaler=scaler,
            desc=f"{epoch_label} val",
        ) if len(val_dataset) else {}
        scheduler.step()

        elapsed = time.time() - start_time
        print(
            f"[aitrain] epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_noop_acc={train_metrics['noop_acc']:.3f} "
            f"train_cmd_type_acc={train_metrics['cmd_type_acc']:.3f} "
            + (
                f"val_loss={val_metrics.get('loss', float('nan')):.4f} "
                f"val_cmd_acc={val_metrics.get('cmd_acc', float('nan')):.3f} "
                f"val_noop_acc={val_metrics.get('noop_acc', float('nan')):.3f} "
                f"val_cmd_type_acc={val_metrics.get('cmd_type_acc', float('nan')):.3f} "
                f"val_cmd_P={val_metrics.get('command_precision', float('nan')):.3f} "
                f"val_cmd_R={val_metrics.get('command_recall', float('nan')):.3f} "
                f"val_xy_mae={val_metrics.get('xy_mae', float('nan')):.4f} "
                f"val_build_mae={val_metrics.get('build_mae', float('nan')):.4f} "
                if val_metrics else "val_loss=n/a "
            )
            + f"time={elapsed:.1f}s"
        )

        is_best = bool(val_metrics) and val_metrics["loss"] < best_val
        if is_best:
            best_val = val_metrics["loss"]

        checkpoint = {
            "format": "aitrain-checkpoint-v1",
            "epoch": epoch,
            "model_config": config.to_dict(),
            "unit_vocab": unit_vocab,
            "command_vocab": list(command_vocab),
            "unit_dictionary": unit_dictionary,
            "unit_static": unit_static,
            "state_unit_token_to_unit_id": unit_token_to_unit_id,
            "unit_build_features": unit_build_features,
            "unit_commander": unit_commander,
            "build_feature_dim": BUILD_FEATURE_DIM,
            "unknown_unit_token": UNK_UNIT_TOKEN,
            "unknown_unit_index": UNK_UNIT_INDEX,
            "build_command_unit_ids": {
                token: unit_dictionary[token[len("build:"):]]
                for token in command_vocab
                if token.startswith("build:") and token[len("build:"):] in unit_dictionary
            },
            "unit_id_commands": {
                f"build:{name}": -def_id for name, def_id in unit_dictionary.items()
            },
            "unit_id_conflicts": unit_id_conflicts,
            "coordinate_normalization": "positions and command targets are x/map_width, z/map_height in [0,1]",
            "args": vars(args),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val": best_val,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        torch.save(checkpoint, out_dir / "last.pt")

        if args.keep_checkpoints > 0:
            epoch_path = out_dir / f"epoch_{epoch:04d}.pt"
            torch.save(checkpoint, epoch_path)
            epoch_ckpts = sorted(
                out_dir.glob("epoch_*.pt"),
                key=lambda p: int(p.stem.split("_", 1)[1]),
            )
            for old_ckpt in epoch_ckpts[:-args.keep_checkpoints]:
                if old_ckpt == epoch_path:
                    continue
                try:
                    old_ckpt.unlink()
                except OSError:
                    pass

        if is_best:
            torch.save(checkpoint, out_dir / "best.pt")
            print(f"[aitrain] saved new best checkpoint to {out_dir / 'best.pt'} (val_loss={best_val:.4f})")

    print(f"[aitrain] done in {time.time() - start_time:.1f}s; checkpoints in {out_dir}")

    if args.export_onnx:
        from export_onnx import export_checkpoint

        source_ckpt = out_dir / "best.pt" if (out_dir / "best.pt").is_file() else out_dir / "last.pt"
        export_checkpoint(source_ckpt, args.export_onnx, verify=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
