#!/usr/bin/env python3
"""Train a transformer command predictor from extracted Recoil replay data.

Example:
    python tools/aitrain/extract_replays.py --out dataset replay1.sdfz replay2.sdfz
    python tools/aitrain/train.py --data dataset --out checkpoints/aitrain
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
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
    FLAG_IS_BUILDER,
    FLAG_SELECTED,
    NOOP_TOKEN,
    PAD_UNIT_INDEX,
    UNK_UNIT_INDEX,
    UNK_UNIT_TOKEN,
    GameMeta,
    SampleIndex,
    build_index,
    read_sample,
)
from model import CommandTransformer, ModelConfig


UNIT_FEATURE_DIM = 31
GLOBAL_FEATURE_DIM = 8


def _safe_log(value: float) -> float:
    return math.copysign(math.log1p(abs(float(value))), float(value)) / 10.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _priority_sort_units(units: np.ndarray, max_units: int) -> np.ndarray:
    if len(units) <= max_units:
        return units
    selected = (units["flags"] & FLAG_SELECTED) != 0
    relation = units["relation"]
    # Keep selected units, then own/allied units, then enemies/neutrals.
    key = np.where(selected, 0, np.where(relation == 0, 1, np.where(relation == 1, 2, 3)))
    order = np.argsort(key, kind="stable")[:max_units]
    return units[order]


def build_unit_features(units: np.ndarray, game: GameMeta) -> np.ndarray:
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

    # Static unit-definition attributes, looked up from meta.json.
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
    ):
        self.samples = list(samples)
        self.unit_vocab = unit_vocab
        self.command_vocab = list(command_vocab)
        self.command_to_id = {token: i for i, token in enumerate(self.command_vocab)}
        self.max_units = max_units
        self.max_commands = max_commands

        self._def_map_cache: Dict[Path, Dict[int, int]] = {}

    def _def_map(self, game: GameMeta) -> Dict[int, int]:
        cached = self._def_map_cache.get(game.game_dir)
        if cached is None:
            cached = {
                def_id: self.unit_vocab.get(ud.name, UNK_UNIT_INDEX)
                for def_id, ud in game.unit_defs.items()
            }
            self._def_map_cache[game.game_dir] = cached
        return cached

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample_index = self.samples[idx]
        game = sample_index.game
        raw = read_sample(sample_index)

        units = _priority_sort_units(raw["units"], self.max_units)
        n_units = len(units)
        def_map = self._def_map(game)

        unit_def_ids = np.full(n_units, UNK_UNIT_INDEX, dtype=np.int64)
        for i, unit in enumerate(units):
            unit_def_ids[i] = def_map.get(int(unit["unit_def_id"]), UNK_UNIT_INDEX)

        unit_features = build_unit_features(units, game)
        global_features = build_global_features(raw["resources"], game)

        k = self.max_commands
        command_classes = np.zeros(k, dtype=np.int64)  # 0 = NOOP
        target_xy = np.zeros((k, 2), dtype=np.float32)
        target_xy_valid = np.zeros(k, dtype=bool)
        target_unit_index = np.zeros(k, dtype=np.int64)
        target_unit_valid = np.zeros(k, dtype=bool)

        unit_id_to_idx = {int(u["unit_id"]): i for i, u in enumerate(units)}
        map_w = max(game.map_width, 1.0)
        map_h = max(game.map_height, 1.0)

        for slot, command in enumerate(raw["commands"][:k]):
            token = sample_index.command_tokens[slot] if slot < len(sample_index.command_tokens) else NOOP_TOKEN
            command_classes[slot] = self.command_to_id.get(token, 0)

            target_unit_id = int(command["target_unit_id"])
            if target_unit_id >= 0 and target_unit_id in unit_id_to_idx:
                target_unit_index[slot] = unit_id_to_idx[target_unit_id]
                target_unit_valid[slot] = True

            if target_unit_id < 0 and int(command["num_params"]) >= 3:
                tx, _ty, tz = command["target_pos"]
                target_xy[slot, 0] = _clamp(tx / map_w, 0.0, 1.0)
                target_xy[slot, 1] = _clamp(tz / map_h, 0.0, 1.0)
                target_xy_valid[slot] = True

        return {
            "unit_def_ids": torch.from_numpy(unit_def_ids),
            "unit_features": torch.from_numpy(unit_features),
            "global_features": torch.from_numpy(global_features),
            "command_classes": torch.from_numpy(command_classes),
            "target_xy": torch.from_numpy(target_xy),
            "target_xy_valid": torch.from_numpy(target_xy_valid),
            "target_unit_index": torch.from_numpy(target_unit_index),
            "target_unit_valid": torch.from_numpy(target_unit_valid),
        }


def collate_samples(batch: List[dict]) -> dict:
    batch_size = len(batch)
    max_units = max(int(item["unit_def_ids"].shape[0]) for item in batch)
    max_units = max(max_units, 1)

    unit_def_ids = torch.zeros((batch_size, max_units), dtype=torch.long)
    unit_features = torch.zeros((batch_size, max_units, UNIT_FEATURE_DIM), dtype=torch.float32)
    unit_mask = torch.zeros((batch_size, max_units), dtype=torch.bool)

    for i, item in enumerate(batch):
        n = int(item["unit_def_ids"].shape[0])
        if n == 0:
            continue
        unit_def_ids[i, :n] = item["unit_def_ids"]
        unit_features[i, :n] = item["unit_features"]
        unit_mask[i, :n] = True

    def stack(key: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.stack([item[key].to(dtype) for item in batch], dim=0)

    return {
        "unit_def_ids": unit_def_ids,
        "unit_features": unit_features,
        "unit_mask": unit_mask,
        "global_features": stack("global_features", torch.float32),
        "command_classes": stack("command_classes", torch.long),
        "target_xy": stack("target_xy", torch.float32),
        "target_xy_valid": stack("target_xy_valid", torch.bool),
        "target_unit_index": stack("target_unit_index", torch.long),
        "target_unit_valid": stack("target_unit_valid", torch.bool),
    }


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

    total = cmd_loss + args.xy_loss_weight * xy_loss + args.unit_loss_weight * unit_loss
    return total, cmd_loss, xy_loss, unit_loss


def run_epoch(model, loader, optimizer, device, args, command_weights, train: bool):
    model.train(train)
    total_loss = 0.0
    total_batches = 0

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

    for batch_index, batch in enumerate(loader):
        if args.max_batches and batch_index >= args.max_batches:
            break

        batch = move_batch(batch, device)
        with torch.set_grad_enabled(train):
            outputs = model(
                batch["unit_def_ids"],
                batch["unit_features"],
                batch["unit_mask"],
                batch["global_features"],
            )
            loss, cmd_loss, xy_loss, unit_loss = compute_losses(outputs, batch, args, command_weights)

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        total_loss += float(loss.detach())
        total_batches += 1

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

    metrics = {
        "loss": total_loss / max(1, total_batches),
        "cmd_acc": slot_correct / max(1, slot_total),
        "noop_acc": noop_correct / max(1, noop_total),
        "cmd_type_acc": command_slot_correct / max(1, command_slot_total),
        "command_precision": command_true_positive / max(1, command_predicted),
        "command_recall": command_true_positive / max(1, command_total),
        "xy_mae": xy_abs_error / max(1, xy_count),
        "unit_acc": unit_correct / max(1, unit_total),
    }
    return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="Directories produced by --ai-extract-out")
    parser.add_argument("--out", default="checkpoints/aitrain", help="Checkpoint output directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-units", type=int, default=256)
    parser.add_argument("--max-commands", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--decoder-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--xy-loss-weight", type=float, default=10.0)
    parser.add_argument("--unit-loss-weight", type=float, default=1.0)
    parser.add_argument("--noop-weight", type=float, default=1.0,
                        help="Cross-entropy loss weight for the NOOP class (default 1.0)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda")
    parser.add_argument("--max-batches", type=int, default=0, help="Debug: limit batches per epoch (0 = all)")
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
    print(f"[aitrain] device={device}")

    samples, unit_vocab, command_vocab, games = build_index(args.data)
    print(f"[aitrain] found {len(games)} game(s), {len(samples)} sample(s), "
          f"{len(unit_vocab)} unit type token(s), {len(command_vocab)} command token(s)")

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
    for game in games:
        players = ", ".join(f"{p.num}:{p.name}(team {p.team})" for p in game.players if p.won)
        print(f"[aitrain]   game {game.name}: winning players = {players or 'none'}")

    train_indices, val_indices = split_samples(samples, args.val_fraction, args.seed)
    print(f"[aitrain] split: train={len(train_indices)} val={len(val_indices)}")

    train_dataset = ReplayCommandDataset(train_indices, unit_vocab, command_vocab, args.max_units, args.max_commands)
    val_dataset = ReplayCommandDataset(val_indices, unit_vocab, command_vocab, args.max_units, args.max_commands)

    def make_loader(dataset, shuffle: bool):
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            collate_fn=collate_samples,
            pin_memory=(device.type == "cuda"),
        )

    train_loader = make_loader(train_dataset, True)
    val_loader = make_loader(val_dataset, False)

    # Command-class weights: NOOP gets an explicit, tunable weight.
    command_weights = torch.ones(len(command_vocab), dtype=torch.float32, device=device)
    command_weights[0] = args.noop_weight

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
    )
    model = CommandTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, args, command_weights, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, args, command_weights, train=False) if len(val_dataset) else {}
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
                if val_metrics else "val_loss=n/a "
            )
            + f"time={elapsed:.1f}s"
        )

        checkpoint = {
            "format": "aitrain-checkpoint-v1",
            "epoch": epoch,
            "model_config": config.to_dict(),
            "unit_vocab": unit_vocab,
            "command_vocab": list(command_vocab),
            "unit_dictionary": unit_dictionary,
            "state_unit_token_to_unit_id": unit_token_to_unit_id,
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
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        torch.save(checkpoint, out_dir / "last.pt")

        if val_metrics and val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(checkpoint, out_dir / "best.pt")
            print(f"[aitrain] saved new best checkpoint to {out_dir / 'best.pt'} (val_loss={best_val:.4f})")

    print(f"[aitrain] done in {time.time() - start_time:.1f}s; checkpoints in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
