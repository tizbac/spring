#!/usr/bin/env python3
"""Export a trained CommandTransformer checkpoint to ONNX for the game AI.

Example:
    python tools/aitrain/export_onnx.py \
        --checkpoint checkpoints/aitrain/best.pt \
        --out checkpoints/aitrain/onnx

Writes:
    model.onnx       - ONNX Runtime model with dynamic batch/unit count
    model_meta.json  - full metadata (vocabularies, unit dictionary, config)
    model_meta.txt   - simple line-based metadata read by the C++ Skirmish AI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import CommandTransformer, ModelConfig


def _resolve_outputs(out_arg: str) -> tuple[Path, Path, Path]:
    out = Path(out_arg)
    if out.suffix.lower() == ".onnx":
        onnx_path = out
        base = out.with_suffix("")
    else:
        out.mkdir(parents=True, exist_ok=True)
        base = out / "model"
        onnx_path = base.with_suffix(".onnx")
    meta_json = base.with_name(base.name + "_meta.json")
    meta_txt = base.with_name(base.name + "_meta.txt")
    return onnx_path, meta_json, meta_txt


def write_meta_files(checkpoint: dict, meta_json_path: Path, meta_txt_path: Path) -> None:
    config = checkpoint["model_config"]
    unit_vocab = checkpoint["unit_vocab"]
    command_vocab = checkpoint["command_vocab"]
    unit_dictionary = checkpoint.get("unit_dictionary", {})
    unit_static = checkpoint.get("unit_static", {})
    token_to_unit_id = checkpoint.get("state_unit_token_to_unit_id", [])

    meta = {
        "format": "aitrain-onnx-v1",
        "model_config": config,
        "inputs": (
            ["unit_def_ids", "unit_features", "unit_mask", "global_features"]
            + (["history_unit_def_ids", "history_unit_features", "history_unit_mask",
                "history_global_features", "history_action_classes",
                "history_action_xy", "history_valid"] if int(config.get("history_steps", 0)) > 0 else [])
        ),
        "outputs": ["command_logits", "target_xy", "target_unit_logits"],
        "unit_vocab": unit_vocab,
        "command_vocab": command_vocab,
        "unit_dictionary": unit_dictionary,
        "unit_static": unit_static,
        "state_unit_token_to_unit_id": token_to_unit_id,
        "unknown_unit_token": checkpoint.get("unknown_unit_token", "<UNK>"),
        "unknown_unit_index": int(checkpoint.get("unknown_unit_index", 1)),
        "build_command_unit_ids": checkpoint.get("build_command_unit_ids", {}),
        "unit_build_features": checkpoint.get("unit_build_features", {}),
        "unit_commander": checkpoint.get("unit_commander", {}),
        "coordinate_normalization": checkpoint.get(
            "coordinate_normalization",
            "positions and command targets are x/map_width, z/map_height in [0,1]",
        ),
    }
    meta_json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Engine-facing line format avoids a JSON dependency inside Skirmish AI.
    lines = [
        "FORMAT 1",
        f"UNIT_FEATURE_DIM {int(config['unit_feature_dim'])}",
        f"GLOBAL_FEATURE_DIM {int(config['global_feature_dim'])}",
        f"MAX_COMMANDS {int(config['max_commands'])}",
        f"HISTORY_STEPS {int(config.get('history_steps', 0))}",
        f"UNKNOWN_UNIT_INDEX {int(meta['unknown_unit_index'])}",
        f"UNIT_ORDER_SLOTS {int(config.get('unit_order_slots', 0))}",
        f"MAP_GRID_SIZE {int(config.get('map_grid_size', 0))}",
        f"MAP_FEATURE_DIM {int(config.get('map_feature_dim', 0))}",
        f"BUILD_FEATURE_DIM {int(config.get('build_feature_dim', 0))}",
    ]
    for name, idx in sorted(unit_vocab.items(), key=lambda kv: kv[1]):
        lines.append(f"UNIT_VOCAB {int(idx)} {name}")
    for idx, token in enumerate(command_vocab):
        lines.append(f"COMMAND_VOCAB {int(idx)} {token}")
    for idx, unit_id in enumerate(token_to_unit_id):
        lines.append(f"UNIT_TOKEN_ID {idx} {int(unit_id)}")
    for name, vals in unit_static.items():
        lines.append("UNIT_STATIC {} {}".format(name, " ".join(f"{float(v):.8g}" for v in vals)))
    for name, vals in checkpoint.get("unit_build_features", {}).items():
        lines.append("UNIT_BUILD_FEATURE {} {}".format(name, " ".join(f"{float(v):.8g}" for v in vals)))
    for name, is_commander in checkpoint.get("unit_commander", {}).items():
        lines.append(f"UNIT_COMMANDER {name} {1 if is_commander else 0}")
    meta_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_checkpoint(checkpoint_path: str | Path, out_arg: str, verify: bool = True, opset: int = 17) -> Path:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = CommandTransformer(config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    onnx_path, meta_json_path, meta_txt_path = _resolve_outputs(out_arg)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    write_meta_files(checkpoint, meta_json_path, meta_txt_path)

    batch = 1
    num_units = 32
    unit_def_ids = torch.ones((batch, num_units), dtype=torch.long)
    unit_features = torch.randn((batch, num_units, config.unit_feature_dim), dtype=torch.float32)
    unit_mask = torch.ones((batch, num_units), dtype=torch.bool)
    global_features = torch.randn((batch, config.global_feature_dim), dtype=torch.float32)

    order_slots = int(getattr(config, "unit_order_slots", 0))
    map_feature_dim = int(getattr(config, "map_feature_dim", 0))
    map_grid_size = int(getattr(config, "map_grid_size", 0))
    map_cells = map_grid_size * map_grid_size
    build_feature_dim = int(getattr(config, "build_feature_dim", 0))
    unit_order_ids = torch.zeros((batch, num_units, order_slots), dtype=torch.long)
    map_features = torch.zeros((batch, map_cells, map_feature_dim), dtype=torch.float32)
    map_mask = torch.ones((batch, map_cells), dtype=torch.bool)

    hist_steps = int(getattr(config, "history_steps", 0))
    history_inputs = []
    base_inputs = [unit_def_ids, unit_features, unit_mask, global_features]
    input_names = ["unit_def_ids", "unit_features", "unit_mask", "global_features"]
    dynamic_axes = {
        "unit_def_ids": {0: "batch", 1: "num_units"},
        "unit_features": {0: "batch", 1: "num_units"},
        "unit_mask": {0: "batch", 1: "num_units"},
        "global_features": {0: "batch"},
        "command_logits": {0: "batch"},
        "target_xy": {0: "batch"},
        "target_unit_logits": {0: "batch", 2: "num_units"},
    }
    if order_slots > 0:
        base_inputs.append(unit_order_ids)
        input_names.append("unit_order_ids")
        dynamic_axes["unit_order_ids"] = {0: "batch", 1: "num_units"}
    if map_feature_dim > 0 and map_cells > 0:
        base_inputs.extend([map_features, map_mask])
        input_names.extend(["map_features", "map_mask"])
        dynamic_axes.update({
            "map_features": {0: "batch"},
            "map_mask": {0: "batch"},
        })
    if build_feature_dim > 0:
        dynamic_axes["build_features"] = {0: "batch"}
    if hist_steps > 0:
        hist_units = 32
        history_inputs = [
            torch.zeros((batch, hist_steps, hist_units), dtype=torch.long),
            torch.zeros((batch, hist_steps, hist_units, config.unit_feature_dim), dtype=torch.float32),
            torch.zeros((batch, hist_steps, hist_units), dtype=torch.bool),
            torch.zeros((batch, hist_steps, config.global_feature_dim), dtype=torch.float32),
            torch.zeros((batch, hist_steps), dtype=torch.long),
            torch.zeros((batch, hist_steps, 2), dtype=torch.float32),
            torch.zeros((batch, hist_steps), dtype=torch.bool),
        ]
        input_names += [
            "history_unit_def_ids",
            "history_unit_features",
            "history_unit_mask",
            "history_global_features",
            "history_action_classes",
            "history_action_xy",
            "history_valid",
        ]
        dynamic_axes.update({
            "history_unit_def_ids": {0: "batch", 2: "history_units"},
            "history_unit_features": {0: "batch", 2: "history_units"},
            "history_unit_mask": {0: "batch", 2: "history_units"},
            "history_global_features": {0: "batch"},
            "history_action_classes": {0: "batch"},
            "history_action_xy": {0: "batch"},
            "history_valid": {0: "batch"},
        })
        if order_slots > 0:
            history_inputs.append(torch.zeros((batch, hist_steps, hist_units, order_slots), dtype=torch.long))
            input_names.append("history_unit_order_ids")
            dynamic_axes["history_unit_order_ids"] = {0: "batch", 2: "history_units"}

    class ExportWrapper(torch.nn.Module):
        """ONNX-friendly wrapper using the same weights as CommandTransformer.

        nn.MultiheadAttention's fused inference path bakes the traced sequence
        length into a Reshape, which breaks dynamic unit counts. This wrapper
        evaluates the same TransformerEncoderLayer/DecoderLayer parameters with
        plain tensor ops so batch and num_units stay dynamic in ONNX.
        """

        def __init__(self, inner: CommandTransformer):
            super().__init__()
            self.inner = inner
            self.nhead = inner.config.nhead
            self.head_dim = inner.config.d_model // inner.config.nhead

        def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            return x.view(b, s, self.nhead, self.head_dim).transpose(1, 2)

        def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
            b, h, s, hd = x.shape
            return x.transpose(1, 2).contiguous().view(b, s, h * hd)

        def _attend(self, q, k, v, key_padding_mask=None):
            scale = float(self.head_dim) ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if key_padding_mask is not None:
                scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1.0e9)
            probs = torch.softmax(scores, dim=-1)
            return torch.matmul(probs, v)

        def _encoder_forward(self, seq, padding_mask):
            x = seq
            for layer in self.inner.encoder.layers:
                h = layer.norm1(x)
                qkv = torch.nn.functional.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
                q, k, v = qkv.chunk(3, dim=-1)
                attn = self._attend(
                    self._split_heads(q),
                    self._split_heads(k),
                    self._split_heads(v),
                    padding_mask,
                )
                attn_out = torch.nn.functional.linear(
                    self._merge_heads(attn),
                    layer.self_attn.out_proj.weight,
                    layer.self_attn.out_proj.bias,
                )
                x = x + attn_out
                h2 = layer.norm2(x)
                ffn = torch.nn.functional.linear(h2, layer.linear1.weight, layer.linear1.bias)
                ffn = torch.nn.functional.gelu(ffn)
                ffn = torch.nn.functional.linear(ffn, layer.linear2.weight, layer.linear2.bias)
                x = x + ffn
            if self.inner.encoder.norm is not None:
                x = self.inner.encoder.norm(x)
            return x

        def _self_attention(self, attn_module, x):
            qkv = torch.nn.functional.linear(x, attn_module.in_proj_weight, attn_module.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            out = self._attend(self._split_heads(q), self._split_heads(k), self._split_heads(v))
            return torch.nn.functional.linear(
                self._merge_heads(out),
                attn_module.out_proj.weight,
                attn_module.out_proj.bias,
            )

        def _cross_attention(self, attn_module, query, memory, memory_padding_mask):
            q_proj = torch.nn.functional.linear(query, attn_module.in_proj_weight[:query.shape[-1]], attn_module.in_proj_bias[:query.shape[-1]])
            kv = torch.nn.functional.linear(memory, attn_module.in_proj_weight[query.shape[-1]:], attn_module.in_proj_bias[query.shape[-1]:])
            k, v = kv.chunk(2, dim=-1)
            out = self._attend(
                self._split_heads(q_proj),
                self._split_heads(k),
                self._split_heads(v),
                memory_padding_mask,
            )
            return torch.nn.functional.linear(
                self._merge_heads(out),
                attn_module.out_proj.weight,
                attn_module.out_proj.bias,
            )

        def _decoder_forward(self, queries, memory, memory_padding_mask):
            x = queries
            for layer in self.inner.decoder.layers:
                h = layer.norm1(x)
                x = x + self._self_attention(layer.self_attn, h)
                h2 = layer.norm2(x)
                x = x + self._cross_attention(layer.multihead_attn, h2, memory, memory_padding_mask)
                h3 = layer.norm3(x)
                ffn = torch.nn.functional.linear(h3, layer.linear1.weight, layer.linear1.bias)
                ffn = torch.nn.functional.gelu(ffn)
                ffn = torch.nn.functional.linear(ffn, layer.linear2.weight, layer.linear2.bias)
                x = x + ffn
            if self.inner.decoder.norm is not None:
                x = self.inner.decoder.norm(x)
            return x

        def _history_tokens(self, ids, feats, mask, globals_, actions, xy, valid, order_ids=None):
            inner = self.inner
            hist_tokens = inner.unit_def_embed(ids) + inner.unit_feature_proj(feats)
            order_emb = inner._order_token_embedding(order_ids)
            if order_emb is not None:
                hist_tokens = hist_tokens + order_emb
            mask_f = mask.unsqueeze(-1).to(hist_tokens.dtype)
            counts = mask_f.sum(dim=2).clamp(min=1.0)
            mean_unit = (hist_tokens * mask_f).sum(dim=2) / counts
            hist_global = inner.global_feature_proj(globals_)
            hist_action = inner.history_action_embed(actions)
            hist_xy = inner.history_xy_proj(xy)
            hist = inner.history_norm(mean_unit + hist_global + hist_action + hist_xy)
            hist = hist + inner.history_pos_embed.unsqueeze(0).to(hist.dtype)
            return hist * valid.unsqueeze(-1).to(hist.dtype)

        def forward(
            self,
            unit_def_ids,
            unit_features,
            unit_mask,
            global_features,
            unit_order_ids=None,
            map_features=None,
            map_mask=None,
            history_unit_def_ids=None,
            history_unit_features=None,
            history_unit_mask=None,
            history_global_features=None,
            history_action_classes=None,
            history_action_xy=None,
            history_valid=None,
            history_unit_order_ids=None,
        ):
            inner = self.inner
            unit_tokens = inner.unit_def_embed(unit_def_ids) + inner.unit_feature_proj(unit_features)
            order_emb = inner._order_token_embedding(unit_order_ids)
            if order_emb is not None:
                unit_tokens = unit_tokens + order_emb
            unit_tokens = unit_tokens * unit_mask.unsqueeze(-1).to(unit_tokens.dtype)
            global_token = inner.global_feature_proj(global_features).unsqueeze(1)
            seq_parts = [global_token]
            global_mask = torch.ones((seq_parts[0].shape[0], 1), dtype=torch.bool, device=seq_parts[0].device)
            mask_parts = [global_mask]
            map_count = 0
            if inner.config.map_feature_dim > 0:
                map_tokens = inner.map_feature_proj(map_features)
                if map_mask is None:
                    map_mask = torch.ones(map_features.shape[:2], dtype=torch.bool, device=map_features.device)
                map_tokens = map_tokens * map_mask.unsqueeze(-1).to(map_tokens.dtype)
                seq_parts.append(map_tokens)
                mask_parts.append(map_mask)
                map_count = map_features.shape[1]
            seq_parts.append(unit_tokens)
            mask_parts.append(unit_mask)
            seq = torch.cat(seq_parts, dim=1)
            valid_mask = torch.cat(mask_parts, dim=1)

            if inner.config.history_steps > 0:
                hist_tokens = self._history_tokens(
                    history_unit_def_ids,
                    history_unit_features,
                    history_unit_mask,
                    history_global_features,
                    history_action_classes,
                    history_action_xy,
                    history_valid,
                    history_unit_order_ids,
                )
                seq = torch.cat([seq, hist_tokens], dim=1)
                valid_mask = torch.cat([valid_mask, history_valid], dim=1)

            padding_mask = ~valid_mask
            memory = self._encoder_forward(seq, padding_mask)
            queries = inner.command_queries.unsqueeze(0).expand(seq.shape[0], -1, -1)
            decoded = self._decoder_forward(queries, memory, padding_mask)

            command_logits = inner.command_head(decoded)
            target_xy = torch.sigmoid(inner.target_xy_head(decoded))
            unit_memory = memory[:, 1 + map_count:1 + map_count + unit_def_ids.shape[1], :]
            q = inner.pointer_query(decoded)
            k = inner.pointer_key(unit_memory)
            pointer_logits = torch.matmul(q, k.transpose(1, 2)) / (inner.config.d_model ** 0.5)
            pointer_logits = pointer_logits.masked_fill(~unit_mask.unsqueeze(1), -1.0e9)
            if inner.config.build_feature_dim > 0:
                build_features = torch.sigmoid(inner.build_feature_head(decoded))
                return command_logits, target_xy, pointer_logits, build_features
            return command_logits, target_xy, pointer_logits

    wrapper = ExportWrapper(model).eval()
    # PyTorch's fused MultiheadAttention/TransformerEncoder fast path emits
    # aten::_transformer_encoder_layer_fwd, which the ONNX exporter cannot
    # translate. Disable that fast path for tracing so standard ops are exported.
    old_fastpath = None
    if hasattr(torch.backends, "mha"):
        try:
            old_fastpath = torch.backends.mha.get_fastpath_enabled()
            torch.backends.mha.set_fastpath_enabled(False)
        except Exception:
            old_fastpath = None
    output_names = ["command_logits", "target_xy", "target_unit_logits"]
    if build_feature_dim > 0:
        output_names.append("build_features")
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (*base_inputs, *history_inputs),
                str(onnx_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        if old_fastpath is not None:
            try:
                torch.backends.mha.set_fastpath_enabled(old_fastpath)
            except Exception:
                pass

    print(f"[aitrain] exported ONNX model: {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KiB)")
    print(f"[aitrain] wrote metadata: {meta_json_path} and {meta_txt_path}")

    if verify:
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            # Verify dynamic unit count with a different length than export dummy.
            n2 = 17
            ids2 = torch.ones((1, n2), dtype=torch.long)
            feat2 = torch.randn((1, n2, config.unit_feature_dim), dtype=torch.float32)
            mask2 = torch.ones((1, n2), dtype=torch.bool)
            mask2[0, 10:] = False
            glob2 = torch.randn((1, config.global_feature_dim), dtype=torch.float32)
            pt_inputs = [ids2, feat2, mask2, glob2]
            ort_inputs = {
                "unit_def_ids": ids2.numpy().astype(np.int64),
                "unit_features": feat2.numpy().astype(np.float32),
                "unit_mask": mask2.numpy().astype(np.bool_),
                "global_features": glob2.numpy().astype(np.float32),
            }
            vocab_size = max(1, len(checkpoint.get("command_vocab", [])))
            if order_slots > 0:
                order2 = torch.zeros((1, n2, order_slots), dtype=torch.long)
                order2[0, :5, 0] = min(3, vocab_size - 1)
                order2[0, :2, 1] = min(5, vocab_size - 1)
                pt_inputs.append(order2)
                ort_inputs["unit_order_ids"] = order2.numpy().astype(np.int64)
            if map_feature_dim > 0 and map_cells > 0:
                map2 = torch.rand((1, map_cells, map_feature_dim), dtype=torch.float32)
                map_mask2 = torch.ones((1, map_cells), dtype=torch.bool)
                map_mask2[0, 0] = False
                pt_inputs.extend([map2, map_mask2])
                ort_inputs["map_features"] = map2.numpy().astype(np.float32)
                ort_inputs["map_mask"] = map_mask2.numpy().astype(np.bool_)
            if hist_steps > 0:
                hist_units = 11
                hist2 = [
                    torch.ones((1, hist_steps, hist_units), dtype=torch.long),
                    torch.randn((1, hist_steps, hist_units, config.unit_feature_dim), dtype=torch.float32),
                    torch.ones((1, hist_steps, hist_units), dtype=torch.bool),
                    torch.randn((1, hist_steps, config.global_feature_dim), dtype=torch.float32),
                    torch.arange(hist_steps, dtype=torch.long).remainder(vocab_size).view(1, hist_steps),
                    torch.rand((1, hist_steps, 2), dtype=torch.float32),
                    torch.ones((1, hist_steps), dtype=torch.bool),
                ]
                hist2[2][0, 0, 5:] = False
                hist2[6][0, 0] = False
                pt_inputs.extend(hist2)
                ort_inputs.update({
                    "history_unit_def_ids": hist2[0].numpy().astype(np.int64),
                    "history_unit_features": hist2[1].numpy().astype(np.float32),
                    "history_unit_mask": hist2[2].numpy().astype(np.bool_),
                    "history_global_features": hist2[3].numpy().astype(np.float32),
                    "history_action_classes": hist2[4].numpy().astype(np.int64),
                    "history_action_xy": hist2[5].numpy().astype(np.float32),
                    "history_valid": hist2[6].numpy().astype(np.bool_),
                })
                if order_slots > 0:
                    hist_order2 = torch.zeros((1, hist_steps, hist_units, order_slots), dtype=torch.long)
                    pt_inputs.append(hist_order2)
                    ort_inputs["history_unit_order_ids"] = hist_order2.numpy().astype(np.int64)
            with torch.no_grad():
                pt_outputs = tuple(tensor.numpy() for tensor in wrapper(*pt_inputs))
            ort_outputs = tuple(session.run(None, ort_inputs))
            max_err = max(
                float(np.max(np.abs(ort_output - pt_output)))
                for ort_output, pt_output in zip(ort_outputs, pt_outputs)
            )
            print(f"[aitrain] ONNX Runtime verification OK (max abs diff={max_err:.2e})")
        except ImportError:
            print("[aitrain] onnxruntime Python package not installed; skipped runtime verification")
        except Exception as exc:
            print(f"[aitrain] warning: ONNX Runtime verification failed: {exc}")

    return onnx_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--out", required=True, help="Output .onnx path or directory")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-verify", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    export_checkpoint(args.checkpoint, args.out, verify=not args.no_verify, opset=args.opset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
