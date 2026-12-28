"""Transformer policy for predicting replay game commands from a game state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    unit_vocab_size: int
    command_vocab_size: int
    unit_feature_dim: int
    global_feature_dim: int
    max_commands: int = 4
    d_model: int = 128
    nhead: int = 4
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.1
    history_steps: int = 0
    unit_order_slots: int = 0
    map_feature_dim: int = 0
    map_grid_size: int = 0
    build_feature_dim: int = 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)


class CommandTransformer(nn.Module):
    """Entity transformer over visible units and resource tokens.

    The encoder consumes one global token plus one token per visible unit.
    A small set of learned command-slot queries cross-attends the encoder and
    emits, for each slot, a command-class distribution (with class 0 = NOOP),
    a normalized target position, and a pointer distribution over units for
    unit-targeted orders.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        d = config.d_model
        self.unit_def_embed = nn.Embedding(config.unit_vocab_size, d, padding_idx=0)
        self.unit_feature_proj = nn.Sequential(
            nn.Linear(config.unit_feature_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.global_feature_proj = nn.Sequential(
            nn.Linear(config.global_feature_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        if config.unit_order_slots > 0:
            self.order_embed = nn.Embedding(config.command_vocab_size, d, padding_idx=0)
            self.order_slot_embed = nn.Parameter(torch.randn(config.unit_order_slots, d) * 0.02)
        if config.map_feature_dim > 0:
            self.map_feature_proj = nn.Sequential(
                nn.Linear(config.map_feature_dim, d),
                nn.GELU(),
                nn.Linear(d, d),
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_encoder_layers,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.num_decoder_layers,
            norm=nn.LayerNorm(d),
        )

        self.command_queries = nn.Parameter(torch.randn(config.max_commands, d) * 0.02)
        self.command_head = nn.Linear(d, config.command_vocab_size)
        self.target_xy_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )
        self.pointer_query = nn.Linear(d, d)
        self.pointer_key = nn.Linear(d, d)
        if config.build_feature_dim > 0:
            self.build_feature_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, config.build_feature_dim),
            )

        if config.history_steps > 0:
            self.history_action_embed = nn.Embedding(config.command_vocab_size, d)
            self.history_xy_proj = nn.Linear(2, d)
            self.history_norm = nn.LayerNorm(d)
            self.history_pos_embed = nn.Parameter(torch.randn(config.history_steps, d) * 0.02)

    def _order_token_embedding(self, order_ids: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.config.unit_order_slots <= 0 or order_ids is None:
            return None
        valid = (order_ids != 0).unsqueeze(-1).to(self.order_embed.weight.dtype)
        emb = self.order_embed(order_ids) * valid
        slot = self.order_slot_embed.view(1, 1, self.config.unit_order_slots, self.config.d_model) * valid
        return (emb + slot).sum(dim=-2)

    def _history_tokens(
        self,
        history_unit_def_ids: torch.Tensor,      # [B, H, Nh]
        history_unit_features: torch.Tensor,     # [B, H, Nh, F_u]
        history_unit_mask: torch.Tensor,         # [B, H, Nh]
        history_global_features: torch.Tensor,   # [B, H, F_g]
        history_action_classes: torch.Tensor,    # [B, H]
        history_action_xy: torch.Tensor,         # [B, H, 2]
        history_valid: torch.Tensor,             # [B, H]
        history_unit_order_ids: Optional[torch.Tensor] = None,  # [B, H, Nh, K]
    ) -> torch.Tensor:
        # Pool the unit tokens of each past state with the same unit encoder
        # embeddings used for the current state, then combine with the past
        # global resource token, the past command token and its target xy.
        hist_tokens = self.unit_def_embed(history_unit_def_ids) + self.unit_feature_proj(history_unit_features)
        order_emb = self._order_token_embedding(history_unit_order_ids)
        if order_emb is not None:
            hist_tokens = hist_tokens + order_emb
        mask_f = history_unit_mask.unsqueeze(-1).to(hist_tokens.dtype)
        counts = mask_f.sum(dim=2).clamp(min=1.0)
        mean_unit = (hist_tokens * mask_f).sum(dim=2) / counts
        hist_global = self.global_feature_proj(history_global_features)
        hist_action = self.history_action_embed(history_action_classes)
        hist_xy = self.history_xy_proj(history_action_xy)
        hist = self.history_norm(mean_unit + hist_global + hist_action + hist_xy)
        hist = hist + self.history_pos_embed.unsqueeze(0).to(hist.dtype)
        return hist * history_valid.unsqueeze(-1).to(hist.dtype)

    def forward(
        self,
        unit_def_ids: torch.Tensor,        # [B, N]
        unit_features: torch.Tensor,       # [B, N, F_u]
        unit_mask: torch.Tensor,           # [B, N] True = valid unit
        global_features: torch.Tensor,     # [B, F_g]
        unit_order_ids: Optional[torch.Tensor] = None,  # [B, N, K]
        map_features: Optional[torch.Tensor] = None,    # [B, M, F_m]
        map_mask: Optional[torch.Tensor] = None,        # [B, M]
        history_unit_def_ids: Optional[torch.Tensor] = None,
        history_unit_features: Optional[torch.Tensor] = None,
        history_unit_mask: Optional[torch.Tensor] = None,
        history_global_features: Optional[torch.Tensor] = None,
        history_action_classes: Optional[torch.Tensor] = None,
        history_action_xy: Optional[torch.Tensor] = None,
        history_valid: Optional[torch.Tensor] = None,
        history_unit_order_ids: Optional[torch.Tensor] = None,
    ) -> dict:
        batch_size = unit_def_ids.shape[0]
        d = self.config.d_model
        device = unit_def_ids.device

        unit_tokens = self.unit_def_embed(unit_def_ids) + self.unit_feature_proj(unit_features)
        order_emb = self._order_token_embedding(unit_order_ids)
        if order_emb is not None:
            unit_tokens = unit_tokens + order_emb
        unit_tokens = unit_tokens * unit_mask.unsqueeze(-1).to(unit_tokens.dtype)

        global_token = self.global_feature_proj(global_features).unsqueeze(1)
        seq_parts = [global_token]
        mask_parts = [torch.ones((batch_size, 1), dtype=torch.bool, device=device)]

        map_count = 0
        if self.config.map_feature_dim > 0:
            if map_features is None:
                raise ValueError("model was built with map_feature_dim > 0 but map_features were not supplied")
            map_tokens = self.map_feature_proj(map_features)
            if map_mask is None:
                map_mask = torch.ones(map_features.shape[:2], dtype=torch.bool, device=device)
            map_tokens = map_tokens * map_mask.unsqueeze(-1).to(map_tokens.dtype)
            seq_parts.append(map_tokens)
            mask_parts.append(map_mask)
            map_count = map_features.shape[1]

        seq_parts.append(unit_tokens)
        mask_parts.append(unit_mask)
        seq = torch.cat(seq_parts, dim=1)
        valid_mask = torch.cat(mask_parts, dim=1)

        if self.config.history_steps > 0:
            if history_valid is None:
                raise ValueError("model was built with history_steps > 0 but history tensors were not supplied")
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
        memory = self.encoder(seq, src_key_padding_mask=padding_mask)

        queries = self.command_queries.unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.decoder(queries, memory, memory_key_padding_mask=padding_mask)

        command_logits = self.command_head(decoded)
        target_xy = torch.sigmoid(self.target_xy_head(decoded))

        unit_start = 1 + map_count
        unit_memory = memory[:, unit_start:unit_start + unit_def_ids.shape[1], :]
        q = self.pointer_query(decoded)
        k = self.pointer_key(unit_memory)
        pointer_logits = torch.matmul(q, k.transpose(1, 2)) / (d ** 0.5)
        pointer_logits = pointer_logits.masked_fill(~unit_mask.unsqueeze(1), -1.0e9)

        result = {
            "command_logits": command_logits,
            "target_xy": target_xy,
            "target_unit_logits": pointer_logits,
        }
        if self.config.build_feature_dim > 0:
            result["build_features"] = torch.sigmoid(self.build_feature_head(decoded))
        return result
