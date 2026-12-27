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

    def forward(
        self,
        unit_def_ids: torch.Tensor,        # [B, N]
        unit_features: torch.Tensor,       # [B, N, F_u]
        unit_mask: torch.Tensor,           # [B, N] True = valid unit
        global_features: torch.Tensor,     # [B, F_g]
    ) -> dict:
        batch_size = unit_def_ids.shape[0]
        d = self.config.d_model
        device = unit_def_ids.device

        unit_tokens = self.unit_def_embed(unit_def_ids) + self.unit_feature_proj(unit_features)
        unit_tokens = unit_tokens * unit_mask.unsqueeze(-1).to(unit_tokens.dtype)

        global_token = self.global_feature_proj(global_features).unsqueeze(1)
        seq = torch.cat([global_token, unit_tokens], dim=1)

        global_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        valid_mask = torch.cat([global_mask, unit_mask], dim=1)
        padding_mask = ~valid_mask

        memory = self.encoder(seq, src_key_padding_mask=padding_mask)

        queries = self.command_queries.unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.decoder(queries, memory, memory_key_padding_mask=padding_mask)

        command_logits = self.command_head(decoded)
        target_xy = torch.sigmoid(self.target_xy_head(decoded))

        unit_memory = memory[:, 1:, :]
        q = self.pointer_query(decoded)
        k = self.pointer_key(unit_memory)
        pointer_logits = torch.matmul(q, k.transpose(1, 2)) / (d ** 0.5)
        pointer_logits = pointer_logits.masked_fill(~unit_mask.unsqueeze(1), -1.0e9)

        return {
            "command_logits": command_logits,
            "target_xy": target_xy,
            "target_unit_logits": pointer_logits,
        }
