"""
Transformer Model — FNSPID-exact TST architecture (PyTorch)
============================================================
Exact replica of FNSPID's tst/ Transformer.

Key properties:
  - d_input = 5 [Volume, Open, High, Low, Close]
  - d_model = 32, q=8, v=8, h=8 heads, N=4 layers
  - 'regular' positional encoding (sinusoidal, period=24)
  - Decoder INPUT = encoder OUTPUT (FNSPID design, not masked causal)
  - Output: sigmoid, last timestep → (B, H×d_input)
  - Normalisation: MinMaxScaler (not per-window)
  - Optimizer: SGD(lr=0.001, momentum=0.9)

Reference: FNSPID/dataset_test/tst/
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    TRANSFORMER_D_MODEL, TRANSFORMER_Q, TRANSFORMER_V,
    TRANSFORMER_H, TRANSFORMER_N, TRANSFORMER_ATTN_SIZE,
    TRANSFORMER_DROPOUT, TRANSFORMER_FEATURES,
)


# ─────────────────────────────────────────────────────────────────────────────
# Positional encoding
# ─────────────────────────────────────────────────────────────────────────────

def generate_regular_PE(length: int, d_model: int,
                        period: int = 24) -> torch.Tensor:
    """FNSPID's 'regular' sinusoidal PE with configurable period."""
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    pe  = torch.sin(pos * 2 * math.pi / period)
    return pe.repeat(1, d_model)   # (length, d_model)


# ─────────────────────────────────────────────────────────────────────────────
# Attention
# ─────────────────────────────────────────────────────────────────────────────

class _ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model: int, q: int, v: int,
                 h: int, attention_size: int | None, dropout: float):
        super().__init__()
        self.W_q = nn.Linear(d_model, q * h)
        self.W_k = nn.Linear(d_model, q * h)
        self.W_v = nn.Linear(d_model, v * h)
        self.W_o = nn.Linear(v * h, d_model)
        self.q, self.v, self.h = q, v, h
        self.attention_size = attention_size
        self.drop = nn.Dropout(dropout)

    def forward(self, query, key, value):
        B, K, _ = query.shape
        Q = self.W_q(query).view(B, K, self.h, self.q).transpose(1, 2)  # (B,h,K,q)
        K_ = self.W_k(key  ).view(B, K, self.h, self.q).transpose(1, 2)
        V  = self.W_v(value).view(B, K, self.h, self.v).transpose(1, 2)

        scores = torch.matmul(Q, K_.transpose(-2, -1)) / math.sqrt(self.q)

        if self.attention_size is not None:
            # Local attention mask (FNSPID's attention_size parameter)
            mask = torch.ones(K, K, device=query.device)
            mask = torch.tril(mask, diagonal=self.attention_size)
            mask = torch.triu(mask, diagonal=-self.attention_size)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0) == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out  = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, K, -1)
        return self.W_o(out)


# ─────────────────────────────────────────────────────────────────────────────
# Feed-forward
# ─────────────────────────────────────────────────────────────────────────────

class _PositionWiseFF(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        return self.ff(x)


# ─────────────────────────────────────────────────────────────────────────────
# Encoder / Decoder blocks
# ─────────────────────────────────────────────────────────────────────────────

class _Encoder(nn.Module):
    def __init__(self, d_model, q, v, h, attention_size, dropout):
        super().__init__()
        self.attn  = _ScaledDotProductAttention(d_model, q, v, h, attention_size, dropout)
        self.ff    = _PositionWiseFF(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.drop(self.attn(x, x, x)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class _Decoder(nn.Module):
    def __init__(self, d_model, q, v, h, attention_size, dropout):
        super().__init__()
        self.self_attn  = _ScaledDotProductAttention(d_model, q, v, h, attention_size, dropout)
        self.cross_attn = _ScaledDotProductAttention(d_model, q, v, h, attention_size, dropout)
        self.ff         = _PositionWiseFF(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, memory):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x)))
        x = self.norm2(x + self.drop(self.cross_attn(x, memory, memory)))
        x = self.norm3(x + self.drop(self.ff(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Full Transformer (FNSPID-exact)
# ─────────────────────────────────────────────────────────────────────────────

class FNSPIDTransformer(nn.Module):
    """
    Exact replica of FNSPID's TST Transformer.

    Input  : (B, seq_len, d_input)    — MinMaxScaler normalised
    Output : (B, H × d_input)         — sigmoid activated, last timestep

    During evaluation take output[:, close_col_within_H_stride] for each
    step of H to get predicted Close values.
    """

    def __init__(
        self,
        d_input:        int  = len(TRANSFORMER_FEATURES),
        d_model:        int  = TRANSFORMER_D_MODEL,
        q:              int  = TRANSFORMER_Q,
        v:              int  = TRANSFORMER_V,
        h:              int  = TRANSFORMER_H,
        N:              int  = TRANSFORMER_N,
        attention_size: int  = TRANSFORMER_ATTN_SIZE,
        dropout:        float = TRANSFORMER_DROPOUT,
        horizon:        int  = 3,
    ):
        super().__init__()
        self.d_model  = d_model
        self.d_input  = d_input
        self.horizon  = horizon
        d_output      = horizon  # Predict only the Close sequence

        self.enc_layers = nn.ModuleList(
            [_Encoder(d_model, q, v, h, attention_size, dropout) for _ in range(N)]
        )
        self.dec_layers = nn.ModuleList(
            [_Decoder(d_model, q, v, h, attention_size, dropout) for _ in range(N)]
        )
        self.embedding = nn.Linear(d_input, d_model)
        self.linear    = nn.Linear(d_model, d_output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, K, d_input)
        Returns: (B, d_output) — sigmoid activated
        """
        K = x.shape[1]
        enc = self.embedding(x)
        pe  = generate_regular_PE(K, self.d_model).to(x.device)
        enc = enc + pe

        for layer in self.enc_layers:
            enc = layer(enc)

        dec = enc.clone()
        pe  = generate_regular_PE(K, self.d_model).to(x.device)
        dec = dec + pe

        for layer in self.dec_layers:
            dec = layer(dec, enc)

        out = self.linear(dec)          # (B, K, d_output)
        out = torch.sigmoid(out)
        return out[:, -1, :]            # (B, d_output)  last timestep
