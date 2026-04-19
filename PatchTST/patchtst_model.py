"""
PatchTST model implementation that mirrors FNSPID's input/output contract.

Architecture follows the original PatchTST paper (Nie et al., 2023):
"A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers"
https://arxiv.org/abs/2211.14730

Key design choices for fair comparison with FNSPID:
- Input shape: (batch, seq_len-1, n_features) — same as FNSPID LSTM input (49 timesteps)
- Output shape: (batch, 1) — single-step prediction of normalized Close price
- The PREDICTION_LENGTH=3 horizon is achieved at inference time via autoregressive
  rollout in evaluator.py, exactly mirroring FNSPID's predict_sequences_multiple_modified.
- Channel-independent backbone: each input variable processed by the same Transformer
  encoder independently, then aggregated to predict only the Close channel.

Notes:
- We deliberately predict 1 step (not 3) inside the model itself, because FNSPID's
  protocol is single-step + autoregressive feedback. This keeps the comparison strictly
  apples-to-apples.
- RevIN normalization is intentionally NOT used here, because FNSPID already applies
  per-window relative normalization upstream in data_loader.py. Adding RevIN on top
  would double-normalize and bias the metric comparison.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Patch embedding
# ============================================================
class PatchEmbedding(nn.Module):
    """
    Splits a 1-D time series into patches and projects each patch to d_model.

    Input:  (batch * n_features, seq_len)   — channel-independent: each variable
                                              is treated as its own univariate series
    Output: (batch * n_features, n_patches, d_model)
    """

    def __init__(self, seq_len: int, patch_len: int, stride: int, d_model: int):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        # Number of patches that fit in seq_len with this stride
        self.n_patches = max(1, (seq_len - patch_len) // stride + 1)
        # Linear projection from raw patch values to model dimension
        self.value_proj = nn.Linear(patch_len, d_model)
        # Learnable positional embedding (one vector per patch position)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B*C, L)
        # unfold along the time axis to create patches: (B*C, n_patches, patch_len)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # Project each patch to d_model:  (B*C, n_patches, d_model)
        x = self.value_proj(x)
        # Add positional information
        x = x + self.pos_embed
        return x


# ============================================================
# Transformer encoder block
# ============================================================
class TransformerEncoderBlock(nn.Module):
    """A single Pre-Norm Transformer encoder block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-Norm self-attention
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.dropout(attn_out)
        # Pre-Norm feed-forward
        h = self.norm2(x)
        x = x + self.dropout(self.ff(h))
        return x


# ============================================================
# PatchTST main model
# ============================================================
class PatchTST(nn.Module):
    """
    Channel-independent PatchTST that predicts a single future value of the Close price.

    Args:
        seq_len:    length of input window seen by the model (FNSPID = 49)
        n_features: number of input variables (FNSPID nonsentiment = 2: Close, Volume)
        patch_len:  patch length
        stride:     stride between patches
        d_model:    model dimension
        n_heads:    number of attention heads
        d_ff:       feed-forward hidden dimension
        n_layers:   number of transformer encoder layers
        dropout:    dropout probability
        target_idx: index of the target column in the input feature axis (Close = 0)
    """

    def __init__(
        self,
        seq_len: int = 49,
        n_features: int = 2,
        patch_len: int = 5,
        stride: int = 5,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
        target_idx: int = 0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.target_idx = target_idx

        self.patch_embed = PatchEmbedding(
            seq_len=seq_len,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
        )
        n_patches = self.patch_embed.n_patches

        self.encoder = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Channel-independent flatten head: each channel's patches → 1 scalar prediction
        self.head_dropout = nn.Dropout(dropout)
        self.head = nn.Linear(n_patches * d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, C) — batch of windows, L = seq_len, C = n_features
                          This matches FNSPID's LSTM input contract.
        Returns:
            y: (B, 1) — predicted normalized Close price for the next time step
        """
        if x.dim() != 3:
            raise ValueError(f"Expected 3-D input (B, L, C), got shape {tuple(x.shape)}")
        B, L, C = x.shape

        # ----- Channel-independent reshape -----
        # (B, L, C) -> (B, C, L) -> (B*C, L)
        x = x.permute(0, 2, 1).contiguous().view(B * C, L)

        # ----- Patch embedding -----
        # (B*C, L) -> (B*C, n_patches, d_model)
        x = self.patch_embed(x)

        # ----- Transformer encoder -----
        for layer in self.encoder:
            x = layer(x)
        x = self.final_norm(x)

        # ----- Flatten head -----
        # (B*C, n_patches, d_model) -> (B*C, n_patches * d_model)
        x = x.flatten(start_dim=1)
        x = self.head_dropout(x)
        # (B*C, 1)
        x = self.head(x)

        # Reshape back to (B, C)
        x = x.view(B, C)

        # Select the target channel only (Close price), keep last dim → (B, 1)
        out = x[:, self.target_idx:self.target_idx + 1]
        return out


# ============================================================
# Quick smoke check (importable, not auto-run)
# ============================================================
def _smoke_check():
    """Tiny shape check — call manually if torch is installed."""
    model = PatchTST(seq_len=49, n_features=2, patch_len=5, stride=5,
                     d_model=32, n_heads=4, d_ff=128, n_layers=3, dropout=0.1)
    dummy = torch.randn(8, 49, 2)
    out = model(dummy)
    assert out.shape == (8, 1), f"Expected (8,1), got {tuple(out.shape)}"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PatchTST OK | output {tuple(out.shape)} | params {n_params:,}")


if __name__ == "__main__":
    _smoke_check()
