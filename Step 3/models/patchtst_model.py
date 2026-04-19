"""
PatchTST — Strong Implementation (Phase 1 & 2: MSE, Phase 3: Sharpe)
=====================================================================
Based on: Nie et al., "A Time Series is Worth 64 Words" (ICLR 2023)
https://arxiv.org/abs/2211.14730

Key advantages over FNSPID baselines:
  1. 4x wider / 2x deeper  (d_model=128, 6 layers vs 32/3)
  2. RevIN: instance normalisation handles distributional shift
  3. Longer lookback: 252 days (1 trading year) vs FNSPID 50
  4. Overlapping patches (patch=16, stride=8) — richer multi-scale context
  5. Sentiment feature as additional input channel
  6. Direct multi-step head (predicts all H steps simultaneously)
  7. Cosine annealing LR with linear warmup
  8. Trained on all 350 stocks (vs FNSPID 5-50)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    PATCHTST_SEQ_LEN, PATCHTST_PATCH_LEN, PATCHTST_STRIDE,
    PATCHTST_D_MODEL, PATCHTST_N_HEADS, PATCHTST_D_FF,
    PATCHTST_N_LAYERS, PATCHTST_DROPOUT, PATCHTST_N_FEATURES,
    ADVANCED_CLOSE_IDX,
)


# -----------------------------------------------------------------------------
# RevIN
# -----------------------------------------------------------------------------

class RevIN(nn.Module):
    """Reversible Instance Normalisation (Kim et al., 2022)."""

    def __init__(self, n_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps     = eps
        self.affine  = affine
        self._close_idx = 0
        if affine:
            self.gamma = nn.Parameter(torch.ones(n_features))
            self.beta  = nn.Parameter(torch.zeros(n_features))

    def set_close_idx(self, idx: int):
        self._close_idx = idx

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True)
            self._std  = x.std(dim=1, keepdim=True) + self.eps
            x = (x - self._mean) / self._std
            if self.affine:
                x = x * self.gamma + self.beta
        elif mode == "denorm":
            if self.affine:
                x = (x - self.beta) / (self.gamma + self.eps)
            x = (x * self._std[:, :, self._close_idx:self._close_idx+1]
                 + self._mean[:, :, self._close_idx:self._close_idx+1])
        return x


# -----------------------------------------------------------------------------
# Patch Embedding
# -----------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """Split each channel into overlapping patches and project to d_model."""

    def __init__(self, seq_len: int, patch_len: int, stride: int,
                 d_model: int, dropout: float = 0.0):
        super().__init__()
        self.patch_len = patch_len
        self.stride    = stride
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.value_proj = nn.Linear(patch_len, d_model)
        self.pos_embed  = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B*C, L) -> (B*C, n_patches, patch_len) -> (B*C, n_patches, d_model)
        x = x.unfold(-1, self.patch_len, self.stride)
        x = self.value_proj(x) + self.pos_embed
        return self.drop(x)


# -----------------------------------------------------------------------------
# Transformer Block
# -----------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer encoder block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                            batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# -----------------------------------------------------------------------------
# PatchTST — MSE version (Phase 1 & 2)
# -----------------------------------------------------------------------------

class PatchTST(nn.Module):
    """
    Strong PatchTST for multi-horizon forecasting.

    Input  : (B, seq_len, n_features)
    Output : (B, horizon) — predicted Close values
    """

    def __init__(
        self,
        seq_len:    int   = PATCHTST_SEQ_LEN,
        n_features: int   = PATCHTST_N_FEATURES,
        patch_len:  int   = PATCHTST_PATCH_LEN,
        stride:     int   = PATCHTST_STRIDE,
        d_model:    int   = PATCHTST_D_MODEL,
        n_heads:    int   = PATCHTST_N_HEADS,
        d_ff:       int   = PATCHTST_D_FF,
        n_layers:   int   = PATCHTST_N_LAYERS,
        dropout:    float = PATCHTST_DROPOUT,
        horizon:    int   = 3,
        close_idx:  int   = ADVANCED_CLOSE_IDX,
        use_revin:  bool  = True,
    ):
        super().__init__()
        self.seq_len    = seq_len
        self.n_features = n_features
        self.close_idx  = close_idx
        self.horizon    = horizon
        self.use_revin  = use_revin

        if use_revin:
            self.revin = RevIN(n_features, affine=True)
            self.revin.set_close_idx(close_idx)

        self.patch_embed = PatchEmbedding(seq_len, patch_len, stride,
                                          d_model, dropout)
        n_patches = self.patch_embed.n_patches

        self.encoder    = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head_drop  = nn.Dropout(dropout)
        self.head       = nn.Linear(n_patches * d_model, horizon)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full backbone pass, returns Close-channel flat representation.
        x: (B, L, C) -> (B, flat_dim)
        """
        B, L, C = x.shape
        if self.use_revin:
            x = self.revin(x, "norm")
        # Channel-independent reshape
        x = x.permute(0, 2, 1).contiguous().view(B * C, L)
        x = self.patch_embed(x)
        for layer in self.encoder:
            x = layer(x)
        x = self.final_norm(x)
        x = x.flatten(start_dim=1)                 # (B*C, flat_dim)
        x = x.view(B, C, -1)                       # (B, C, flat_dim)
        return x[:, self.close_idx, :]             # (B, flat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, H) — predicted Close values."""
        B = x.shape[0]
        # Cache RevIN stats by running norm on full x
        if self.use_revin:
            x_normed = self.revin(x, "norm")
        else:
            x_normed = x

        # Encode
        xc = x_normed.permute(0, 2, 1).contiguous().view(B * self.n_features, self.seq_len)
        xc = self.patch_embed(xc)
        for layer in self.encoder:
            xc = layer(xc)
        xc = self.final_norm(xc)
        xc = xc.flatten(start_dim=1)
        xc = xc.view(B, self.n_features, -1)
        x_close = xc[:, self.close_idx, :]
        out = self.head(self.head_drop(x_close))   # (B, H)

        # RevIN denorm
        if self.use_revin:
            out = out.unsqueeze(-1)
            mean = self.revin._mean[:, :, self.close_idx:self.close_idx+1]
            std  = self.revin._std[:, :, self.close_idx:self.close_idx+1]
            if self.revin.affine:
                g = self.revin.gamma[self.close_idx]
                b = self.revin.beta[self.close_idx]
                out = (out - b) / (g + self.revin.eps)
            out = out * std + mean
            out = out.squeeze(-1)
        return out


# -----------------------------------------------------------------------------
# PatchTSTMultiTask — Sharpe version (Phase 3)
# -----------------------------------------------------------------------------

class PatchTSTMultiTask(PatchTST):
    """
    Extends PatchTST with three prediction heads for multi-task Sharpe loss:
      1. Return Head     — predicts expected H-step return sequence
      2. Volatility Head — predicts H-step volatility (Softplus -> positive)
      3. Sharpe Head     — predicts H-step Sharpe ratio directly

    The backbone is shared and pre-loaded from the Phase 2 MSE checkpoint.
    Only the three heads are new.

    Usage (Phase 3):
        model = PatchTSTMultiTask(horizon=10)
        model.load_backbone_from(mse_checkpoint_path)
        return_pred, vol_pred, sharpe_pred = model(x)
        loss, metrics = sharpe_criterion(return_pred, vol_pred, sharpe_pred, y)
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        flat_dim = self.patch_embed.n_patches * PATCHTST_D_MODEL

        self.return_head = nn.Linear(flat_dim, self.horizon)
        self.vol_head    = nn.Sequential(
            nn.Linear(flat_dim, self.horizon),
            nn.Softplus(),
        )
        self.sharpe_head = nn.Linear(flat_dim, self.horizon)

        nn.init.xavier_uniform_(self.return_head.weight)
        nn.init.xavier_uniform_(self.sharpe_head.weight)
        nn.init.xavier_uniform_(self.vol_head[0].weight)

    def load_backbone_from(self, checkpoint_path: str, device=None):
        """Load Phase 2 MSE weights; new heads stay random."""
        if device is None:
            device = next(self.parameters()).device
        state     = torch.load(checkpoint_path, map_location=device)
        own_state = self.state_dict()
        for k, v in state.items():
            if k in own_state and own_state[k].shape == v.shape:
                own_state[k] = v
        self.load_state_dict(own_state, strict=False)
        print(f"  [PatchTSTMultiTask] Loaded backbone from {checkpoint_path}")

    def freeze_backbone(self):
        """Freeze all params except the three new heads."""
        head_names = {"return_head", "vol_head", "sharpe_head"}
        for name, p in self.named_parameters():
            if not any(h in name for h in head_names):
                p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

    def _get_flat_close(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone -> Close-channel flat vector (B, flat_dim)."""
        B = x.shape[0]
        if self.use_revin:
            x = self.revin(x, "norm")
        xc = x.permute(0, 2, 1).contiguous().view(B * self.n_features, self.seq_len)
        xc = self.patch_embed(xc)
        for layer in self.encoder:
            xc = layer(xc)
        xc = self.final_norm(xc).flatten(start_dim=1)
        xc = xc.view(B, self.n_features, -1)
        return xc[:, self.close_idx, :]

    def forward(self, x: torch.Tensor):
        """
        Returns tuple: (return_pred, vol_pred, sharpe_pred) each (B, H).
        """
        feat = self.head_drop(self._get_flat_close(x))
        return (
            self.return_head(feat),
            self.vol_head(feat),
            self.sharpe_head(feat),
        )

    def point_forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Return return_pred only (for MSE evaluator compatibility)."""
        return_pred, _, _ = self.forward(x)
        return return_pred


# -----------------------------------------------------------------------------
# Smoke check
# -----------------------------------------------------------------------------

def _smoke_check():
    model = PatchTST(seq_len=252, n_features=6, patch_len=16, stride=8,
                     d_model=128, n_heads=8, d_ff=512, n_layers=6,
                     dropout=0.1, horizon=10, close_idx=3)
    x   = torch.randn(4, 252, 6)
    out = model(x)
    assert out.shape == (4, 10), f"Expected (4,10), got {out.shape}"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PatchTST          OK | {tuple(out.shape)} | params {n_params:,}")

    mt = PatchTSTMultiTask(seq_len=252, n_features=6, patch_len=16, stride=8,
                            d_model=128, n_heads=8, d_ff=512, n_layers=6,
                            dropout=0.1, horizon=10, close_idx=3)
    r, v, s = mt(x)
    assert r.shape == (4, 10) and v.shape == (4, 10) and s.shape == (4, 10)
    n2 = sum(p.numel() for p in mt.parameters())
    print(f"PatchTSTMultiTask OK | r{tuple(r.shape)} | params {n2:,}")


if __name__ == "__main__":
    _smoke_check()
