"""
Temporal Fusion Transformer (TFT) — Strong Implementation
==========================================================
Based on: Lim et al., "Temporal Fusion Transformers for Interpretable
Multi-horizon Time Series Forecasting" (IJF 2021)
https://arxiv.org/abs/1912.09363

Phase 1 & 2 (MSE): TemporalFusionTransformer — quantile outputs + MSE fine-tune
Phase 3 (Sharpe):  TFTMultiTask — adds return/vol/sharpe heads for custom loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    TFT_SEQ_LEN, TFT_D_MODEL, TFT_N_HEADS, TFT_DROPOUT,
    TFT_N_LSTM_LAYERS, TFT_N_FEATURES, TFT_QUANTILES,
    ADVANCED_CLOSE_IDX,
)


# -----------------------------------------------------------------------------
# Building blocks
# -----------------------------------------------------------------------------

class GLU(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.fc   = nn.Linear(d_in, d_out)
        self.gate = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.fc(x) * torch.sigmoid(self.gate(x)))


class GRN(nn.Module):
    """Gated Residual Network."""

    def __init__(self, d_model: int, d_context: int = 0, dropout: float = 0.1):
        super().__init__()
        self.fc1     = nn.Linear(d_model, d_model)
        self.fc_ctx  = nn.Linear(d_context, d_model, bias=False) if d_context > 0 else None
        self.fc2     = nn.Linear(d_model, d_model)
        self.fc_gate = nn.Linear(d_model, d_model)
        self.norm    = nn.LayerNorm(d_model)
        self.drop    = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context=None) -> torch.Tensor:
        h = self.fc1(x)
        if context is not None and self.fc_ctx is not None:
            h = h + self.fc_ctx(context)
        h    = F.elu(h)
        h    = self.drop(h)
        gate = torch.sigmoid(self.fc_gate(h))
        h    = gate * self.fc2(h)
        return self.norm(x + h)


class VariableSelectionNetwork(nn.Module):
    """Soft attention over input features to select the most relevant ones."""

    def __init__(self, n_vars: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.n_vars    = n_vars
        self.var_projs = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_vars)])
        self.weight_grn  = GRN(n_vars * d_model, dropout=dropout)
        self.weight_head = nn.Linear(n_vars * d_model, n_vars)
        self.var_grns    = nn.ModuleList([GRN(d_model, dropout=dropout) for _ in range(n_vars)])

    def forward(self, x: torch.Tensor):
        B, T, _ = x.shape
        var_embeds = [self.var_projs[i](x[:, :, i:i+1]) for i in range(self.n_vars)]
        stacked    = torch.stack(var_embeds, dim=2)    # (B, T, n_vars, d_model)
        flat       = stacked.view(B * T, self.n_vars * stacked.shape[-1])
        flat       = self.weight_grn(flat)
        weights    = F.softmax(self.weight_head(flat), dim=-1).view(B, T, self.n_vars)

        var_proc   = torch.stack([
            self.var_grns[i](var_embeds[i].view(B * T, -1)).view(B, T, -1)
            for i in range(self.n_vars)
        ], dim=2)   # (B, T, n_vars, d_model)

        out = (weights.unsqueeze(-1) * var_proc).sum(dim=2)   # (B, T, d_model)
        return out, weights


class InterpretableMultiHeadAttention(nn.Module):
    """TFT's shared-value multi-head attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.d_k     = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, dk   = self.n_heads, self.d_k
        Q = self.W_q(x).view(B, T, H, dk).transpose(1, 2)
        K = self.W_k(x).view(B, T, H, dk).transpose(1, 2)
        V = self.W_v(x).view(B, T, H, dk).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (dk ** 0.5)
        attn   = self.drop(F.softmax(scores, dim=-1))
        out    = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, -1)
        return self.W_o(out)


# -----------------------------------------------------------------------------
# TemporalFusionTransformer — Phase 1 & 2 (MSE + quantile)
# -----------------------------------------------------------------------------

class TemporalFusionTransformer(nn.Module):
    """
    Full TFT for multi-horizon forecasting.

    Input  : (B, seq_len, n_features)
    Output : (B, horizon, n_quantiles)   — use point_forecast() for median
    """

    def __init__(
        self,
        seq_len:      int   = TFT_SEQ_LEN,
        n_features:   int   = TFT_N_FEATURES,
        d_model:      int   = TFT_D_MODEL,
        n_heads:      int   = TFT_N_HEADS,
        dropout:      float = TFT_DROPOUT,
        n_lstm_layers: int  = TFT_N_LSTM_LAYERS,
        horizon:      int   = 3,
        quantiles:    list  = None,
        close_idx:    int   = ADVANCED_CLOSE_IDX,
    ):
        super().__init__()
        self.seq_len    = seq_len
        self.n_features = n_features
        self.d_model    = d_model
        self.horizon    = horizon
        self.close_idx  = close_idx
        self.quantiles  = list(quantiles or TFT_QUANTILES)
        n_q             = len(self.quantiles)

        self.vsn          = VariableSelectionNetwork(n_features, d_model, dropout)
        self.lstm_encoder = nn.LSTM(d_model, d_model, n_lstm_layers,
                                    batch_first=True,
                                    dropout=dropout if n_lstm_layers > 1 else 0.0)
        self.gate_encoder = GLU(d_model, d_model)
        self.norm_encoder  = nn.LayerNorm(d_model)
        self.attn          = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        self.gate_attn     = GLU(d_model, d_model)
        self.norm_attn     = nn.LayerNorm(d_model)
        self.grn_ff        = GRN(d_model, dropout=dropout)
        self.gate_ff       = GLU(d_model, d_model)
        self.norm_ff       = nn.LayerNorm(d_model)
        self.quantile_heads = nn.ModuleList([
            nn.Linear(d_model, horizon) for _ in range(n_q)
        ])
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _backbone(self, x: torch.Tensor) -> torch.Tensor:
        """Shared backbone -> (B, T, d_model)."""
        vsn_out, _ = self.vsn(x)
        lstm_out, _ = self.lstm_encoder(vsn_out)
        enc_out  = self.norm_encoder(vsn_out + self.gate_encoder(lstm_out))
        attn_out = self.norm_attn(enc_out + self.gate_attn(self.attn(enc_out)))
        final    = self.norm_ff(attn_out + self.gate_ff(self.grn_ff(attn_out)))
        return final

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, horizon, n_quantiles)."""
        final = self._backbone(x)
        last  = final[:, -1, :]            # (B, d_model)
        q_preds = torch.stack([h(last) for h in self.quantile_heads], dim=-1)
        return q_preds                     # (B, H, n_q)

    def point_forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Median quantile forecast. Returns (B, H)."""
        q_out      = self.forward(x)
        median_idx = self.quantiles.index(0.5)
        return q_out[:, :, median_idx]


# -----------------------------------------------------------------------------
# TFTMultiTask — Phase 3 (Sharpe Optimisation)
# -----------------------------------------------------------------------------

class TFTMultiTask(TemporalFusionTransformer):
    """
    Extends TFT with three prediction heads for multi-task Sharpe loss.

    The VSN + LSTM + attention backbone is shared (loaded from Phase 2 checkpoint).
    Three new heads are added:
      1. Return Head     -> (B, H)
      2. Volatility Head -> (B, H)  strictly positive via Softplus
      3. Sharpe Head     -> (B, H)
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d = self.d_model
        h = self.horizon

        self.return_head = nn.Linear(d, h)
        self.vol_head    = nn.Sequential(nn.Linear(d, h), nn.Softplus())
        self.sharpe_head = nn.Linear(d, h)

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
        print(f"  [TFTMultiTask] Loaded backbone from {checkpoint_path}")

    def freeze_backbone(self):
        head_names = {"return_head", "vol_head", "sharpe_head"}
        for name, p in self.named_parameters():
            if not any(hn in name for hn in head_names):
                p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor):
        """Returns tuple: (return_pred, vol_pred, sharpe_pred) each (B, H)."""
        final = self._backbone(x)
        last  = final[:, -1, :]            # (B, d_model)
        return (
            self.return_head(last),
            self.vol_head(last),
            self.sharpe_head(last),
        )

    def point_forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Return return_pred for MSE evaluator compatibility."""
        return_pred, _, _ = self.forward(x)
        return return_pred


# -----------------------------------------------------------------------------
# Quantile Loss (Pinball Loss)
# -----------------------------------------------------------------------------

class QuantileLoss(nn.Module):
    """Pinball loss for quantile regression."""

    def __init__(self, quantiles: list):
        super().__init__()
        self.register_buffer("quantiles",
                             torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """preds: (B, H, n_q); target: (B, H)"""
        target = target.unsqueeze(-1)
        errors = target - preds
        loss   = torch.max(self.quantiles * errors,
                           (self.quantiles - 1) * errors)
        return loss.mean()


# -----------------------------------------------------------------------------
# Smoke check
# -----------------------------------------------------------------------------

def _smoke_check():
    model = TemporalFusionTransformer(
        seq_len=252, n_features=6, d_model=128, n_heads=4,
        dropout=0.1, n_lstm_layers=2, horizon=10,
        quantiles=[0.1, 0.5, 0.9]
    )
    x     = torch.randn(4, 252, 6)
    q_out = model(x)
    p_out = model.point_forecast(x)
    assert q_out.shape == (4, 10, 3)
    assert p_out.shape == (4, 10)
    n = sum(p.numel() for p in model.parameters())
    print(f"TFT          OK | q{tuple(q_out.shape)} | params {n:,}")

    mt    = TFTMultiTask(seq_len=252, n_features=6, d_model=128, n_heads=4,
                         dropout=0.1, n_lstm_layers=2, horizon=10,
                         quantiles=[0.1, 0.5, 0.9])
    r, v, s = mt(x)
    assert r.shape == (4, 10) and v.shape == (4, 10) and s.shape == (4, 10)
    n2 = sum(p.numel() for p in mt.parameters())
    print(f"TFTMultiTask OK | r{tuple(r.shape)} | params {n2:,}")


if __name__ == "__main__":
    _smoke_check()
