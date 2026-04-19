"""
Multi-Task Sharpe Loss with Regime Kill Switch
===============================================
Implements the custom loss function from the Step 3 Implementation Plan.

Mathematical framework:

    L_Sharpe = -E[R_p - R_f] / σ_combined + λ · MSE(Ŝ, S)

    L_total  = α·L_Sharpe + β·L_Return + γ·L_Volatility + Penalty_KillSwitch

Where:
  - α, β, γ are LEARNABLE nn.Parameter weights (dynamic task balancing)
  - σ_combined incorporates Monte Carlo uncertainty: σ_combined = σ_pred + σ_MC
  - Kill Switch fires when predicted volatility Z-score exceeds threshold
  - All operations use torch.mean/var to stay differentiable

Usage:
    criterion = MultiTaskSharpeLoss(horizon=10)
    loss = criterion(return_pred, vol_pred, sharpe_pred, y_true, rolling_vol_stats)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    RISK_FREE_RATE_DAILY,
    SHARPE_ALPHA_INIT, SHARPE_BETA_INIT, SHARPE_GAMMA_INIT,
    SHARPE_LAMBDA,
    KILL_SWITCH_ZSCORE_THRESHOLD, KILL_SWITCH_PENALTY,
    MC_DROPOUT_RATE,
)


# ─────────────────────────────────────────────────────────────────────────────
# Differentiable Sharpe Ratio computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_sharpe(returns: torch.Tensor,
                   risk_free: float = RISK_FREE_RATE_DAILY,
                   eps: float = 1e-8) -> torch.Tensor:
    """
    Compute Sharpe ratio over a sequence of returns.
    Fully differentiable (uses torch.mean and torch.var).

    returns : (B, H) — predicted or actual return sequence
    Returns : (B,)   — per-sample Sharpe ratio
    """
    excess = returns - risk_free
    mean_r = torch.mean(excess, dim=-1)                  # (B,)
    std_r  = torch.sqrt(torch.var(excess, dim=-1) + eps) # (B,)
    return mean_r / std_r                                # (B,)


def compute_returns_from_prices(prices: torch.Tensor,
                                eps: float = 1e-8) -> torch.Tensor:
    """
    Convert H predicted prices to H-1 period returns.
    prices : (B, H) — normalised price predictions
    Returns: (B, H-1)
    """
    # Simple return: (p_t - p_{t-1}) / p_{t-1}
    r = (prices[:, 1:] - prices[:, :-1]) / (prices[:, :-1].abs() + eps)
    return r


# ─────────────────────────────────────────────────────────────────────────────
# Kill Switch
# ─────────────────────────────────────────────────────────────────────────────

class RegimeKillSwitch(nn.Module):
    """
    Adds a penalty to the loss when the model's predicted volatility
    is anomalously high (Z-score exceeds threshold).

    This discourages the model from making confident predictions
    during volatile regimes, promoting capital preservation.

    During training:
      - Keep a running buffer of recent predicted volatilities
      - Compute Z-score of current batch's predicted vol against the buffer
      - If Z-score > threshold → add KILL_SWITCH_PENALTY to the loss

    Note: We use a soft exponential activation instead of a hard if/else
    so the kill switch penalty is smooth and differentiable.
    """

    def __init__(
        self,
        threshold:   float = KILL_SWITCH_ZSCORE_THRESHOLD,
        penalty:     float = KILL_SWITCH_PENALTY,
        buffer_size: int   = 500,
    ):
        super().__init__()
        self.threshold   = threshold
        self.penalty     = penalty
        self.buffer_size = buffer_size
        self.register_buffer("vol_buffer", torch.zeros(buffer_size))
        self.register_buffer("buf_ptr",    torch.tensor(0, dtype=torch.long))
        self.register_buffer("buf_full",   torch.tensor(False))

    def _update_buffer(self, vol_scalar: torch.Tensor):
        """Update circular buffer with current mean predicted volatility."""
        with torch.no_grad():
            ptr = int(self.buf_ptr.item())
            self.vol_buffer[ptr % self.buffer_size] = vol_scalar.detach()
            self.buf_ptr += 1
            if self.buf_ptr >= self.buffer_size:
                self.buf_full = torch.tensor(True, device=self.buf_full.device)

    def forward(self, predicted_vol: torch.Tensor) -> torch.Tensor:
        """
        predicted_vol : (B, H) — predicted volatility sequence
        Returns       : scalar penalty tensor (differentiable)
        """
        mean_vol = predicted_vol.mean()    # scalar
        self._update_buffer(mean_vol)

        if not self.buf_full.item():
            return torch.tensor(0.0, device=predicted_vol.device, requires_grad=False)

        # Compute Z-score against buffer
        buf_vals = self.vol_buffer
        buf_mean = buf_vals.mean()
        buf_std  = buf_vals.std() + 1e-8
        z_score  = (mean_vol - buf_mean) / buf_std

        # Soft penalty: sigmoid ramp (differentiable)
        # penalty = P * sigmoid(z - threshold) → 0 when z << threshold, P when z >> threshold
        soft_trigger = torch.sigmoid((z_score - self.threshold) * 5.0)
        return self.penalty * soft_trigger


# ─────────────────────────────────────────────────────────────────────────────
# Main Multi-Task Sharpe Loss
# ─────────────────────────────────────────────────────────────────────────────

class MultiTaskSharpeLoss(nn.Module):
    """
    Custom Multi-Task Loss for Sharpe ratio optimisation.

    L_total = α·L_Sharpe + β·L_Return + γ·L_Volatility + KillSwitch_Penalty

    Where α, β, γ are LEARNABLE parameters initialised from config.

    Usage:
        criterion = MultiTaskSharpeLoss(horizon=10)
        # model returns (return_pred, vol_pred, sharpe_pred) via multi-task head
        loss = criterion(return_pred, vol_pred, sharpe_pred, y_true_prices)
    """

    def __init__(
        self,
        horizon:       int   = 3,
        risk_free:     float = RISK_FREE_RATE_DAILY,
        sharpe_lambda: float = SHARPE_LAMBDA,
        alpha_init:    float = SHARPE_ALPHA_INIT,
        beta_init:     float = SHARPE_BETA_INIT,
        gamma_init:    float = SHARPE_GAMMA_INIT,
    ):
        super().__init__()
        self.horizon       = horizon
        self.risk_free     = risk_free
        self.sharpe_lambda = sharpe_lambda

        # Learnable task weights (log-parameterised → always positive)
        self.log_alpha = nn.Parameter(torch.tensor(alpha_init).log())
        self.log_beta  = nn.Parameter(torch.tensor(beta_init).log())
        self.log_gamma = nn.Parameter(torch.tensor(gamma_init).log())

        self.kill_switch = RegimeKillSwitch()

    @property
    def alpha(self): return self.log_alpha.exp()

    @property
    def beta(self):  return self.log_beta.exp()

    @property
    def gamma(self): return self.log_gamma.exp()

    def forward(
        self,
        return_pred:  torch.Tensor,    # (B, H) — predicted returns
        vol_pred:     torch.Tensor,    # (B, H) — predicted volatility (>0 via Softplus)
        sharpe_pred:  torch.Tensor,    # (B, H) — predicted Sharpe ratio
        y_true_prices: torch.Tensor,   # (B, H) — ground-truth normalised prices
        mc_vol_uncertainty: torch.Tensor | None = None,  # (B, H) optional
    ) -> tuple[torch.Tensor, dict]:
        """
        Returns (total_loss, metrics_dict)
        metrics_dict contains individual loss components for logging.
        """
        # ── Derive ground-truth returns from price sequence ──────────────────
        y_returns = compute_returns_from_prices(y_true_prices)  # (B, H-1)

        # ── σ_combined: predicted vol + Monte Carlo uncertainty ──────────────
        sigma_pred = vol_pred.mean(dim=-1)                       # (B,)
        if mc_vol_uncertainty is not None:
            sigma_combined = sigma_pred + mc_vol_uncertainty.mean(dim=-1)
        else:
            sigma_combined = sigma_pred

        # ── L_Sharpe: maximise risk-adjusted return ───────────────────────────
        pred_returns = compute_returns_from_prices(return_pred)  # (B, H-1)
        excess_ret   = pred_returns - self.risk_free
        mean_excess  = torch.mean(excess_ret, dim=-1)            # (B,)

        # Compute target Sharpe from actual prices for MSE term
        target_sharpe = compute_sharpe(y_returns, self.risk_free) # (B,)
        # MSE between predicted Sharpe (last step) and actual Sharpe
        sharpe_mse    = F.mse_loss(sharpe_pred[:, -1], target_sharpe)

        # Main Sharpe loss: negate mean excess return / sigma_combined
        l_sharpe = -(mean_excess / (sigma_combined + 1e-8)).mean() \
                   + self.sharpe_lambda * sharpe_mse

        # ── L_Return: MSE between predicted and actual returns ────────────────
        if y_returns.shape[-1] > 0:
            pred_ret_clipped = pred_returns[:, :y_returns.shape[-1]]
            l_return = F.mse_loss(pred_ret_clipped, y_returns)
        else:
            l_return = torch.tensor(0.0, device=return_pred.device)

        # ── L_Volatility: MSE between predicted vol and realised vol ─────────
        # Realised vol = std of actual returns per sample
        realised_vol = torch.sqrt(
            torch.var(y_returns, dim=-1, keepdim=True).expand_as(vol_pred) + 1e-8
        )
        l_vol = F.mse_loss(vol_pred, realised_vol)

        # ── Kill Switch Penalty ───────────────────────────────────────────────
        kill_penalty = self.kill_switch(vol_pred)

        # ── Total loss ────────────────────────────────────────────────────────
        total = (self.alpha * l_sharpe
                 + self.beta  * l_return
                 + self.gamma * l_vol
                 + kill_penalty)

        metrics = {
            "loss_sharpe":   l_sharpe.item(),
            "loss_return":   l_return.item(),
            "loss_vol":      l_vol.item(),
            "kill_penalty":  kill_penalty.item(),
            "alpha":         self.alpha.item(),
            "beta":          self.beta.item(),
            "gamma":         self.gamma.item(),
        }
        return total, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Monte Carlo Uncertainty Estimator
# ─────────────────────────────────────────────────────────────────────────────

def mc_dropout_uncertainty(model: nn.Module,
                           x: torch.Tensor,
                           n_samples: int = 30,
                           return_head: str = "vol") -> tuple[torch.Tensor, torch.Tensor]:
    """
    Estimate predictive uncertainty via Monte Carlo Dropout.
    Keeps dropout ACTIVE during inference (model.train() mode).

    Returns:
        mean_pred  : (B, H) — mean prediction across MC samples
        uncertainty: (B, H) — standard deviation across MC samples
    """
    model.train()   # keep dropout active
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            out = model(x)
            if isinstance(out, tuple):
                # Multi-task model returns (return_pred, vol_pred, sharpe_pred)
                idx = {"return": 0, "vol": 1, "sharpe": 2}.get(return_head, 1)
                preds.append(out[idx])
            else:
                preds.append(out)

    stacked    = torch.stack(preds, dim=0)   # (n_samples, B, H)
    mean_pred  = stacked.mean(dim=0)         # (B, H)
    uncertainty = stacked.std(dim=0)         # (B, H)
    model.eval()
    return mean_pred, uncertainty
