"""
Step 3 Models Package
=====================
Exports all model constructors across the 3-phase experimental design.

Phase 1 & 2 — MSE training (all 8 models):
    build_lstm, build_gru, build_rnn, build_cnn   (Keras/TF, FNSPID-exact)
    FNSPIDTransformer, FNSPIDTimesNet              (PyTorch, FNSPID-exact)
    PatchTST, TemporalFusionTransformer            (PyTorch, strong)

Phase 3 — Sharpe optimisation (PatchTST & TFT only):
    PatchTSTMultiTask    (inherits PatchTST backbone + 3 task heads)
    TFTMultiTask         (inherits TFT backbone + 3 task heads)
    MultiTaskSharpeLoss  (α·L_Sharpe + β·L_Return + γ·L_Vol + KillSwitch)
"""

from .lstm_model        import build_lstm
from .gru_model         import build_gru
from .rnn_model         import build_rnn
from .cnn_model         import build_cnn
from .transformer_model import FNSPIDTransformer
from .timesnet_model    import FNSPIDTimesNet
from .patchtst_model    import PatchTST, PatchTSTMultiTask
from .tft_model         import TemporalFusionTransformer, TFTMultiTask
from .sharpe_loss       import MultiTaskSharpeLoss, mc_dropout_uncertainty

__all__ = [
    # Phase 1 & 2 — Keras baselines
    "build_lstm", "build_gru", "build_rnn", "build_cnn",
    # Phase 1 & 2 — PyTorch baselines
    "FNSPIDTransformer", "FNSPIDTimesNet",
    # Phase 1 & 2 — Strong models (MSE)
    "PatchTST", "TemporalFusionTransformer",
    # Phase 3 — Multi-task Sharpe models
    "PatchTSTMultiTask", "TFTMultiTask",
    # Phase 3 — Loss function
    "MultiTaskSharpeLoss", "mc_dropout_uncertainty",
]
