"""
TimesNet Model — FNSPID-exact (actually a 4-layer 1D CNN)
==========================================================
Note: This is NOT the real TimesNet (Wu et al., 2023).
FNSPID mislabelled a simple 4-layer 1D CNN as "TimesNet".
This file replicates that exact architecture for apple-to-apple comparison.

Architecture:
    4 × Conv1d(in → 64, kernel=3, padding=1) + ReLU
    Flatten
    Linear(64 × seq_len, H)

Input  : (B, n_features, seq_len)  — channels-first for Conv1d
Output : (B, H)                    — direct H-step prediction

Reference: FNSPID/dataset_test/TimesNet-for-Time-Series-Prediction/run.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    TIMESNET_NUM_LAYERS, SEQUENCE_LENGTH,
    TIMESNET_FEATURES,
)


class FNSPIDTimesNet(nn.Module):
    """
    Exact replica of FNSPID's "TimesNet".

    Parameters
    ----------
    input_features  : number of input channels (FNSPID: 3 = Volume, Open, Close)
    sequence_length : look-back window (FNSPID: 50)
    output_length   : prediction horizon H
    num_layers      : number of Conv1d layers (FNSPID: 4)
    """

    def __init__(
        self,
        input_features:  int = len(TIMESNET_FEATURES),
        sequence_length: int = SEQUENCE_LENGTH,
        output_length:   int = 3,
        num_layers:      int = TIMESNET_NUM_LAYERS,
    ):
        super().__init__()
        self.conv_layers = nn.ModuleList()
        for i in range(num_layers):
            in_ch = input_features if i == 0 else 64
            self.conv_layers.append(
                nn.Conv1d(in_ch, 64, kernel_size=3, padding=1)
            )
        self.flatten = nn.Flatten()
        self.dense   = nn.Linear(64 * sequence_length, output_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, n_features, seq_len)  — channels first
        Returns: (B, output_length)
        """
        for conv in self.conv_layers:
            x = F.relu(conv(x))
        x = self.flatten(x)     # (B, 64 × seq_len)
        return self.dense(x)    # (B, output_length)
