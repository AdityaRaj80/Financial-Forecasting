import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    """
    4-layer stacked LSTM — FNSPID-exact architecture in PyTorch.
    """
    def __init__(self, input_dim=3, hidden_dim=100, output_dim=1, dropout=0.2):
        super(LSTMModel, self).__init__()
        # Matches Keras sequence: LSTM(100) -> Drop -> LSTM(100) -> LSTM(100) -> LSTM(100) -> Drop -> Dense(1)
        self.lstm1 = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.lstm3 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.lstm4 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (Batch, SeqLen, InputDim)
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out, _ = self.lstm3(out)
        out, _ = self.lstm4(out)
        out = out[:, -1, :] # Take last timestep
        out = self.drop2(out)
        return self.fc(out)

def build_lstm(input_dim: int = 3) -> nn.Module:
    """Compatibility wrapper for Step 3 Trainer."""
    return LSTMModel(input_dim=input_dim)
