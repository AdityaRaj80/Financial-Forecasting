import torch
import torch.nn as nn

class RNNModel(nn.Module):
    """
    3-layer stacked RNN — FNSPID-exact architecture in PyTorch.
    """
    def __init__(self, input_dim=3, hidden_dim=100, output_dim=1, dropout=0.2):
        super(RNNModel, self).__init__()
        self.rnn1 = nn.RNN(input_dim, hidden_dim, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.rnn2 = nn.RNN(hidden_dim, hidden_dim, batch_first=True)
        self.rnn3 = nn.RNN(hidden_dim, hidden_dim, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.rnn1(x)
        out = self.drop1(out)
        out, _ = self.rnn2(out)
        out, _ = self.rnn3(out)
        out = out[:, -1, :]
        out = self.drop2(out)
        return self.fc(out)

def build_rnn(input_dim: int = 3) -> nn.Module:
    return RNNModel(input_dim=input_dim)
