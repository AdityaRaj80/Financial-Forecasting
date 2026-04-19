import torch
import torch.nn as nn

class GRUModel(nn.Module):
    """
    4-layer stacked GRU — FNSPID-exact architecture in PyTorch.
    """
    def __init__(self, input_dim=3, hidden_dim=100, output_dim=1, dropout=0.2):
        super(GRUModel, self).__init__()
        self.gru1 = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gru3 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gru4 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.gru1(x)
        out = self.drop1(out)
        out, _ = self.gru2(out)
        out, _ = self.gru3(out)
        out, _ = self.gru4(out)
        out = out[:, -1, :]
        out = self.drop2(out)
        return self.fc(out)

def build_gru(input_dim: int = 3) -> nn.Module:
    return GRUModel(input_dim=input_dim)
