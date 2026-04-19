import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNModel(nn.Module):
    """
    4-layer stacked Conv1D — FNSPID-exact sentiment architecture in PyTorch.
    """
    def __init__(self, input_dim=3, output_dim=1, dropout=0.2):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3)
        self.conv2 = nn.Conv1d(64,     32, kernel_size=3)
        self.conv3 = nn.Conv1d(32,     32, kernel_size=3)
        self.conv4 = nn.Conv1d(32,     32, kernel_size=3)
        self.pool  = nn.MaxPool1d(2)
        self.drop  = nn.Dropout(dropout)
        self.fc    = nn.Linear(32, output_dim)

    def forward(self, x):
        # x: (B, L, C) -> permute to (B, C, L)
        x = x.permute(0, 2, 1)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = self.drop(x)
        x = x.flatten(1)
        return self.fc(x)

def build_cnn(input_dim: int = 3) -> nn.Module:
    return CNNModel(input_dim=input_dim)
