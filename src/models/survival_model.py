import torch
import torch.nn as nn

class DeepSurv(nn.Module):
    def __init__(self, input_dim=32, hidden_dim=16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim,1)
        )

    def forward(self,user_embeddings):
        hazard_score = self.network(user_embeddings)
        return hazard_score
