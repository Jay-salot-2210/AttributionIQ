"""
Heterogeneous Attention Network (HAN) for Marketing Attribution.

Uses PyG's SAGEConv on heterogeneous data to learn user embeddings that predict
conversion probability. Designed for the AttributionIQ pipeline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, to_hetero


class HomogeneousGNN(nn.Module):
    """Base homogeneous GNN that gets converted to heterogeneous via to_hetero."""

    def __init__(self, in_channels, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        self.convs.append(SAGEConv(in_channels, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))
        self.dropouts.append(nn.Dropout(dropout))

        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.dropouts.append(nn.Dropout(dropout))

    def forward(self, x, edge_index):
        for conv, norm, drop in zip(self.convs, self.norms, self.dropouts):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.elu(x)
            x = drop(x)
        return x


class AttributionHAN(nn.Module):
    """
    Heterogeneous Attention Network for conversion prediction.

    Wraps a homogeneous GNN via PyG's `to_hetero` to handle the
    User/Touchpoint/Campaign heterogeneous graph structure.
    """

    def __init__(self, metadata, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.user_lin = nn.Linear(5, hidden_dim)
        self.tp_lin = nn.Linear(5, hidden_dim)
        self.camp_lin = nn.Linear(4, hidden_dim)

        base_model = HomogeneousGNN(
            in_channels=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.gnn = to_hetero(base_model, metadata, aggr="mean")

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, data):
        x_dict = {
            "user": self.user_lin(data["user"].x),
            "touchpoint": self.tp_lin(data["touchpoint"].x),
            "campaign": self.camp_lin(data["campaign"].x),
        }

        edge_index_dict = {
            key: data[key].edge_index
            for key in data.edge_types
        }

        embeddings = self.gnn(x_dict, edge_index_dict)

        user_emb = embeddings["user"]
        logits = self.classifier(user_emb).squeeze(-1)

        return logits, user_emb

    def get_embeddings(self, data):
        with torch.no_grad():
            _, embeddings = self.forward(data)
        return embeddings
