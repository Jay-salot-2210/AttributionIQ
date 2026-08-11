import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, to_hetero

class BaseGAT(nn.Module):
    def __init__(self, hidden_dim = 32 , out_dim=32, heads=4):
        super().__init__()
        self.conv1 = GATConv((-1,-1),hidden_dim,heads=heads, add_self_loops=False)
        self.conv2 = GATConv(hidden_dim*heads, out_dim,heads=1,add_self_loops=False)

    def forward(self,x,edge_index,edge_attr):
        x ,alpha1 = self.conv1(x,edge_index,edge_attr,return_attention_weights=True)
        x = torch.relu(x)
        x,alpha2 = self.conv2(x,edge_index,edge_attr,return_attention_weights=True)

        return x,alpha2

def create_han_model(metadata,hidden_dim=32,out_dim=32,heads=4):
    base_model = BaseGAT(hidden_dim,out_dim,heads)
    han_model = to_hetero(base_model,metadata,aggr='sum')
    return han_model