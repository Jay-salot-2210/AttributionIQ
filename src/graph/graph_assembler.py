import torch
import pandas as pd
from torch_geometric.data import HeteroData
from src.graph.node_builder import build_user_nodes, build_touchpoint_nodes

def assemeble_hetero_graph(df: pd.DataFrame, stats_path: str):
    data = HeteroData()

    # building Nodes
    unique_channels = sorted(df['channel'].unique().tolist())
    user_tensor,user_mapping = build_user_nodes(df)
    touchpoint_tensor,channel_mapping = build_touchpoint_nodes(stats_path, unique_channels)

    data['user'].x = user_tensor
    data['touchpoint'].x = touchpoint_tensor

    #building edges
    user_indices = [user_mapping[uid] for uid in df['user_id']]
    touchpoint_indices = [channel_mapping[cid] for cid in df['channel']]

    data['user', 'interacts','touchpoint'].edge_index = torch.tensor([user_indices,touchpoint_indices], dtype = torch.long)

    max_ts = df['timestamp'].max()
    df['timestamp_norm']=df['timestamp']/max_ts if max_ts> 0 else 0
    edge_attr = df[['timestamp_norm','clicked','cost','days_before_conversion']].values
    data['user','interacts','touchpoint'].edge_attr = torch.tensor(edge_attr,dtype=torch.float) 

    #label and survival info
    user_labels_df = df.drop_duplicates(subset=['user_id'],keep='last').set_index('user_id')
    user_labels_df = user_labels_df.reindex(user_mapping.keys())

    #classify head target if they converted?
    data['user'].y = torch.tensor(user_labels_df['conversion_status'].values, dtype=torch.float)
    data['user'].time = torch.tensor(user_labels_df['time_to_event'].values,dtype= torch.float)

    return data