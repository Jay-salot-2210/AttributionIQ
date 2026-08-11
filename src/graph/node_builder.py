import pandas as pd
import json
import torch
import numpy as np

def build_user_nodes(df: pd.DataFrame):
    user_group = df.groupby('user_id')
    features = user_group.agg(
        num_touchpoint=('channel','count'),
        total_cost=('cost','sum'),
        total_click=('clicked','sum'),
        unique_channels=('channel','nunique')
    )

    features['click_rate'] = features['total_click'] / features['num_touchpoints']

    user_tensor = torch.tensor(features.values, dtype=torch.float)
    user_mapping = {uid: idx for idx,uid in enumerate(features.index)}

    return user_tensor, user_mapping

def build_touchpoint_nodes(stats_path: str, unique_channels: list):
    with open(stats_path,'r') as f:
        channel_stats = json.load(f)

    feature_list=[]
    channel_mapping={}

    for idx, channel in enumerate(unique_channels):
        channel_mapping[channel] = idx
        str_channel = str(channel)

        if str_channel in channel_stats:
            stats = channel_stats[str_channel]
            feature_list.append([stats['avg_click_rate'], stats.get('median_cost', stats.get('avg_cost')),stats['interaction_count']])
        else:
            feature_list.append([0.0,0.0,0.0])
    touchpoint_tensor = torch.tensor(feature_list, dtype=torch.float)
    return touchpoint_tensor, channel_mapping