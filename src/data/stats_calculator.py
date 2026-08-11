import pandas as pd
import json
from pathlib import Path

def compute_dynamic_channel_stats(train_df: pd.DataFrame, output_path: str="data/processed/channel_stats.json"):
    print("Computing dynamic channel statistics from training window...")

    channel_stats = train_df.groupby('channel').agg(
        avg_click_rate = ('clicked','mean'),
        median_cost = ('cost','median'),
        interaction_count = ('channel','count')
    ).reset_index()

    stats_dict = channel_stats.set_index('channel').to_dict(orient="index")
    Path(output_path).parent.mkdir(parent=True, exist_ok=True)

    with open(output_path,'w') as f:
        json.dump(stats_dict, f, indent=4)

    print(f"Channel stats exported to {output_path}")

    return stats_dict