"""
Synthetic Heterogeneous Graph Generator for AttributionIQ.

Generates a marketing attribution graph with three node types (User, Touchpoint, Campaign)
and two edge types (interacted, belongs_to). Designed to simulate multi-touch financial
marketing journeys for training the HAN model.
"""
import os
import random
import numpy as np
import torch
from torch_geometric.data import HeteroData

CHANNEL_MAP = {
    0: "Webinar",
    1: "Email Drip",
    2: "WhatsApp Nudge",
    3: "LinkedIn Article",
    4: "Display Ad",
}

CHANNEL_PROFILES = {
    0: {"avg_cost": 2.50, "avg_ctr": 0.15, "influence_strength": 0.8},
    1: {"avg_cost": 0.30, "avg_ctr": 0.08, "influence_strength": 0.5},
    2: {"avg_cost": 0.05, "avg_ctr": 0.25, "influence_strength": 0.3},
    3: {"avg_cost": 1.20, "avg_ctr": 0.06, "influence_strength": 0.6},
    4: {"avg_cost": 0.80, "avg_ctr": 0.03, "influence_strength": 0.2},
}


def generate_synthetic_graph(
    num_users=50,
    num_campaigns=5,
    tp_min=3,
    tp_max=8,
    conversion_rate=0.30,
    seed=42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    user_features = []
    touchpoint_features = []
    campaign_features = []

    user_to_tp_src, user_to_tp_dst = [], []
    tp_to_camp_src, tp_to_camp_dst = [], []

    tp_idx = 0
    user_journeys = {}

    for camp_id in range(num_campaigns):
        profile = CHANNEL_PROFILES[camp_id]
        campaign_features.append([
            profile["avg_cost"],
            profile["avg_ctr"],
            profile["influence_strength"],
            float(camp_id),
        ])

    for user_id in range(num_users):
        num_tps = random.randint(tp_min, tp_max)
        total_cost = 0.0
        total_clicks = 0
        channels_seen = set()
        journey_influence = 0.0

        journey_tps = []
        for t in range(num_tps):
            camp_id = random.randint(0, num_campaigns - 1)
            profile = CHANNEL_PROFILES[camp_id]

            cost = max(0.01, np.random.normal(profile["avg_cost"], profile["avg_cost"] * 0.3))
            clicked = 1 if random.random() < profile["avg_ctr"] else 0
            days_before = max(1, int(np.random.exponential(30)))
            timestamp_norm = 1.0 - (days_before / 90.0)

            influence = profile["influence_strength"] * (1.0 if clicked else 0.3)
            decay = np.exp(-0.05 * days_before)
            journey_influence += influence * decay

            touchpoint_features.append([
                cost,
                float(clicked),
                timestamp_norm,
                float(days_before),
                float(camp_id),
            ])

            user_to_tp_src.append(user_id)
            user_to_tp_dst.append(tp_idx)

            tp_to_camp_src.append(tp_idx)
            tp_to_camp_dst.append(camp_id)

            total_cost += cost
            total_clicks += clicked
            channels_seen.add(camp_id)
            journey_tps.append(tp_idx)
            tp_idx += 1

        ctr = total_clicks / num_tps if num_tps > 0 else 0
        user_features.append([
            float(num_tps),
            total_cost,
            float(total_clicks),
            float(len(channels_seen)),
            ctr,
        ])

        conv_prob = 1.0 / (1.0 + np.exp(-(journey_influence - 1.5)))
        noise = np.random.normal(0, 0.05)
        conv_prob = np.clip(conv_prob + noise, 0, 1)
        user_journeys[user_id] = {
            "touchpoints": journey_tps,
            "conversion_prob": conv_prob,
        }

    labels = []
    for uid in range(num_users):
        p = user_journeys[uid]["conversion_prob"]
        if uid < int(num_users * conversion_rate):
            labels.append(1.0)
        else:
            labels.append(1.0 if random.random() < p else 0.0)

    data = HeteroData()

    data["user"].x = torch.tensor(user_features, dtype=torch.float)
    data["user"].y = torch.tensor(labels, dtype=torch.float)
    data["user"].num_nodes = num_users

    data["touchpoint"].x = torch.tensor(touchpoint_features, dtype=torch.float)
    data["touchpoint"].num_nodes = tp_idx

    data["campaign"].x = torch.tensor(campaign_features, dtype=torch.float)
    data["campaign"].num_nodes = num_campaigns

    data["user", "interacted", "touchpoint"].edge_index = torch.tensor(
        [user_to_tp_src, user_to_tp_dst], dtype=torch.long
    )
    data["touchpoint", "belongs_to", "campaign"].edge_index = torch.tensor(
        [tp_to_camp_src, tp_to_camp_dst], dtype=torch.long
    )

    data["touchpoint", "rev_interacted", "user"].edge_index = torch.tensor(
        [user_to_tp_dst, user_to_tp_src], dtype=torch.long
    )
    data["campaign", "rev_belongs_to", "touchpoint"].edge_index = torch.tensor(
        [tp_to_camp_dst, tp_to_camp_src], dtype=torch.long
    )

    return data, user_journeys


def save_graph(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(data, path)


def load_graph(path):
    return torch.load(path, weights_only=False)


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
    os.makedirs(base_dir, exist_ok=True)

    train_data, train_journeys = generate_synthetic_graph(num_users=50, seed=42)
    val_data, val_journeys = generate_synthetic_graph(num_users=15, seed=99)

    save_graph(train_data, os.path.join(base_dir, "train_graph.pt"))
    save_graph(val_data, os.path.join(base_dir, "val_graph.pt"))

    print(f"Train graph: {train_data}")
    print(f"  Users: {train_data['user'].num_nodes}")
    print(f"  Touchpoints: {train_data['touchpoint'].num_nodes}")
    print(f"  Campaigns: {train_data['campaign'].num_nodes}")
    print(f"  Conversions: {int(train_data['user'].y.sum())}/{train_data['user'].num_nodes}")
    print(f"\nVal graph: {val_data}")
    print(f"  Users: {val_data['user'].num_nodes}")
    print(f"\nSaved to {base_dir}")
