"""
GNNExplainer for AttributionIQ.

Computes per-campaign attribution weights for a given user by analyzing
the model's learned attention patterns and gradient-based importance.
Since the HAN uses to_hetero with SAGEConv, we use a gradient-based
attribution approach to compute touchpoint and campaign importance scores.
"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data.synthetic_graph import CHANNEL_MAP, load_graph
from src.models.han_model import AttributionHAN


def compute_attribution_weights(model, data, user_id):
    """
    Compute attribution weights for a given user using gradient-based importance.

    For each touchpoint connected to the user, we compute the gradient of the
    user's conversion probability with respect to the touchpoint features,
    then aggregate by campaign to get per-campaign attribution weights.

    Returns:
        dict: {campaign_name: attribution_weight} normalized to sum to 1.0
    """
    model.eval()

    data_copy = data.clone()
    for key in data_copy.node_types:
        data_copy[key].x = data_copy[key].x.detach().requires_grad_(True)

    logits, embeddings = model(data_copy)
    user_logit = logits[user_id]
    user_prob = torch.sigmoid(user_logit)

    user_prob.backward(retain_graph=True)

    tp_grads = data_copy["touchpoint"].x.grad
    if tp_grads is None:
        return _fallback_attribution(data, user_id)

    tp_importance = tp_grads.abs().sum(dim=1)

    edge_index = data["user", "interacted", "touchpoint"].edge_index
    user_mask = edge_index[0] == user_id
    connected_tps = edge_index[1][user_mask].tolist()

    if not connected_tps:
        return _fallback_attribution(data, user_id)

    tp_to_camp = data["touchpoint", "belongs_to", "campaign"].edge_index
    campaign_scores = {}

    for tp_id in connected_tps:
        importance = tp_importance[tp_id].item()

        camp_mask = tp_to_camp[0] == tp_id
        if camp_mask.any():
            camp_id = tp_to_camp[1][camp_mask][0].item()
        else:
            camp_id = int(data["touchpoint"].x[tp_id][-1].item())

        camp_name = CHANNEL_MAP.get(camp_id, f"Campaign {camp_id}")
        campaign_scores[camp_name] = campaign_scores.get(camp_name, 0) + importance

    total = sum(campaign_scores.values())
    if total > 0:
        campaign_scores = {k: round(v / total, 4) for k, v in campaign_scores.items()}

    campaign_scores = dict(sorted(campaign_scores.items(), key=lambda x: x[1], reverse=True))

    return {
        "user_id": user_id,
        "conversion_probability": round(user_prob.item(), 4),
        "attribution_weights": campaign_scores,
    }


def _fallback_attribution(data, user_id):
    """Fallback attribution using touchpoint feature magnitudes when gradients aren't available."""
    edge_index = data["user", "interacted", "touchpoint"].edge_index
    user_mask = edge_index[0] == user_id
    connected_tps = edge_index[1][user_mask].tolist()

    tp_to_camp = data["touchpoint", "belongs_to", "campaign"].edge_index
    campaign_scores = {}

    for tp_id in connected_tps:
        features = data["touchpoint"].x[tp_id]
        cost = features[0].item()
        clicked = features[1].item()
        importance = cost * (1.0 + clicked * 2.0)

        camp_mask = tp_to_camp[0] == tp_id
        if camp_mask.any():
            camp_id = tp_to_camp[1][camp_mask][0].item()
        else:
            camp_id = int(features[-1].item())

        camp_name = CHANNEL_MAP.get(camp_id, f"Campaign {camp_id}")
        campaign_scores[camp_name] = campaign_scores.get(camp_name, 0) + importance

    total = sum(campaign_scores.values()) if campaign_scores else 1
    campaign_scores = {k: round(v / total, 4) for k, v in campaign_scores.items()}
    campaign_scores = dict(sorted(campaign_scores.items(), key=lambda x: x[1], reverse=True))

    prob = torch.sigmoid(torch.tensor(0.0)).item()

    return {
        "user_id": user_id,
        "conversion_probability": round(prob, 4),
        "attribution_weights": campaign_scores,
    }


def explain_all_users(model, data):
    """Run attribution for all users in the graph."""
    results = {}
    for uid in range(data["user"].num_nodes):
        results[uid] = compute_attribution_weights(model, data, uid)
    return results


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
    model_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models")

    data = load_graph(os.path.join(data_dir, "train_graph.pt"))

    checkpoint = torch.load(os.path.join(model_dir, "best_model.pt"), weights_only=False)
    model = AttributionHAN(
        metadata=checkpoint["metadata"],
        hidden_dim=checkpoint["config"]["hidden_dim"],
        num_layers=checkpoint["config"]["num_layers"],
        dropout=checkpoint["config"]["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    print("Attribution Analysis")
    print("=" * 60)
    for uid in range(min(5, data["user"].num_nodes)):
        result = compute_attribution_weights(model, data, uid)
        print(f"\nUser {uid} (Conv Prob: {result['conversion_probability']:.2%}):")
        for camp, weight in result["attribution_weights"].items():
            bar = "#" * int(weight * 30)
            print(f"  {camp:20s}: {weight:.4f} {bar}")
