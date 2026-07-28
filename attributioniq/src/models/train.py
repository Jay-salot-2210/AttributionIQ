"""
Training script for the AttributionIQ HAN model.

Trains on synthetic heterogeneous graph data, logs metrics to MLflow,
and saves the best model checkpoint.
"""
import os
import sys
import yaml
import torch
import torch.nn as nn
import numpy as np
import mlflow

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data.synthetic_graph import generate_synthetic_graph, save_graph
from src.models.han_model import AttributionHAN


def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "model_config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def compute_pos_weight(labels):
    """Dynamically compute pos_weight from actual label distribution."""
    num_pos = labels.sum().item()
    num_neg = len(labels) - num_pos
    if num_pos == 0:
        return torch.tensor(1.0)
    return torch.tensor(num_neg / num_pos)


def train():
    config = load_config()
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]

    data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
    model_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print("Generating synthetic graph data...")
    train_data, train_journeys = generate_synthetic_graph(
        num_users=data_cfg["num_users"],
        num_campaigns=data_cfg["num_campaigns"],
        tp_min=data_cfg["touchpoints_per_user_min"],
        tp_max=data_cfg["touchpoints_per_user_max"],
        conversion_rate=data_cfg["conversion_rate"],
        seed=42,
    )
    val_data, _ = generate_synthetic_graph(
        num_users=15,
        num_campaigns=data_cfg["num_campaigns"],
        seed=99,
    )

    save_graph(train_data, os.path.join(data_dir, "train_graph.pt"))
    save_graph(val_data, os.path.join(data_dir, "val_graph.pt"))

    print(f"Train: {int(train_data['user'].y.sum())}/{train_data['user'].num_nodes} conversions")
    print(f"Val:   {int(val_data['user'].y.sum())}/{val_data['user'].num_nodes} conversions")

    model = AttributionHAN(
        metadata=train_data.metadata(),
        hidden_dim=model_cfg["hidden_dim"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
    )

    labels = train_data["user"].y
    pos_weight = compute_pos_weight(labels)
    print(f"Computed pos_weight: {pos_weight.item():.2f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])

    mlflow_dir = os.path.join(os.path.dirname(__file__), "..", "..")
    db_path = os.path.abspath(os.path.join(mlflow_dir, "mlflow.db"))
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("AttributionIQ-HAN-v1")

    best_loss = float("inf")
    best_acc = 0.0

    with mlflow.start_run(run_name="han_prototype_v1"):
        mlflow.log_params({
            "hidden_dim": model_cfg["hidden_dim"],
            "num_layers": model_cfg["num_layers"],
            "num_heads": model_cfg["num_heads"],
            "dropout": model_cfg["dropout"],
            "lr": train_cfg["lr"],
            "epochs": train_cfg["epochs"],
            "num_users": data_cfg["num_users"],
            "num_campaigns": data_cfg["num_campaigns"],
            "pos_weight": pos_weight.item(),
        })

        for epoch in range(train_cfg["epochs"]):
            model.train()
            optimizer.zero_grad()

            logits, embeddings = model(train_data)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                preds = (torch.sigmoid(logits) > 0.5).float()
                acc = (preds == labels).float().mean().item()

            if epoch % 20 == 0 or epoch == train_cfg["epochs"] - 1:
                print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | Acc: {acc:.4f}")

            mlflow.log_metrics({"train_loss": loss.item(), "train_accuracy": acc}, step=epoch)

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_acc = acc
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "metadata": train_data.metadata(),
                    "config": model_cfg,
                    "epoch": epoch,
                    "loss": best_loss,
                    "accuracy": best_acc,
                }, os.path.join(model_dir, "best_model.pt"))

        model.eval()
        with torch.no_grad():
            val_logits, val_emb = model(val_data)
            val_loss = criterion(val_logits, val_data["user"].y).item()
            val_preds = (torch.sigmoid(val_logits) > 0.5).float()
            val_acc = (val_preds == val_data["user"].y).float().mean().item()

        mlflow.log_metrics({
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "best_train_loss": best_loss,
            "best_train_accuracy": best_acc,
        })

        print(f"\n{'='*50}")
        print(f"Training Complete!")
        print(f"Best Train Loss: {best_loss:.4f} | Best Train Acc: {best_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print(f"Model saved to: models/best_model.pt")
        print(f"MLflow tracking at: {mlflow_dir}")
        print(f"{'='*50}")


if __name__ == "__main__":
    train()
