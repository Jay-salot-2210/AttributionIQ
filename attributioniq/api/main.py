"""
FastAPI backend for AttributionIQ.

Single API that loads the trained HAN model, runs GNNExplainer-based
attribution on demand, and optionally generates LLM strategy summaries.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import AttributionRequest, AttributionResponse, HealthResponse
from src.models.han_model import AttributionHAN
from src.explainability.explainer import compute_attribution_weights
from src.copilot.llm_copilot import generate_strategy
from src.data.synthetic_graph import load_graph, generate_synthetic_graph

app = FastAPI(
    title="AttributionIQ API",
    description="Graph-based marketing attribution intelligence. "
                "Accepts a user ID, runs inference through a Heterogeneous Attention Network, "
                "and returns per-channel attribution weights with optional LLM strategy insights.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
graph_data = None


@app.on_event("startup")
def load_model():
    global model, graph_data

    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(PROJECT_ROOT, "models", "best_model.pt")
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "train_graph.pt")
    print(f"Looking for model at: {model_path}")
    print(f"Looking for data at: {data_path}")

    if os.path.exists(data_path):
        graph_data = load_graph(data_path)
    else:
        print("No saved graph found. Generating synthetic data...")
        graph_data, _ = generate_synthetic_graph(num_users=50, seed=42)

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, weights_only=False)
        model = AttributionHAN(
            metadata=checkpoint["metadata"],
            hidden_dim=checkpoint["config"]["hidden_dim"],
            num_layers=checkpoint["config"]["num_layers"],
            dropout=checkpoint["config"]["dropout"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        print(f"Model loaded from {model_path}")
    else:
        print("WARNING: No trained model found. Train the model first with: python src/models/train.py")
        model = AttributionHAN(
            metadata=graph_data.metadata(),
            hidden_dim=64,
            num_layers=2,
            dropout=0.3,
        )
        model.eval()


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        total_users=graph_data["user"].num_nodes if graph_data is not None else 0,
    )


@app.post("/attribute", response_model=AttributionResponse)
def run_attribution(request: AttributionRequest):
    if model is None or graph_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    if request.user_id >= graph_data["user"].num_nodes:
        raise HTTPException(
            status_code=404,
            detail=f"User {request.user_id} not found. Valid range: 0-{graph_data['user'].num_nodes - 1}",
        )

    result = compute_attribution_weights(model, graph_data, request.user_id)

    strategy_summary = None
    llm_provider = None

    if request.include_strategy:
        strategy_summary, llm_provider = generate_strategy(result)

    return AttributionResponse(
        user_id=result["user_id"],
        conversion_probability=result["conversion_probability"],
        attribution_weights=result["attribution_weights"],
        strategy_summary=strategy_summary,
        llm_provider=llm_provider,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
