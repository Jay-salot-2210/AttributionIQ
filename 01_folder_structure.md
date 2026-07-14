# AttributionIQ — Project Folder Structure (v3)

> **🔄 What changed from v2 → v3, and why**
> - **`.github/workflows/`, `tests/`** — v2 had zero automated testing or CI. Added so every push is linted and tested for free via GitHub Actions.
> - **`.env.example`, removed hardcoded secrets** — API keys (Groq/Gemini) must never be committed; `.env` is git-ignored, `.env.example` documents required variables.
> - **`src/baselines/`** — new module implementing Last-Click, Linear/Time-Decay, and Markov Chain attribution, so the HAN model has something concrete to beat.
> - **`src/explainability/`** — new module using PyTorch Geometric's native `GNNExplainer`, more appropriate for a graph model than a generic SHAP wrapper (kept SHAP as a secondary lens, not the primary one).
> - **`src/monitoring/`** — new module for drift detection on live API predictions (Evidently).
> - **`src/clustering/cluster_validator.py`** — new file; v2 picked a K-Means `k` with no justification. This adds silhouette-score/elbow validation.
> - **`notebooks/`** — new; EDA and baseline-model exploration now have a documented, reviewable home instead of being implicit.
> - **`configs/`** — new; hyperparameters now live in YAML, not hardcoded inside scripts (also enables Optuna sweeps).
> - **`Dockerfile`, `docker-compose.yml`** — new; containerizes the API + dashboard for reproducible, free deployment (Hugging Face Spaces, Docker SDK).
> - **`dvc.yaml`, `data/raw.dvc`** — new; versions the dataset and processed artifacts alongside Git without bloating the repo.
> - **`mlruns/`** — new; local MLflow experiment tracking store (git-ignored, regenerated per run).
> - **`api/app.py` → `api/main.py`** — renamed to reflect the Flask→FastAPI migration (see tech stack doc); added `auth.py` and `middleware.py` for API-key auth and rate limiting.
> - **`MODEL_CARD.md`** — new; documents intended use, training data caveats (see problem statement §1.1), and limitations — standard practice for any deployed ML model.
> - **`requirements-dev.txt`** — new; separates dev-only tooling (pytest, ruff, mlflow-skinny) from runtime dependencies.

```text
attributioniq/
│
├── .github/
│   └── workflows/
│       └── ci.yml                      # NEW: lint (ruff) + pytest on every push/PR, free on GitHub Actions
│
├── .env.example                        # NEW: template for GROQ_API_KEY, GEMINI_API_KEY, API_SECRET_KEY
├── .gitignore                          # Excludes .env, mlruns/, __pycache__, data/raw (tracked via DVC instead)
├── .dvc/                                # NEW: DVC internal config (data version control)
├── dvc.yaml                             # NEW: defines tracked data/model artifact pipeline stages
│
├── configs/                             # NEW
│   ├── model_config.yaml               # HAN/DeepSurv hyperparameters + Optuna search space
│   └── logging_config.yaml             # Structured logging setup (used by api/ and src/)
│
├── api/
│   ├── main.py                         # RENAMED from app.py: FastAPI entrypoint (replaces Flask)
│   ├── routes.py                       # Endpoint definitions (/score_journey, /recommend, /health)
│   ├── schemas.py                      # Pydantic v2 models for request/response validation
│   ├── auth.py                         # NEW: simple API-key header authentication
│   └── middleware.py                   # NEW: rate limiting (slowapi) + request logging
│
├── data/
│   ├── raw/
│   │   └── criteo_attribution.tsv
│   ├── raw.dvc                         # NEW: DVC pointer file (raw data versioned, not committed to git)
│   ├── processed/
│   │   ├── channel_stats.json          # Dynamically computed avg_click_rate & avg_cost per channel
│   │   ├── train_graph.pt / val_graph.pt / test_graph.pt   # Time-based split (see pipeline doc, Phase 2)
│   │   ├── pca_clusters.pkl            # Saved KMeans model + PCA transformer + chosen-k justification
│   │   └── attention_weights.pt
│   └── results/
│       ├── decay_constants.csv
│       ├── baseline_comparison.csv     # NEW: HAN+DeepSurv vs. Last-Click/Linear/Markov metrics
│       └── copilot_strategies.txt      # Generated plain-English LLM recommendations
│
├── notebooks/                           # NEW
│   ├── 00_eda.ipynb                    # Missingness, channel/journey-length distributions, class balance
│   └── 01_baseline_models_eval.ipynb   # Baseline attribution exploration and sanity checks
│
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   └── stats_calculator.py         # Computes dynamic channel statistics (removes static placeholders)
│   │
│   ├── graph/
│   │   ├── node_builder.py             # Uses dynamic channel_stats.json for touchpoint features
│   │   └── graph_assembler.py          # Assembles HeteroData object; enforces time-based split
│   │
│   ├── models/
│   │   ├── han_model.py                # Heterogeneous Attention Network architecture
│   │   └── survival_model.py           # DeepSurv (Cox partial-likelihood loss)
│   │
│   ├── baselines/                       # NEW module
│   │   ├── last_click.py               # 100%-credit-to-final-touch baseline
│   │   ├── linear_time_decay.py        # Equal-split and exponential time-decay baselines
│   │   └── markov_chain.py             # Removal-effect Markov attribution (industry standard baseline)
│   │
│   ├── clustering/
│   │   ├── pca_reducer.py              # Reduces 32-dim GNN embeddings to 3D via PCA
│   │   ├── cluster_validator.py        # NEW: silhouette score / elbow method to pick optimal k
│   │   └── persona_builder.py          # K-Means clustering on reduced, validated embeddings
│   │
│   ├── explainability/                  # NEW module
│   │   ├── gnn_explainer.py            # PyG-native GNNExplainer / CaptumExplainer (primary)
│   │   └── shap_wrapper.py             # Generic SHAP DeepExplainer (secondary, feature-level view)
│   │
│   ├── copilot/
│   │   ├── llm_agent.py                # Provider-agnostic orchestration + fallback chain + caching
│   │   ├── providers.py                # NEW: Groq / Gemini / (optional) HF adapter classes
│   │   └── prompt_templates.py         # Context structures injecting decay, baseline-lift, SHAP data
│   │
│   ├── monitoring/                      # NEW module
│   │   └── drift_detector.py           # Evidently-based feature/prediction drift checks on live API data
│   │
│   └── attribution/
│       └── budget_optimizer.py
│
├── dashboard/
│   ├── app.py
│   └── pages/
│       ├── 0_eda.py                    # NEW: data quality & distribution overview
│       ├── 1_overview.py
│       ├── 5_persona_clusters.py       # 3D interactive Plotly scatter of validated PCA clusters
│       ├── 6_budget_optimizer.py
│       ├── 7_copilot_chat.py           # Conversational interface with the LLM Copilot
│       ├── 8_real_time_api.py          # Interface to test the FastAPI inference endpoint
│       ├── 9_baseline_comparison.py    # NEW: HAN+DeepSurv vs. baselines, side-by-side
│       └── 10_monitoring.py            # NEW: live drift metrics from src/monitoring
│
├── tests/                               # NEW
│   ├── test_data_loader.py
│   ├── test_graph_builder.py
│   ├── test_baselines.py
│   ├── test_api.py                     # FastAPI TestClient — schema + auth + rate-limit checks
│   └── test_cluster_validator.py
│
├── Dockerfile                           # NEW: single image serving both API and dashboard (multi-stage)
├── docker-compose.yml                   # NEW: orchestrates api + dashboard (+ optional local Redis cache)
├── mlruns/                               # NEW: local MLflow tracking store (git-ignored)
│
├── requirements.txt                     # Runtime dependencies only
├── requirements-dev.txt                 # NEW: pytest, ruff, mlflow, optuna, jupyter
├── MODEL_CARD.md                        # NEW: intended use, training data caveats, known limitations
└── README.md
```
