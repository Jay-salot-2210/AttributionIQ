# AttributionIQ — End-to-End Data Pipeline (v3)

Complete walkthrough of all phases from raw data ingestion to final AI Copilot dashboard, including baseline benchmarking, graph-native explainability, containerized deployment, and MLOps.

---

> **🔄 What changed from v2 → v3, and why**
> - **Added Phase 0 (EDA)** — v2 jumped straight into modeling with no documented look at the data first; every serious pipeline starts here.
> - **Phase 1** — clarified that the train/val/test split (already an output in v2) must be **time-based, not random**, to avoid leakage in a sequential-journey problem.
> - **Phase 3** — fixed the hardcoded `pos_weight=24.0` to be **computed dynamically** from the actual class ratio (same principle v2 already applied to channel stats), and added MLflow + Optuna.
> - **Phase 4** — added **4C (graph-native explainability via GNNExplainer)**, **4D (baseline attribution benchmarking)**, and a validation step for choosing K in K-Means.
> - **Phase 5** — migrated Flask → FastAPI, added auth + rate limiting.
> - **Phase 6** — replaced the single Hugging Face/Mistral call with a **Groq → Gemini fallback chain** plus caching.
> - **Phase 7** — added three new dashboard pages (EDA, baseline comparison, monitoring).
> - **Added Phase 8 (Containerization & Deployment)** and **Phase 9 (MLOps: Testing, CI/CD & Monitoring)** — entirely new, since "production ready" was previously undefined for this project.

---

## Pipeline Overview (v3)

```
Phase 0  Exploratory Data Analysis
Phase 1  Data Ingestion & Dynamic Stats            (time-based split enforced)
Phase 2  Heterogeneous Graph Construction
Phase 3  HAN Training & Survival Layer              (dynamic pos_weight, MLflow, Optuna)
Phase 4  Decay Extraction, Clustering, Explainability & Baselines
           4A  Empirical Decay (λ)
           4B  Persona Clustering (silhouette-validated)
           4C  Graph-Native Explainability (GNNExplainer)      [NEW]
           4D  Baseline Attribution Benchmarking                [NEW]
Phase 5  Real-Time Inference API (FastAPI, auth, rate-limited)
Phase 6  Generative AI Copilot (Groq → Gemini fallback, cached)
Phase 7  Dashboard UI Compilation (10 panels)
Phase 8  Containerization & Deployment                          [NEW]
Phase 9  MLOps: Testing, CI/CD & Monitoring                      [NEW]
```

---

## Phase 0 — Exploratory Data Analysis (NEW)

**Notebook**: `notebooks/00_eda.ipynb`

**What happens**:
1. Inspects raw schema, missingness, and dtypes of the Criteo Attribution TSV.
2. Plots journey-length distribution (touchpoints per user) and time-span distribution (days from first touch to conversion/censor).
3. Quantifies the class imbalance precisely (this is where the real 96.8%-vs-3.2% figure used later in Phase 3 comes from — it is measured here, not assumed).
4. Visualizes per-channel click-through rate and cost distributions to sanity-check the "dynamic stats" that Phase 1 will compute at scale.

**Why this phase exists**: v2 had no documented data-inspection step. Every number quoted later (imbalance ratio, decay half-lives, cluster count) should be traceable back to something actually observed here, not asserted.

**Output**: `notebooks/00_eda.ipynb` (committed with rendered outputs, so it's readable without re-running).

---

## Phase 1 — Data Ingestion & Dynamic Stats

**Scripts**: `src/data/loader.py` & `src/data/stats_calculator.py`

**What happens**:
1. Reads Criteo Attribution TSV and applies standard dtype casting.
2. Identifies right-censored users (`conversion_timestamp == -1`).
3. **Dynamic Stats (v2 Innovation, retained)**: Scans the entire dataset to compute the genuine `avg_click_rate` and `avg_cost` for each distinct channel type. This replaces static placeholders, ensuring the graph learns from ground-truth financial dynamics.
4. **Time-based split (v3 fix)**: Users are split into train/val/test by **conversion/last-activity timestamp**, not randomly. A random split would leak future-channel-behavior patterns into training in a way that inflates offline metrics relative to real deployment — the model must be evaluated on journeys that are chronologically *after* the ones it trained on.

**Outputs**:
* `data/processed/journeys.pkl` (grouped sequence dictionaries)
* `data/processed/channel_stats.json` (dynamic touchpoint node features, computed on the training window only, then applied to val/test — never fit on data the model will later be evaluated against)

---

## Phase 2 — Heterogeneous Graph Construction

**Scripts**: `src/graph/node_builder.py` & `src/graph/edge_builder.py`

**What happens**:
Instead of a basic homogeneous graph, we build a `HeteroData` object in PyTorch Geometric to distinguish between different interaction types (e.g., viewing an ad vs. clicking a webinar link).

**User node features**:
`[num_touchpoints, total_cost, total_clicks, unique_channels, click_rate]`

**Touchpoint node features**:
Mapped directly from `channel_stats.json` computed in Phase 1 (train-window statistics only, per the leakage fix above).

**Edge Attributes**:
```python
edge_attrs.append([
    tp['timestamp_norm'],
    float(tp['clicked']),               # Distinguishes passive view vs. active click
    tp['cost'],
    days_before_conversion              # CRITICAL: used later for decay extraction (Phase 4A)
])
```

**Output**: `data/processed/train_graph.pt`, `val_graph.pt`, `test_graph.pt` (time-ordered split, as enforced in Phase 1)

---

## Phase 3 — HAN Training & Survival Layer

**Scripts**: `src/models/han_model.py` & `src/training/survival_trainer.py`

**What happens**:
1. The **Heterogeneous Attention Network (HAN)** performs message passing. It treats edges differently based on their semantics (clicks vs. views).
2. **Loss (v3 fix)**: `BCEWithLogitsLoss(pos_weight=neg_count/pos_count)`, where the ratio is **computed at runtime from the actual training-split label counts**, not hardcoded. (v2's hardcoded `24.0` didn't even match its own stated 96.8% imbalance figure — 96.8/3.2 ≈ 30.25 — so this also fixes a real internal inconsistency, not just a style preference.)
3. The network outputs 32-dimensional user embeddings and per-edge attention weights ($\alpha$).
4. Embeddings are directly passed to **DeepSurv** (our neural Cox model), trained with the **Cox partial-likelihood loss** — a separate loss from the BCE classifier above, since the two heads answer different questions (will they convert vs. when will they convert) — to predict time-to-conversion, handling right-censored data accurately.
5. **Experiment tracking (NEW)**: every run — hyperparameters, loss curves, final AUC/PR-AUC/C-index — is logged to **MLflow**, and hyperparameters (hidden dim, number of GAT heads, learning rate, dropout) are tuned via **Optuna** rather than picked by hand.
6. **Evaluation metrics (v3 addition, previously unstated)**: ROC-AUC and **PR-AUC** (PR-AUC matters more than ROC-AUC here given the ~97/3 imbalance) for the classifier head; **concordance index (C-index)** for the DeepSurv head.

**Saved Outputs**:
* `data/processed/best_han_model.pt`
* `data/processed/attention_weights.pt`
* `data/processed/train_embeddings.pt`
* `mlruns/` (MLflow run history: metrics, params, artifacts per experiment)

---

## Phase 4 — Decay Extraction, Behavioral Clustering, Explainability & Baselines

### Step 4A — Empirical Decay ($\lambda$)
**Script**: `src/decay/curve_fitter.py`
Analyzes the attention weights against the `days_before_conversion` edge attribute. It fits an $e^{-\lambda t}$ exponential decay curve per channel to extract the exact half-life of marketing influence (e.g., Webinar half-life = 46 days, WhatsApp = 2 days).
**Output**: `data/results/decay_constants.csv`

### Step 4B — Persona Clustering (now statistically validated)
**Scripts**: `src/clustering/pca_reducer.py`, `src/clustering/cluster_validator.py` *(NEW)*, `src/clustering/persona_builder.py`
1. Loads the 32-dim user embeddings outputted by the HAN.
2. Applies **PCA** to compress them down to 3 principal components.
3. **(NEW)** `cluster_validator.py` sweeps K from 2–10 and reports **silhouette score** and an elbow plot of inertia, so the final choice of K is justified rather than assumed.
4. Applies **K-Means clustering** at the validated K to group users (e.g., identifying "High-Velocity Retail Buyers" vs. "Cautious Long-Cycle Researchers").
**Output**: `data/processed/pca_clusters.pkl` (now including the silhouette-score justification alongside the fitted model)

### Step 4C — Graph-Native Explainability (NEW)
**Script**: `src/explainability/gnn_explainer.py`
1. Applies PyTorch Geometric's native **`GNNExplainer`** (or `CaptumExplainer`) directly to the trained HAN, identifying which specific edges and subgraphs drove an individual prediction — a method built for graph attention structures, rather than adapting a tabular/image tool (generic SHAP) to a graph.
2. `src/explainability/shap_wrapper.py` runs SHAP as a **secondary**, more familiar feature-level view for non-technical stakeholders (e.g., in the LLM Copilot's prompt context), but GNNExplainer's edge-level output is the primary interpretability claim.
**Output**: per-user explanation subgraphs, consumed by both the dashboard (Phase 7) and the Copilot (Phase 6).

### Step 4D — Baseline Attribution Benchmarking (NEW)
**Scripts**: `src/baselines/last_click.py`, `src/baselines/linear_time_decay.py`, `src/baselines/markov_chain.py`
1. Runs three standard, non-graph attribution methods on the **identical held-out test split** used to evaluate the HAN model: Last-Click, Linear/simple Time-Decay, and Markov-chain removal-effect.
2. Compares all four methods (HAN+DeepSurv plus the three baselines) on log-loss, PR-AUC, and — critically — the resulting **budget reallocation delta**: how differently each method would split a fixed marketing budget across channels.
**Why this step matters**: this is the number that answers "why build this instead of using a spreadsheet Markov model?" It converts the project from "here's a sophisticated model" to "here's a sophisticated model, and here's the measured lift."
**Output**: `data/results/baseline_comparison.csv`

---

## Phase 5 — Real-Time Inference API (FastAPI, migrated from Flask)

**Scripts**: `api/main.py`, `api/routes.py`, `api/auth.py`, `api/middleware.py`

**What happens**:
Proves production ML engineering capability by wrapping the model in a real web service.
1. Spins up a **FastAPI** app served by **Uvicorn** (async, with native Pydantic validation and auto-generated OpenAPI/Swagger docs at `/docs` — none of which Flask provides natively).
2. Loads `best_han_model.pt` into memory once at startup for fast inference.
3. Exposes `POST /score_journey`, `POST /recommend`, and a **`GET /health`** endpoint *(NEW)* for uptime checks.
4. **(NEW)** Requests require a simple API-key header (`api/auth.py`), and are rate-limited via `slowapi` (`api/middleware.py`) — the minimum security posture expected of anything calling itself production-ready, even a demo.

**Example JSON Request Payload** (unchanged from v2):
```json
{
  "user_id": "U992",
  "touchpoints": [
    {"channel": 2, "cost": 0.15, "clicked": 1, "days_ago": 12},
    {"channel": 4, "cost": 0.80, "clicked": 0, "days_ago": 2}
  ]
}
```
**Example JSON Response**:
```json
{
  "conversion_probability": 0.84,
  "hazard_score": 1.2,
  "persona_cluster": 2
}
```

---

## Phase 6 — Generative AI Copilot Integration (corrected provider)

**Scripts**: `src/copilot/llm_agent.py`, `src/copilot/providers.py` *(NEW)*

**What happens**:
Bridges the gap between math and business strategy.
1. Ingests the mathematical outputs (`decay_constants.csv`, `baseline_comparison.csv`, optimal budget splits, GNNExplainer/SHAP values).
2. Formats a context-rich prompt securely, with the API key loaded from `.env` via `python-dotenv`.
3. **(v3 fix)** Calls **Groq** (Llama 3.1 8B / 3.3 70B) as the primary provider — fast, generous free tier. If Groq is rate-limited, `providers.py` falls back to **Google Gemini's** free tier. Hugging Face Serverless is kept only as an optional tertiary fallback, since HF's own documentation states it isn't meant for production traffic.
4. **(NEW)** Identical prompts are cached (`functools.lru_cache` / `diskcache`) to avoid redundant calls when a user revisits the same journey in the dashboard.
5. Asks the model to act as a fractional CMO and translate the matrix weights — now including the baseline-lift numbers from Phase 4D — into a plain-English marketing calendar and budget reallocation strategy.

**Output**: `data/results/copilot_strategies.txt` (or streams directly to the UI).

---

## Phase 7 — Dashboard UI Compilation

**Trigger**: `streamlit run dashboard/app.py`

**What happens**:
The dashboard grows from 9 panels to **11 panels**, tying the entire project together into a single interactive product.

**Key Highlight Pages**:
* **Page 0 — EDA (NEW)**: renders the Phase 0 notebook's key distributions directly in the app for reviewers who won't open Jupyter.
* **Page 3 (Decay Curves)**: Interactive multi-line Plotly chart showing the fading influence of different channels.
* **Page 5 (Persona Clusters)**: 3D interactive `plotly.graph_objects.Scatter3d` rendering the PCA-reduced user embeddings, colored by their (now silhouette-validated) K-Means cluster.
* **Page 7 (Copilot Chat)**: Streamlit chat UI (`st.chat_message`) allowing the user to literally "chat with their model's findings" via the Groq/Gemini-backed Copilot.
* **Page 8 (Live API Sandbox)**: A form to manually add touchpoints to a dummy customer journey, hit the FastAPI endpoint (with the API key wired in behind the scenes), and watch the conversion probability update in real-time.
* **Page 9 — Baseline Comparison (NEW)**: Side-by-side bar chart of HAN+DeepSurv vs. Last-Click, Linear, and Markov attribution — the single most important slide in a viva or stakeholder demo.
* **Page 10 — Monitoring (NEW)**: Live drift metrics (Evidently) comparing recent API prediction inputs against the training distribution, flagging when the model may need retraining.

---

## Phase 8 — Containerization & Deployment (NEW)

**Files**: `Dockerfile`, `docker-compose.yml`

**What happens**:
1. A multi-stage `Dockerfile` builds a lightweight image containing the trained model artifacts, the FastAPI service, and the Streamlit dashboard.
2. `docker-compose.yml` orchestrates the API and dashboard as separate services on a shared network, plus an optional local Redis container for the copilot's response cache.
3. The containerized app is pushed to a **Hugging Face Space (Docker SDK)** on its free CPU-basic tier (2 vCPU / 16GB RAM) — turning "it runs on my laptop" into a live, shareable HTTPS URL at $0 cost, deployed via a simple `git push`.

**Why this phase exists**: "production ready" without a deployment target is just a claim. This phase makes it verifiable — anyone can open the link.

**Output**: a public (or unlisted) Hugging Face Space URL serving the live dashboard and API.

---

## Phase 9 — MLOps: Testing, CI/CD & Monitoring (NEW)

**Files**: `tests/`, `.github/workflows/ci.yml`, `src/monitoring/drift_detector.py`

**What happens**:
1. `pytest` covers the data loader, graph builder, baseline models, and the FastAPI endpoints (via `TestClient`) — checking schema validation, auth rejection on missing keys, and rate-limit behavior.
2. `ruff` lints the codebase for style and common errors.
3. **GitHub Actions** (`ci.yml`) runs lint + tests automatically on every push and pull request — free for public repos — so a broken commit is caught before it reaches the deployed Space.
4. In production, `src/monitoring/drift_detector.py` uses **Evidently** to periodically compare the feature distribution of live `/score_journey` requests against the Phase 1 training distribution, surfacing drift on Dashboard Page 10 before it silently degrades predictions.

**Why this phase exists**: this is the difference between "a model that worked once in a notebook" and "a system someone could actually operate" — which is the bar "production ready" implies.
