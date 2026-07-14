# AttributionIQ — Tech Stack Reference (v3)

Every technology used in the full system, organised by layer. Cost column shows free-tier viability. Layers 9–13 are new in v3.

> **🔄 What changed from v2 → v3, and why**
> 1. **LLM Copilot: Hugging Face Serverless (Mistral-7B) → Groq (primary) + Gemini (fallback).** I checked current documentation: Hugging Face's free Serverless Inference API is explicitly described by HF itself as *"not meant to be used for heavy production applications,"* with informal, unpublished rate limits and cold starts on less-popular models — Mistral-7B specifically is no longer a strong fit there, as the free tier now focuses on smaller CPU-friendly models. Groq's free tier, by contrast, gives ~30K tokens/minute on Llama 3.1 8B with sub-second latency, and is commonly paired with free Hugging Face Spaces deployments in current production tutorials. Gemini's free tier (a frontier model, permanent, no expiring credits) is added as a second fallback so the copilot doesn't go down if one provider rate-limits you.
> 2. **Flask → FastAPI.** You're already using Pydantic for schema validation — FastAPI has native Pydantic integration, built-in async support, and auto-generates OpenAPI/Swagger docs for free, none of which Flask gives you out of the box. This is a strict upgrade at zero extra cost.
> 3. **Fixed a hidden inconsistency:** v2 hardcoded `pos_weight=24.0` while separately stating the imbalance is 96.8%. Those two numbers don't match (96.8/3.2 ≈ 30.25, not 24). v2 already made "compute it from real data instead of guessing" its headline innovation for channel stats — this fix applies that same principle to the loss function.
> 4. **Added baseline attribution models** (Layer 9) — without this, there's no number to prove the HAN model is actually better than what already exists.
> 5. **Added MLOps layer** (Layers 10–13: experiment tracking, versioning, testing/CI, containerization/deployment) — required for anything calling itself "production ready."
> 6. **Swapped generic SHAP-on-GAT for PyG's native `GNNExplainer`** as the primary explainability tool (Layer 8), since it's purpose-built for graph attention structures rather than adapted from tabular/image use cases. SHAP is kept as a secondary, feature-level view.

---

## 1. Graph Construction

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **PyTorch Geometric (PyG)** | Building HeteroData graph objects, HAN/GAT layers | Industry standard for GNNs; native HeteroData support | $0 |
| **`torch-scatter`** | Aggregation operations during message passing | Required dependency for PyG | $0 |
| **`torch-sparse`** | Sparse adjacency matrix operations | Required dependency for PyG | $0 |
| **`networkx`** | Small subgraph visualisation in EDA | Standard Python graph library | $0 |

---

## 2. Deep Learning — HAN Model

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **PyTorch** | Full model definition, training loop | Industry standard DL framework | $0 |
| **`torch.nn.GATConv`** | Attention layers in Heterogeneous Network | Native implementation with `return_attention_weights=True` | $0 |
| **`torch.nn.BCEWithLogitsLoss`** | Loss for binary conversion prediction | `pos_weight` now **computed from the actual train-split class ratio at runtime**, not hardcoded — fixes the 24.0-vs-96.8% mismatch in v2 | $0 |
| **`torch.optim.Adam`** | Parameter optimisation | Standard for GNN training | $0 |
| **Optuna** *(NEW)* | Hyperparameter search (layers, hidden dim, LR, dropout) | Free, sample-efficient Bayesian search; integrates directly with the PyTorch training loop | $0 |
| **Google Colab** | GPU compute for model training | Free T4 GPU (15GB VRAM) | $0 |

---

## 3. Survival Analysis

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **`lifelines`** | CoxPHFitter, KaplanMeierFitter | Most complete Python survival analysis library | $0 |
| **`pycox`** | DeepSurv neural survival model | Official implementation for neural Cox models | $0 |
| **Custom `DeepSurv`** | Neural Cox model taking GNN embeddings | Allows direct piping of 32-dim HAN embeddings; trained with Cox partial-likelihood loss (kept separate from the BCE classifier head above — the two losses train two different heads, clarified here since v2's phrasing blurred them) | $0 |

---

## 4. Innovation Layer 1: Behavioral Clustering

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **`scikit-learn` (PCA)** | Reducing 32-dim user embeddings to 3D | Required to visualize distinct customer personas | $0 |
| **`scikit-learn` (K-Means)** | Clustering reduced embeddings | Separates fast converters from long-cycle researchers | $0 |
| **`scikit-learn` (silhouette_score)** *(NEW)* | Choosing the number of clusters `k` | v2 picked `k` with no stated justification; silhouette/elbow analysis makes the choice defensible in a viva | $0 |

---

## 5. Innovation Layer 2: LLM Copilot & AI Strategy (Corrected)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **Groq API** *(NEW primary)* | Fast inference for open-weights LLMs (Llama 3.1 8B / 3.3 70B) | Free tier gives ~30K tokens/minute with sub-second latency — reliable enough to demo live in a viva without visible lag | $0 (free tier) |
| **Google Gemini API** *(NEW fallback)* | Backup provider if Groq rate-limits | Permanent free tier (no expiring credits) on a frontier-class model, used as a second link in the fallback chain | $0 (free tier) |
| **Hugging Face Serverless API** *(demoted, optional)* | Tertiary fallback / model comparison only | Kept only as a last-resort option — HF's own docs state it's not meant for production and gives no rate-limit guarantee | $0 |
| **`langchain` (Optional)** | Prompt templating and chaining | Structures the injection of mathematical outputs into prompts | $0 |
| **`functools.lru_cache` / `diskcache`** *(NEW)* | Caching repeated copilot queries | Avoids re-calling the LLM for identical inputs; also demonstrates production-minded engineering | $0 |

> **Honest caveat, stated once here rather than hidden:** none of these free tiers carry an uptime SLA. That's an acceptable, disclosed tradeoff for an MSc project and portfolio demo — not something to claim as enterprise-grade in the report.

---

## 6. Innovation Layer 3: Simulated Real-Time API (Migrated to FastAPI)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **`FastAPI`** *(replaces Flask)* | REST API framework wrapping the trained PyTorch model | Native Pydantic integration, async support, auto-generated OpenAPI/Swagger docs — a strict upgrade over Flask at the same $0 cost | $0 |
| **`uvicorn`** *(NEW)* | ASGI server running FastAPI | Standard production server for FastAPI; can run behind Gunicorn workers for multi-process serving | $0 |
| **`pydantic`** | Schema validation | Validates incoming JSON payloads of live customer journeys — now natively wired into FastAPI's routing | $0 |
| **`slowapi`** *(NEW)* | Rate limiting | Free, lightweight rate limiter for FastAPI; prevents the demo API from being hammered | $0 |
| **`python-dotenv`** *(NEW)* | Secrets management | Loads `GROQ_API_KEY`, `GEMINI_API_KEY`, `API_SECRET_KEY` from `.env`, keeping them out of source control | $0 |
| **`requests` / `httpx`** | Dashboard-to-API communication | Allows the Streamlit UI to ping the FastAPI backend | $0 |

---

## 7. Decay Constant Extraction

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **`scipy.optimize.curve_fit`** | Fit $e^{-\lambda t}$ exponential decay | Nonlinear least squares fitting; handles noisy attention data | $0 |
| **`numpy` & `pandas`** | Array operations and dataframe building | GroupBy channel + time binning before curve fitting | $0 |

---

## 8. Explainability (Corrected: graph-native tool is now primary)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **`torch_geometric.explain.GNNExplainer`** *(NEW, primary)* | Explaining which edges/subgraphs drove a prediction | Purpose-built for graph attention models — identifies influential touchpoints and edges directly, rather than treating the GNN as a black-box tabular model | $0 |
| **`shap`** *(demoted, secondary)* | Feature-level explanation view | Still useful as a complementary, more familiar lens for non-technical stakeholders, but no longer the primary interpretability claim | $0 |

---

## 9. Baseline Attribution Models (NEW — the benchmarking layer)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **Custom `last_click.py`** | Naive 100%-to-final-touch baseline | The exact incumbent method the project argues against — must be measured, not just described | $0 |
| **Custom `linear_time_decay.py`** | Equal-split and simple exponential-decay baselines | Represents the "better than nothing" tier of existing tools | $0 |
| **Custom Markov-chain removal-effect model** (`networkx`-based) | Industry-standard non-ML attribution baseline | The strongest non-graph-learning baseline; beating this is the real bar for the HAN model | $0 |

---

## 10. Experiment Tracking & Reproducibility (NEW)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **MLflow** (self-hosted, local tracking store) | Logging hyperparameters, metrics, and model artifacts per run | Free, open-source, no external service required; makes "which run produced this model" answerable months later | $0 |
| **DVC (Data Version Control)** | Versioning `data/raw` and large processed artifacts alongside Git | Keeps the Git repo lightweight while still versioning multi-GB files; free remote storage via Google Drive | $0 |

---

## 11. Testing & CI/CD (NEW)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **`pytest`** | Unit/integration tests for data loading, graph building, baselines, and the API | Catches breakage before it reaches the dashboard or API | $0 |
| **`ruff`** | Linting | Fast, zero-config Python linter | $0 |
| **GitHub Actions** | CI pipeline running lint + tests on every push/PR | Free for public repos (and a generous free minutes allowance on private ones) | $0 |

---

## 12. Containerization & Deployment (NEW)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **Docker** | Containerizing the API and dashboard | Reproducible environment; "works on my machine" stops being a risk | $0 |
| **Docker Compose** | Orchestrating API + dashboard (+ optional local Redis) together | Single-command local production simulation | $0 |
| **Hugging Face Spaces (Docker SDK)** | Free public hosting for the containerized app | Free CPU-basic tier (2 vCPU / 16GB RAM), git-push deploys, HTTPS included — turns "runs locally" into a shareable live demo link | $0 |

---

## 13. Monitoring (NEW)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **Evidently** | Feature and prediction drift detection on live API traffic vs. training distribution | Open-source, generates drift reports/dashboards without a paid monitoring platform | $0 |

---

## 14. Dashboard (IDV Layer)

| Technology | Used For | Why | Cost |
|---|---|---|---|
| **`streamlit`** | Interactive web dashboard | Python-native; multi-panel navigation including Chat UI | $0 |
| **`plotly`** | All interactive charts | Essential for the 3D PCA scatter plot and interactive timelines | $0 |

---

## Full Cost Summary (v3)

```text
LAYER                                TECHNOLOGY                              MONTHLY COST
──────────────────────────────────────────────────────────────────────────────────────────
Graph construction                   PyTorch Geometric                       $0
Deep learning framework              PyTorch + Optuna                        $0
GPU compute (training)               Google Colab free tier                  $0
Survival analysis                    lifelines + pycox                       $0
Clustering & decay extraction        scikit-learn + scipy                    $0
Baseline benchmarking (NEW)          custom Last-Click/Linear/Markov         $0
Explainability                       PyG GNNExplainer + shap (secondary)     $0
REST API pipeline                    FastAPI + Uvicorn + slowapi             $0
LLM Strategy Copilot (corrected)     Groq (primary) + Gemini (fallback)      $0
Experiment tracking (NEW)            MLflow                                  $0
Data/model versioning (NEW)          DVC                                     $0
Testing & CI/CD (NEW)                pytest + ruff + GitHub Actions          $0
Containerization & deploy (NEW)      Docker + HF Spaces                      $0
Monitoring (NEW)                     Evidently                                $0
Dashboard                            streamlit + plotly                      $0
All datasets                         Criteo + UCI                            $0
──────────────────────────────────────────────────────────────────────────────────────────
TOTAL MONTHLY INFRASTRUCTURE COST                                             $0
```

**One honest asterisk on that $0:** every free tier above (Groq, Gemini, Colab, HF Spaces) is rate-limited or usage-capped and carries no uptime SLA. That's the correct tradeoff for a student project — the report should say so explicitly rather than implying enterprise-grade guarantees.
