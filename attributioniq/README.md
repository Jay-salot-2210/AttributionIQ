# 🧠 AttributionIQ

### Graph Neural Network-Powered Marketing Attribution Intelligence

> **Stop guessing which ad worked. Start knowing.**

AttributionIQ replaces naive last-click attribution with a **Heterogeneous Attention Network (HAN)** that learns the true influence of every marketing touchpoint across a customer's multi-channel journey — then explains it in plain English using an AI copilot.

---

## 🎯 The Problem

Every marketing attribution system today makes the same mistake: **it credits the last ad clicked before conversion and ignores everything else.**

In financial marketing, customers don't decide in one click. They research, compare, and build trust over 30–90 days across 5–8 channels. A webinar seen 60 days ago primes a customer to respond to an email 20 days later — but last-click attribution gives the email 100% of the credit.

**AttributionIQ fixes this** by modeling the entire customer journey as a graph and learning which channels actually drove the conversion.

---

## 🏗️ Architecture

```mermaid
graph LR
    A["📊 Synthetic Data<br>(User/Touchpoint/Campaign)"] --> B["🔷 Heterogeneous Graph<br>(PyTorch Geometric)"]
    B --> C["🧠 HAN Model<br>(Attention Network)"]
    C --> D["🔍 GNNExplainer<br>(Attribution Weights)"]
    D --> E["🤖 LLM Copilot<br>(Groq / Gemini)"]
    D --> F["📈 Streamlit Dashboard"]
    E --> F
    C --> G["⚡ FastAPI Backend"]
    G --> F
    C --> H["📋 MLflow<br>(Experiment Tracking)"]
```

---

## 🧰 Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Graph Construction** | PyTorch Geometric | Heterogeneous graph with User/Touchpoint/Campaign nodes |
| **Model** | PyTorch + HAN | Heterogeneous Attention Network for conversion prediction |
| **Explainability** | GNNExplainer | Gradient-based per-channel attribution weights |
| **Backend** | FastAPI + Uvicorn | REST API for real-time inference |
| **Experiment Tracking** | MLflow | Hyperparameter & metric logging |
| **LLM Copilot** | Groq / Gemini | Plain-English strategy generation |
| **Dashboard** | Streamlit + Plotly | Interactive attribution visualization |

**Total infrastructure cost: $0** — all free-tier tools.

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/AttributionIQ.git
cd AttributionIQ/attributioniq
pip install -r requirements.txt
```

### 2. (Optional) Set Up LLM API Keys

```bash
cp .env.example .env
# Edit .env with your Groq and/or Gemini API keys
# The system works without them (uses template-based summaries)
```

### 3. Train the Model

```bash
python -m src.models.train
```

This will:
- Generate synthetic multi-touch marketing data
- Train the HAN model to predict conversions
- Log all metrics to MLflow
- Save the best model to `models/best_model.pt`

### 4. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

### 5. (Optional) Run the API Server

```bash
uvicorn api.main:app --reload --port 8000
```

Then visit `http://localhost:8000/docs` for interactive Swagger docs.

---

## 📊 What You'll See

### Dashboard Features
- **🔍 Journey Lookup** — Enter any user ID to analyze their marketing journey
- **📊 Attribution Bar Chart** — Visual breakdown of per-channel contribution weights
- **📈 Conversion Gauge** — Real-time conversion probability estimate
- **🤖 AI Copilot** — LLM-generated marketing strategy recommendation

### API Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health check |
| `/attribute` | POST | Run attribution for a user ID |

---

## 📁 Project Structure

```
attributioniq/
├── api/
│   ├── main.py              # FastAPI backend
│   └── schemas.py            # Pydantic request/response models
├── configs/
│   └── model_config.yaml     # Hyperparameters
├── dashboard/
│   └── app.py                # Streamlit frontend
├── src/
│   ├── data/
│   │   └── synthetic_graph.py    # Heterogeneous graph generator
│   ├── models/
│   │   ├── han_model.py          # HAN architecture
│   │   └── train.py              # Training + MLflow logging
│   ├── explainability/
│   │   └── explainer.py          # GNNExplainer attribution
│   └── copilot/
│       └── llm_copilot.py        # Groq/Gemini LLM integration
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔬 How It Works

### 1. Heterogeneous Graph Construction
Customer journeys are modeled as a **heterogeneous graph** with three node types:
- **User** — demographics, engagement score, click history
- **Touchpoint** — individual ad interactions (cost, clicked, timestamp, channel)
- **Campaign** — marketing channel metadata (budget, CTR, influence strength)

### 2. HAN Model Training
A **Heterogeneous Attention Network** performs message passing across the graph, learning which touchpoints and campaigns truly influence conversion. The model outputs:
- Per-user **conversion probability**
- **32-dim embeddings** capturing journey patterns

### 3. GNNExplainer Attribution
For any user, gradient-based attribution identifies **which campaigns contributed most** to the predicted conversion, producing normalized per-channel weights.

### 4. LLM Strategy Generation
Attribution weights are fed into a prompt template and sent to **Groq** (Llama 3.1) or **Google Gemini** to generate an executive-summary marketing strategy recommendation.

---

## 🗺️ Roadmap (v2+)

- [ ] **Real Data**: Replace synthetic data with Criteo Attribution Modeling dataset
- [ ] **DeepSurv**: Add survival analysis layer for time-to-conversion prediction
- [ ] **Baseline Benchmarking**: Compare HAN vs. Last-Click, Linear, Markov Chain
- [ ] **Behavioral Clustering**: PCA + K-Means personas from graph embeddings
- [ ] **Docker**: Containerized deployment on Hugging Face Spaces
- [ ] **CI/CD**: GitHub Actions with pytest + ruff linting
- [ ] **Drift Monitoring**: Evidently-based prediction drift detection

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Jay Salot**

Built as a production-grade marketing attribution system demonstrating Graph Neural Networks, MLOps, and LLM integration for real-world marketing optimization.

---

<p align="center">
  <i>AttributionIQ — Because every touchpoint tells a story.</i>
</p>
