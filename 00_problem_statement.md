# AttributionIQ — Problem Statement & Proposed Solution (v3)

> **🔄 What changed from v2 → v3, and why**
> 1. **Added an honest "Methodological Note"** on the Criteo↔financial-marketing framing (see §1.1) — an examiner will ask this question, so it's answered up front instead of left implicit.
> 2. **Added Component 5 — Benchmarking & Trust Layer.** v2 never proved the HAN+DeepSurv model is actually *better* than a naive baseline. A model that beats last-click attribution is the entire thesis of the project — it needs a number, not an assertion.
> 3. **Added Component 6 — Production & MLOps Layer**, since you explicitly asked for "production ready": experiment tracking, testing, containerization, and monitoring were entirely absent in v2.
> 4. **Expanded the capability comparison table** with rows for benchmarking, reproducibility, and deployment — these are now graded dimensions, not afterthoughts.
> 5. Everything else (the five structural failures, the four original components) was sound and is kept largely as-is.

---

## 1. The Core Problem: Marketing Gets Credit for the Wrong Thing

Every financial marketing attribution system built today makes the same foundational mistake: it reads the last ad a customer clicked and gives it 100% of the credit for the conversion.

Financial marketing is not an instantaneous system. It is a trust-building machine. A customer considering an SIP investment does not decide in one click. They read, hesitate, compare, research, get reassured over 30 to 90 days — and then act. Every touchpoint along that journey contributes to the final decision by a different amount, and that contribution fades at a different rate depending on which channel delivered it.

Current attribution models are blind to this reality. They assign credit based on position (first or last) or equal splits — never on learned influence, never on temporal decay, never on the network structure of a customer's multi-channel journey.

### 1.1 Methodological Note — Why Criteo Data, Framed as Financial Marketing (NEW)

**This is worth stating explicitly rather than leaving implicit, because a supervisor or examiner will ask it.** The Criteo Attribution Modeling dataset is a large-scale, real, publicly available ad-conversion log — but it is generic e-commerce/display advertising, not literally SIP or mutual-fund marketing data. No public, free, financial-services-specific attribution dataset with the scale and censoring structure needed for this project exists.

The approach taken here — standard in academic ML research — is to **prove the methodology on the best available benchmark dataset**, and **semantically map its generic channel IDs onto financial-marketing channel archetypes** (e.g., channel type 2 → "Webinar", channel type 4 → "WhatsApp Nudge") purely for narrative and dashboard purposes. This mapping is cosmetic, not statistical: no model behaviour depends on it, and it should be disclosed as a deliberate framing choice in the README and final report, not presented as if the data were literally sourced from a financial institution. This protects the project's credibility far more than silence would.

### The Five Structural Failures of Existing Attribution Systems

**Failure 1 — The Last-Click Fallacy**
Standard attribution pipelines assign 100% of conversion credit to the final touchpoint. In financial marketing, where a customer's decision forms over 60+ days across 5–8 channels, the last click is merely the door. The house was built by everything that came before it.

**Failure 2 — The Sequence Blindspot**
Linear and time-decay models treat a customer journey as a flat ordered list, ignoring compounding interaction effects between touchpoints. A LinkedIn article seen 60 days ago primes a customer to respond more strongly to an email 20 days later. Only a graph structure captures these non-linear effects.

**Failure 3 — No Temporal Decay Measurement**
No system learns from data how fast each channel's influence actually fades. A webinar's influence may last 46 days, while a WhatsApp message may be irrelevant after 48 hours. These rates must be extracted empirically.

**Failure 4 — The Censored Data Problem**
Standard attribution models exclude the 70–80% of customers still in the consideration phase, introducing catastrophic survivorship bias. The model learns only from fast converters, completely missing the slow, high-value customers. The correct tool is Survival Analysis.

**Failure 5 — No Business Output or Strategic Context**
Existing academic attribution methods produce mathematical scores but no actionable output. A marketing manager cannot use a raw weight vector to decide budget splits. They need plain-English, strategic intelligence.

**Failure 6 — No Proof of Improvement (NEW)**
Almost as damaging as Failure 1: most attribution research papers and student projects present a sophisticated model **without ever comparing it, on the same data, against the naive baseline it's trying to replace.** A stakeholder's first question is always "how much better is this than what we do today?" Without a baseline comparison, that question has no answer.

---

## 2. The Solution: AttributionIQ v3

AttributionIQ is a decay-aware, graph-structured, survival-modelled, benchmark-validated, and production-deployed attribution intelligence framework. It is built on six integrated technical components (four original + two new).

### Component 1 — Heterogeneous Graph Attention Network (HAN)
Customer journeys are modelled as a heterogeneous graph. Unlike basic models that treat all interactions equally, this network differentiates the semantic weight of a passive "Display View" versus an active "Webinar Registration." It learns which channels carry genuine conversion influence and produces dynamic per-user embedding vectors.

### Component 2 — DeepSurv Survival Model
User embeddings are passed into a DeepSurv layer — a neural Cox Proportional Hazards network — to predict time-to-conversion. This handles the right-censored customers without discarding them.

### Component 3 — Decay Constant Extraction
By analysing how attention weights vary as a function of temporal distance from the conversion event, the system fits an exponential decay curve ($Influence(t) = e^{-\lambda \times t}$) per channel. The decay constant $\lambda$ is extracted empirically from learned attention weights.

### Component 4 — Intelligence & Strategy Layer (Zero-Cost Innovations)
*   **Behavioral Clustering (PCA + K-Means, statistically validated):** Journey embeddings are reduced via PCA and clustered to map out distinct financial personas (e.g., high-velocity retail investors vs. long-cycle researchers), with the number of clusters chosen via silhouette score rather than guessed.
*   **LLM Attribution Copilot:** A free-tier hosted LLM (Groq or Gemini — see tech stack) ingests extracted decay constants, SHAP/GNNExplainer values, and budget allocations to generate plain-English, actionable marketing strategies automatically.
*   **Simulated Real-Time Inference (FastAPI):** The trained GNN is wrapped in a production-style REST API, simulating an environment capable of scoring live customer journeys instantly, with authentication and rate limiting.

### Component 5 — Benchmarking & Trust Layer (NEW)
Before any credibility can be claimed for the HAN+DeepSurv approach, it is benchmarked on identical held-out data against three industry-standard baselines: **Last-Click**, **Linear/Time-Decay**, and **Markov Chain removal-effect** attribution. Reported lift (in log-loss, AUC, and reallocated-budget delta) is the single most important number in the final report — it is the quantitative answer to "why does this matter?"

### Component 6 — Production & MLOps Layer (NEW)
Since the goal is a production-ready system, not just a notebook: every experiment is logged (MLflow), data and model artifacts are versioned (DVC), the pipeline is tested (pytest) and continuously validated (GitHub Actions CI), the API and dashboard are containerized (Docker) and deployed to a free hosting tier (Hugging Face Spaces), and live predictions are checked for drift against training data (Evidently) — all at $0 monthly cost.

---

## 3. System Capabilities Summary

| Dimension | Existing Systems | AttributionIQ v3 |
|---|---|---|
| Attribution method | Rule-based or Markov | Heterogeneous Graph Attention |
| Temporal decay | Manual or none | Empirically extracted $\lambda$ |
| Censored data | Excluded | Survival model (DeepSurv) |
| Business output | Score only | Budget optimizer + PCA Persona Clusters |
| Strategy Engine | None | LLM Marketing Copilot (Groq/Gemini, free-tier) |
| Production readiness | Batch only | Dockerized FastAPI + Streamlit, deployed free on HF Spaces |
| **Proof of improvement (NEW)** | **Rarely measured** | **Quantified lift vs. Last-Click / Linear / Markov baselines** |
| **Reproducibility (NEW)** | **Ad-hoc scripts** | **MLflow experiment tracking + DVC data/model versioning** |
| **Reliability engineering (NEW)** | **None** | **CI tests, drift monitoring, provider fallback for the LLM layer** |
| Explainability | None or generic SHAP | Native attention weights + GNNExplainer, SHAP as secondary view |

---

## 4. Known Limitations & Honest Tradeoffs (NEW)

A production-ready story is a *credible* one, which means naming the tradeoffs rather than hiding them:

- **Free-tier LLM APIs (Groq/Gemini) have no uptime SLA.** They are excellent for a student project and portfolio demo, but a real institutional deployment would need a paid tier or self-hosted model for guaranteed availability. This is stated explicitly in the tech stack document as a "when you'd outgrow this" note.
- **Criteo data is a proxy, not real financial-services data** (see §1.1). Results demonstrate methodology validity, not literal SIP-market decay constants.
- **Hugging Face Spaces' free CPU tier** is sufficient for demo-scale traffic (a handful of concurrent users) but is not meant for high-throughput production load — this is fine for an MSc deliverable and is the same caveat any zero-cost deployment carries.
