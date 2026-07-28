"""
AttributionIQ — Streamlit Dashboard (v1 Prototype)

A premium, dark-themed dashboard with three core elements:
1. User/Journey ID input
2. Attribution scores bar chart (GNNExplainer output)
3. LLM Copilot strategy summary
"""
import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import requests

st.set_page_config(
    page_title="AttributionIQ — Marketing Attribution Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CHANNEL_COLORS = {
    "Webinar": "#6366f1",
    "Email Drip": "#8b5cf6",
    "WhatsApp Nudge": "#06b6d4",
    "LinkedIn Article": "#10b981",
    "Display Ad": "#f59e0b",
}

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #2d1b69 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(99, 102, 241, 0.2);
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.1);
    }

    .main-header h1 {
        background: linear-gradient(135deg, #818cf8, #c084fc, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
    }

    .main-header p {
        color: #a5b4fc;
        font-size: 1rem;
        font-weight: 300;
        letter-spacing: 0.02em;
    }

    .metric-card {
        background: linear-gradient(145deg, #1e1b4b, #312e81);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.2);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        color: #a5b4fc;
        font-size: 0.85rem;
        font-weight: 400;
        margin-top: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .strategy-box {
        background: linear-gradient(145deg, #1e1b4b, #1a1a3e);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 12px;
        padding: 1.8rem;
        line-height: 1.7;
        color: #e0e7ff;
        font-size: 0.95rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }

    .strategy-box .provider-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.2);
        color: #818cf8;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .section-title {
        color: #c7d2fe;
        font-size: 1.15rem;
        font-weight: 600;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    div[data-testid="stNumberInput"] label {
        color: #c7d2fe !important;
        font-weight: 500 !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.02em !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
    }

    div[data-testid="stVerticalBlock"] > div {
        gap: 0.8rem;
    }

    .footer-text {
        text-align: center;
        color: #6366f1;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding: 1rem;
        border-top: 1px solid rgba(99, 102, 241, 0.15);
    }
</style>
""", unsafe_allow_html=True)


def create_attribution_chart(weights):
    channels = list(weights.keys())
    values = list(weights.values())
    colors = [CHANNEL_COLORS.get(ch, "#6366f1") for ch in channels]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=values,
        y=channels,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.1)", width=1),
            cornerradius=6,
        ),
        text=[f"{v:.1%}" for v in values],
        textposition="outside",
        textfont=dict(color="#e0e7ff", size=13, family="Inter"),
        hovertemplate="<b>%{y}</b><br>Attribution: %{x:.1%}<extra></extra>",
    ))

    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#c7d2fe"),
        xaxis=dict(
            title=dict(text="Attribution Weight", font=dict(size=12, color="#a5b4fc")),
            tickformat=".0%",
            gridcolor="rgba(99, 102, 241, 0.1)",
            range=[0, max(values) * 1.3] if values else [0, 1],
            zeroline=False,
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=13),
        ),
        margin=dict(l=10, r=40, t=20, b=40),
        height=300,
        hoverlabel=dict(
            bgcolor="#1e1b4b",
            bordercolor="#6366f1",
            font=dict(family="Inter", color="#e0e7ff"),
        ),
    )

    return fig


def create_conversion_gauge(prob):
    color = "#10b981" if prob > 0.6 else "#f59e0b" if prob > 0.3 else "#ef4444"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number=dict(suffix="%", font=dict(size=36, color="#e0e7ff", family="Inter")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#4b5563", dtick=25),
            bar=dict(color=color, thickness=0.7),
            bgcolor="rgba(30, 27, 75, 0.5)",
            borderwidth=1,
            bordercolor="rgba(99, 102, 241, 0.3)",
            steps=[
                dict(range=[0, 30], color="rgba(239, 68, 68, 0.1)"),
                dict(range=[30, 60], color="rgba(245, 158, 11, 0.1)"),
                dict(range=[60, 100], color="rgba(16, 185, 129, 0.1)"),
            ],
        ),
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#c7d2fe"),
        height=200,
        margin=dict(l=20, r=20, t=30, b=10),
    )

    return fig


def run_attribution_local(user_id):
    """Run attribution locally without requiring the API server."""
    try:
        import torch
        from src.data.synthetic_graph import load_graph, generate_synthetic_graph
        from src.models.han_model import AttributionHAN
        from src.explainability.explainer import compute_attribution_weights
        from src.copilot.llm_copilot import generate_strategy

        base_dir = os.path.join(os.path.dirname(__file__), "..")
        data_path = os.path.join(base_dir, "data", "processed", "train_graph.pt")
        model_path = os.path.join(base_dir, "models", "best_model.pt")

        if os.path.exists(data_path):
            data = load_graph(data_path)
        else:
            data, _ = generate_synthetic_graph(num_users=50, seed=42)

        if user_id >= data["user"].num_nodes:
            return None, f"User {user_id} not found. Valid range: 0-{data['user'].num_nodes - 1}"

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, weights_only=False)
            model = AttributionHAN(
                metadata=checkpoint["metadata"],
                hidden_dim=checkpoint["config"]["hidden_dim"],
                num_layers=checkpoint["config"]["num_layers"],
                dropout=checkpoint["config"]["dropout"],
            )
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model = AttributionHAN(
                metadata=data.metadata(),
                hidden_dim=64,
                num_layers=2,
                dropout=0.3,
            )

        model.eval()
        result = compute_attribution_weights(model, data, user_id)

        strategy, provider = generate_strategy(result)
        result["strategy_summary"] = strategy
        result["llm_provider"] = provider

        return result, None

    except Exception as e:
        return None, str(e)


st.markdown("""
<div class="main-header">
    <h1>🧠 AttributionIQ</h1>
    <p>Graph Neural Network-Powered Marketing Attribution Intelligence</p>
</div>
""", unsafe_allow_html=True)

col_input, col_spacer = st.columns([2, 3])

with col_input:
    st.markdown('<div class="section-title">🔍 Journey Lookup</div>', unsafe_allow_html=True)
    user_id = st.number_input(
        "Enter User / Journey ID",
        min_value=0,
        max_value=49,
        value=0,
        step=1,
        help="Enter a user ID (0-49) to analyze their marketing journey attribution",
    )
    analyze_btn = st.button("⚡ Analyze Attribution", use_container_width=True)

if analyze_btn:
    with st.spinner("Running HAN inference & GNNExplainer..."):
        result, error = run_attribution_local(user_id)

    if error:
        st.error(f"❌ {error}")
    elif result:
        st.markdown("---")

        col_gauge, col_top, col_channels = st.columns([1, 1, 1])

        with col_gauge:
            st.markdown('<div class="section-title">📊 Conversion Probability</div>', unsafe_allow_html=True)
            fig_gauge = create_conversion_gauge(result["conversion_probability"])
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_top:
            top_channel = max(result["attribution_weights"], key=result["attribution_weights"].get)
            top_weight = result["attribution_weights"][top_channel]

            st.markdown('<div class="section-title">🏆 Top Channel</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{top_channel}</div>
                <div class="metric-label">{top_weight:.1%} Attribution Weight</div>
            </div>
            """, unsafe_allow_html=True)

        with col_channels:
            st.markdown('<div class="section-title">📈 Channels Analyzed</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(result["attribution_weights"])}</div>
                <div class="metric-label">Marketing Channels</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        col_chart, col_strategy = st.columns([1, 1])

        with col_chart:
            st.markdown('<div class="section-title">📊 Attribution Scores by Channel</div>', unsafe_allow_html=True)
            fig = create_attribution_chart(result["attribution_weights"])
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("""
            <div style="color: #6b7280; font-size: 0.78rem; margin-top: 0.5rem; padding: 0 0.5rem;">
                Attribution weights computed via gradient-based GNNExplainer on a Heterogeneous Attention Network.
                Weights represent each channel's relative contribution to the predicted conversion.
            </div>
            """, unsafe_allow_html=True)

        with col_strategy:
            st.markdown('<div class="section-title">🤖 AI Copilot — Strategy Recommendation</div>', unsafe_allow_html=True)

            provider = result.get("llm_provider", "template")
            provider_label = {
                "groq": "⚡ Groq (Llama 3.1)",
                "gemini": "✨ Google Gemini",
                "template": "📝 Template Engine",
            }.get(provider, provider)

            st.markdown(f"""
            <div class="strategy-box">
                <div class="provider-badge">{provider_label}</div>
                <p>{result.get("strategy_summary", "No strategy generated.")}</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        with st.expander("🔧 Raw Attribution Data (JSON)", expanded=False):
            display_data = {
                "user_id": result["user_id"],
                "conversion_probability": result["conversion_probability"],
                "attribution_weights": result["attribution_weights"],
            }
            st.json(display_data)

else:
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">HAN</div>
            <div class="metric-label">Heterogeneous Attention Network</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">GNN</div>
            <div class="metric-label">Graph Neural Network Explainer</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">LLM</div>
            <div class="metric-label">AI Strategy Copilot</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align: center; margin-top: 2rem; color: #6b7280; font-size: 0.9rem;">
        Enter a User ID above and click <b>⚡ Analyze Attribution</b> to begin
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="footer-text">
    AttributionIQ v1.0 — Built with PyTorch Geometric, FastAPI, MLflow & Streamlit<br>
    <span style="color: #4b5563;">Graph-based attribution intelligence for financial marketing</span>
</div>
""", unsafe_allow_html=True)
