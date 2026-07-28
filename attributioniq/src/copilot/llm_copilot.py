"""
LLM Attribution Copilot for AttributionIQ.

Takes GNNExplainer output (per-campaign attribution weights) and generates
a plain-English marketing strategy summary using Groq (primary) or
Google Gemini (fallback). Gracefully degrades to a template-based summary
if no API keys are available.
"""
import os
import json
from dotenv import load_dotenv

load_dotenv()

ATTRIBUTION_PROMPT = """You are a senior marketing strategist analyzing multi-touch attribution data for a financial services marketing campaign.

The following data shows the attribution weights from a Graph Neural Network (GNNExplainer) that analyzed a customer's marketing journey. Each weight represents how much each marketing channel contributed to the customer's conversion decision.

**User ID**: {user_id}
**Conversion Probability**: {conversion_prob:.1%}
**Attribution Weights**:
{weights_formatted}

Based on this attribution analysis, write a concise ONE-PARAGRAPH business strategy recommendation. Cover:
1. Which channels are driving the most value and deserve increased investment
2. Which channels are underperforming and should be reconsidered
3. A specific, actionable budget reallocation suggestion
4. Any cross-channel synergy opportunities visible in the data

Write in confident, executive-summary style suitable for a CMO briefing. Be specific about percentages and channel names. Do NOT use bullet points — write a flowing paragraph."""


def format_weights(attribution_weights):
    lines = []
    for channel, weight in attribution_weights.items():
        pct = weight * 100
        lines.append(f"- {channel}: {pct:.1f}%")
    return "\n".join(lines)


def _call_groq(prompt):
    """Primary LLM provider: Groq API with Llama 3.1 8B."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "gsk_your_key_here":
        return None

    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=500,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Groq API error: {e}")
        return None


def _call_gemini(prompt):
    """Fallback LLM provider: Google Gemini API."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_key_here":
        return None

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"Gemini API error: {e}")
        return None


def _template_fallback(user_id, conversion_prob, attribution_weights):
    """Template-based summary when no LLM API is available."""
    sorted_channels = sorted(attribution_weights.items(), key=lambda x: x[1], reverse=True)
    top_channel = sorted_channels[0] if sorted_channels else ("Unknown", 0)
    bottom_channel = sorted_channels[-1] if len(sorted_channels) > 1 else ("Unknown", 0)

    return (
        f"For User {user_id} (conversion probability: {conversion_prob:.1%}), "
        f"the attribution analysis reveals that {top_channel[0]} is the dominant conversion driver "
        f"at {top_channel[1]*100:.1f}% attribution weight, suggesting this channel deserves priority "
        f"in budget allocation. In contrast, {bottom_channel[0]} contributes only "
        f"{bottom_channel[1]*100:.1f}%, indicating potential over-investment that could be redirected. "
        f"Consider reallocating 15-20% of {bottom_channel[0]}'s budget toward {top_channel[0]} "
        f"to maximize conversion efficiency across the marketing funnel. "
        f"Cross-channel synergy between the top-performing channels should be explored through "
        f"coordinated campaign sequencing."
    )


def generate_strategy(attribution_result):
    """
    Generate a plain-English marketing strategy from attribution weights.

    Tries Groq first, then Gemini, then falls back to template.

    Args:
        attribution_result: dict with keys 'user_id', 'conversion_probability', 'attribution_weights'

    Returns:
        str: One-paragraph marketing strategy recommendation
    """
    user_id = attribution_result["user_id"]
    conv_prob = attribution_result["conversion_probability"]
    weights = attribution_result["attribution_weights"]

    prompt = ATTRIBUTION_PROMPT.format(
        user_id=user_id,
        conversion_prob=conv_prob,
        weights_formatted=format_weights(weights),
    )

    result = _call_groq(prompt)
    if result:
        return result, "groq"

    result = _call_gemini(prompt)
    if result:
        return result, "gemini"

    return _template_fallback(user_id, conv_prob, weights), "template"


if __name__ == "__main__":
    sample = {
        "user_id": 0,
        "conversion_probability": 0.73,
        "attribution_weights": {
            "Webinar": 0.42,
            "Email Drip": 0.28,
            "WhatsApp Nudge": 0.15,
            "LinkedIn Article": 0.10,
            "Display Ad": 0.05,
        },
    }

    strategy, provider = generate_strategy(sample)
    print(f"Provider: {provider}")
    print(f"\nStrategy:\n{strategy}")
