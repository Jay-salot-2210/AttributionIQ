"""
Pydantic schemas for the AttributionIQ API.
"""
from pydantic import BaseModel, Field
from typing import Dict, Optional


class AttributionRequest(BaseModel):
    user_id: int = Field(..., ge=0, description="User ID to run attribution for")
    include_strategy: bool = Field(
        default=True,
        description="Whether to include LLM-generated strategy summary",
    )


class AttributionResponse(BaseModel):
    user_id: int
    conversion_probability: float
    attribution_weights: Dict[str, float]
    strategy_summary: Optional[str] = None
    llm_provider: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    total_users: int
