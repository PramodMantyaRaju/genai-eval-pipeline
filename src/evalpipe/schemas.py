"""Typed records shared by every stage of the pipeline."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["bereavement", "refunds", "baggage", "changes", "pets", "other"]
Source = Literal["golden", "production", "synthetic", "adversarial"]
RiskTier = Literal["high", "medium", "low"]


class EvalCase(BaseModel):
    """One exam question with its verified answer (Stage 1)."""

    case_id: str
    question: str
    reference_answer: str
    policy_doc_ids: list[str]
    must_not_say: list[str] = []
    category: Category
    source: Source
    risk_tier: RiskTier


class BotResponse(BaseModel):
    """What the system under test returned for one case (Stage 2)."""

    case_id: str
    answer: Optional[str]
    retrieved_doc_ids: list[str]
    retrieved_context: str
    latency_ms: Optional[int]
    error: Optional[str] = None


class JudgeVerdict(BaseModel):
    """Structured output of the judge (Stage 3). Invalid output fails validation."""

    claims: list[str]
    unsupported_claims: list[str]
    contradicted_claims: list[str]
    faithfulness_score: int = Field(ge=1, le=5)
    answer_relevancy_score: int = Field(ge=1, le=5)
    verdict: Literal["PASS", "FAIL"]
    reasoning: str
