"""Typed data shapes and native function-calling schemas used across the agent."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

PolicyCategory = Literal[
    "cutoff_times",
    "pricing_tiers",
    "overdraft_rates",
    "authentication",
    "pretrade_requirements",
]

Category = Literal[
    "cutoff_times",
    "pricing_tiers",
    "overdraft_rates",
    "authentication",
    "pretrade_requirements",
    "out_of_scope",
]

CATEGORIES: list[str] = [
    "cutoff_times",
    "pricing_tiers",
    "overdraft_rates",
    "authentication",
    "pretrade_requirements",
]


class SearchPolicyKBArgs(BaseModel):
    """Arguments for the `search_policy_kb` retrieval tool."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        description=(
            "Concise, self-contained search query preserving any currency, client tier, "
            "product, or condition mentioned by the user (e.g. 'USD time deposit same-day cutoff')."
        ),
    )
    category: Optional[PolicyCategory] = Field(
        default=None,
        description=(
            "Optional policy area filter: 'cutoff_times', 'pricing_tiers', 'overdraft_rates', "
            "'authentication', or 'pretrade_requirements'. Omit or pass null to search all areas."
        ),
    )

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, v: Any) -> Any:
        if isinstance(v, str) and v.strip().lower() in ("", "all", "none", "null"):
            return None
        return v


SEARCH_POLICY_KB_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_policy_kb",
        "description": (
            "Search the private banking operational policy knowledge base for authoritative clauses. "
            "Call this tool to retrieve clauses, verify cross-referenced grids/exceptions, or "
            "broaden/reformulate a search when initial results lack detail."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Focused search keywords or phrase keeping any currency, client tier, "
                        "amount band, or product."
                    ),
                },
                "category": {
                    "type": "string",
                    "enum": CATEGORIES,
                    "description": (
                        "Optional policy domain filter. Omit this argument to search across all "
                        "policy categories."
                    ),
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


CLIENT_PROFILE_FIELD_WHITELIST = (
    "tier",
    "risk_classification",
    "risk_profile_review_date",
    "risk_profile_status",
    "professional_investor",
)


class GetClientProfileArgs(BaseModel):
    """Arguments for the bounded `get_client_profile` tool."""

    model_config = ConfigDict(extra="forbid")

    client_id: str = Field(
        min_length=1,
        description=(
            "The client_id supplied in the trusted selected-client context. "
            "Do not invent, infer, or substitute a client_id."
        ),
    )


GET_CLIENT_PROFILE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_client_profile",
        "description": (
            "Retrieve the selected fictional client's bounded profile context when the question requires it. "
            "Only call it with the client_id supplied in trusted selected-client context. It returns only tier, "
            "risk classification, risk-profile review status, and Professional Investor status."
        ),
        "parameters": GetClientProfileArgs.model_json_schema(),
    },
}


class ClientContextItem(BaseModel):
    """One bounded client fact used separately from policy-grounded answer points."""

    field: str = Field(description="One permitted client-profile field name.")
    value: str = Field(description="The value returned by get_client_profile, copied exactly.")

    @field_validator("field")
    @classmethod
    def _permitted_field(cls, value: str) -> str:
        if value not in CLIENT_PROFILE_FIELD_WHITELIST:
            raise ValueError(f"field must be one of: {', '.join(CLIENT_PROFILE_FIELD_WHITELIST)}")
        return value


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk_id of the clause being cited, copied exactly from retrieved clauses.")
    quote: str = Field(description="A short phrase copied word for word from that clause that supports the statement.")


class Point(BaseModel):
    text: str = Field(description="One short statement for the user.")
    citations: list[Citation] = Field(default_factory=list)


class KeyValue(BaseModel):
    label: str
    value: str


class AnswerCard(BaseModel):
    """The structured answer shown to frontline staff."""

    out_of_scope: bool = Field(
        default=False,
        description=(
            "True ONLY when the question is unrelated to ARM Copilot's five policy areas "
            "(cutoff times, pricing tiers, overdraft/loan rates, authentication/payments, pre-trade)."
        ),
    )
    cannot_answer: bool = Field(
        default=False,
        description="True if the context does not contain the answer (or the question is out of scope). Never guess.",
    )
    headline: str = Field(default="", description="One-line direct answer.")
    key_values: list[KeyValue] = Field(
        default_factory=list,
        description="The key facts to highlight, e.g. label 'USD deposit cutoff (T)' value '12:00 HKT'.",
    )
    points: list[Point] = Field(default_factory=list, description="Supporting statements, each with citations.")
    client_context_used: list[ClientContextItem] = Field(
        default_factory=list,
        description=(
            "Bounded client-profile facts returned by get_client_profile and used in this answer. "
            "Do not put client facts in headline, key_values, points, exceptions, or signoff fields."
        ),
    )
    exceptions: list[str] = Field(default_factory=list, description="Exceptions or conditions that change the answer.")
    requires_signoff: bool = Field(default=False, description="True if a manager approval is needed.")
    signoff_by: Optional[str] = Field(default=None, description="Who must approve, if known from the context.")
    confidence: Literal["high", "low"] = Field(
        default="high", description="'low' if the context is ambiguous or details are missing from the question."
    )
    note: Optional[str] = Field(default=None, description="Why the question cannot be answered, or what to check.")


SUBMIT_ANSWER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_answer_card",
        "description": (
            "Submit the final structured AnswerCard once you have retrieved sufficient clauses to "
            "back every claim with verbatim quotes, or when the request is out_of_scope / cannot_answer."
        ),
        "parameters": AnswerCard.model_json_schema(),
    },
}


class ToolCallSpec(BaseModel):
    """Provider-agnostic representation of a tool invocation."""

    id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class AgentTurn(BaseModel):
    """Normalized result of a single agent reasoning step."""

    tool_calls: list[ToolCallSpec] = Field(default_factory=list)
    deferred_call_ids: list[str] = Field(default_factory=list)
    card: Optional[AnswerCard] = None
    submit_call_id: Optional[str] = None
    raw_message: Any = None


class SourceRef(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    clause_id: str
    clause_title: str
    version: str
    effective_date: str


class FinalResponse(BaseModel):
    status: Literal["answered", "escalated", "out_of_scope"]
    message: str = ""
    card: Optional[AnswerCard] = None
    sources: list[SourceRef] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list, description="e.g. low_confidence, requires_signoff")
    attempts: int = 0
    trace: list[str] = Field(default_factory=list, description="Step-by-step decision trace for audit.")

    def cited_chunk_ids(self) -> set[str]:
        if not self.card:
            return set()
        return {c.chunk_id for p in self.card.points for c in p.citations}

    def answer_text(self) -> str:
        """All user-facing answer text in one string (used by the evaluator)."""
        if not self.card:
            return self.message
        parts = [self.card.headline]
        parts += [f"{kv.label} {kv.value}" for kv in self.card.key_values]
        parts += [p.text for p in self.card.points]
        parts += self.card.exceptions
        if self.card.signoff_by:
            parts.append(self.card.signoff_by)
        return "\n".join(x for x in parts if x)
