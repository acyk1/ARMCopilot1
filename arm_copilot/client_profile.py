"""Bounded profile lookup for the fictional Streamlit-panel clients.

This module deliberately exposes only a small whitelist. It never returns the full mock-client
record or its free-text background and investor-profile fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

from .panel.clients import load_clients, risk_profile_valid
from .schemas import CLIENT_PROFILE_FIELD_WHITELIST, GetClientProfileArgs


@dataclass(frozen=True)
class ClientProfileLookup:
    """The only client data that may enter the agent state or tool response."""

    found: bool
    context: tuple[tuple[str, str], ...] = ()


def get_client_profile(
    client_id: str,
    selected_client_id: Optional[str],
    *,
    today: Optional[date] = None,
) -> ClientProfileLookup:
    """Return the selected fictional client's whitelisted profile, or a not-found result.

    ``selected_client_id`` is trusted request context supplied by the Streamlit sidebar. The
    requested ID must match it, so a model cannot retrieve another profile by inventing an ID.
    """
    if not selected_client_id or client_id != selected_client_id:
        return ClientProfileLookup(found=False)

    client = next((candidate for candidate in load_clients() if candidate.client_id == client_id), None)
    if client is None:
        return ClientProfileLookup(found=False)

    as_of = today or date.today()
    values = {
        "tier": client.tier,
        "risk_classification": client.risk_profile,
        "risk_profile_review_date": client.risk_profile_reviewed.isoformat(),
        "risk_profile_status": "valid" if risk_profile_valid(client.risk_profile_reviewed, as_of) else "overdue",
        "professional_investor": "Yes" if client.professional_investor else "No",
    }
    return ClientProfileLookup(
        found=True,
        context=tuple((field, values[field]) for field in CLIENT_PROFILE_FIELD_WHITELIST),
    )


def format_client_profile(lookup: ClientProfileLookup) -> str:
    """Format the bounded tool observation without leaking any other mock-client fields."""
    if not lookup.found:
        return "No profile found for the selected client. Do not infer or guess client data."
    return "\n".join(f"{field}: {value}" for field, value in lookup.context)


def make_get_client_profile_tool(selected_client_id: Optional[str]) -> Any:
    """Create a state-bound LangChain tool for the selected client only."""
    from langchain_core.tools import StructuredTool

    def _run(client_id: str) -> tuple[str, ClientProfileLookup]:
        lookup = get_client_profile(client_id, selected_client_id)
        return format_client_profile(lookup), lookup

    return StructuredTool.from_function(
        func=_run,
        name="get_client_profile",
        description=(
            "Retrieve only the selected fictional client's bounded profile fields. "
            "The client_id must exactly match trusted selected-client context."
        ),
        args_schema=GetClientProfileArgs,
        response_format="content_and_artifact",
    )
