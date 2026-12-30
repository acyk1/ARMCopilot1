"""Offline tests for the bounded fictional-client profile tool."""

from datetime import date

from arm_copilot.client_profile import format_client_profile, get_client_profile
from arm_copilot.schemas import CLIENT_PROFILE_FIELD_WHITELIST


def test_profile_tool_returns_only_whitelisted_fields_for_selected_mock_client():
    lookup = get_client_profile("C-1001", "C-1001", today=date(2026, 11, 2))

    assert lookup.found
    assert [field for field, _ in lookup.context] == list(CLIENT_PROFILE_FIELD_WHITELIST)
    observation = format_client_profile(lookup)
    assert "source_of_assets" not in observation
    assert "Sale of a family manufacturing business" not in observation
    assert "knowledge_and_experience" not in observation


def test_profile_tool_returns_not_found_for_unknown_client():
    lookup = get_client_profile("C-9999", "C-9999", today=date(2026, 11, 2))

    assert not lookup.found
    assert lookup.context == ()
    assert format_client_profile(lookup) == "No profile found for the selected client. Do not infer or guess client data."


def test_profile_tool_does_not_allow_a_different_mock_client_id():
    lookup = get_client_profile("C-1002", "C-1001", today=date(2026, 11, 2))

    assert not lookup.found
    assert lookup.context == ()
