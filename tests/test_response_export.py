"""Offline checks for the Streamlit plain-text response export."""

import ast
from pathlib import Path

from arm_copilot.panel.clients import load_clients
from arm_copilot.schemas import AnswerCard, Citation, ClientContextItem, FinalResponse, Point, SourceRef


APP_PATH = Path(__file__).parents[1] / "app.py"


def _response_to_plain_text():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "response_to_plain_text"
    )
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(APP_PATH), "exec"), namespace)
    return namespace["response_to_plain_text"]


def test_plain_text_export_contains_status_and_citations_without_background_data():
    response = FinalResponse(
        status="answered",
        card=AnswerCard(
            headline="USD same-day cutoff is 12:00 HKT.",
            points=[
                Point(
                    text="USD same-day cutoff is 12:00 HKT.",
                    citations=[Citation(chunk_id="OPS-CUT-001#1.2", quote="| USD | 12:00 | 16:30 | 17:00 |")] ,
                )
            ],
            client_context_used=[ClientContextItem(field="risk_classification", value="Balanced")],
        ),
        sources=[
            SourceRef(
                chunk_id="OPS-CUT-001#1.2",
                doc_id="OPS-CUT-001",
                doc_title="Transaction Cutoff Times",
                clause_id="1.2",
                clause_title="Deposit cutoff times",
                version="3.2",
                effective_date="2026-07-01",
            )
        ],
        trace=["tool[get_client_profile]: retrieved fields: risk_classification"],
    )

    exported = _response_to_plain_text()("What is the USD same-day cutoff?", response)

    assert "Status: Answered" in exported
    assert "OPS-CUT-001#1.2" in exported
    assert '| USD | 12:00 | 16:30 | 17:00 |' in exported
    assert "Agent steps" not in exported
    assert "risk_classification" not in exported
    forbidden_background = [value for client in load_clients() for value in client.background.values()]
    assert not any(value.casefold() in exported.casefold() for value in forbidden_background)
