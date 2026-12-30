"""Offline checks for the Streamlit full-clause viewer helpers."""

import ast
from pathlib import Path

from arm_copilot.config import Settings
from arm_copilot.kb import load_chunks
from arm_copilot.panel.clients import load_clients
from arm_copilot.schemas import SourceRef


APP_PATH = Path(__file__).parents[1] / "app.py"


def _viewer_helpers():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    names = {"clause_text_for_id", "clause_viewer_entries"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {function.name for function in functions} == names
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(APP_PATH), "exec"), namespace)
    return namespace["clause_text_for_id"], namespace["clause_viewer_entries"]


def test_clause_text_lookup_returns_existing_text_or_none():
    lookup, _ = _viewer_helpers()
    chunks = {chunk.chunk_id: chunk for chunk in load_chunks(Settings().kb_dir)}

    assert lookup("OPS-CUT-001#1.2", chunks) == chunks["OPS-CUT-001#1.2"].content
    assert lookup("OPS-NOT-FOUND#0.0", chunks) is None


def test_clause_viewer_entries_do_not_include_mock_client_background_text():
    _, entries_for = _viewer_helpers()
    chunks = {chunk.chunk_id: chunk for chunk in load_chunks(Settings().kb_dir)}
    source = SourceRef(
        chunk_id="OPS-CUT-001#1.2",
        doc_id="OPS-CUT-001",
        doc_title="Transaction Cutoff Times",
        clause_id="1.2",
        clause_title="Deposit cutoff times",
        version="3.2",
        effective_date="2026-07-01",
    )

    entries = entries_for([source], chunks)
    assert entries == [(source.chunk_id, chunks[source.chunk_id].content)]
    rendered_text = "\n".join(text or "" for _, text in entries)
    forbidden_background = [value for client in load_clients() for value in client.background.values()]
    assert not any(value.casefold() in rendered_text.casefold() for value in forbidden_background)
