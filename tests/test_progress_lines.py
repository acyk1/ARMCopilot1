"""Offline checks for safe, factual live-progress labels."""

import ast
import re
from pathlib import Path

from arm_copilot.panel.clients import load_clients


APP_PATH = Path(__file__).parents[1] / "app.py"


def _progress_line():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "progress_line")
    namespace = {"re": re}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(APP_PATH), "exec"), namespace)
    return namespace["progress_line"]


def test_progress_lines_are_trace_based_and_exclude_background_text():
    progress = _progress_line()
    lines = [
        progress("agent: call search_policy_kb(query='USD deposit cutoff', category='cutoff_times')"),
        progress("tool[search_policy_kb]: query='USD deposit cutoff' category='cutoff_times' -> 3 clauses: OPS-CUT-001#1.2"),
        progress("agent: submit answer card (attempt 1)"),
        progress("validate[guardrails-ai]: passed"),
        progress("finalize: escalated"),
    ]

    assert lines == [
        "Searching policy: cutoff_times",
        "Found 3 clauses",
        "Checking the answer against quotes",
        "Quote check passed",
        "Escalated to Desk Head",
    ]
    assert progress("unrecognized trace event") is None
    forbidden_background = [value for client in load_clients() for value in client.background.values()]
    assert not any(
        value.casefold() in line.casefold()
        for value in forbidden_background
        for line in lines
        if line is not None
    )
