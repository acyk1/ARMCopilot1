"""Static regression checks for the Streamlit cached-agent call path."""

import ast
from pathlib import Path


APP_PATH = Path(__file__).parents[1] / "app.py"


def test_chat_uses_one_versioned_cached_agent_call():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    cached_agent_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "get_agent"
    ]
    assert cached_agent_calls
    assert all(len(call.args) == 1 and not call.keywords for call in cached_agent_calls)

    chat_ask_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "ask"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "get_agent"
    ]
    assert len(chat_ask_calls) == 1
