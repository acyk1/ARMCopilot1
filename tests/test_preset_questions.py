"""Static checks for the visitor-facing question presets in app.py."""

import ast
from pathlib import Path

from arm_copilot.panel.clients import load_clients


APP_PATH = Path(__file__).parents[1] / "app.py"


def _preset_questions() -> tuple[str, ...]:
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PRESET_QUESTIONS" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            return tuple(value)
    raise AssertionError("PRESET_QUESTIONS is not defined in app.py")


def test_preset_questions_are_non_empty_and_do_not_expose_background_text():
    presets = _preset_questions()

    assert presets
    assert all(isinstance(question, str) and question.strip() for question in presets)
    forbidden_background = [value for client in load_clients() for value in client.background.values()]
    for question in presets:
        assert not any(value.casefold() in question.casefold() for value in forbidden_background)
