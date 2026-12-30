"""Run the separate client-profile and policy multihop evaluation.

This does not alter the core evaluation set or eval/results_latest.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arm_copilot.config import Settings  # noqa: E402
from arm_copilot.evaluation import CaseResult, evaluate_case, load_cases  # noqa: E402


def _check_multihop_requirements(case: dict, resp, result: CaseResult) -> CaseResult:
    """Add checks specific to bounded client context without changing core scoring."""
    problems = list(result.problems)
    client_id = case.get("client_id")

    if (
        client_id
        and case.get("requires_profile_lookup", True)
        and not case.get("expect_escalate")
        and resp.status == "answered"
    ):
        if not any(line.startswith("tool[get_client_profile]: retrieved fields:") for line in resp.trace):
            problems.append("expected a selected-client profile lookup in the trace")
        if not (resp.card and resp.card.client_context_used):
            problems.append("expected non-empty client_context_used")

    payload = resp.model_dump_json().casefold()
    for text in case.get("must_not_say", []):
        if text.casefold() in payload:
            problems.append(f"forbidden client data appeared in response or trace: {text!r}")

    return CaseResult(result.case_id, not problems, problems, result.status, result.attempts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default=str(ROOT / "eval" / "test_set_multihop.json"))
    parser.add_argument("--engine", default="langgraph", choices=["langgraph", "sequential"])
    args = parser.parse_args()

    data = load_cases(Path(args.set))
    settings = Settings.from_env()
    from arm_copilot.factory import create_agent

    agent = create_agent(settings, engine=args.engine)
    results: list[dict] = []
    passed = 0

    for case in data["cases"]:
        try:
            response = agent.ask(case["question"], client_id=case.get("client_id"))
            result = _check_multihop_requirements(case, response, evaluate_case({
                key: value for key, value in case.items() if key != "must_not_say"
            }, response))
            trace = response.trace
        except Exception as exc:
            result = CaseResult(case["id"], False, [f"{type(exc).__name__}: {exc}"])
            trace = []

        passed += result.passed
        print(f"{'PASS' if result.passed else 'FAIL'}  {result.case_id}  status={result.status or 'error'} attempts={result.attempts}")
        for problem in result.problems:
            print(f"      - {problem}")
        results.append(
            {
                "id": result.case_id,
                "client_id": case.get("client_id"),
                "passed": result.passed,
                "problems": result.problems,
                "status": result.status,
                "attempts": result.attempts,
                "trace": trace,
            }
        )

    output = ROOT / "eval" / "results_multihop_latest.json"
    output.write_text(
        json.dumps({"passed": passed, "total": len(data["cases"]), "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {output.relative_to(ROOT)}")
    return 0 if passed == len(data["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
