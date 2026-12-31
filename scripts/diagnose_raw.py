"""Show the single-attempt raw agent execution and exactly which grounding checks failed, bypassing retries.

    python scripts/diagnose_raw.py --set eval/test_set_v2.json --ids T01,T05,T10

Writes eval/diagnosis_raw.txt. Contains only fictional knowledge-base content and your test questions.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arm_copilot.config import Settings  # noqa: E402
from arm_copilot.evaluation import load_cases  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(ROOT / "eval" / "test_set_v2.json"))
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", default=str(ROOT / "eval" / "diagnosis_raw.txt"))
    args = ap.parse_args()

    from arm_copilot.factory import create_agent

    data = load_cases(Path(args.set))
    cases = data["cases"] + data.get("guardrail_cases", [])
    wanted = {x.strip() for x in args.ids.split(",")}
    settings = replace(Settings.from_env(), max_answer_attempts=1)
    agent = create_agent(settings)
    out: list[str] = []
    for case in [c for c in cases if c["id"] in wanted]:
        start = len(out)
        out.append(f"=== {case['id']}: {case['question']}")
        print(f"... running {case['id']}", flush=True)
        try:
            resp = agent.ask(case["question"])
            out.append(f"Status: {resp.status} (attempts={resp.attempts})")
            if resp.card is not None:
                out.append("Raw card:\n" + resp.card.model_dump_json(indent=2))
            else:
                out.append(f"Message: {resp.message}")
            out.append("Sources: " + (", ".join(s.chunk_id for s in resp.sources) or "none"))
            out.append("Trace:")
            out.extend(f"  {t}" for t in resp.trace)
        except Exception:
            out.append("ERROR (send this too):\n" + traceback.format_exc())
        out.append("")
        print("\n".join(out[start:]), flush=True)
    text = "\n".join(out)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
