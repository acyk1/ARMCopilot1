"""Tests for the LangGraph ReAct / ToolNode wiring and the Guardrails AI adapter."""

import importlib.util
import unittest

from arm_copilot.agent import AgentRunner, Deps
from arm_copilot.config import Settings
from arm_copilot.guardrail import GUARDRAILS_AVAILABLE, CitationGuard
from arm_copilot.kb import load_chunks
from arm_copilot.retrieval import KeywordRetriever
from arm_copilot.schemas import AgentTurn, AnswerCard, ClientContextItem, Point, ToolCallSpec

from .golden_cards import GOLDEN

HAVE_LANGGRAPH = importlib.util.find_spec("langgraph") is not None
CHUNKS = load_chunks(Settings().kb_dir)
BY_ID = {c.chunk_id: c for c in CHUNKS}
QUESTION = "A client wants to place a USD time deposit with same-day value. What is the cutoff time?"


def _search_turn(query="USD deposit same-day cutoff", category="cutoff_times", call_id="call_1"):
    return AgentTurn(
        tool_calls=[ToolCallSpec(id=call_id, name="search_policy_kb", args={"query": query, "category": category})]
    )


def _submit_turn(card, call_id="sub_1"):
    return AgentTurn(card=card, submit_call_id=call_id)


@unittest.skipUnless(HAVE_LANGGRAPH, "langgraph is not installed")
class LangGraphWiringTests(unittest.TestCase):
    def runner(self, turns, **settings):
        queue = list(turns)
        calls = []

        def agent_fn(messages, profile_tool_available=False):
            calls.append(list(messages))
            return queue.pop(0) if len(queue) > 1 else queue[0]

        s = Settings(require_guardrails=False, **settings)
        deps = Deps(
            agent_fn=agent_fn,
            retriever=KeywordRetriever(CHUNKS),
            guard=CitationGuard(require_guardrails=False),
            settings=s,
        )
        return AgentRunner(deps, engine="langgraph"), calls

    def test_happy_path_through_langgraph(self):
        runner, calls = self.runner([_search_turn(), _submit_turn(GOLDEN["Q01"])])
        resp = runner.ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(len(calls), 2)

    def test_native_aimessage_executes_langgraph_tool_node(self):
        """Verify real LangChain AIMessage tool_calls execute through LangGraph's prebuilt ToolNode."""
        from langchain_core.messages import AIMessage, ToolMessage

        ai_search = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "lc_call_1",
                    "name": "search_policy_kb",
                    "args": {"query": "USD deposit same-day cutoff", "category": "cutoff_times"},
                    "type": "tool_call",
                }
            ],
        )
        ai_submit = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "lc_sub_1",
                    "name": "submit_answer_card",
                    "args": GOLDEN["Q01"].model_dump(),
                    "type": "tool_call",
                }
            ],
        )
        turns = [
            AgentTurn(
                tool_calls=[
                    ToolCallSpec(
                        id="lc_call_1",
                        name="search_policy_kb",
                        args={"query": "USD deposit same-day cutoff", "category": "cutoff_times"},
                    )
                ],
                raw_message=ai_search,
            ),
            AgentTurn(card=GOLDEN["Q01"], submit_call_id="lc_sub_1", raw_message=ai_submit),
        ]
        runner, calls = self.runner(turns)
        resp = runner.ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertIsInstance(calls[1][-1], ToolMessage)
        self.assertIn("OPS-CUT-001#1.2", calls[1][-1].content)

    def test_native_aimessage_executes_bounded_profile_tool(self):
        """The LangGraph path returns only the selected client's bounded profile context."""
        from langchain_core.messages import AIMessage, ToolMessage

        ai_profile = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "lc_profile_1",
                    "name": "get_client_profile",
                    "args": {"client_id": "C-1001"},
                    "type": "tool_call",
                }
            ],
        )
        card = GOLDEN["Q01"].model_copy(
            update={"client_context_used": [ClientContextItem(field="tier", value="A")]}
        )
        turns = [
            AgentTurn(
                tool_calls=[ToolCallSpec(id="lc_profile_1", name="get_client_profile", args={"client_id": "C-1001"})],
                raw_message=ai_profile,
            ),
            _search_turn(),
            _submit_turn(card),
        ]
        runner, calls = self.runner(turns)
        resp = runner.ask(QUESTION, client_id="C-1001")
        self.assertEqual(resp.status, "answered")
        self.assertIsInstance(calls[1][-1], ToolMessage)
        self.assertNotIn("source_of_assets", calls[1][-1].content)
        self.assertTrue(any("retrieved fields: tier" in line for line in resp.trace))

    def test_multihop_reformulation_through_langgraph(self):
        runner, calls = self.runner([
            _search_turn(query="zzzz unmatched", category="pricing_tiers", call_id="c1"),
            _search_turn(query="USD deposit same-day cutoff", category="cutoff_times", call_id="c2"),
            _submit_turn(GOLDEN["Q01"]),
        ])
        resp = runner.ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(len(calls), 3)

    def test_retry_then_answer_through_langgraph(self):
        bad = AnswerCard(headline="x", points=[Point(text="12:00 HKT", citations=[])])
        runner, calls = self.runner([_search_turn(), _submit_turn(bad, "s1"), _submit_turn(GOLDEN["Q01"], "s2")])
        resp = runner.ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.attempts, 2)
        last_feedback = getattr(calls[2][-1], "content", "") or calls[2][-1].get("content", "")
        self.assertIn("uncited_point", last_feedback)

    def test_escalation_after_repeated_failures_through_langgraph(self):
        bad = AnswerCard(headline="x", points=[Point(text="12:00 HKT", citations=[])])
        runner, _ = self.runner([_search_turn(), _submit_turn(bad)])
        resp = runner.ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertEqual(resp.attempts, 2)

    def test_step_limit_through_langgraph(self):
        runner, _ = self.runner([_search_turn()], recursion_limit=3)
        resp = runner.ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertIn("too many steps", resp.message)


@unittest.skipUnless(GUARDRAILS_AVAILABLE, "guardrails-ai is not installed")
class GuardrailsAdapterTests(unittest.TestCase):
    def test_engine_is_guardrails_ai(self):
        self.assertEqual(CitationGuard(require_guardrails=True).engine, "guardrails-ai")

    def test_good_answer_passes(self):
        res = CitationGuard().validate(GOLDEN["Q01"], BY_ID, QUESTION)
        self.assertTrue(res.passed, [str(v) for v in res.violations])
        self.assertFalse(res.error)

    def test_uncited_answer_is_blocked(self):
        bad = AnswerCard(headline="x", points=[Point(text="The cutoff is 12:00 HKT.", citations=[])])
        res = CitationGuard().validate(bad, BY_ID, QUESTION)
        self.assertFalse(res.passed)
        self.assertFalse(res.error)

    def test_all_golden_answers_pass(self):
        import json
        from pathlib import Path

        cases = {c["id"]: c for c in json.loads((Path(__file__).parents[1] / "eval" / "test_set_v1.json").read_text())["cases"]}
        guard = CitationGuard()
        for qid, card in GOLDEN.items():
            res = guard.validate(card, BY_ID, cases[qid]["question"])
            self.assertTrue(res.passed, f"{qid}: {[str(v) for v in res.violations]}")


class GuardrailsRequirementTests(unittest.TestCase):
    @unittest.skipIf(GUARDRAILS_AVAILABLE, "only meaningful when guardrails-ai is missing")
    def test_missing_guardrails_is_a_loud_error_by_default(self):
        with self.assertRaises(RuntimeError):
            CitationGuard(require_guardrails=True)


if __name__ == "__main__":
    unittest.main()
