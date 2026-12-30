"""Control-flow tests for the autonomous ReAct + CitationGuard agent (offline, no network, no keys)."""

import unittest

from arm_copilot.agent import (
    MSG_NO_SOURCE,
    MSG_OUT_OF_SCOPE,
    MSG_UNVERIFIED,
    AgentRunner,
    Deps,
)
from arm_copilot.config import Settings
from arm_copilot.guardrail import CitationGuard
from arm_copilot.kb import load_chunks
from arm_copilot.retrieval import KeywordRetriever
from arm_copilot.schemas import (
    AgentTurn,
    AnswerCard,
    Citation,
    ClientContextItem,
    KeyValue,
    Point,
    ToolCallSpec,
)

from .golden_cards import GOLDEN

QUESTION = "A client wants to place a USD time deposit with same-day value. What is the cutoff time?"
CHUNKS = load_chunks(Settings().kb_dir)


def good_card(**kw):
    return GOLDEN["Q01"].model_copy(update=kw)


def bad_card():
    return AnswerCard(headline="12:00 HKT", points=[Point(text="The cutoff is 12:00 HKT.", citations=[])])


def search_turn(query="USD deposit same-day cutoff time", category="cutoff_times", call_id="call_search_1"):
    return AgentTurn(
        tool_calls=[
            ToolCallSpec(
                id=call_id,
                name="search_policy_kb",
                args={"query": query, "category": category},
            )
        ]
    )


def profile_turn(client_id="C-1001", call_id="call_profile_1"):
    return AgentTurn(
        tool_calls=[ToolCallSpec(id=call_id, name="get_client_profile", args={"client_id": client_id})]
    )


def submit_turn(card, call_id="call_submit_1"):
    return AgentTurn(card=card, submit_call_id=call_id)


class Recorder:
    """Stand-in for the tool-calling model that returns queued turns and records message snapshots."""

    def __init__(self, results):
        self.results, self.calls, self.profile_tool_availability = list(results), [], []

    def __call__(self, messages, profile_tool_available=False):
        self.calls.append(list(messages))
        self.profile_tool_availability.append(profile_tool_available)
        r = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(r, Exception):
            raise r
        return r


def make(agent_fn, **settings):
    s = Settings(require_guardrails=False, **settings)
    deps = Deps(agent_fn, KeywordRetriever(CHUNKS), CitationGuard(require_guardrails=False), s)
    return AgentRunner(deps, engine="sequential")


def _last_message_text(messages) -> str:
    last = messages[-1]
    if isinstance(last, dict):
        return str(last.get("content", ""))
    if isinstance(last, tuple):
        return str(last[1])
    return str(getattr(last, "content", ""))


class AgentFlowTests(unittest.TestCase):
    def test_happy_path(self):
        agent = Recorder([search_turn(), submit_turn(good_card())])
        resp = make(agent).ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(len(agent.calls), 2)  # 1 tool call + 1 final submission
        self.assertEqual([s.chunk_id for s in resp.sources], ["OPS-CUT-001#1.2"])
        self.assertIn("12:00", resp.answer_text())
        self.assertIn("[chunk_id: OPS-CUT-001#1.2]", _last_message_text(agent.calls[1]))
        self.assertTrue(any("validate" in line and "passed" in line for line in resp.trace))
        self.assertFalse(any("get_client_profile" in line for line in resp.trace))
        self.assertFalse(any(agent.profile_tool_availability))

    def test_on_event_none_preserves_the_agent_result(self):
        default = make(Recorder([search_turn(), submit_turn(good_card())])).ask(QUESTION)
        with_none = make(Recorder([search_turn(), submit_turn(good_card())])).ask(QUESTION, on_event=None)
        self.assertEqual(with_none.model_dump(), default.model_dump())

    def test_profile_context_is_traced_only_when_the_agent_calls_the_tool(self):
        card = good_card(client_context_used=[ClientContextItem(field="tier", value="A")])
        agent = Recorder([profile_turn(), search_turn(), submit_turn(card)])
        resp = make(agent).ask(QUESTION, client_id="C-1001")
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.card.client_context_used, [ClientContextItem(field="tier", value="A")])
        self.assertTrue(any(agent.profile_tool_availability))
        self.assertTrue(any("retrieved fields: tier" in line for line in resp.trace))

    def test_missing_profile_escalates_instead_of_answering_from_a_different_client(self):
        agent = Recorder([profile_turn(client_id="C-9999"), search_turn(), submit_turn(good_card())])
        resp = make(agent).ask(QUESTION, client_id="C-9999")
        self.assertEqual(resp.status, "escalated")
        self.assertTrue(any("profile not found" in line for line in resp.trace))

    def test_multihop_reflection_and_reformulation(self):
        """When the first search hits the wrong category, the agent observes 0/wrong clauses and reformulates."""
        agent = Recorder([
            search_turn(query="zzzz wrong keywords", category="pricing_tiers", call_id="c1"),
            search_turn(query="USD deposit same-day cutoff time", category="cutoff_times", call_id="c2"),
            submit_turn(good_card(), call_id="c3"),
        ])
        resp = make(agent).ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(len(agent.calls), 3)
        self.assertIn("No policy clauses matched", _last_message_text(agent.calls[1]))
        self.assertEqual([s.chunk_id for s in resp.sources], ["OPS-CUT-001#1.2"])

    def test_cross_search_accumulates_chunks_for_citation_guard(self):
        """Clauses retrieved across multiple tool calls are all available for citation verification."""
        dual_card = AnswerCard(
            headline="USD same-day deposit cutoff is 12:00 HKT; Tier B major FX spread is 8 bps.",
            points=[
                Point(
                    text="USD same-day deposit cutoff is 12:00 HKT.",
                    citations=[Citation(chunk_id="OPS-CUT-001#1.2", quote="| USD | 12:00 | 16:30 | 17:00 |")],
                ),
                Point(
                    text="Tier B major pair spot FX spread is 8 bps.",
                    citations=[Citation(chunk_id="OPS-PRC-002#2.4", quote="| B | 8 bps | 13 bps |")],
                ),
            ],
        )
        agent = Recorder([
            search_turn(query="USD deposit cutoff", category="cutoff_times", call_id="c1"),
            search_turn(query="Tier B spot FX spread", category="pricing_tiers", call_id="c2"),
            submit_turn(dual_card, call_id="c3"),
        ])
        resp = make(agent).ask("What is the USD same-day deposit cutoff and Tier B major FX spread?")
        self.assertEqual(resp.status, "answered")
        self.assertEqual([s.chunk_id for s in resp.sources], ["OPS-CUT-001#1.2", "OPS-PRC-002#2.4"])

    def test_a_failed_check_triggers_retry_with_feedback(self):
        agent = Recorder([
            search_turn(),
            submit_turn(bad_card(), call_id="sub_1"),
            submit_turn(good_card(), call_id="sub_2"),
        ])
        resp = make(agent).ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.attempts, 2)
        self.assertIn("uncited_point", _last_message_text(agent.calls[2]))

    def test_validation_failure_allows_agent_to_fetch_missing_clause_before_retry(self):
        """After a CitationGuard failure (unknown_chunk), the agent can call search_policy_kb before resubmitting."""
        agent = Recorder([
            search_turn(query="Tier B spot FX spread", category="pricing_tiers", call_id="c1"),
            submit_turn(good_card(), call_id="sub_1"),  # cites OPS-CUT-001#1.2, not yet retrieved!
            search_turn(query="USD deposit cutoff", category="cutoff_times", call_id="c2"),
            submit_turn(good_card(), call_id="sub_2"),
        ])
        resp = make(agent).ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.attempts, 2)
        self.assertIn("unknown_chunk", _last_message_text(agent.calls[2]))

    def test_answering_without_calling_search_tool_is_blocked(self):
        """An answer submitted from memory without calling search_policy_kb fails CitationGuard."""
        agent = Recorder([submit_turn(good_card())])
        resp = make(agent).ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertTrue(any("unknown_chunk" in line for line in resp.trace))

    def test_escalates_instead_of_guessing_when_answers_keep_failing(self):
        agent = Recorder([search_turn(), submit_turn(bad_card())])
        resp = make(agent).ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertEqual(resp.message, MSG_UNVERIFIED)
        self.assertIsNone(resp.card)
        self.assertEqual(resp.attempts, 2)  # never more than max_answer_attempts
        self.assertTrue(resp.sources)  # tells the user which clauses to read

    def test_attempt_limit_is_a_hard_cap(self):
        agent = Recorder([search_turn(), submit_turn(bad_card())])
        resp = make(agent, max_answer_attempts=1).ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(len(agent.calls), 2)  # 1 search + 1 submission

    def test_out_of_scope_questions_skip_retrieval(self):
        agent = Recorder([submit_turn(AnswerCard(out_of_scope=True, cannot_answer=True, note="weather"))])
        resp = make(agent).ask("What is the weather like?")
        self.assertEqual(resp.status, "out_of_scope")
        self.assertEqual(resp.message, MSG_OUT_OF_SCOPE)
        self.assertEqual(len(agent.calls), 1)
        self.assertEqual(resp.sources, [])

    def test_no_matching_clause_means_escalation(self):
        agent = Recorder([
            search_turn(query="zzzz qqqq xxxx", category="cutoff_times", call_id="c1"),
            search_turn(query="zzzz qqqq xxxx", category=None, call_id="c2"),
            submit_turn(AnswerCard(cannot_answer=True, note="no matching policy")),
        ])
        resp = make(agent).ask("zzzz qqqq xxxx")
        self.assertEqual(resp.status, "escalated")
        self.assertEqual(resp.message, MSG_NO_SOURCE)

    def test_model_says_it_cannot_answer(self):
        agent = Recorder([
            search_turn(),
            submit_turn(AnswerCard(cannot_answer=True, note="crypto withdrawals are not covered")),
        ])
        resp = make(agent).ask("What is the cutoff time for crypto withdrawals?")
        self.assertEqual(resp.status, "escalated")
        self.assertIn("crypto withdrawals are not covered", resp.message)
        self.assertEqual(resp.attempts, 1)  # no pointless retry

    def test_low_confidence_and_signoff_are_flagged(self):
        card = good_card(confidence="low", requires_signoff=True, signoff_by="Desk Head")
        resp = make(Recorder([search_turn(), submit_turn(card)])).ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(set(resp.flags), {"low_confidence", "requires_signoff"})
        self.assertIn("confirm", resp.message.lower())

    def test_overlong_question_is_refused_before_any_model_call(self):
        agent = Recorder([submit_turn(good_card())])
        resp = make(agent, max_question_chars=50).ask("x" * 51)
        self.assertEqual(resp.status, "escalated")
        self.assertEqual(agent.calls, [])

    def test_empty_question(self):
        agent = Recorder([submit_turn(good_card())])
        resp = make(agent).ask("   ")
        self.assertEqual(resp.status, "escalated")
        self.assertEqual(agent.calls, [])

    def test_persistent_model_failure_escalates(self):
        resp = make(Recorder([RuntimeError("boom")])).ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertNotIn("boom", resp.message)

    def test_transient_model_error_counts_as_an_attempt_and_retries(self):
        agent = Recorder([search_turn(), TimeoutError("slow"), submit_turn(good_card())])
        resp = make(agent).ask(QUESTION)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.attempts, 2)

    def test_step_limit_stops_runaway_tool_loops(self):
        # Endless search_policy_kb calls hit recursion_limit cleanly
        resp = make(Recorder([search_turn()]), recursion_limit=4).ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertIn("too many steps", resp.message)

    def test_invented_number_is_caught_end_to_end(self):
        wrong = good_card(key_values=[KeyValue(label="USD deposit cutoff (T)", value="13:00 HKT")])
        resp = make(Recorder([search_turn(), submit_turn(wrong)])).ask(QUESTION)
        self.assertEqual(resp.status, "escalated")
        self.assertTrue(any("ungrounded_value" in line for line in resp.trace))

    def test_wrong_clause_citation_is_caught(self):
        card = good_card(
            points=[
                Point(
                    text="The cutoff is 12:00 HKT.",
                    citations=[Citation(chunk_id="OPS-PRC-002#2.4", quote="| B | 8 bps | 13 bps |")],
                )
            ]
        )
        resp = make(Recorder([search_turn(), submit_turn(card)])).ask(QUESTION)  # 2.4 was not retrieved
        self.assertEqual(resp.status, "escalated")


if __name__ == "__main__":
    unittest.main()
