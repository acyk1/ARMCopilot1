"""Autonomous ARM Copilot agent: ReAct tool-calling loop (`search_policy_kb`) -> CitationGuard validate -> finalize.

All decision logic lives in plain node functions that take and return a state dict. ``build_graph``
wires the ReAct loop and LangGraph ``ToolNode`` into a ``StateGraph``, and ``run_sequential`` runs the
exact same control flow in a simple loop so it can be tested offline without LangGraph installed.

Hard limits (see config.py): at most ``max_answer_attempts`` answer submissions per question, and a
``recursion_limit`` on graph steps. If an answer cannot be backed by verbatim citations from retrieved
clauses, the agent escalates to a human and lists the clauses to read instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, TypedDict

from .client_profile import ClientProfileLookup, format_client_profile, get_client_profile, make_get_client_profile_tool
from .config import Settings
from .guardrail import CitationGuard
from .kb import Chunk
from .prompts import AGENT_SYSTEM, VALIDATION_RETRY_TEMPLATE
from .retrieval import Retriever, ScoredChunk, execute_search_policy_kb, make_search_policy_kb_tool
from .schemas import AgentTurn, AnswerCard, FinalResponse, SourceRef, ToolCallSpec

MSG_NO_SOURCE = (
    "I couldn't find this in the knowledge base, so I won't guess. "
    "Please check with your Desk Head or the policy owner."
)
MSG_UNVERIFIED = (
    "I found related clauses but couldn't give an answer that is fully backed by quotes from them. "
    "Please read the clauses listed below or check with your Desk Head."
)
MSG_OUT_OF_SCOPE = (
    "This looks outside what ARM Copilot covers (cutoff times, pricing tiers, overdraft rates, "
    "authentication, pre-trade requirements). Please check the relevant policy or your Desk Head."
)
MSG_LOW_CONFIDENCE = "Low confidence: the clauses do not fully settle this. Please confirm with your Desk Head before acting."

AgentFn = Callable[[list[Any], bool], AgentTurn]


class AgentState(TypedDict, total=False):
    question: str
    selected_client_id: Optional[str]
    messages: list[Any]
    pending_tool_calls: list[ToolCallSpec]
    deferred_call_ids: list[str]
    submit_call_id: Optional[str]
    chunks: list[ScoredChunk]
    client_context: list[tuple[str, str]]
    profile_not_found: bool
    card: Optional[AnswerCard]
    feedback: Optional[str]
    violations: list[str]
    attempts: int
    outcome: str  # answered | escalated | out_of_scope (set when the run is decided)
    message: str
    trace: list[str]
    response: FinalResponse


@dataclass
class Deps:
    agent_fn: AgentFn
    retriever: Retriever
    guard: CitationGuard
    settings: Settings


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _t(state: AgentState, line: str) -> list[str]:
    return list(state.get("trace", [])) + [line]


def _init_messages(question: str, selected_client_id: Optional[str] = None) -> list[Any]:
    if selected_client_id:
        question += (
            f"\n\nTrusted selected-client context: client_id={selected_client_id}. "
            "This is the only permitted client_id for get_client_profile."
        )
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        return [SystemMessage(content=AGENT_SYSTEM), HumanMessage(content=question)]
    except ImportError:
        return [("system", AGENT_SYSTEM), ("human", question)]


def _make_human_message(content: str) -> Any:
    try:
        from langchain_core.messages import HumanMessage

        return HumanMessage(content=content)
    except ImportError:
        return ("human", content)


def _make_tool_message(tool_call_id: str, content: str, name: str = "search_policy_kb") -> Any:
    try:
        from langchain_core.messages import ToolMessage

        return ToolMessage(content=content, tool_call_id=tool_call_id, name=name)
    except ImportError:
        return {"role": "tool", "tool_call_id": tool_call_id, "name": name, "content": content}


def _merge_chunks(existing: list[ScoredChunk], incoming: list[ScoredChunk]) -> list[ScoredChunk]:
    by_id: dict[str, ScoredChunk] = {sc.chunk.chunk_id: sc for sc in existing}
    for sc in incoming:
        cid = sc.chunk.chunk_id
        if cid not in by_id or sc.score > by_id[cid].score:
            by_id[cid] = sc
    return list(by_id.values())


# --------------------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------------------


def agent_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    q = (state.get("question") or "").strip()
    messages = list(state.get("messages", []))

    if not messages:
        if not q:
            return {
                "outcome": "escalated",
                "message": "Please type a question.",
                "trace": _t(state, "input: empty question"),
            }
        if len(q) > deps.settings.max_question_chars:
            return {
                "outcome": "escalated",
                "message": (
                    f"That question is too long (limit {deps.settings.max_question_chars} characters). "
                    "Please shorten it."
                ),
                "trace": _t(state, "input: question too long, no model call made"),
            }
        messages = _init_messages(q, state.get("selected_client_id"))

    try:
        turn = deps.agent_fn(messages, bool(state.get("selected_client_id")))
    except Exception as exc:
        attempts = state.get("attempts", 0) + 1
        err = f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"
        return {
            "messages": messages,
            "pending_tool_calls": [],
            "deferred_call_ids": [],
            "card": None,
            "submit_call_id": None,
            "attempts": attempts,
            "trace": _t(state, f"agent: attempt {attempts} failed ({err})"),
        }

    if turn.raw_message is not None:
        messages.append(turn.raw_message)
    else:
        messages.append({"role": "assistant", "turn": turn})

    if turn.tool_calls:
        calls_desc = ", ".join(
            (
                f"search_policy_kb(query={tc.args.get('query')!r}, category={tc.args.get('category')!r})"
                if tc.name == "search_policy_kb"
                else f"{tc.name}()"
            )
            for tc in turn.tool_calls
        )
        return {
            "messages": messages,
            "pending_tool_calls": turn.tool_calls,
            "deferred_call_ids": turn.deferred_call_ids,
            "trace": _t(state, f"agent: call {calls_desc}"),
        }

    attempts = state.get("attempts", 0) + 1
    return {
        "messages": messages,
        "pending_tool_calls": [],
        "deferred_call_ids": [],
        "card": turn.card,
        "submit_call_id": turn.submit_call_id,
        "attempts": attempts,
        "trace": _t(state, f"agent: submit answer card (attempt {attempts})"),
    }


def tools_node(state: AgentState, deps: Deps, lc_tool_node: Any = None) -> dict[str, Any]:
    """Execute pending information-tool calls and retain only bounded profile context."""
    messages = list(state.get("messages", []))
    chunks = list(state.get("chunks", []))
    trace = list(state.get("trace", []))
    client_context = list(state.get("client_context", []))
    profile_not_found = bool(state.get("profile_not_found", False))
    calls = state.get("pending_tool_calls", [])
    last_msg = messages[-1] if messages else None

    def record_profile(lookup: ClientProfileLookup) -> None:
        nonlocal client_context, profile_not_found
        if lookup.found:
            client_context = list(lookup.context)
            profile_not_found = False
            trace.append(f"tool[get_client_profile]: retrieved fields: {', '.join(field for field, _ in lookup.context)}")
        else:
            client_context = []
            profile_not_found = True
            trace.append("tool[get_client_profile]: profile not found")

    if lc_tool_node is not None and hasattr(last_msg, "tool_calls") and not state.get("deferred_call_ids"):
        out = lc_tool_node.invoke({"messages": [last_msg]})
        for idx, tmsg in enumerate(out.get("messages", [])):
            messages.append(tmsg)
            call = calls[idx] if idx < len(calls) else None
            name = call.name if call else getattr(tmsg, "name", "")
            content = str(getattr(tmsg, "content", ""))
            if name == "search_policy_kb":
                found: list[ScoredChunk] = list(getattr(tmsg, "artifact", None) or [])
                chunks = _merge_chunks(chunks, found)
                call_arg = call.args if call else {}
                if content.startswith("Error:"):
                    trace.append(
                        f"tool[search_policy_kb]: query={call_arg.get('query')!r} "
                        f"category={call_arg.get('category')!r} failed ({content})"
                    )
                else:
                    ids = ", ".join(c.chunk.chunk_id for c in found) or "none"
                    trace.append(
                        f"tool[search_policy_kb]: query={call_arg.get('query')!r} "
                        f"category={call_arg.get('category')!r} -> {len(found)} clauses: {ids}"
                    )
            elif name == "get_client_profile":
                artifact = getattr(tmsg, "artifact", None)
                if isinstance(artifact, ClientProfileLookup):
                    record_profile(artifact)
                elif content.startswith("Error:"):
                    trace.append(f"tool[get_client_profile]: failed ({content})")
                else:
                    record_profile(ClientProfileLookup(found=False))

    else:
        for tc in calls:
            tool_error = None
            if tc.name == "search_policy_kb":
                try:
                    obs, found = execute_search_policy_kb(
                        deps.retriever,
                        query=tc.args.get("query", ""),
                        category=tc.args.get("category"),
                        top_k=deps.settings.top_k,
                    )
                except Exception as exc:
                    tool_error = f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"
                    obs, found = (
                        f"Invalid search_policy_kb arguments ({tool_error}). "
                        "Provide a non-empty `query` and a valid `category` (or omit `category`).",
                        [],
                    )
                messages.append(_make_tool_message(tc.id, obs, name=tc.name))
                chunks = _merge_chunks(chunks, found)
                if tool_error:
                    trace.append(
                        f"tool[{tc.name}]: query={tc.args.get('query')!r} "
                        f"category={tc.args.get('category')!r} failed ({tool_error})"
                    )
                else:
                    ids = ", ".join(c.chunk.chunk_id for c in found) or "none"
                    trace.append(
                        f"tool[{tc.name}]: query={tc.args.get('query')!r} "
                        f"category={tc.args.get('category')!r} -> {len(found)} clauses: {ids}"
                    )
            elif tc.name == "get_client_profile":
                lookup = get_client_profile(
                    str(tc.args.get("client_id", "")),
                    state.get("selected_client_id"),
                )
                messages.append(_make_tool_message(tc.id, format_client_profile(lookup), name=tc.name))
                record_profile(lookup)
            else:
                messages.append(_make_tool_message(tc.id, f"Unknown tool '{tc.name}'.", name=tc.name))
                trace.append(f"tool[{tc.name}]: unknown tool")

        for deferred_id in state.get("deferred_call_ids", []):
            messages.append(
                _make_tool_message(
                    deferred_id,
                    "Deferred: inspect the information-tool results first, then call submit_answer_card.",
                    name="submit_answer_card",
                )
            )

    return {
        "messages": messages,
        "chunks": chunks,
        "client_context": client_context,
        "profile_not_found": profile_not_found,
        "pending_tool_calls": [],
        "deferred_call_ids": [],
        "trace": trace,
    }


def validate_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    card = state.get("card")
    attempts = state.get("attempts", 0)
    messages = list(state.get("messages", []))
    submit_call_id = state.get("submit_call_id")

    def _append_feedback(fb_text: str) -> list[Any]:
        prompt = VALIDATION_RETRY_TEMPLATE.format(feedback=fb_text)
        if submit_call_id:
            return messages + [_make_tool_message(submit_call_id, prompt, name="submit_answer_card")]
        return messages + [_make_human_message(prompt)]

    if card is None:
        fb = "The previous output could not be turned into the answer card format. Return a complete AnswerCard."
        return {
            "messages": _append_feedback(fb),
            "violations": [fb],
            "feedback": fb,
            "trace": _t(state, "validate: no usable card"),
        }

    if state.get("profile_not_found"):
        return {
            "outcome": "escalated",
            "message": "I couldn't retrieve the selected client's profile, so I won't guess. Please check with your Desk Head.",
            "trace": _t(state, "validate: selected client profile not found"),
        }

    if card.client_context_used:
        retrieved_context = dict(state.get("client_context", []))
        submitted_context = {item.field: item.value for item in card.client_context_used}
        if not retrieved_context or any(retrieved_context.get(field) != value for field, value in submitted_context.items()):
            fb = (
                "client_context_used must contain only exact field/value pairs returned by get_client_profile. "
                "Do not put client facts in points or other answer fields."
            )
            return {
                "messages": _append_feedback(fb),
                "violations": [fb],
                "feedback": fb,
                "trace": _t(state, "validate: client context was not returned by the profile tool"),
            }

        other_text = "\n".join(
            [
                card.headline,
                *(f"{kv.label}: {kv.value}" for kv in card.key_values),
                *(point.text for point in card.points),
                *card.exceptions,
                card.signoff_by or "",
                card.note or "",
            ]
        ).casefold()
        for field, value in submitted_context.items():
            label = field.replace("_", " ")
            phrases = (f"{label} is {value}", f"{label}: {value}", f"{label}={value}", f"client {label} {value}")
            if any(phrase.casefold() in other_text for phrase in phrases):
                fb = "Client facts returned by get_client_profile belong only in client_context_used."
                return {
                    "messages": _append_feedback(fb),
                    "violations": [fb],
                    "feedback": fb,
                    "trace": _t(state, "validate: client fact appeared outside client_context_used"),
                }

    if card.out_of_scope:
        return {
            "outcome": "out_of_scope",
            "message": MSG_OUT_OF_SCOPE,
            "trace": _t(state, "validate: out_of_scope"),
        }

    if card.cannot_answer:
        if not state.get("chunks"):
            return {
                "outcome": "escalated",
                "message": MSG_NO_SOURCE,
                "trace": _t(state, "validate: no matching clauses retrieved"),
            }
        why = card.note or "the clauses do not contain the answer"
        return {
            "outcome": "escalated",
            "message": f"The retrieved clauses don't answer this: {why}. Please check with your Desk Head.",
            "trace": _t(state, "validate: model reports the clauses do not contain the answer"),
        }

    by_id = {sc.chunk.chunk_id: sc.chunk for sc in state.get("chunks", [])}
    result = deps.guard.validate(card, by_id, state["question"])
    if result.passed:
        return {"outcome": "answered", "violations": [], "trace": _t(state, f"validate[{result.engine}]: passed")}

    codes = ", ".join(sorted({v.code for v in result.violations})) or "failed"
    feedback = "\n".join(f"- {v}" for v in result.violations)
    update: dict[str, Any] = {
        "messages": _append_feedback(feedback),
        "violations": [str(v) for v in result.violations],
        "feedback": feedback,
        "trace": _t(
            state,
            f"validate[{result.engine}]: failed ({codes}) after attempt {attempts}: "
            + " | ".join(str(v)[:160] for v in result.violations[:3]),
        ),
    }
    if result.error:  # the guard itself broke: retrying the model will not help
        update.update(outcome="escalated", message=MSG_UNVERIFIED)
    return update


def finalize_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    outcome = state.get("outcome")
    chunks = state.get("chunks", [])
    by_id = {sc.chunk.chunk_id: sc.chunk for sc in chunks}
    attempts = state.get("attempts", 0)
    card = state.get("card")

    if outcome is None:  # validation kept failing and the attempt budget is spent
        outcome = "escalated"
        fallback_msg = MSG_UNVERIFIED if chunks else MSG_NO_SOURCE
        state = {**state, "message": fallback_msg}

    trace = _t(state, f"finalize: {outcome}")

    if outcome == "answered" and card is not None:
        cited: list[str] = []
        for p in card.points:
            for c in p.citations:
                if c.chunk_id not in cited:
                    cited.append(c.chunk_id)
        flags = []
        message = ""
        if card.confidence == "low":
            flags.append("low_confidence")
            message = MSG_LOW_CONFIDENCE
        if card.requires_signoff:
            flags.append("requires_signoff")
        response = FinalResponse(
            status="answered",
            message=message,
            card=card,
            sources=[_source_ref(by_id[i]) for i in cited if i in by_id],
            flags=flags,
            attempts=attempts,
            trace=trace,
        )
    else:
        status = "out_of_scope" if outcome == "out_of_scope" else "escalated"
        response = FinalResponse(
            status=status,
            message=state.get("message") or (MSG_UNVERIFIED if chunks else MSG_NO_SOURCE),
            card=None,
            sources=[_source_ref(sc.chunk) for sc in chunks[:3]],
            flags=["escalated"],
            attempts=attempts,
            trace=trace,
        )
    return {"response": response, "trace": trace}


def _source_ref(c: Chunk) -> SourceRef:
    return SourceRef(
        chunk_id=c.chunk_id,
        doc_id=c.doc_id,
        doc_title=c.doc_title,
        clause_id=c.clause_id,
        clause_title=c.clause_title,
        version=c.version,
        effective_date=c.effective_date,
    )


# --------------------------------------------------------------------------------------
# Routing between nodes
# --------------------------------------------------------------------------------------


def after_agent(state: AgentState) -> str:
    if state.get("outcome"):
        return "finalize"
    if state.get("pending_tool_calls"):
        return "tools"
    return "validate"


def after_validate(deps: Deps) -> Callable[[AgentState], str]:
    def _after(state: AgentState) -> str:
        if state.get("outcome"):
            return "finalize"
        if state.get("attempts", 0) < deps.settings.max_answer_attempts:
            return "agent"  # loop back so the agent can fix citations or call search_policy_kb again
        return "finalize"

    return _after


# --------------------------------------------------------------------------------------
# Runners
# --------------------------------------------------------------------------------------


class RecursionLimitExceeded(RuntimeError):
    pass


def run_sequential(
    deps: Deps,
    initial: AgentState,
    on_event: Optional[Callable[[str], None]] = None,
) -> AgentState:
    """Run the ReAct + CitationGuard nodes and optionally emit newly recorded trace lines."""
    state: AgentState = dict(initial)  # type: ignore[assignment]
    emitted_trace_lines = 0
    nodes = {
        "agent": lambda s: agent_node(s, deps),
        "tools": lambda s: tools_node(s, deps),
        "validate": lambda s: validate_node(s, deps),
        "finalize": lambda s: finalize_node(s, deps),
    }
    nxt = {
        "agent": after_agent,
        "tools": lambda s: "agent",
        "validate": after_validate(deps),
        "finalize": lambda s: "END",
    }
    node, steps = "agent", 0
    while node != "END":
        steps += 1
        if steps > deps.settings.recursion_limit:
            raise RecursionLimitExceeded(f"More than {deps.settings.recursion_limit} steps")
        state.update(nodes[node](state))  # type: ignore[typeddict-item]
        if on_event:
            trace = state.get("trace", [])
            for line in trace[emitted_trace_lines:]:
                on_event(line)
            emitted_trace_lines = len(trace)
        node = nxt[node](state)
    return state


def build_graph(deps: Deps):
    """Wire the ReAct loop and LangGraph ToolNode into a StateGraph (requires `langgraph`)."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode

    def tool_node_for(state: AgentState) -> Any:
        return ToolNode(
            [
                make_search_policy_kb_tool(deps.retriever, deps.settings.top_k),
                make_get_client_profile_tool(state.get("selected_client_id")),
            ],
            handle_tool_errors=True,
        )

    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda s: agent_node(s, deps))
    graph.add_node("tools", lambda s: tools_node(s, deps, tool_node_for(s)))
    graph.add_node("validate", lambda s: validate_node(s, deps))
    graph.add_node("finalize", lambda s: finalize_node(s, deps))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        after_agent,
        {"tools": "tools", "validate": "validate", "finalize": "finalize"},
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "validate",
        after_validate(deps),
        {"agent": "agent", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


class AgentRunner:
    def __init__(self, deps: Deps, engine: str = "langgraph"):
        if engine not in ("langgraph", "sequential"):
            raise ValueError("engine must be 'langgraph' or 'sequential'")
        self.deps = deps
        self.engine = engine
        self._graph = build_graph(deps) if engine == "langgraph" else None

    def ask(
        self,
        question: str,
        *,
        client_id: Optional[str] = None,
        on_event: Optional[Callable[[str], None]] = None,
    ) -> FinalResponse:
        initial: AgentState = {
            "question": question,
            "selected_client_id": client_id,
            "attempts": 0,
            "chunks": [],
            "client_context": [],
            "profile_not_found": False,
            "trace": [],
        }
        try:
            if self._graph is not None:
                if on_event is None:
                    final = self._graph.invoke(initial, config={"recursion_limit": self.deps.settings.recursion_limit})
                else:
                    emitted_trace_lines = 0
                    final = None
                    for state in self._graph.stream(
                        initial,
                        config={"recursion_limit": self.deps.settings.recursion_limit},
                        stream_mode="values",
                    ):
                        trace = state.get("trace", [])
                        for line in trace[emitted_trace_lines:]:
                            on_event(line)
                        emitted_trace_lines = len(trace)
                        final = state
                    if final is None:
                        raise RuntimeError("Agent graph returned no state.")
            else:
                final = run_sequential(self.deps, initial, on_event=on_event)
        except Exception as exc:
            if isinstance(exc, RecursionLimitExceeded) or type(exc).__name__ == "GraphRecursionError":
                line = "stopped: step limit reached"
                if on_event:
                    on_event(line)
                return FinalResponse(
                    status="escalated",
                    message="This took too many steps, so I stopped. Please check with your Desk Head.",
                    flags=["escalated"],
                    trace=[line],
                )
            raise
        return final["response"]
