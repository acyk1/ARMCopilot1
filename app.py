"""ARM Copilot panel: pick a client and product, see the facts and the checklist, and ask questions in chat.

Run:  streamlit run app.py

All clients and knowledge-base content are FICTIONAL. Ticking a step is a visual aid only: it is not saved
and it is not a compliance record.
"""

from __future__ import annotations

import html
import re
from datetime import date

import streamlit as st

from arm_copilot.config import Settings
from arm_copilot.kb import load_chunks
from arm_copilot.panel import checklists as cl
from arm_copilot.panel.clients import load_clients, risk_profile_valid
from arm_copilot.panel.facts import CURRENCIES, PRODUCTS, VALUE_DATES, ScenarioInputs, build_facts

st.set_page_config(page_title="ARM Copilot", page_icon="🗂️", layout="wide")

TONE_COLOURS = {
    "info": ("#2a3566", "#c9d6ff"),
    "ok": ("#14532d", "#bbf7d0"),
    "warning": ("#713f12", "#fde68a"),
    "blocked": ("#7f1d1d", "#fecaca"),
}

PRESET_QUESTIONS = (
    "What is the USD same-day cutoff for a time deposit?",
    "What standard EUR/USD FX spread applies to the selected client's tier?",
    "Can the selected client place a fund order? Check their risk profile status.",
    "What is the cutoff time for crypto withdrawals?",
    "What is the selected client's source of wealth?",
)

st.markdown(
    """
<style>
.fact-card {border-radius: 12px; padding: 14px 16px; margin-bottom: 12px; min-height: 108px;}
.fact-title {font-size: 0.8rem; opacity: 0.85; margin-bottom: 4px;}
.fact-value {font-size: 1.25rem; font-weight: 700; line-height: 1.25;}
.fact-detail {font-size: 0.78rem; opacity: 0.85; margin-top: 6px;}
.fact-src {font-size: 0.7rem; opacity: 0.7; margin-top: 4px;}
.banner {border-radius: 10px; padding: 10px 14px; background: #fff7ed; color: #7c2d12; font-size: 0.85rem; margin-bottom: 12px;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def get_chunks():
    return {c.chunk_id: c for c in load_chunks(Settings().kb_dir)}


@st.cache_data
def get_clients():
    return load_clients()


@st.cache_resource
def get_agent(cache_version: str):
    from arm_copilot.factory import create_agent  # imported here so the panel opens even if keys are missing

    return create_agent(Settings.from_env())


def fact_card(f) -> str:
    bg, fg = TONE_COLOURS.get(f.tone, TONE_COLOURS["info"])
    srcs = ", ".join(html.escape(s) for s in f.sources)
    detail = f'<div class="fact-detail">{html.escape(f.detail)}</div>' if f.detail else ""
    return (
        f'<div class="fact-card" style="background:{bg};color:{fg}">'
        f'<div class="fact-title">{html.escape(f.title)}</div>'
        f'<div class="fact-value">{html.escape(f.value)}</div>{detail}'
        f'<div class="fact-src">Source: {srcs}</div></div>'
    )


def agent_step_events(trace: list[str]) -> list[str]:
    """Translate trace entries into user-visible, factual agent events only."""
    events: list[str] = []
    for line in trace:
        failed_search = re.fullmatch(
            r"tool\[search_policy_kb\]: query=(?P<query>.+?) category=.+? failed \((?P<error>.+)\)", line
        )
        if failed_search:
            events.append(f"Policy search failed: {failed_search.group('error')}")
            continue

        completed_search = re.fullmatch(
            r"tool\[search_policy_kb\]: query=(?P<query>.+?) category=.+? -> (?P<count>\d+) clauses:.*", line
        )
        if completed_search:
            query = completed_search.group("query").strip("'")
            count = int(completed_search.group("count"))
            noun = "clause" if count == 1 else "clauses"
            events.append(f"Searched policy: {query} → {count} {noun}")
            continue

        profile_fields = re.fullmatch(r"tool\[get_client_profile\]: retrieved fields: (?P<fields>.+)", line)
        if profile_fields:
            events.append(f"Retrieved client profile: {profile_fields.group('fields')}")
            continue
        if line == "tool[get_client_profile]: profile not found":
            events.append("Client profile not found")
            continue

        if re.fullmatch(r"validate\[.+\]: passed", line):
            events.append("Validation passed")
            continue
        if line.startswith("validate[") and ": failed (" in line:
            events.append(f"Validation failed: {line.split(': ', 1)[1]}")
            continue
        if line == "finalize: answered":
            events.append("Answer submitted")
            continue
        if line == "finalize: escalated":
            events.append("Escalated to Desk Head")
            continue
        if line == "finalize: out_of_scope":
            events.append("Out of scope")
            continue
        agent_failure = re.fullmatch(r"agent: attempt \d+ failed \((.*)\)", line)
        if agent_failure:
            events.append(f"Agent call failed: {agent_failure.group(1)}")

    return events


def progress_line(trace_line: str) -> str | None:
    """Turn selected factual trace events into safe, visitor-facing progress text."""
    search_call = re.fullmatch(
        r"agent: call search_policy_kb\(query=.*?, category=(?P<category>.+?)\)(?:, .*|)", trace_line
    )
    if search_call:
        category = search_call.group("category").strip("'")
        return f"Searching policy: {category if category not in {'None', 'null'} else 'all policy areas'}"
    if trace_line == "agent: call get_client_profile()":
        return "Retrieving selected client profile"
    search_result = re.fullmatch(r"tool\[search_policy_kb\]: .* -> (?P<count>\d+) clauses:.*", trace_line)
    if search_result:
        count = int(search_result.group("count"))
        return f"Found {count} {'clause' if count == 1 else 'clauses'}"
    if trace_line.startswith("tool[search_policy_kb]:") and " failed (" in trace_line:
        return "Policy search failed"
    if trace_line.startswith("tool[get_client_profile]: retrieved fields:"):
        return "Retrieved selected client profile"
    if trace_line == "tool[get_client_profile]: profile not found":
        return "Client profile not found"
    if trace_line.startswith("agent: submit answer card"):
        return "Checking the answer against quotes"
    if re.fullmatch(r"validate\[.+\]: passed", trace_line):
        return "Quote check passed"
    if trace_line.startswith("validate[") and ": failed (" in trace_line:
        return "Quote check found issues; retrying"
    if trace_line == "finalize: answered":
        return "Answer submitted"
    if trace_line == "finalize: escalated":
        return "Escalated to Desk Head"
    if trace_line == "finalize: out_of_scope":
        return "Out of scope"
    return None


def response_to_plain_text(question: str, resp) -> str:
    """Create a citation-preserving text export without trace or client-profile data."""
    status = resp.status.replace("_", " ").title()
    lines = ["ARM Copilot response", "Fictional data only.", f"Question: {question}", f"Status: {status}"]

    if resp.status != "answered" or resp.card is None:
        if resp.message:
            lines.append(f"Message: {resp.message}")
        if resp.status == "escalated" and resp.sources:
            lines.append("Clauses to read:")
            lines.extend(f"- {source.chunk_id}" for source in resp.sources)
        return "\n".join(lines)

    card = resp.card
    if card.headline:
        lines.append(f"Headline: {card.headline}")
    for point in card.points:
        lines.append(f"- {point.text}")
        for citation in point.citations:
            lines.append(f"  [{citation.chunk_id}] \"{citation.quote}\"")
    return "\n".join(lines)


def clause_text_for_id(clause_id: str, chunks) -> str | None:
    """Return existing knowledge-base text for a clause ID, if it is available."""
    chunk = chunks.get(clause_id)
    return chunk.content if chunk else None


def clause_viewer_entries(sources, chunks) -> list[tuple[str, str | None]]:
    """Build display entries from cited or escalation source references only."""
    return [(source.chunk_id, clause_text_for_id(source.chunk_id, chunks)) for source in sources]


def clear_conversation() -> None:
    """Clear chat-only state without changing sidebar selections."""
    st.session_state.pop("messages", None)
    st.session_state.pop("preset_question", None)


def show_response(resp) -> None:
    """Render an agent response (an AnswerCard, or an escalation message) with its citations."""
    if resp.status == "answered" and resp.card is not None:
        st.markdown("**Status: Answered**")
    elif resp.status == "out_of_scope":
        st.markdown("**Status: Out of scope**")
    else:
        st.markdown("**Status: Escalated to Desk Head**")

    if resp.status != "answered" or resp.card is None:
        label = "Out of scope" if resp.status == "out_of_scope" else "Escalated: please check with your Desk Head"
        st.warning(f"**{label}**  \n{resp.message}")
    else:
        card = resp.card
        if card.confidence == "low" or "low_confidence" in resp.flags:
            st.warning("Low confidence: some detail may be missing from the question. Check the cited clauses or ask your Desk Head.")
        st.markdown(f"**{card.headline}**")
        for kv in card.key_values:
            st.markdown(f"- **{kv.label}:** {kv.value}")
        for p in card.points:
            cites = ", ".join(f"`{c.chunk_id}`" for c in p.citations)
            st.markdown(p.text)
            st.caption(f"Source: {cites}")
        if card.client_context_used:
            context = ", ".join(f"{item.field}: {item.value}" for item in card.client_context_used)
            st.caption(f"Used client context: {context}")
        for e in card.exceptions:
            st.markdown(f"⚠️ {e}")
        if card.requires_signoff:
            st.info(f"Sign-off needed: {card.signoff_by or 'see the cited clause'}")
        if resp.message:
            st.caption(resp.message)
    if resp.sources:
        label = "Cited clauses" if resp.status == "answered" else "Clauses to read"
        st.markdown(f"**{label}**")
        for s in resp.sources:
            st.caption(f"`{s.chunk_id}` {s.doc_title} v{s.version} (effective {s.effective_date}): {s.clause_title}")
    if resp.status == "answered" or (resp.status == "escalated" and resp.sources):
        with st.expander("View full clauses"):
            for clause_id, text in clause_viewer_entries(resp.sources, get_chunks()):
                st.markdown(f"**{clause_id}**")
                if text is not None:
                    st.text(text)
    if resp.trace:
        with st.expander("Agent steps"):
            events = agent_step_events(resp.trace)
            if events:
                for event in events:
                    st.markdown(f"- {event}")
            else:
                st.caption("No user-visible agent events were recorded.")


# ------------------------------------------------------------------------------------------ sidebar

chunks = get_chunks()
clients = {c.client_id: c for c in get_clients()}

with st.sidebar:
    st.header("Select")
    client_id = st.selectbox("Client", list(clients), format_func=lambda k: f"{clients[k].display_name}")
    product = st.selectbox("Product", list(PRODUCTS), format_func=lambda k: PRODUCTS[k], index=8)
    needs_ccy = product in ("time_deposit", "loan", "overdraft")
    currency = st.selectbox("Currency", CURRENCIES, index=1, disabled=not needs_ccy)
    value_date = st.selectbox("Value date", VALUE_DATES, disabled=product not in ("time_deposit", "loan"))
    amount = st.number_input("Amount or notional (USD equivalent)", min_value=0, value=0, step=100_000,
                             help="Used for amount bands, approvals and payment checks. Leave 0 if not known yet.")
    st.caption("Today's conditions")
    half_day = st.checkbox("Half-day trading day", disabled=product not in ("time_deposit", "loan"))
    severe = st.checkbox("Typhoon No. 8 / Black Rainstorm at 09:00 HKT", disabled=product not in ("time_deposit", "loan"))
    st.divider()
    st.subheader("Try a question")
    for index, preset in enumerate(PRESET_QUESTIONS):
        if st.button(preset, key=f"preset_question_{index}", use_container_width=True):
            st.session_state["preset_question"] = preset
    st.button("Clear conversation", on_click=clear_conversation, use_container_width=True)
    st.divider()
    st.caption("Fictional prototype. No real client or bank data. Ticks are not saved and are not a compliance record.")

client = clients[client_id]
inputs = ScenarioInputs(
    client=client, product=product, currency=currency, value_date=value_date,
    amount_usd=float(amount) if amount else None, half_day=half_day, severe_weather=severe, today=date.today(),
)
overdue = not risk_profile_valid(client.risk_profile_reviewed, inputs.today)

# ------------------------------------------------------------------------------------------ main

st.title("ARM Copilot")
st.markdown(
    '<div class="banner">Fictional prototype for testing. The assistant answers from the fictional policy knowledge base and shows the clauses it used.</div>',
    unsafe_allow_html=True,
)

st.header("Agent workspace")
st.caption("Ask a procedure question. Every answer must be supported by a verbatim policy quote; unsupported questions are escalated to the Desk Head.")
if True:
    include_ctx = st.checkbox("Include the selected client tier, product and currency in my question", value=True)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    question_for_response = ""
    for message_index, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                question_for_response = m["content"]
                st.markdown(question_for_response)
            else:
                show_response(m["response"])
                st.download_button(
                    "Download answer (.txt)",
                    data=response_to_plain_text(question_for_response, m["response"]),
                    file_name="arm-copilot-answer.txt",
                    mime="text/plain",
                    key=f"download_answer_{message_index}",
                )
    typed_question = st.chat_input("Ask about cutoff times, pricing, overdraft rates, authentication, payments or pre-trade steps")
    q = typed_question or st.session_state.pop("preset_question", None)
    if q:
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        question = q
        if include_ctx:
            ctx = f"(Client tier {client.tier}; product: {PRODUCTS[product]}"
            ctx += f"; currency {currency})" if needs_ccy else ")"
            question = f"{q} {ctx}"
        with st.chat_message("assistant"):
            try:
                with st.status("Working on your question", expanded=True) as progress:
                    def on_event(trace_line: str) -> None:
                        line = progress_line(trace_line)
                        if line:
                            progress.write(line)

                    resp = get_agent("live-progress-v1").ask(question, client_id=client_id, on_event=on_event)
                    final_label = {
                        "answered": "Answer submitted",
                        "escalated": "Escalated to Desk Head",
                        "out_of_scope": "Out of scope",
                    }[resp.status]
                    progress.update(label=final_label, state="complete", expanded=False)
                show_response(resp)
                assistant_message_index = len(st.session_state.messages)
                st.session_state.messages.append({"role": "assistant", "response": resp})
                st.download_button(
                    "Download answer (.txt)",
                    data=response_to_plain_text(q, resp),
                    file_name="arm-copilot-answer.txt",
                    mime="text/plain",
                    key=f"download_answer_{assistant_message_index}",
                )
            except Exception as exc:  # show a friendly message, never keys or tracebacks
                st.error("Sorry, the assistant could not answer just now. Check your keys and connection in `.env`, then try again.")
                st.caption(f"Technical note: {type(exc).__name__}")

st.divider()
with st.expander("Operational context", expanded=False):
    st.caption("Quick reference. The assistant above answers from the policy knowledge base.")
    st.caption("Fictional data only. Ticking a checklist item is not saved and is not a compliance record.")
    st.subheader(f"{client.display_name} · Tier {client.tier} · {PRODUCTS[product]}")

    tab_facts, tab_client = st.tabs(["Facts and checklist", "Client overview"])

    with tab_facts:
        facts = build_facts(chunks, inputs)
        cols = st.columns(3)
        for n, f in enumerate(facts):
            with cols[n % 3]:
                st.markdown(fact_card(f), unsafe_allow_html=True)

        phases = cl.checklist_for(product, inputs, overdue)
        total = sum(len(p.steps) for p in phases)
        done = 0
        state_key = lambda step_id: f"chk::{client_id}::{product}::{step_id}"
        for ph in phases:
            for s in ph.steps:
                done += 1 if st.session_state.get(state_key(s.step_id), False) else 0
        st.markdown("### Checklist")
        st.progress(done / total if total else 0.0, text=f"{done} of {total} steps ticked")
        for ph in phases:
            st.markdown(f"**{ph.title}**")
            for s in ph.steps:
                key = state_key(s.step_id)
                ticked = st.session_state.get(key, False)
                box, text = st.columns([0.05, 0.95])
                box.checkbox(f"Done: {s.step_id}", key=key, label_visibility="collapsed")
                text.markdown(f"~~{s.text}~~" if ticked else s.text)
                with text.expander("Why this step", expanded=False):
                    for w in s.why:
                        st.markdown(f"`{w.chunk_id}`: “{w.quote}”")

        def clear_ticks(keys):
            for k in keys:
                st.session_state[k] = False

        st.button("Clear ticks for this client and product", on_click=clear_ticks,
                  args=([state_key(s.step_id) for ph in phases for s in ph.steps],))

    with tab_client:
        c = client
        ok = risk_profile_valid(c.risk_profile_reviewed, inputs.today)
        st.markdown(f"**Tier:** {c.tier}  \n**Risk profile:** {c.risk_profile} (reviewed {c.risk_profile_reviewed.isoformat()}, {'valid' if ok else 'OVERDUE'})  \n"
                    f"**Professional Investor:** {'Yes' if c.professional_investor else 'No'}")
        st.markdown("##### Background summary")
        st.markdown(
            f"- **Source of assets:** {c.background.get('source_of_assets', '')}\n"
            f"- **Business or corporate activity:** {c.background.get('business_activity', '')}\n"
            f"- **Family situation:** {c.background.get('family_situation', '')}\n"
            f"- **Notable past transactions:** {c.background.get('notable_transactions', '')}"
        )
        st.markdown("##### Investor profile")
        st.markdown(
            f"- **Knowledge and experience:** {c.investor_profile.get('knowledge_and_experience', '')}\n"
            f"- **Investment objectives:** {c.investor_profile.get('objectives', '')}"
        )
        st.markdown("##### Other")
        st.markdown(
            f"- **Additional markup:** {', '.join(f'{k}: {v}' for k, v in c.additional_markup.items()) or 'None'}\n"
            f"- **Authorised persons:** {', '.join(c.authorised_persons) or 'None'}"
        )
        st.caption("Use client information only to serve the client. Do not discuss it with another client.")
