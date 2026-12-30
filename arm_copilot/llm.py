"""Tool-calling model setup (Anthropic direct, or any model through OpenRouter, via LangChain).

Binds the native function tools (`search_policy_kb`, `get_client_profile`, and `submit_answer_card`) to the agent chat model
with `tool_choice="any"`. The rest of the agent receives a plain callable `AgentFn`, allowing offline
control-flow testing with stand-ins.
"""

from __future__ import annotations

from typing import Any, Callable

from .config import Settings
from .schemas import (
    GET_CLIENT_PROFILE_TOOL_SCHEMA,
    SEARCH_POLICY_KB_TOOL_SCHEMA,
    SUBMIT_ANSWER_TOOL_SCHEMA,
    AgentTurn,
    AnswerCard,
    ToolCallSpec,
)

AgentFn = Callable[[list[Any], bool], AgentTurn]


def _chat_model(settings: Settings, model_name: str, max_tokens: int, timeout: int):
    """Build a chat model for the configured provider. Imports are lazy so tests need no packages."""
    provider = settings.llm_provider
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model_name, temperature=0.0, max_tokens=max_tokens, timeout=timeout, max_retries=1)
    if provider == "openrouter":
        if "/" not in model_name:
            raise ValueError(
                f"'{model_name}' is not an OpenRouter model name. Use the 'vendor/model' form "
                "from openrouter.ai/models in ARM_ANSWER_MODEL."
            )
        key = settings.openrouter_api_key
        if not key:
            raise ValueError("OPENROUTER_API_KEY is not set.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=key,
            base_url=settings.openrouter_base_url,
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=1,
        )
    raise ValueError(f"Unknown ARM_LLM_PROVIDER '{provider}'. Use 'anthropic' or 'openrouter'.")


def make_agent_fn(settings: Settings) -> AgentFn:
    """Create the autonomous tool-calling step callable for the ReAct loop."""
    model = _chat_model(settings, settings.answer_model, settings.max_answer_tokens, 60)
    policy_bound = model.bind_tools(
        [SEARCH_POLICY_KB_TOOL_SCHEMA, SUBMIT_ANSWER_TOOL_SCHEMA],
        tool_choice="any",
    )
    profile_bound = model.bind_tools(
        [SEARCH_POLICY_KB_TOOL_SCHEMA, GET_CLIENT_PROFILE_TOOL_SCHEMA, SUBMIT_ANSWER_TOOL_SCHEMA],
        tool_choice="any",
    )

    def step(messages: list[Any], profile_tool_available: bool = False) -> AgentTurn:
        ai_msg = (profile_bound if profile_tool_available else policy_bound).invoke(messages)
        raw_calls = getattr(ai_msg, "tool_calls", None) or []

        information_calls: list[ToolCallSpec] = []
        submit_calls: list[tuple[str, dict[str, Any]]] = []
        for idx, tc in enumerate(raw_calls):
            tc_id = tc.get("id") or f"call_{idx}"
            name = tc.get("name", "")
            args = tc.get("args") or {}
            if name in ("search_policy_kb", "get_client_profile"):
                information_calls.append(ToolCallSpec(id=tc_id, name=name, args=args))
            elif name == "submit_answer_card":
                submit_calls.append((tc_id, args))

        if information_calls:
            return AgentTurn(
                tool_calls=information_calls,
                deferred_call_ids=[cid for cid, _ in submit_calls],
                raw_message=ai_msg,
            )

        if submit_calls:
            submit_id, args = submit_calls[0]
            return AgentTurn(
                card=AnswerCard.model_validate(args),
                submit_call_id=submit_id,
                raw_message=ai_msg,
            )

        raise ValueError("The agent model returned neither a `search_policy_kb` nor a `submit_answer_card` tool call.")

    return step
