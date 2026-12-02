import json
from unittest.mock import AsyncMock, Mock

import pytest

from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from nanobot.session.title_generation import TitleUpdate, generate_title_update

_TURNS = [{"user": "用哪种纸？", "assistant": "用再生纸。"}]


async def _update(provider: LLMProvider, model: str = "title-model") -> TitleUpdate | None:
    return await generate_title_update(
        provider=provider, model=model, session_key="test:cards", summary="为读书会做邀请卡。",
        title="读书会邀请卡", turns=_TURNS,
    )


@pytest.mark.parametrize("suggestion, expected", [(None, None), ("读书会邀请卡", None), ("再生纸邀请卡", "再生纸邀请卡")])
async def test_update_carries_topic_forward(suggestion: str | None, expected: str | None) -> None:
    summary = "用再生纸制作读书会邀请卡。"
    provider = Mock(spec=LLMProvider, provider_name="custom")
    provider.chat_stream_with_retry = AsyncMock(return_value=LLMResponse(
        content=json.dumps({"summary": summary, "title": suggestion}), reasoning_content="private reasoning",
    ))

    assert await _update(provider) == TitleUpdate(summary, expected)
    call = provider.chat_stream_with_retry.await_args
    assert json.loads(call.args[0][-1]["content"]) == {
        "summary": "为读书会做邀请卡。", "title": "读书会邀请卡", "turns": _TURNS,
    }
    assert call.kwargs["model"] == "title-model"
    assert call.kwargs["max_tokens"] > 96  # #6718: budget includes reasoning


@pytest.mark.parametrize("provider_name, model, effort", [
    ("openai", "gpt-4o", None),
    ("anthropic", "claude-3-5-sonnet-latest", None),
    ("custom", "deepseek-v4.1-flash", None),
    ("moonshot", "kimi-k3.1-pro", "low"),
    ("deepseek", "deepseek-v4-flash", "low"),
    ("opencode_go", "deepseek-v4.1-flash", "low"),
])
async def test_title_effort_only_for_known_models(provider_name: str, model: str, effort: str | None) -> None:
    provider = Mock(spec=LLMProvider, provider_name=provider_name)
    text = "Document the error code and `<think>` token"
    provider.chat_stream_with_retry = AsyncMock(return_value=LLMResponse(
        content=json.dumps({"summary": text, "title": text}),
    ))
    assert await _update(provider, model) == TitleUpdate(text, text)
    assert provider.chat_stream_with_retry.await_args.kwargs["reasoning_effort"] == effort


@pytest.mark.parametrize("field", ["summary", "title"])
@pytest.mark.parametrize("invalid", ["标题：<think> private reasoning", "Results <think> private", "A" + chr(0xD800) + "B"])
async def test_reject_unsafe_generated_text(field: str, invalid: str) -> None:
    payload = {"summary": "A summary", "title": "A title", field: invalid}
    provider = Mock(spec=LLMProvider, provider_name="custom")
    provider.chat_stream_with_retry = AsyncMock(return_value=LLMResponse(content=json.dumps(payload)))
    assert await _update(provider) is None


@pytest.mark.parametrize("response", [
    LLMResponse(content='{"summary":"Picnic","title":"Picnic menu"}', finish_reason="length"),
    LLMResponse(content='{"summary":"Picnic","title":null}', finish_reason="error"),
    LLMResponse(content='{"summary":"Picnic","title":null}', tool_calls=[ToolCallRequest("1", "name", {})]),
    LLMResponse(content=None, reasoning_content='{"summary":"Picnic","title":"Picnic menu"}'),
    LLMResponse(content='```json\n{"summary":"Picnic","title":null}\n```'),
    LLMResponse(content='{"summary":"Picnic","title":null,"title":"Revised"}'),
    LLMResponse(content='{"title":"Picnic"}'),
    LLMResponse(content='{"summary":"Picnic","title":42}'),
    LLMResponse(content='{"summary":"  ","title":"Picnic"}'),
    LLMResponse(content='{"summary":"Picnic","title":"<think>consider a title"}'),
    LLMResponse(content=json.dumps({"summary": "Picnic", "title": "x" * 61})),
])
async def test_unusable_response_is_not_a_partial_update(response: LLMResponse) -> None:
    provider = Mock(spec=LLMProvider, provider_name="custom")
    provider.chat_stream_with_retry = AsyncMock(return_value=response)
    assert await _update(provider) is None


async def test_provider_failure_is_not_an_update() -> None:
    provider = Mock(spec=LLMProvider, provider_name="custom")
    provider.chat_stream_with_retry = AsyncMock(side_effect=TimeoutError())
    assert await _update(provider) is None
