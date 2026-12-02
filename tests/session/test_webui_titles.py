import asyncio
import json
from unittest.mock import AsyncMock, Mock

from nanobot.bus.queue import MessageBus
from nanobot.bus.runtime_events import RuntimeEventContext, TurnCompleted
from nanobot.providers.base import LLMProvider, LLMResponse
from nanobot.session.manager import SessionManager
from nanobot.session.webui_titles import maybe_generate_webui_title
from nanobot.session.webui_turns import WebuiTurnCoordinator
from nanobot.utils.llm_runtime import LLMRuntime

_KEY = "websocket:work"


async def _append(sessions, question, answer):
    draft = await sessions.state.get(_KEY)
    draft.metadata["webui"] = True
    draft.add_message("user", question)
    draft.add_message("assistant", answer)
    await sessions.state.finish_turn(draft)
    return draft.generation


def _answer(summary, title):
    return LLMResponse(content=json.dumps({"summary": summary, "title": title}))


async def test_followup_checkpoints_summary_and_retries_invalid_reply_without_renaming(tmp_path):
    sessions = SessionManager(tmp_path)
    provider = Mock(spec=LLMProvider, provider_name="test")
    provider.chat_stream_with_retry = AsyncMock(side_effect=[
        _answer("Plan a book exchange", "Community book exchange"),
        LLMResponse(content='{"summary":"partial', finish_reason="length"),
        _answer("Shorten the invitation for the book exchange", None),
    ])

    async def update():
        return await maybe_generate_webui_title(sessions=sessions, session_key=_KEY, provider=provider, model="test")

    try:
        await _append(sessions, "Plan a community book exchange", "Here is an invitation.")
        assert await update()
        first = (await sessions.state.read_header(_KEY)).metadata
        await _append(sessions, "Shorten it", "Here is a shorter invitation.")
        assert not await update()
        assert (await sessions.state.read_header(_KEY)).metadata == first
        assert not await update()  # Summary advanced, but no visible rename.
        current = (await sessions.state.read_header(_KEY)).metadata
        assert current["title"] == first["title"]
        assert current["webui_topic"]["cursor"] != first["webui_topic"]["cursor"]
        assert current["webui_topic"]["summary"] == "Shorten the invitation for the book exchange"
        assert not await update()
        assert provider.chat_stream_with_retry.await_count == 3
        prompt = json.loads(provider.chat_stream_with_retry.await_args.args[0][-1]["content"])
        assert prompt == {"summary": first["webui_topic"]["summary"], "title": first["title"],
                          "turns": [{"user": "Shorten it", "assistant": "Here is a shorter invitation."}]}
    finally:
        await sessions.state.aclose()


async def test_legacy_manual_name_is_preserved_while_auto_topic_advances(tmp_path):
    sessions = SessionManager(tmp_path)
    await _append(sessions, "Plan a weekend hike", "Try the hill trail.")
    await sessions.state.update_metadata(_KEY, {"title": "Keep this", "title_user_edited": True})
    provider = Mock(spec=LLMProvider, provider_name="test")
    provider.chat_stream_with_retry = AsyncMock(return_value=_answer("Plan a hike", "Hill trail hike"))
    try:
        assert not await maybe_generate_webui_title(sessions=sessions, session_key=_KEY, provider=provider, model="test")
        metadata = (await sessions.state.read_header(_KEY)).metadata
        assert (metadata["title"], metadata["webui_topic"]["auto_title"]) == ("Keep this", "Hill trail hike")
    finally:
        await sessions.state.aclose()


async def test_slow_title_is_superseded_by_latest_completed_task(tmp_path):
    sessions = SessionManager(tmp_path)
    started, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def generate(messages, **kwargs):
        seen.append(json.loads(messages[-1]["content"]))
        if len(seen) == 1:
            started.set()
            await release.wait()
            return _answer("Design a badge", "Badge design")
        return _answer("New task is the drinks menu", "Picnic drinks menu")

    generation = await _append(sessions, "Design a badge", "Here is the badge.")
    provider = Mock(spec=LLMProvider, provider_name="test")
    provider.chat_stream_with_retry = generate
    runtime = LLMRuntime.capture(provider, "test", context_window_tokens=1000)
    ctx = RuntimeEventContext("websocket", "work", _KEY, {"webui": True}, session_generation=generation)
    completed = TurnCompleted(ctx, runtime=runtime)
    tasks = []
    bus = Mock(spec=MessageBus)
    coordinator = WebuiTurnCoordinator(bus, sessions, lambda coro: tasks.append(asyncio.create_task(coro)))
    try:
        coordinator._schedule_title_update_from_event(completed)
        await asyncio.wait_for(started.wait(), timeout=5)
        await _append(sessions, "Thanks", "You're welcome.")
        coordinator._schedule_title_update_from_event(completed)
        await _append(sessions, "New task: draft the drinks menu", "Here is a menu.")
        coordinator._schedule_title_update_from_event(completed)
        release.set()
        await asyncio.gather(*tasks)
        assert len(tasks) == 1 and len(seen) == 2
        assert seen[-1]["turns"][-1]["user"] == "New task: draft the drinks menu"
        assert (await sessions.state.read_header(_KEY)).metadata["title"] == "Picnic drinks menu"
        bus.publish_outbound.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(*tasks)
        await sessions.state.aclose()


async def test_old_model_result_cannot_write_into_a_reset_session(tmp_path):
    sessions = SessionManager(tmp_path)
    generation = await _append(sessions, "Design a badge", "Here is the badge.")

    async def generate(*args, **kwargs):
        await sessions.state.reset(_KEY)
        return _answer("Design a badge", "Badge design")

    provider = Mock(spec=LLMProvider, provider_name="test")
    provider.chat_stream_with_retry = generate
    try:
        assert not await maybe_generate_webui_title(
            sessions=sessions, session_key=_KEY, provider=provider, model="test", expected_generation=generation,
        )
        header = await sessions.state.read_header(_KEY)
        assert header.generation != generation
        assert header.metadata == {"webui": True}
    finally:
        await sessions.state.aclose()
