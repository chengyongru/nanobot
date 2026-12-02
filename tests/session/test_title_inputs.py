from collections.abc import Iterator
from typing import Any

from nanobot.runtime_context import (
    RUNTIME_CONTEXT_HISTORY_META,
    RuntimeContextBlock,
    append_runtime_context,
)
from nanobot.session.manager import Session, SessionManager
from nanobot.session.title_inputs import TitleDelta, TitleTurn, collect_title_delta


def _rows(session: Session) -> Iterator[tuple[int, dict[str, Any]]]:
    return ((i, session.messages[i]) for i in reversed(range(len(session.messages))))


def test_cursor_uses_latest_bounded_new_exchanges_even_after_a_backlog():
    session = Session(key="websocket:title")
    session.add_message("user", "repeat", input_id="user:0")
    session.add_message("assistant", "repeat")
    old = collect_title_delta(_rows(session)).next_cursor
    for i in range(1, 9):
        session.add_message("user", f"{i}:" + "u" * 600)
        session.add_message("assistant", f"{i}:" + "a" * 600)
    delta = collect_title_delta(_rows(session), old)
    assert delta.turns == tuple(TitleTurn(f"{i}:" + "u" * 498, f"{i}:" + "a" * 498) for i in range(5, 9))
    assert collect_title_delta(_rows(session), delta.next_cursor) == TitleDelta((), delta.next_cursor)


def test_only_visible_text_from_attributed_inputs_and_final_answer_enters_title():
    session = Session(key="websocket:title")
    content, marker = append_runtime_context(
        [{"type": "image_attachment", "id": "a" * 64}, {"type": "text", "text": "caption"}],
        [RuntimeContextBlock(source="test", content="runtime only")],
    )
    session.add_message("user", content, input_id="user:a", **{RUNTIME_CONTEXT_HISTORY_META: marker})
    session.add_message("user", "follow-up", input_id="user:b")
    session.add_message("assistant", "running", tool_calls=[{"id": "tool-1"}])
    session.add_message("tool", "raw result", tool_call_id="tool-1")
    session.add_message("user", "continue", _hidden_history={"kind": "internal_continuation"})
    session.add_message("assistant", "<think>reasoning</think>answer", response_input_ids=["user:a", "user:b"])
    session.add_message("user", "/status", _command=True)
    session.add_message("assistant", "command receipt", _command=True)
    session.add_message("user", "automation", _automation_turn={"kind": "cron"})
    session.add_message("assistant", "automated answer")
    session.add_message("user", "unfinished question")
    session.add_message("assistant", "<think>still thinking", reasoning_content="internal details")
    session.add_message("user", [{"type": "image_attachment", "id": "b" * 64}])
    session.add_message("assistant", "unattributed image description")
    assert collect_title_delta(_rows(session)).turns == (TitleTurn("caption\nfollow-up", "answer"),)


async def test_committed_projection_resumes_after_checkpoint_insertion_and_restart(tmp_path):
    key = "websocket:title"
    manager = SessionManager(tmp_path)
    draft = await manager.state.get(key)
    draft.add_message("user", "repeat", input_id="user:first", timestamp="2026-01-01T00:00:00")
    draft.add_message("assistant", "same answer", timestamp="2026-01-01T00:00:00")
    await manager.state.finish_turn(draft)
    first = manager.project_session_messages(key, lambda _, rows: collect_title_delta(rows))
    assert first is not None and first.turns == (TitleTurn("repeat", "same answer"),)
    assert first.next_cursor is not None
    await manager.state.update_metadata(key, {"cursor": first.next_cursor})
    await manager.state.commit_summary(draft, "private checkpoint", archive_end=1)
    draft = await manager.state.get(key)
    draft.add_message("user", "repeat", input_id="user:second", timestamp="2026-01-01T00:00:00")
    await manager.state.prepare_input(draft)
    draft.add_message("assistant", "same answer", timestamp="2026-01-01T00:00:00")
    assert manager.project_session_messages(
        key, lambda header, rows: collect_title_delta(rows, header["metadata"]["cursor"]),
    ) == TitleDelta((), first.next_cursor)
    await manager.state.finish_turn(draft)
    await manager.state.aclose()

    reopened = SessionManager(tmp_path)
    try:
        after = reopened.project_session_messages(
            key, lambda header, rows: collect_title_delta(rows, header["metadata"]["cursor"]),
        )
        assert after is not None and after.turns == first.turns
        assert after.next_cursor != first.next_cursor
        assert reopened.project_session_messages(
            key, lambda _, rows: collect_title_delta(rows, after.next_cursor),
        ) == TitleDelta((), after.next_cursor)
    finally:
        await reopened.state.aclose()


def test_tool_heavy_unfinished_turn_caps_source_rows_without_advancing_cursor():
    def records():
        for i in range(128):
            yield 300 - 2 * i, {"role": "tool", "content": "raw result", "tool_call_id": str(i)}
            yield 299 - 2 * i, {"role": "assistant", "tool_calls": [{"id": str(i)}]}
        raise AssertionError("scanned past source budget")

    assert collect_title_delta(records(), "previous") == TitleDelta((), "previous")
