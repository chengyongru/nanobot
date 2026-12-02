"""Maintain a WebUI session's topic without changing its conversation context."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, cast

from nanobot.providers.base import LLMProvider
from nanobot.session.manager import SessionHistoryPayload, SessionManager, metadata_title
from nanobot.session.sqlite_store import SessionConflictError
from nanobot.session.title_generation import generate_title_update
from nanobot.session.title_inputs import TitleDelta, collect_title_delta


@dataclass(frozen=True)
class _Topic:
    cursor: str | None
    summary: str
    title: str

    @classmethod
    def read(cls, metadata: dict[str, Any]) -> _Topic:
        raw: object = metadata.get("webui_topic")
        state = cast(dict[str, object], raw) if isinstance(raw, dict) else {}
        cursor = state.get("cursor")
        summary = state.get("summary")
        # Current clients keep manual overrides in sidebar state. Older sessions
        # can have a manual name in metadata.title; never feed it back or replace it.
        title = state.get("auto_title") if metadata.get("title_user_edited") is True else metadata_title(metadata)
        return cls(cursor if isinstance(cursor, str) else None, summary if isinstance(summary, str) else "",
                   title if isinstance(title, str) else "")


async def maybe_generate_webui_title(
    *, sessions: SessionManager, session_key: str, provider: LLMProvider, model: str,
    expected_generation: str | None = None, is_current: Callable[[], bool] = lambda: True,
) -> bool:
    """Checkpoint one valid update; return whether clients need fresh title metadata."""
    def snapshot(
        header: SessionHistoryPayload, messages: Iterator[tuple[int, dict[str, Any]]],
    ) -> tuple[str, _Topic, TitleDelta] | None:
        metadata = header["metadata"]
        generation = header["generation"]
        if metadata.get("webui") is not True or expected_generation not in (None, generation):
            return None
        previous = _Topic.read(metadata)
        return generation, previous, collect_title_delta(messages, previous.cursor)

    source = await sessions.state.project_session_messages(session_key, snapshot)
    if source is None:
        return False
    generation, previous, delta = source
    if not delta.turns or not is_current():
        return False
    update = await generate_title_update(
        provider=provider, model=model, session_key=session_key, summary=previous.summary, title=previous.title,
        turns=[{"user": turn.user, "assistant": turn.assistant} for turn in delta.turns],
    )
    if update is None or not is_current():
        return False

    def commit(metadata: dict[str, Any]) -> bool:
        if _Topic.read(metadata) != previous:
            raise SessionConflictError("session topic advanced during generation")
        title = update.title or previous.title
        topic = {"cursor": delta.next_cursor, "summary": update.summary}
        metadata["webui_topic"] = topic
        if metadata.get("title_user_edited") is True:
            topic["auto_title"] = title
            return False
        if update.title is None or title == previous.title:
            return False
        metadata["title"] = title
        return True

    try:
        changed, _ = await sessions.state.mutate_metadata(session_key, commit, expected_generation=generation)
    except SessionConflictError:
        return False
    return changed
