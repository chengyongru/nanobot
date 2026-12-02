"""Bounded title input from committed model messages, independent of display delivery."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from typing import Any, cast

from nanobot.runtime_context import RUNTIME_CONTEXT_HISTORY_META, public_history_message
from nanobot.session.history_visibility import HIDDEN_HISTORY_META, is_hidden_history_message
from nanobot.session.message_content import message_text
from nanobot.session.summary import is_summary_checkpoint
from nanobot.utils.helpers import strip_think

_MAX_TURNS = 4
_MAX_CHARS = 500
_MAX_RECORDS = 256


@dataclass(frozen=True, slots=True)
class TitleTurn:
    user: str
    assistant: str


@dataclass(frozen=True, slots=True)
class TitleDelta:
    turns: tuple[TitleTurn, ...]
    next_cursor: str | None


def _public_text(message: dict[str, Any]) -> str:
    if RUNTIME_CONTEXT_HISTORY_META in message:
        message = public_history_message(message)
    return strip_think(message_text(message.get("content")))[:_MAX_CHARS]


def _exchanges(messages: Iterator[tuple[int, dict[str, Any]]]) -> Iterator[tuple[TitleTurn, str]]:
    answer = ""
    answered_at = None
    input_ids: list[str] = []
    users: list[tuple[str | None, str | None, str]] = []
    for _, message in islice(messages, _MAX_RECORDS):
        role = message.get("role")
        if role == "assistant" and not answer:
            if message.get("tool_calls") or message.get("_command") or is_hidden_history_message(message):
                continue
            answer = _public_text(message)
            answered_at = message.get("timestamp")
            input_ids = list(message.get("response_input_ids") or ())
            users = []
        elif role == "user" and answer:
            marker = message.get(HIDDEN_HISTORY_META)
            if is_summary_checkpoint(message) or (
                isinstance(marker, dict) and cast(dict[str, Any], marker).get("kind") == "internal_continuation"
            ):
                continue  # These can appear between the actual user input and its answer.
            if message.get("_command") or is_hidden_history_message(message):
                answer = ""
                continue
            input_id = message.get("input_id")
            if input_ids and input_id != input_ids.pop():
                answer = ""  # Don't attribute a different input's reply to this one.
                continue
            users.append((input_id, message.get("timestamp"), _public_text(message)))
            if input_ids:
                continue  # Multiple admitted follow-ups can share a reply.
            users.reverse()
            user = "\n".join(text for _, _, text in users if text)[:_MAX_CHARS]
            if user:
                # Input IDs/timestamps distinguish repeated wording. Physical row
                # indices are deliberately absent: compaction can insert a checkpoint.
                identity = json.dumps([users, answered_at, answer], separators=(",", ":"))
                yield TitleTurn(user, answer), hashlib.sha256(identity.encode()).hexdigest()
            answer = ""


def collect_title_delta(
    messages: Iterator[tuple[int, dict[str, Any]]], cursor: str | None = None,
) -> TitleDelta:
    """Read newest-first canonical rows in a project_session_messages transaction.

    Return at most the newest four unseen complete exchanges, oldest first. An
    old cursor beyond the scan window does not force replay of the backlog. A
    pending input (or an exchange cut off by the scan limit) is not consumed.
    """
    turns: list[TitleTurn] = []
    next_cursor = cursor
    for turn, fingerprint in _exchanges(messages):
        if fingerprint == cursor:
            break
        if not turns:
            next_cursor = fingerprint
        turns.append(turn)
        if len(turns) == _MAX_TURNS:
            break
    return TitleDelta(tuple(reversed(turns)), next_cursor)
