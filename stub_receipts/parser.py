"""
Parses a Claude Code session JSONL file into a Session object.

Approach:
    1. Load all events from the JSONL file.
    2. Sort events chronologically by timestamp.
    3. Walk events in order. Each real user prompt opens a new Turn.
       Every assistant event after it (until the next real prompt) belongs
       to that turn.
    4. Extract tool calls, response text, and token counts per turn.
    5. Return a complete Session object ready for rendering.

Why we use timestamps instead of parentUuid trees:
    Claude Code's parentUuid forms a linear chain (each event points to the
    immediately previous event, regardless of type), not a per-turn tree.
    Timestamp ordering is more reliable for assigning events to turns.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from stub_receipts.models import FileChange, Session, ToolCall, Turn


def _parse_timestamp(ts: str) -> datetime:
    """Claude Code uses ISO 8601 with Z suffix. Python wants +00:00."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _load_events(jsonl_path: Path) -> list[dict[str, Any]]:
    """Read every JSON line into a list of dicts. Skips malformed lines."""
    events: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Warning: skipping malformed line {line_num}: {e}")
    return events


def _is_real_user_prompt(event: dict) -> bool:
    """
    Determine if a 'user' event is a real prompt typed by the user,
    versus a synthetic tool-result message or a local Claude Code command.

    Real prompts: message.content is a non-empty string AND doesn't start
    with a Claude Code command tag.
    """
    if event.get("type") != "user":
        return False

    msg = event.get("message", {})
    content = msg.get("content", "")

    # Tool results have content as a list.
    if isinstance(content, list):
        return False

    if not isinstance(content, str):
        return False

    stripped = content.strip()
    if not stripped:
        return False

    # Filter out Claude Code's internal local-command events.
    command_prefixes = (
        "<command-name>",
        "<command-message>",
        "<command-stdout>",
        "<local-command-stdout>",
        "<local-command-caveat>",
    )
    if stripped.startswith(command_prefixes):
        return False

    return True


def _extract_tool_calls(content: list[dict]) -> list[ToolCall]:
    """
    Pull tool_use blocks out of an assistant message's content array.
    Anthropic API content blocks have a 'type' field — we want type='tool_use'.
    """
    tool_calls: list[ToolCall] = []
    for block in content:
        if block.get("type") == "tool_use":
            tool_calls.append(
                ToolCall(
                    name=block.get("name", "Unknown"),
                    arguments=block.get("input", {}),
                )
            )
    return tool_calls


def _extract_response_text(content: list[dict]) -> str:
    """Concatenate all text blocks (ignoring thinking and tool_use blocks)."""
    parts = []
    for block in content:
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts).strip()


def _add_assistant_to_turn(turn: Turn, asst_event: dict, model_counter: dict[str, int]) -> None:
    """
    Merge one assistant event's data into a turn.
    Used by parse_session — extracted for readability.
    """
    asst_msg = asst_event.get("message", {})
    content = asst_msg.get("content", [])
    if not isinstance(content, list):
        content = []

    turn.tool_calls.extend(_extract_tool_calls(content))

    text = _extract_response_text(content)
    if text:
        turn.response_text = (turn.response_text + "\n" + text).strip()

    usage = asst_msg.get("usage", {})
    turn.input_tokens += usage.get("input_tokens", 0)
    turn.output_tokens += usage.get("output_tokens", 0)
    turn.cache_read_tokens += usage.get("cache_read_input_tokens", 0)
    turn.cache_creation_tokens += usage.get("cache_creation_input_tokens", 0)

    model = asst_msg.get("model")
    if model:
        model_counter[model] = model_counter.get(model, 0) + 1

    turn.ended_at = _parse_timestamp(asst_event["timestamp"])


def parse_session(jsonl_path: str | Path) -> Session:
    """
    Parse a Claude Code session JSONL into a Session object.

    Raises FileNotFoundError if the path doesn't exist.
    Raises ValueError if the file has no real user prompts.
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Session file not found: {path}")

    events = _load_events(path)
    if not events:
        raise ValueError(f"Session file is empty: {path}")

    # Pull session-level metadata.
    session_id = ""
    cwd = ""
    git_branch = None
    for ev in events:
        if "sessionId" in ev:
            session_id = ev["sessionId"]
        if "cwd" in ev and not cwd:
            cwd = ev["cwd"]
        if "gitBranch" in ev and ev["gitBranch"]:
            git_branch = ev["gitBranch"]
        if session_id and cwd:
            break

    project_name = Path(cwd).name if cwd else "unknown"

    # Sort all events chronologically. Some events may lack a timestamp
    # (rare — typically meta events); sort those to the start using
    # the minimum datetime as a fallback.
    def _ts_key(ev: dict) -> datetime:
        ts = ev.get("timestamp")
        if not ts:
            return datetime.min.replace(tzinfo=None)
        try:
            parsed = _parse_timestamp(ts)
            # Strip tzinfo for consistent sorting.
            return parsed.replace(tzinfo=None)
        except (ValueError, TypeError):
            return datetime.min.replace(tzinfo=None)

    events_sorted = sorted(events, key=_ts_key)

    # Walk chronologically. Track the current turn; every assistant event
    # we encounter belongs to the most-recently-opened turn.
    turns: list[Turn] = []
    model_counter: dict[str, int] = {}
    current_turn: Turn | None = None

    for ev in events_sorted:
        ev_type = ev.get("type")

        if ev_type == "user" and _is_real_user_prompt(ev):
            # Start a new turn.
            msg = ev.get("message", {})
            prompt_text = msg.get("content", "")
            if isinstance(prompt_text, list):
                prompt_text = "\n".join(
                    b.get("text", "") for b in prompt_text if b.get("type") == "text"
                )

            current_turn = Turn(
                number=len(turns) + 1,
                prompt=prompt_text.strip(),
                started_at=_parse_timestamp(ev["timestamp"]),
            )
            turns.append(current_turn)

        elif ev_type == "assistant" and current_turn is not None:
            # Attribute to whichever turn is currently open.
            _add_assistant_to_turn(current_turn, ev, model_counter)

        # All other event types (system, attachment, file-history-snapshot,
        # permission-mode, synthetic tool-result users) are ignored here.
        # We'll incorporate file-history-snapshots in Sprint 3.5.

    if not turns:
        raise ValueError(f"No real user prompts found in {path}")

    dominant_model = (
        max(model_counter, key=model_counter.get) if model_counter else "unknown"
    )

    session_started = turns[0].started_at
    session_ended = turns[-1].ended_at or turns[-1].started_at

    return Session(
        session_id=session_id,
        project_name=project_name,
        cwd=cwd,
        git_branch=git_branch,
        model=dominant_model,
        started_at=session_started,
        ended_at=session_ended,
        turns=turns,
        files_changed=[],
    )