"""
Data models for a parsed Claude Code session.

This is the contract between the parser (which reads JSONL) and the renderer
(which produces HTML). Everything our receipt shows must come from these
classes — if it's not here, the receipt can't display it.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


# A single tool invocation by the AI (Read, Edit, Write, Bash, etc.).
@dataclass
class ToolCall:
    name: str                       # "Read", "Edit", "Write", "Bash", etc.
    arguments: dict                 # Raw input as it appeared in the JSONL
    result: str | None = None       # Text result from the tool (truncated)
    is_error: bool = False          # Tool returned an error
    timestamp: datetime | None = None


# A file the AI touched during the session.
@dataclass
class FileChange:
    path: str                       # Relative file path
    operation: Literal["created", "edited", "read"]
    lines_added: int = 0
    lines_removed: int = 0
    before_content: str | None = None  # From file-history snapshots, if available
    after_content: str | None = None


# One back-and-forth: a user prompt and everything the AI did to satisfy it.
@dataclass
class Turn:
    number: int                     # 1, 2, 3...
    prompt: str                     # The user's message text
    response_text: str = ""         # Final assistant text (excluding tool use)
    tool_calls: list[ToolCall] = field(default_factory=list)
    started_at: datetime | None = None
    ended_at: datetime | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


# The whole parsed session — what gets handed to the renderer.
@dataclass
class Session:
    session_id: str
    project_name: str               # Inferred from cwd basename
    cwd: str                        # Full working directory path
    git_branch: str | None
    model: str                      # Most-used model in the session
    started_at: datetime
    ended_at: datetime
    turns: list[Turn] = field(default_factory=list)
    files_changed: list[FileChange] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return (self.ended_at - self.started_at).total_seconds()

    @property
    def total_input_tokens(self) -> int:
        return sum(t.input_tokens for t in self.turns)

    @property
    def total_output_tokens(self) -> int:
        return sum(t.output_tokens for t in self.turns)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(t.cache_read_tokens for t in self.turns)

    @property
    def total_cache_creation_tokens(self) -> int:
        return sum(t.cache_creation_tokens for t in self.turns)