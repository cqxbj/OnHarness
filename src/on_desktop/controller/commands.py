"""Desktop-local slash command metadata."""

from __future__ import annotations

from on_core import contracts

CLEAR_CONVERSATION_COMMAND = "/clear"
DELETE_SESSION_COMMAND = "/delete-session"
HOST_COMMANDS = (
    contracts.CommandOutput(
        name="delete-session",
        path="delete-session",
        description="Delete this session and its saved record",
        executable=True,
        children=(),
    ),
)
