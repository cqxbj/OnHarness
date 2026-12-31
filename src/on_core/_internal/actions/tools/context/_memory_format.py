"""Tool-layer adapter for rendering memory entries via input callbacks."""

from __future__ import annotations

from ....state.memory import MemoryEntry
from .._base import SessionToolView


def format_memory_for_tool(
    view: SessionToolView,
    entry: MemoryEntry,
    *,
    bullet: bool = False,
) -> str:
    """Render one memory using the prompt renderer injected by the loop."""
    renderer = view.render_memory_entry
    if renderer is None:
        raise RuntimeError("memory entry renderer is not configured")
    return renderer(entry, bullet=bullet)
