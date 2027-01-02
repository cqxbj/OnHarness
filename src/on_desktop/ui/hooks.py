"""Reusable Flet component hooks shared by desktop UI modules."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

__all__ = ["hover_on", "use_hover"]


def hover_on(event: object) -> bool:
    """Extract a bool hover state from Flet hover events or bool payloads."""
    data = getattr(event, "data", None)
    if isinstance(data, bool):
        return data
    return str(data).lower() == "true"


def use_hover() -> tuple[bool, Callable[[object], None]]:
    """Track pointer hover for one component; returns (hovered, on_hover)."""
    hovered, set_hovered = ft.use_state(False)

    def on_hover(event: object) -> None:
        value = hover_on(event)
        if value != hovered:
            set_hovered(value)

    return hovered, on_hover
