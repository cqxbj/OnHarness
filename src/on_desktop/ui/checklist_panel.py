"""Composer checklist entry and expanded read-only checklist panel."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

from on_core import contracts

from ..formatting import truncate
from .sidebar import _use_hover
from .theme import (
    DEFAULT_CONTENT_WIDTH,
    HOVER_ANIM,
    MONO_FONT,
    Palette,
    mono_style,
    popover_shadow,
)


@ft.component
def ChecklistTrigger(
    palette: Palette,
    *,
    checklist: tuple[contracts.ChecklistItemOutput, ...],
    expanded: bool,
    on_toggle: Callable[[], None],
    compact: bool = False,
):
    """Compact Checklist entry for the composer top-right utility slot."""
    hovered, hover = _use_hover()
    total = len(checklist)
    completed = sum(
        1 for item in checklist if item.status == contracts.ChecklistStatus.COMPLETED
    )
    active = next(
        (
            item.content
            for item in checklist
            if item.status == contracts.ChecklistStatus.IN_PROGRESS
        ),
        "",
    )
    pending = next(
        (item.content for item in checklist if item.status == contracts.ChecklistStatus.PENDING),
        "",
    )
    all_done = total > 0 and completed == total
    if active:
        summary = active
    elif all_done:
        summary = "All done"
    elif pending:
        summary = f"Next: {pending}"
    else:
        summary = ""
    icon_color = palette.green if all_done else palette.accent
    controls: list[ft.Control] = [
        ft.Icon(
            ft.Icons.CHECK_CIRCLE_ROUNDED if all_done else ft.Icons.CHECKLIST_ROUNDED,
            size=13.5,
            color=icon_color,
        ),
        ft.Text(
            "Checklist",
            size=palette.fs(12.5),
            weight=ft.FontWeight.W_600,
            color=palette.text,
        ),
        ft.Text(
            f"{completed}/{total}",
            size=palette.fs(11),
            font_family=MONO_FONT,
            style=mono_style(
                palette,
                size=11,
                weight=ft.FontWeight.W_500,
                color=palette.text_secondary,
            ),
        ),
    ]
    if summary and not compact:
        controls.extend(
            [
                ft.Text(
                    "·",
                    size=palette.fs(11),
                    color=palette.text_tertiary,
                ),
                ft.Text(
                    truncate(summary, 30),
                    size=palette.fs(11.5),
                    color=palette.text_secondary,
                    max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS,
                ),
            ]
        )
    controls.append(
        ft.Icon(
            ft.Icons.EXPAND_LESS if expanded else ft.Icons.EXPAND_MORE,
            size=15,
            color=palette.accent if hovered else palette.text_tertiary,
        )
    )
    return ft.Container(
        data="checklist-trigger",
        content=ft.Row(
            controls,
            spacing=5,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=palette.accent_soft if hovered else palette.surface_raised,
        border_radius=8,
        padding=ft.Padding.only(left=8, right=5, top=4.5, bottom=4.5),
        animate=HOVER_ANIM,
        ink=True,
        tooltip="Collapse checklist" if expanded else "Expand checklist",
        on_hover=hover,
        on_click=lambda _e: on_toggle(),
    )


@ft.component
def ChecklistPanel(
    palette: Palette,
    *,
    checklist: tuple[contracts.ChecklistItemOutput, ...],
    content_width: int = DEFAULT_CONTENT_WIDTH,
    on_close: Callable[[], None] | None = None,
):
    """Expanded read-only checklist card, right-aligned under the trigger."""
    total = len(checklist)
    completed = sum(
        1 for item in checklist if item.status == contracts.ChecklistStatus.COMPLETED
    )
    all_done = total > 0 and completed == total
    rows: list[ft.Control] = []
    line_height = round(18 * palette.font_scale)
    estimated_height = 0
    for index, item in enumerate(checklist):
        content = item.content
        status = item.status
        if status == contracts.ChecklistStatus.COMPLETED:
            icon = ft.Icon(
                ft.Icons.CHECK_CIRCLE_ROUNDED,
                size=14,
                color=palette.text_tertiary,
            )
            text_color = palette.text_tertiary
            decoration: ft.TextDecoration | None = ft.TextDecoration.LINE_THROUGH
            weight = ft.FontWeight.W_400
        elif status == contracts.ChecklistStatus.IN_PROGRESS:
            icon = ft.Icon(
                ft.Icons.RADIO_BUTTON_CHECKED_ROUNDED,
                size=14,
                color=palette.accent,
            )
            text_color = palette.text
            decoration = None
            weight = ft.FontWeight.W_600
        else:
            icon = ft.Icon(
                ft.Icons.RADIO_BUTTON_UNCHECKED_ROUNDED,
                size=14,
                color=palette.text_tertiary,
            )
            text_color = palette.text_secondary
            decoration = None
            weight = ft.FontWeight.W_400
        wrapped_lines = max(1, (len(content) + 36) // 37)
        estimated_height += wrapped_lines * line_height + 10 + (3 if index else 0)
        rows.append(
            ft.Container(
                content=ft.Row(
                    [
                        ft.Container(
                            content=icon,
                            padding=ft.Padding.only(top=1),
                        ),
                        ft.Text(
                            content,
                            size=palette.fs(12.5),
                            color=text_color,
                            weight=weight,
                            style=(
                                ft.TextStyle(decoration=decoration, height=1.4)
                                if decoration is not None
                                else ft.TextStyle(height=1.4)
                            ),
                            expand=True,
                        ),
                    ],
                    spacing=8,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
                bgcolor=(
                    palette.accent_soft
                    if status == contracts.ChecklistStatus.IN_PROGRESS
                    else None
                ),
                border_radius=7,
                padding=ft.Padding.symmetric(horizontal=8, vertical=5),
            )
        )
    header_controls: list[ft.Control] = [
        ft.Icon(
            ft.Icons.CHECK_CIRCLE_ROUNDED if all_done else ft.Icons.CHECKLIST_ROUNDED,
            size=14,
            color=palette.green if all_done else palette.accent,
        ),
        ft.Text(
            "Checklist",
            size=palette.fs(12.5),
            weight=ft.FontWeight.W_600,
            color=palette.text,
        ),
        ft.Text(
            f"{completed}/{total}",
            size=palette.fs(11),
            font_family=MONO_FONT,
            style=mono_style(
                palette,
                size=11,
                weight=ft.FontWeight.W_500,
                color=palette.green if all_done else palette.text_secondary,
            ),
            expand=True,
        ),
    ]
    if on_close is not None:
        header_controls.append(
            ft.IconButton(
                data="checklist-panel-close",
                icon=ft.Icons.CLOSE_ROUNDED,
                icon_size=14,
                icon_color=palette.text_tertiary,
                tooltip="Close checklist",
                style=ft.ButtonStyle(
                    padding=ft.Padding.all(2),
                    overlay_color=palette.surface_hover,
                ),
                width=22,
                height=22,
                on_click=lambda _e: on_close(),
            )
        )
    list_height = 220 if estimated_height > 220 else None
    if not rows:
        rows.append(
            ft.Text(
                "No steps yet.",
                size=palette.fs(12),
                color=palette.text_secondary,
            )
        )
    return ft.Container(
        data="checklist-panel",
        width=min(370, content_width),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=12,
        padding=ft.Padding.symmetric(horizontal=12, vertical=10),
        shadow=popover_shadow(palette),
        content=ft.Column(
            [
                ft.Row(
                    header_controls,
                    spacing=6,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                ft.Divider(height=1, thickness=1, color=palette.border),
                ft.Column(
                    rows,
                    spacing=3,
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                    height=list_height,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ],
            spacing=8,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
    )
