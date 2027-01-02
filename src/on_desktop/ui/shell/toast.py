"""Declarative application-level toast notification overlay."""

from __future__ import annotations

import flet as ft

from ..context import use_controller, use_palette, use_shell
from ..theme import popover_shadow


@ft.memo
@ft.component
def ToastOverlay():
    """Render transient app-level toast notices without re-rendering siblings."""
    shell = use_shell()
    palette = use_palette()
    toast = shell.toast
    if toast is None:
        return ft.Container(visible=False)

    controller = use_controller()
    accent = palette.red if toast.error else palette.accent
    icon = ft.Icons.ERROR_OUTLINE_ROUNDED if toast.error else ft.Icons.INFO_OUTLINE_ROUNDED
    return ft.Container(
        right=20,
        bottom=20,
        bgcolor=palette.surface,
        border=ft.Border.all(1, ft.Colors.with_opacity(0.35, accent)),
        border_radius=10,
        padding=ft.Padding.symmetric(horizontal=12, vertical=9),
        shadow=popover_shadow(palette),
        content=ft.Row(
            [
                ft.Icon(icon, size=15, color=accent),
                ft.Text(
                    toast.text,
                    size=palette.fs(12),
                    color=palette.text,
                    max_lines=3,
                    overflow=ft.TextOverflow.ELLIPSIS,
                ),
                ft.IconButton(
                    icon=ft.Icons.CLOSE_ROUNDED,
                    icon_size=14,
                    icon_color=palette.text_tertiary,
                    tooltip="Dismiss",
                    on_click=lambda _e, tid=toast.id: controller.dismiss_toast(tid),
                    style=ft.ButtonStyle(padding=ft.Padding.all(2)),
                ),
            ],
            spacing=8,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )
