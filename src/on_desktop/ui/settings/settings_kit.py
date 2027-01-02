"""Shared layout primitives for the Settings surface.

Visual hierarchy has three clear levels:

1. Page header — title, one-line description, actions, drawn directly on the
   tinted settings canvas.
2. Category card — a surface with a tinted header band naming the group and a
   hairline separating it from the body.
3. Rows and fields — item titles, metadata, and form controls inside the card.

The single accent color is reserved for primary actions and active selection;
semantic colors appear only for status.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import flet as ft

from ..theme import (
    DISPLAY_FONT,
    DISPLAY_FONT_FALLBACK,
    MONO_FONT,
    RADIUS_CARD,
    RADIUS_CONTROL,
    Palette,
    mono_style,
)
from ..widgets import compact_input, empty_status, setting_switch


def use_status(
    *,
    reset_key: object = None,
) -> tuple[tuple[str, bool], Callable[[tuple[str, bool]], None], Callable[[], None]]:
    """Shared transient status state for settings panels.

    Every settings surface uses this hook so save/load/error reminders follow
    one lifecycle: local component state, cleared when the component unmounts
    or (when ``reset_key`` is provided) whenever that key changes.
    """
    status, set_status = ft.use_state(empty_status)

    def clear() -> None:
        set_status(empty_status())

    def reset_on_key_change() -> None:
        if reset_key is not None:
            clear()

    # Always call the hook so hook order stays stable even when a caller
    # switches between an unkeyed and keyed status instance.
    ft.use_effect(reset_on_key_change, [reset_key])
    return status, set_status, clear


def field_bg(palette: Palette) -> str:
    """Filled background for inputs and quiet controls inside cards."""
    return palette.code_bg if palette.is_dark else palette.surface


def well_bg(palette: Palette) -> str:
    """Neutral inset fill for secondary controls and grouped segments."""
    return palette.code_bg if palette.is_dark else palette.surface_raised


def band_bg(palette: Palette) -> str:
    """Header-band fill that separates a category from its rows."""
    return palette.surface_raised


def panel_header(
    palette: Palette,
    *,
    title: str,
    description: str = "",
    meta: str = "",
    actions: Sequence[ft.Control] = (),
    notice: tuple[str, str] | None = None,
    children: Sequence[ft.Control] = (),
) -> ft.Column:
    """Page title block: title + quiet meta, one-line description, and actions."""
    title_row: list[ft.Control] = [
        ft.Text(
            title,
            size=palette.fs(24),
            weight=ft.FontWeight.W_600,
            color=palette.text,
            font_family=DISPLAY_FONT,
            font_family_fallback=DISPLAY_FONT_FALLBACK,
            style=ft.TextStyle(letter_spacing=-0.5),
        )
    ]
    if meta:
        title_row.append(
            ft.Text(
                meta,
                style=mono_style(palette, size=11, color=palette.text_tertiary),
            )
        )
    left: list[ft.Control] = [
        ft.Row(
            title_row,
            spacing=10,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
    ]
    if description:
        left.append(
            ft.Text(
                description,
                size=palette.fs(12),
                color=palette.text_tertiary,
                style=ft.TextStyle(height=1.45),
            )
        )
    rows: list[ft.Control] = []
    if actions:
        rows.append(
            ft.Row(
                [
                    ft.Column(left, spacing=5, tight=True, expand=True),
                    ft.Row(
                        list(actions),
                        spacing=6,
                        tight=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                ],
                spacing=14,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
        )
    else:
        rows.append(
            ft.Column(
                left,
                spacing=5,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            )
        )
    if notice is not None and notice[0]:
        rows.append(status_line(palette, notice[0], color=notice[1]))
    rows.extend(children)
    return ft.Column(
        rows,
        spacing=12,
        tight=True,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )


def collection_header(
    palette: Palette,
    *,
    title: str,
    meta: str = "",
    description: str = "",
    icon: ft.IconData | None = None,
    trailing: ft.Control | None = None,
) -> ft.Row:
    """Tinted category band naming a collection and its count."""
    title_row: list[ft.Control] = []
    if icon is not None:
        title_row.append(ft.Icon(icon, size=16, color=palette.accent))
    title_row.append(
        ft.Text(
            title,
            size=palette.fs(13),
            weight=ft.FontWeight.W_600,
            color=palette.text,
            font_family=DISPLAY_FONT,
            font_family_fallback=DISPLAY_FONT_FALLBACK,
            style=ft.TextStyle(letter_spacing=-0.05),
        )
    )
    if meta:
        title_row.append(
            ft.Text(
                meta,
                style=mono_style(palette, size=11, color=palette.text_tertiary),
            )
        )
    text_controls: list[ft.Control] = [
        ft.Row(
            title_row,
            spacing=7,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
    ]
    if description:
        text_controls.append(
            ft.Text(
                description,
                size=palette.fs(11.5),
                color=palette.text_tertiary,
                style=ft.TextStyle(height=1.4),
            )
        )
    header_controls: list[ft.Control] = [
        ft.Column(text_controls, spacing=2, tight=True, expand=True)
    ]
    if trailing is not None:
        header_controls.append(trailing)
    return ft.Row(
        header_controls,
        spacing=12,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )


def card_shell(
    palette: Palette,
    *,
    header: ft.Control,
    body: Sequence[ft.Control],
    spacing: int = 14,
    body_padding: ft.Padding | None = None,
    header_padding: ft.Padding | None = None,
) -> ft.Container:
    """Flat card: a quiet header row, hairline, and body on the same surface."""
    return ft.Container(
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=RADIUS_CARD,
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        content=ft.Column(
            [
                ft.Container(
                    content=header,
                    padding=header_padding
                    or ft.Padding.symmetric(horizontal=20, vertical=16),
                ),
                ft.Container(height=1, bgcolor=palette.border),
                ft.Container(
                    content=ft.Column(
                        list(body),
                        spacing=spacing,
                        tight=True,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    ),
                    padding=body_padding
                    or ft.Padding.symmetric(horizontal=20, vertical=16),
                ),
            ],
            spacing=0,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
    )


def card(
    palette: Palette,
    controls: Sequence[ft.Control],
    *,
    padding: int | ft.Padding = 20,
    spacing: int = 14,
) -> ft.Container:
    """Plain hairline-bordered surface panel."""
    return ft.Container(
        content=ft.Column(
            list(controls),
            spacing=spacing,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=RADIUS_CARD,
        padding=padding,
    )


def section_card(
    palette: Palette,
    *,
    title: str,
    description: str = "",
    icon: ft.IconData | None = None,
    trailing: ft.Control | None = None,
    controls: Sequence[ft.Control] = (),
    padding: int | ft.Padding = 20,
    spacing: int = 16,
) -> ft.Container:
    """Category card: tinted title band + description + stacked controls."""
    header_controls: list[ft.Control] = []
    if icon is not None:
        header_controls.append(ft.Icon(icon, size=17, color=palette.accent))
    header_controls.append(
        ft.Column(
            [
                ft.Text(
                    title,
                    size=palette.fs(15),
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                    font_family=DISPLAY_FONT,
                    font_family_fallback=DISPLAY_FONT_FALLBACK,
                    style=ft.TextStyle(letter_spacing=-0.2),
                ),
                *(
                    [
                        ft.Text(
                            description,
                            size=palette.fs(11.5),
                            color=palette.text_tertiary,
                            style=ft.TextStyle(height=1.4),
                        )
                    ]
                    if description
                    else []
                ),
            ],
            spacing=2,
            tight=True,
            expand=True,
        )
    )
    if trailing is not None:
        header_controls.append(trailing)
    header = ft.Row(
        header_controls,
        spacing=10,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    if isinstance(padding, ft.Padding):
        body_padding = padding
    else:
        body_padding = ft.Padding.symmetric(horizontal=padding, vertical=padding - 4)
    return card_shell(
        palette,
        header=header,
        body=controls,
        spacing=spacing,
        body_padding=body_padding,
    )


def form_section(palette: Palette, title: str) -> ft.Row:
    """In-form group heading with a hairline rule extending to the right."""
    return ft.Row(
        [
            ft.Text(
                title,
                size=palette.fs(12.5),
                weight=ft.FontWeight.W_600,
                color=palette.text,
                font_family=DISPLAY_FONT,
                font_family_fallback=DISPLAY_FONT_FALLBACK,
                style=ft.TextStyle(letter_spacing=-0.05),
            ),
            ft.Container(height=1, bgcolor=palette.border, expand=True),
        ],
        spacing=10,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )


def collection_card(
    palette: Palette,
    *,
    rows: Sequence[ft.Control],
    header: ft.Control | None = None,
) -> ft.Container:
    """Card wrapping a divided list of rows, optionally with a category band."""
    blocks: list[ft.Control] = []
    if header is not None:
        blocks.append(
            ft.Container(
                content=header,
                padding=ft.Padding.symmetric(horizontal=16, vertical=13),
            )
        )
        blocks.append(ft.Container(height=1, bgcolor=palette.border))
    blocks.append(
        ft.Column(
            list(rows),
            spacing=0,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
    )
    return ft.Container(
        content=ft.Column(
            blocks,
            spacing=0,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=RADIUS_CARD,
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
    )


def list_card(palette: Palette, controls: Sequence[ft.Control]) -> ft.Container:
    """Collection card without a category band."""
    return collection_card(palette, rows=controls)


def list_divider(palette: Palette, *, indent: int = 16) -> ft.Divider:
    """Hairline between list rows, inset from the card edges."""
    return ft.Divider(
        height=1,
        thickness=1,
        color=palette.border,
        leading_indent=indent,
        trailing_indent=indent,
    )


def form_field(
    palette: Palette,
    label: str,
    control: ft.Control,
    *,
    hint: str = "",
    helper: str = "",
    expand: bool | int = False,
) -> ft.Column:
    """Labeled control with optional inline hint and helper copy below."""
    label_row: list[ft.Control] = [
        ft.Text(
            label,
            size=palette.fs(12),
            weight=ft.FontWeight.W_600,
            color=palette.text_secondary,
            style=ft.TextStyle(letter_spacing=-0.05),
        )
    ]
    if hint:
        label_row.append(
            ft.Text(
                hint,
                style=mono_style(palette, size=10.5, color=palette.text_tertiary),
            )
        )
    rows: list[ft.Control] = [
        ft.Row(
            label_row,
            spacing=6,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        control,
    ]
    if helper:
        rows.append(
            ft.Text(
                helper,
                size=palette.fs(11.5),
                color=palette.text_tertiary,
                style=ft.TextStyle(height=1.4),
            )
        )
    return ft.Column(
        rows,
        spacing=5,
        tight=True,
        expand=expand,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )


def text_field(
    palette: Palette,
    name: str,
    value: str,
    *,
    hint: str = "",
    mono: bool = False,
    multiline: bool = False,
    password: bool = False,
    read_only: bool = False,
    key: str | None = None,
    on_change: Callable[[ft.Event[ft.TextField]], object] | None = None,
    min_lines: int = 3,
    max_lines: int = 8,
) -> ft.TextField:
    """Outlined text field matching the settings input style."""
    field = compact_input(
        palette,
        name,
        value,
        hint=hint,
        multiline=multiline,
        mono=mono,
        password=password,
        read_only=read_only,
        key=key,
        on_change=on_change,
    )
    if multiline:
        field.min_lines = min_lines
        field.max_lines = max_lines
    return field


def switch_row(
    palette: Palette,
    *,
    title: str,
    value: bool,
    on_change: Callable[[ft.Event[ft.Switch]], object] | None,
    description: str = "",
    disabled: bool = False,
    data: str | None = None,
) -> ft.Row:
    """Setting row: title + helper copy on the left, switch on the right."""
    text_controls: list[ft.Control] = [
        ft.Text(
            title,
            size=palette.fs(13.5),
            weight=ft.FontWeight.W_600,
            color=palette.text,
            style=ft.TextStyle(letter_spacing=-0.1),
        )
    ]
    if description:
        text_controls.append(
            ft.Text(
                description,
                size=palette.fs(11.5),
                color=palette.text_tertiary,
                style=ft.TextStyle(height=1.4),
            )
        )
    return ft.Row(
        [
            ft.Column(text_controls, spacing=3, tight=True, expand=True),
            setting_switch(
                palette,
                value=value,
                on_change=on_change,
                disabled=disabled,
                data=data,
            ),
        ],
        spacing=16,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )


def status_line(
    palette: Palette,
    text: str,
    *,
    error: bool = False,
    color: str | None = None,
    size: float = 11.5,
) -> ft.Row:
    """Quiet status reminder: a clear semantic icon plus concise neutral text."""
    if error or color == palette.red:
        icon = ft.Icons.ERROR_ROUNDED
        icon_color = palette.red
        text_color = palette.red
    elif color == palette.yellow:
        icon = ft.Icons.INFO_ROUNDED
        icon_color = palette.yellow
        text_color = palette.text_secondary
    else:
        icon = ft.Icons.CHECK_CIRCLE_ROUNDED
        icon_color = palette.accent
        text_color = palette.text_secondary
    return ft.Row(
        [
            ft.Icon(icon, size=15, color=icon_color),
            ft.Text(
                text,
                size=palette.fs(size),
                weight=ft.FontWeight.W_500,
                color=text_color,
                style=ft.TextStyle(height=1.35),
            ),
        ],
        spacing=6,
        tight=True,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )


def path_line(
    palette: Palette,
    path: str,
    *,
    icon: ft.IconData = ft.Icons.FOLDER_OUTLINED,
) -> ft.Row:
    """Selectable monospace path caption under a page header."""
    return ft.Row(
        [
            ft.Icon(icon, size=13, color=palette.text_tertiary),
            ft.Container(
                expand=True,
                content=ft.SelectionArea(
                    content=ft.Text(
                        path,
                        size=palette.fs(11),
                        color=palette.text_tertiary,
                        font_family=MONO_FONT,
                        style=mono_style(
                            palette,
                            size=11,
                            color=palette.text_tertiary,
                        ),
                        max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    ),
                ),
            ),
        ],
        spacing=6,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )


def empty_state(
    palette: Palette,
    *,
    icon: ft.IconData,
    title: str,
    description: str,
    action: ft.Control | None = None,
) -> ft.Container:
    """Centered, quiet empty state for an empty settings list."""
    children: list[ft.Control] = [
        ft.Icon(icon, size=26, color=palette.accent),
        ft.Text(
            title,
            size=palette.fs(14),
            weight=ft.FontWeight.W_600,
            color=palette.text,
            font_family=DISPLAY_FONT,
            font_family_fallback=DISPLAY_FONT_FALLBACK,
        ),
        ft.Container(
            width=400,
            alignment=ft.Alignment.CENTER,
            content=ft.Text(
                description,
                size=palette.fs(12),
                color=palette.text_secondary,
                text_align=ft.TextAlign.CENTER,
                style=ft.TextStyle(height=1.45),
            ),
        ),
    ]
    if action is not None:
        children.append(ft.Container(content=action, margin=ft.Margin.only(top=4)))
    return ft.Container(
        content=ft.Column(
            children,
            spacing=8,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        alignment=ft.Alignment.CENTER,
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=RADIUS_CARD,
        padding=ft.Padding.symmetric(horizontal=24, vertical=36),
    )


def leading_icon(
    palette: Palette,
    icon: ft.IconData,
    *,
    tone: str | None = None,
    size: float = 19,
) -> ft.Container:
    """Flat theme-colored glyph that anchors each list row without a tile."""
    return ft.Container(
        width=24,
        height=24,
        alignment=ft.Alignment.CENTER,
        content=ft.Icon(icon, size=size, color=tone or palette.accent),
    )


def subtle_tag(
    palette: Palette,
    text: str,
    *,
    color: str | None = None,
    bgcolor: str | None = None,
) -> ft.Container:
    """Quiet neutral label for type/scope metadata on rows."""
    return ft.Container(
        content=ft.Text(
            text,
            style=mono_style(
                palette,
                size=10,
                color=color or palette.text_secondary,
                weight=ft.FontWeight.W_600,
            ),
        ),
        bgcolor=bgcolor or well_bg(palette),
        border_radius=RADIUS_CONTROL - 2,
        padding=ft.Padding.symmetric(horizontal=7, vertical=2.5),
    )


def dot(palette: Palette, color: str, *, size: int = 7) -> ft.Container:
    return ft.Container(
        width=size,
        height=size,
        border_radius=size // 2,
        bgcolor=color,
    )
