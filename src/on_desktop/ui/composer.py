"""Floating composer widget: input, workspace switcher, and control deck chips.

The composer input stays uncontrolled (constant ``value`` prop) so IME
composition is never disturbed; clearing or filling it remounts the field under
a new key instead of mutating a live control. ``on_change`` only READS the text
to drive /command and @file autocomplete (a separate list); it never sets the
value prop, so the field is not remounted while typing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import flet as ft

from on_core import contracts

from ..formatting import format_context_window, format_sandbox_backend, truncate
from ..state.ui_state import ActivityPhase, ActivitySnapshot
from .checklist_panel import ChecklistTrigger
from .sidebar import _hover_on, _use_hover
from .status_bar import status_details, usage_readout
from .tasks_panel import TasksTrigger
from .theme import (
    DEFAULT_CONTENT_WIDTH,
    HOVER_ANIM,
    MONO_FONT,
    RADIUS_CARD,
    RADIUS_CONTROL,
    Palette,
    mono_style,
)
from .widgets import kbd_badge, provider_logo

# Agent menu icons; mode behavior stays model-facing in <agent status> rather
# than being explained in the UI. Unknown names fall back cleanly.
_AGENT_ICONS: dict[str, ft.IconData] = {
    "build": ft.Icons.BUILD_ROUNDED,
    "plan": ft.Icons.LOCK_OUTLINE_ROUNDED,
}

_AGENT_HINTS: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "build": (
        ("Built-in read/write", "base"),
        ("Sandboxed shell (rules)", "base"),
    ),
    "plan": (
        ("Built-in read", "base"),
        ("No write · No shell", "muted"),
    ),
}


_EFFORT_LABELS: dict[str, str] = {
    "none": "None",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "Extra high",
    "max": "Max",
}

_COMPACT_EFFORT_LABELS: dict[str, str] = {
    "none": "None",
    "low": "Low",
    "medium": "Med",
    "high": "High",
    "xhigh": "XHigh",
    "max": "Max",
}

@dataclass(frozen=True, slots=True)
class _SandboxDisplay:
    on: bool
    installable: bool
    backend_label: str
    reason: str


def _describe_sandbox(
    _palette: Palette,
    sandbox: contracts.SandboxStatusOutput | None,
) -> _SandboxDisplay:
    """Resolve display labels for the host shell sandbox state."""
    if sandbox is None:
        return _SandboxDisplay(on=False, installable=False, backend_label="", reason="")
    return _SandboxDisplay(
        on=bool(sandbox.enabled),
        installable=bool(sandbox.installable),
        backend_label=format_sandbox_backend(sandbox.backend),
        reason=sandbox.reason.strip(),
    )


def _composer_chip(
    palette: Palette,
    icon: ft.IconData | ft.Control,
    label: str,
    color: str,
    *,
    compact: bool,
    bgcolor: str | None = None,
    label_color: str | None = None,
    tooltip: str | None = None,
) -> ft.Container:
    """Compact dropdown chip shared by mode, model, and reasoning controls."""
    leading: ft.Control = (
        icon
        if isinstance(icon, ft.Control)
        else ft.Icon(icon, size=13 if compact else 14, color=color)
    )
    return ft.Container(
        content=ft.Row(
            [
                leading,
                ft.Text(
                    label,
                    size=palette.fs(11 if compact else 11.5),
                    weight=ft.FontWeight.W_600 if label_color is not None else ft.FontWeight.W_500,
                    color=label_color or palette.text_secondary,
                ),
                ft.Icon(
                    ft.Icons.KEYBOARD_ARROW_DOWN_ROUNDED,
                    size=13.5 if compact else 14.5,
                    color=label_color or palette.text_tertiary,
                ),
            ],
            spacing=4 if compact else 4.5,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        border_radius=RADIUS_CONTROL,
        padding=ft.Padding.only(
            left=6 if compact else 8,
            right=4 if compact else 5,
            top=4.5,
            bottom=4.5,
        ),
        bgcolor=bgcolor or "transparent",
        animate=HOVER_ANIM,
        tooltip=tooltip,
    )


def _toggle_chip(
    palette: Palette,
    *,
    icon: ft.IconData,
    label: str,
    on: bool,
    locked: bool,
    compact: bool,
    tooltip_on: str,
    tooltip_off: str,
    on_toggle: Callable[[bool], None],
    data: str,
) -> ft.Control:
    """Compact boolean toggle chip (used for Web search/fetch)."""
    glyph = ft.Icon(
        icon,
        size=14 if compact else 15,
        color=palette.accent if on else palette.text_tertiary,
    )
    tip = tooltip_on if on else tooltip_off
    if locked:
        tip = f"{tip} · Select a model first"
    chip_control = ft.Container(
        data=data,
        height=26,
        alignment=ft.Alignment.CENTER,
        border_radius=7,
        bgcolor=palette.accent_soft if on else "transparent",
        padding=ft.Padding.symmetric(horizontal=6 if compact else 7, vertical=0),
        opacity=0.55 if locked else 1.0,
        animate=HOVER_ANIM,
        tooltip=tip,
        on_click=(None if locked else (lambda _e: on_toggle(not on))),
        ink=not locked,
        content=ft.Row(
            [
                ft.Container(width=18, height=18, alignment=ft.Alignment.CENTER, content=glyph),
                ft.Text(
                    label,
                    size=palette.fs(11 if compact else 11.5),
                    weight=ft.FontWeight.W_600,
                    color=palette.accent if on else palette.text_secondary,
                    no_wrap=True,
                ),
            ],
            spacing=3.5 if compact else 4,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )
    return ft.Semantics(
        label=f"{label} {'on' if on else 'off'}",
        button=True,
        toggled=on,
        content=chip_control,
    )


def _mode_lock_hint(
    name: str,
    sb: _SandboxDisplay,
    *,
    installing: bool = False,
) -> str | None:
    """Return the lock hint for a mode unavailable under the current sandbox state."""
    if name != contracts.ApprovalMode.BUILD or sb.on:
        return None
    if installing:
        return "Requires shell sandbox · downloading MXC…"
    if sb.installable:
        return "Requires shell sandbox · install MXC below"
    return "Requires shell sandbox · unavailable"


@ft.component
def _ModeMenu(
    palette: Palette,
    *,
    agent_names: tuple[str, ...],
    agent_name: str,
    sandbox: contracts.SandboxStatusOutput | None,
    sandbox_installing: bool,
    locked: bool,
    compact: bool,
    on_agent: Callable[[str], None],
    on_open_sandbox_settings: Callable[[], None] | None,
):
    """Approval-mode selector with a quiet sandbox status footer."""
    hovered_agent, set_hovered_agent = ft.use_state("")
    hovered_sandbox, set_hovered_sandbox = ft.use_state(False)

    popup_bg = palette.surface_raised if palette.is_dark else palette.surface
    menu_width = max(324, round(336 * palette.font_scale))
    sb = _describe_sandbox(palette, sandbox)
    can_install = (
        (not sb.on)
        and sb.installable
        and (not sandbox_installing)
        and on_open_sandbox_settings is not None
    )

    def clear_hover() -> None:
        set_hovered_agent("")
        set_hovered_sandbox(False)

    def mode_item(idx: int, name: str) -> ft.PopupMenuItem:
        active = name == agent_name
        lock_hint = _mode_lock_hint(name, sb, installing=sandbox_installing)
        mode_locked = lock_hint is not None
        row_hovered = (not mode_locked) and hovered_agent == name
        is_first = idx == 0

        def on_row_hover(event: object, n: str = name) -> None:
            if _hover_on(event):
                if hovered_agent != n:
                    set_hovered_agent(n)
            elif hovered_agent == n:
                set_hovered_agent("")

        muted_fg = ft.Colors.with_opacity(0.45, palette.text_tertiary)
        row_bg = (
            ft.Colors.TRANSPARENT
            if mode_locked
            else (
                palette.accent_soft
                if active
                else (palette.surface_hover if row_hovered else ft.Colors.TRANSPARENT)
            )
        )
        icon_color = (
            muted_fg
            if mode_locked
            else (
                palette.accent
                if active
                else (palette.text if row_hovered else palette.text_secondary)
            )
        )
        parts = _AGENT_HINTS.get(name)
        label_controls: list[ft.Control] = [
            ft.Text(
                name.title(),
                size=palette.fs(13),
                color=muted_fg if mode_locked else (palette.accent if active else palette.text),
                weight=ft.FontWeight.W_600,
                style=ft.TextStyle(letter_spacing=-0.1),
            )
        ]
        if lock_hint is not None:
            label_controls.append(
                ft.Text(
                    lock_hint,
                    size=palette.fs(10.5),
                    color=ft.Colors.with_opacity(0.65, palette.text_tertiary),
                    max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            )
        elif parts:
            col_widths = (round(114 * palette.font_scale), None)
            part_controls: list[ft.Control] = []
            for part_idx, ((text, tone), col_w) in enumerate(zip(parts, col_widths, strict=True)):
                if part_idx > 0:
                    part_controls.append(ft.Container(width=1, height=10, bgcolor=palette.border))
                fg = (
                    ft.Colors.with_opacity(0.65, palette.text_tertiary)
                    if tone == "muted"
                    else palette.text_tertiary
                )
                cell = ft.Text(
                    text,
                    size=palette.fs(10.5),
                    color=fg,
                    max_lines=1,
                    no_wrap=True,
                )
                part_controls.append(
                    ft.Container(content=cell, width=col_w) if col_w is not None else cell
                )
            label_controls.append(
                ft.Row(
                    part_controls,
                    spacing=9,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                )
            )

        row_controls: list[ft.Control] = [
            ft.Row(
                [
                    ft.Icon(_AGENT_ICONS.get(name, ft.Icons.SMART_TOY), size=17, color=icon_color),
                    ft.Column(label_controls, spacing=3, tight=True, expand=True),
                ],
                spacing=11,
                expand=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        ]
        if mode_locked:
            row_controls.append(ft.Icon(ft.Icons.LOCK_OUTLINE_ROUNDED, size=14, color=muted_fg))
        elif active:
            row_controls.append(ft.Icon(ft.Icons.CHECK_ROUNDED, size=15, color=palette.accent))

        row_height = 54 if (parts or lock_hint) else 40
        pad_top = 6 if is_first else 2
        pad_bottom = 2 if is_first else 6
        return ft.PopupMenuItem(
            key=f"agent-menu-item-{name}",
            height=pad_top + row_height + pad_bottom,
            padding=0,
            disabled=mode_locked,
            tooltip=lock_hint,
            on_click=None if mode_locked else (lambda _e, n=name: (clear_hover(), on_agent(n))),
            content=ft.Container(
                width=menu_width,
                padding=ft.Padding.only(left=6, right=6, top=pad_top, bottom=pad_bottom),
                content=ft.Container(
                    height=row_height,
                    padding=ft.Padding.symmetric(horizontal=11),
                    bgcolor=row_bg,
                    border_radius=8,
                    alignment=ft.Alignment.CENTER_LEFT,
                    animate=HOVER_ANIM,
                    on_hover=(None if mode_locked else on_row_hover),
                    content=ft.Row(
                        row_controls,
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                ),
            ),
        )

    # --- Quiet sandbox footer (neutral when active, amber only when missing) ---
    if sb.on:
        footer_bg = palette.code_bg
        footer_border = palette.border
        footer_icon = ft.Icons.SHIELD_OUTLINED
        footer_icon_color = palette.text_tertiary
        footer_title = (
            f"Shell sandbox · {sb.backend_label}" if sb.backend_label else "Shell sandbox active"
        )
        footer_caption = f"{footer_title} — shell writes in project & tmp"
        footer_controls: list[ft.Control] = [
            ft.Icon(footer_icon, size=12, color=footer_icon_color),
            ft.Text(
                footer_caption,
                size=palette.fs(9.5),
                color=palette.text_tertiary,
                max_lines=1,
                overflow=ft.TextOverflow.ELLIPSIS,
                expand=True,
            ),
        ]
        footer_height = round(30 * max(1.0, palette.font_scale))
        footer_tooltip: str | None = (
            "Shell sandbox is always on when available; reads and network remain allowed."
        )
    else:
        footer_bg = ft.Colors.with_opacity(0.08, palette.yellow)
        footer_border = ft.Colors.with_opacity(0.28, palette.yellow)
        footer_icon = ft.Icons.WARNING_AMBER_ROUNDED
        footer_icon_color = palette.yellow
        footer_title = (
            "Shell sandbox not installed" if sb.installable else "Shell sandbox unavailable"
        )
        footer_detail = sb.reason or "Plan mode only"
        footer_controls = [
            ft.Icon(footer_icon, size=13, color=footer_icon_color),
            ft.Column(
                [
                    ft.Text(
                        footer_title,
                        size=palette.fs(10),
                        weight=ft.FontWeight.W_500,
                        color=palette.text,
                        max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    ),
                    ft.Text(
                        footer_detail,
                        size=palette.fs(9.5),
                        color=palette.text_tertiary,
                        max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    ),
                ],
                spacing=1,
                tight=True,
                expand=True,
            ),
        ]
        if sandbox_installing:
            footer_controls.append(
                ft.ProgressRing(width=12, height=12, stroke_width=2, color=palette.accent)
            )
        elif can_install:
            footer_controls.append(
                ft.Row(
                    [
                        ft.Text(
                            "Install",
                            size=palette.fs(10),
                            weight=ft.FontWeight.W_600,
                            color=palette.accent,
                        ),
                        ft.Icon(ft.Icons.CHEVRON_RIGHT_ROUNDED, size=13, color=palette.accent),
                    ],
                    spacing=1,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                )
            )
        footer_height = round(38 * max(1.0, palette.font_scale))
        footer_tooltip = (
            "Open Settings → Permissions to install MXC"
            if can_install
            else (sb.reason or None)
        )

    def on_sandbox_hover(event: object) -> None:
        active_hover = _hover_on(event)
        if active_hover != hovered_sandbox:
            set_hovered_sandbox(active_hover)

    footer_hover_bg = ft.Colors.with_opacity(0.14, palette.yellow) if hovered_sandbox else footer_bg
    sandbox_item = ft.PopupMenuItem(
        key="sandbox-menu-item",
        height=footer_height,
        padding=0,
        disabled=not can_install,
        tooltip=footer_tooltip,
        on_click=(
            (lambda _e: (clear_hover(), on_open_sandbox_settings()))
            if can_install and on_open_sandbox_settings is not None
            else None
        ),
        content=ft.Container(
            width=menu_width,
            height=footer_height,
            bgcolor=footer_hover_bg if can_install else footer_bg,
            border_radius=ft.BorderRadius.only(bottom_left=11, bottom_right=11),
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            animate=HOVER_ANIM,
            on_hover=(on_sandbox_hover if can_install else None),
            content=ft.Column(
                [
                    ft.Container(height=1, bgcolor=footer_border),
                    ft.Container(
                        height=max(0, footer_height - 1),
                        padding=ft.Padding.symmetric(horizontal=14),
                        alignment=ft.Alignment.CENTER_LEFT,
                        content=ft.Row(
                            footer_controls,
                            spacing=9,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                    ),
                ],
                spacing=0,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
        ),
    )
    items = [mode_item(idx, name) for idx, name in enumerate(agent_names)]
    items.append(sandbox_item)
    if sb.on:
        status_label = f"On · {sb.backend_label}" if sb.backend_label else "On"
    else:
        status_label = footer_title
    menu_border = palette.border_strong if sb.on else ft.Colors.with_opacity(0.45, palette.yellow)
    return ft.PopupMenuButton(
        content=_composer_chip(
            palette,
            _AGENT_ICONS.get(agent_name, ft.Icons.SMART_TOY),
            agent_name.title(),
            palette.accent,
            compact=compact,
            bgcolor=palette.accent_soft,
            label_color=palette.accent,
            tooltip=f"Mode: {agent_name.title()} · Sandbox: {status_label}",
        ),
        items=items,
        disabled=locked,
        bgcolor=popup_bg,
        elevation=4,
        shadow_color=palette.shadow,
        shape=ft.RoundedRectangleBorder(
            radius=12,
            side=ft.BorderSide(1, menu_border),
        ),
        menu_padding=ft.Padding.all(0),
        size_constraints=ft.BoxConstraints(min_width=menu_width, max_width=menu_width),
        on_cancel=lambda _e: clear_hover(),
    )


@ft.component
def _EffortMenu(
    palette: Palette,
    *,
    effort: str,
    effort_choices: tuple[str, ...],
    locked: bool,
    compact: bool,
    on_effort: Callable[[str], None],
):
    """Reasoning-effort selector with proportional level highlight bars."""
    hovered_effort, set_hovered_effort = ft.use_state("")

    popup_bg = palette.surface_raised if palette.is_dark else palette.surface
    label_full = _EFFORT_LABELS.get(effort, effort.title())
    chip_label = _COMPACT_EFFORT_LABELS.get(effort, effort.title()) if compact else label_full
    effort_index = effort_choices.index(effort) if effort in effort_choices else 0
    row_height = 36
    menu_width = 224

    items: list[ft.PopupMenuItem] = [
        ft.PopupMenuItem(
            height=34,
            padding=0,
            disabled=True,
            content=ft.Container(
                width=menu_width,
                height=34,
                padding=ft.Padding.only(left=14, right=14, top=6),
                bgcolor=popup_bg,
                content=ft.Text(
                    "Reasoning effort",
                    size=palette.fs(10.5),
                    color=palette.text_tertiary,
                    weight=ft.FontWeight.W_500,
                ),
            ),
        )
    ]
    for value in reversed(effort_choices):
        index = effort_choices.index(value)
        selected = index == effort_index
        label = _EFFORT_LABELS.get(value, value.title())
        level_t = index / (len(effort_choices) - 1) if len(effort_choices) > 1 else 0.0
        fill_width = round(menu_width * (0.30 + 0.70 * level_t))
        row_hovered = hovered_effort == value
        if row_hovered:
            highlight_alpha, highlight_width = 0.10 + 0.04 * level_t, fill_width
        elif selected:
            highlight_alpha, highlight_width = 0.04 + 0.03 * level_t, fill_width
        else:
            highlight_alpha, highlight_width = 0.0, 0

        def on_row_hover(event: object, v: str = value) -> None:
            if _hover_on(event):
                if hovered_effort != v:
                    set_hovered_effort(v)
            elif hovered_effort == v:
                set_hovered_effort("")

        label_color = (
            palette.accent
            if selected and not row_hovered
            else (palette.text if row_hovered else palette.text_secondary)
        )
        row_controls: list[ft.Control] = [
            ft.Text(
                label,
                size=palette.fs(12),
                color=label_color,
                weight=(
                    ft.FontWeight.W_600
                    if selected
                    else (ft.FontWeight.W_500 if row_hovered else ft.FontWeight.W_400)
                ),
            )
        ]
        if selected:
            row_controls.append(ft.Icon(ft.Icons.CHECK_ROUNDED, size=14, color=palette.accent))
        items.append(
            ft.PopupMenuItem(
                height=row_height,
                padding=0,
                content=ft.Container(
                    width=menu_width,
                    height=row_height,
                    bgcolor=popup_bg,
                    on_hover=on_row_hover,
                    content=ft.Stack(
                        [
                            ft.Container(
                                left=0,
                                top=4,
                                width=highlight_width,
                                height=row_height - 8,
                                border_radius=8,
                                bgcolor=ft.Colors.with_opacity(highlight_alpha, palette.accent),
                                animate=HOVER_ANIM,
                            ),
                            ft.Container(
                                width=menu_width,
                                height=row_height,
                                padding=ft.Padding.symmetric(horizontal=14),
                                alignment=ft.Alignment.CENTER_LEFT,
                                content=ft.Row(
                                    row_controls,
                                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                ),
                            ),
                        ],
                        width=menu_width,
                        height=row_height,
                    ),
                ),
                on_click=lambda _e, v=value: (set_hovered_effort(""), on_effort(v)),
            )
        )
    return ft.PopupMenuButton(
        content=_composer_chip(
            palette,
            ft.Icons.BOLT_ROUNDED,
            chip_label,
            palette.text_tertiary
            if effort == contracts.ReasoningEffort.NONE
            else palette.text_secondary,
            compact=compact,
            tooltip=f"Reasoning effort: {label_full}",
        ),
        items=items,
        disabled=locked,
        menu_padding=ft.Padding.all(0),
        size_constraints=ft.BoxConstraints(min_width=menu_width, max_width=menu_width),
        on_cancel=lambda _e: set_hovered_effort(""),
    )


@ft.component
def ComposerInput(
    seed_text: str,
    palette: Palette,
    disabled: bool,
    max_lines: int,
    on_submit: Callable[[], None],
    on_change: Callable[[str], None],
    register: Callable[[ft.TextField], None],
    hint_text: str = "Ask about this workspace…",
    ignore_up_down_keys: bool = True,
):
    # Uncontrolled on purpose: keep live text untouched across re-renders so
    # switching mode/connection/web/effort or IME composition never resets it.
    text_ref = ft.use_ref(seed_text)
    submit_ref = ft.use_ref(lambda: on_submit)
    change_ref = ft.use_ref(cast(Callable[[str], None] | None, None))
    register_ref = ft.use_ref(cast(Callable[[ft.TextField], None] | None, None))
    submit_ref.current = on_submit
    change_ref.current = on_change
    register_ref.current = register

    def _handle_change(e: ft.Event[ft.TextField]) -> None:
        val = str(e.control.value or "")
        text_ref.current = val
        if change_ref.current is not None:
            change_ref.current(val)

    field = ft.TextField(
        value=text_ref.current or "",
        hint_text=hint_text,
        multiline=True,
        min_lines=1,
        max_lines=max_lines,
        shift_enter=True,
        # Arrow Up/Down drive the autocomplete highlight only while suggestions
        # are visible; otherwise the multiline field handles caret movement.
        ignore_up_down_keys=ignore_up_down_keys,
        filled=False,
        border=ft.NoInputBorder(),
        text_size=palette.fs(14),
        text_style=ft.TextStyle(size=palette.fs(14), color=palette.text, height=1.5),
        color=palette.text,
        hint_style=ft.TextStyle(size=palette.fs(14), color=palette.text_tertiary),
        content_padding=ft.Padding.symmetric(horizontal=2, vertical=2),
        autofocus=True,
        disabled=disabled,
        on_submit=lambda _e: submit_ref.current() if submit_ref.current is not None else None,
        on_change=_handle_change,
    )
    # Hand the live instance to the host for read-on-submit and focus().
    if register_ref.current is not None:
        register_ref.current(field)
    return field


_MemoComposerInput = ft.memo(ComposerInput)


def _shimmer_icon(glyph: ft.IconData, fg: str) -> ft.Control:
    """State glyph with a gentle infinite shimmer sweep (animated)."""
    return ft.Shimmer(
        content=ft.Icon(glyph, size=14, color=fg),
        base_color=ft.Colors.with_opacity(0.35, fg),
        highlight_color=fg,
        period=1200,
        width=14,
        height=14,
    )


def _work_status_glyph(palette: Palette, activity: ActivitySnapshot) -> ft.Control:
    """Return the state glyph for the work chip."""
    animated = True
    if activity.waiting:
        glyph = ft.Icons.SHIELD_OUTLINED
        animated = False
    elif activity.stream_tool == contracts.ToolName.WRITE:
        glyph = ft.Icons.EDIT_NOTE_ROUNDED
    elif activity.stream_tool == contracts.ToolName.EDIT:
        glyph = ft.Icons.EDIT_ROUNDED
    elif activity.stream_tool:
        glyph = ft.Icons.HOURGLASS_TOP_ROUNDED
    elif activity.running_tools:
        glyph = ft.Icons.SYNC_ROUNDED
    elif activity.phase == ActivityPhase.RUNNING_AGENTS:
        glyph = ft.Icons.GROUPS_ROUNDED
    elif activity.phase == ActivityPhase.RESPONDING:
        glyph = ft.Icons.CHAT_BUBBLE_OUTLINE_ROUNDED
    elif activity.phase == ActivityPhase.THINKING:
        glyph = ft.Icons.PSYCHOLOGY_OUTLINED
    elif activity.phase == ActivityPhase.COMPACTING:
        glyph = ft.Icons.COMPRESS_ROUNDED
    else:
        glyph = ft.Icons.BOLT_ROUNDED
    fg = palette.yellow if activity.waiting else palette.accent
    return _shimmer_icon(glyph, fg) if animated else ft.Icon(glyph, size=14, color=fg)


def _work_chip(
    palette: Palette,
    activity: ActivitySnapshot,
    usage: contracts.ContextUsageOutput | None = None,
) -> ft.Container:
    """Merged agent-state + context chip, separate from the folder pill.

    Visible surface is minimal: a state glyph (or idle standby ring) plus the
    context percentage when available. Action details, token budget, cache hit,
    and run counts live in the hover tooltip. Working adds a sliding hairline
    along the bottom.
    """
    tip = status_details(usage, activity)
    readout = usage_readout(usage, palette)
    pct_color = readout[1] if readout is not None else palette.text_tertiary
    pct_texts: list[ft.Control] = []
    if readout is not None:
        pct_text, _pct_color = readout
        pct_texts.append(
            ft.Text(
                pct_text,
                style=mono_style(
                    palette,
                    size=11,
                    weight=ft.FontWeight.W_600,
                    color=pct_color,
                ),
                width=30,
                max_lines=1,
            )
        )
    waiting = False
    if not activity.active:
        if readout is None:
            # No usage yet (fresh draft): keep the strip silent rather than
            # showing a bare glyph that reads like a stray refresh button.
            return ft.Container(width=0, height=0)
        # A usage-pie glyph ties the idle chip to context capacity/percentage.
        glyph: ft.Control = ft.Icon(
            ft.Icons.DATA_USAGE_ROUNDED,
            size=14,
            color=pct_color,
        )
        bg = "transparent"
        border = None
    else:
        glyph = _work_status_glyph(palette, activity)
        waiting = activity.waiting
        bg = ft.Colors.with_opacity(0.14, palette.yellow) if waiting else palette.accent_soft
        border = None
    icon_box = ft.Container(
        content=glyph,
        width=16,
        height=16,
        alignment=ft.Alignment.CENTER,
    )
    inner = ft.Container(
        content=ft.Row(
            [icon_box, *pct_texts],
            spacing=5,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        padding=ft.Padding.only(left=4.5, right=4.5, top=3, bottom=4),
    )
    stack_children: list[ft.Control] = [inner]
    if activity.active and not waiting:
        stack_children.append(
            ft.Container(
                left=4.5,
                right=4.5,
                bottom=1.5,
                height=2,
                content=ft.ProgressBar(
                    color=palette.accent,
                    bgcolor=ft.Colors.with_opacity(0.18, palette.accent),
                    bar_height=2,
                    border_radius=2,
                ),
            )
        )
    return ft.Container(
        data="work-chip",
        content=ft.Stack(stack_children),
        bgcolor=bg,
        border=border,
        border_radius=RADIUS_CONTROL,
        padding=ft.Padding.all(0),
        tooltip=tip,
    )


@ft.component
def _WorkspaceStrip(
    palette: Palette,
    *,
    content_width: int,
    workspace_name: str,
    workspace_path: str,
    workspaces: tuple[tuple[str, str], ...],
    is_draft: bool,
    disabled: bool,
    on_select_workspace: Callable[[str], None] | None,
    on_open_workspace: Callable[[], None] | None,
    on_create_workspace: Callable[[], None] | None = None,
    activity: ActivitySnapshot | None = None,
    usage: Any | None = None,
    trailing: list[ft.Control] | None = None,
):
    """Flat project strip sitting cleanly above the composer deck.

    On a blank draft the project pill opens a unified selector listing known
    projects, 'New project…', and 'Open folder…'; on committed sessions it
    stays a calm label.
    """
    hovered, hover = _use_hover()
    interactive = (
        is_draft
        and not disabled
        and (
            on_open_workspace is not None
            or on_select_workspace is not None
            or on_create_workspace is not None
        )
    )

    if interactive:
        seen: set[str] = set()
        choices: list[tuple[str, str]] = []
        for name, path in (
            (workspace_name, workspace_path),
            *workspaces,
        ):
            key = path or name
            if not key or key in seen:
                continue
            seen.add(key)
            choices.append((name, path))

        menu_items: list[ft.PopupMenuItem] = [
            ft.PopupMenuItem(
                height=26,
                padding=ft.Padding.symmetric(horizontal=12, vertical=0),
                disabled=True,
                content=ft.Text(
                    "Project",
                    size=palette.fs(10.5),
                    weight=ft.FontWeight.W_600,
                    color=palette.text_tertiary,
                    style=ft.TextStyle(letter_spacing=0.3),
                ),
            )
        ]
        if on_select_workspace is not None:
            for name, path in choices:
                selected = (path or name) == (workspace_path or workspace_name)
                row_items: list[ft.Control] = [
                    ft.Container(
                        width=26,
                        height=26,
                        border_radius=6,
                        bgcolor=(palette.accent_soft if selected else palette.bg),
                        alignment=ft.Alignment.CENTER,
                        content=ft.Icon(
                            ft.Icons.FOLDER_ROUNDED if selected else ft.Icons.FOLDER_OUTLINED,
                            size=14,
                            color=(palette.accent if selected else palette.text_tertiary),
                        ),
                    ),
                    ft.Column(
                        [
                            ft.Text(
                                name,
                                size=palette.fs(12),
                                weight=(ft.FontWeight.W_600 if selected else ft.FontWeight.W_500),
                                color=(palette.accent if selected else palette.text),
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                            ft.Text(
                                path or name,
                                size=palette.fs(10.5),
                                font_family=MONO_FONT,
                                style=mono_style(
                                    palette,
                                    size=10.5,
                                    color=palette.text_tertiary,
                                ),
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                        ],
                        spacing=1,
                        tight=True,
                        expand=True,
                    ),
                ]
                if selected:
                    row_items.append(
                        ft.Icon(
                            ft.Icons.CHECK_ROUNDED,
                            size=15,
                            color=palette.accent,
                        )
                    )
                def choose_row(
                    _e: object,
                    target: str = path,
                    already_selected: bool = selected,
                ) -> None:
                    if (
                        already_selected
                        or target == (workspace_path or workspace_name)
                        or on_select_workspace is None
                    ):
                        return
                    on_select_workspace(target)

                menu_items.append(
                    ft.PopupMenuItem(
                        height=44,
                        padding=ft.Padding.symmetric(horizontal=10, vertical=3),
                        content=ft.Container(
                            width=256,
                            border_radius=RADIUS_CONTROL,
                            padding=ft.Padding.symmetric(horizontal=7, vertical=4),
                            bgcolor=(
                                ft.Colors.with_opacity(0.55, palette.accent_soft)
                                if selected
                                else None
                            ),
                            content=ft.Row(
                                row_items,
                                spacing=10,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                        ),
                        on_click=choose_row,
                    )
                )
        if on_create_workspace is not None or on_open_workspace is not None:
            menu_items.append(ft.PopupMenuItem())
        if on_create_workspace is not None:
            menu_items.append(
                ft.PopupMenuItem(
                    height=40,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=2),
                    content=ft.Container(
                        width=256,
                        padding=ft.Padding.symmetric(horizontal=7, vertical=4),
                        content=ft.Row(
                            [
                                ft.Container(
                                    width=26,
                                    height=26,
                                    border_radius=6,
                                    bgcolor=palette.bg,
                                    alignment=ft.Alignment.CENTER,
                                    content=ft.Icon(
                                        ft.Icons.CREATE_NEW_FOLDER_OUTLINED,
                                        size=14,
                                        color=palette.accent,
                                    ),
                                ),
                                ft.Text(
                                    "New project…",
                                    size=palette.fs(12),
                                    weight=ft.FontWeight.W_500,
                                    color=palette.text,
                                    expand=True,
                                ),
                            ],
                            spacing=10,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                    ),
                    on_click=lambda _e: on_create_workspace(),
                )
            )
        if on_open_workspace is not None:
            menu_items.append(
                ft.PopupMenuItem(
                    height=40,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=2),
                    content=ft.Container(
                        width=256,
                        padding=ft.Padding.symmetric(horizontal=7, vertical=4),
                        content=ft.Row(
                            [
                                ft.Container(
                                    width=26,
                                    height=26,
                                    border_radius=6,
                                    bgcolor=palette.bg,
                                    alignment=ft.Alignment.CENTER,
                                    content=ft.Icon(
                                        ft.Icons.FOLDER_OPEN_OUTLINED,
                                        size=14,
                                        color=palette.accent,
                                    ),
                                ),
                                ft.Text(
                                    "Open folder…",
                                    size=palette.fs(12),
                                    weight=ft.FontWeight.W_500,
                                    color=palette.text,
                                    expand=True,
                                ),
                                kbd_badge("⌘O", palette),
                            ],
                            spacing=10,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                    ),
                    on_click=lambda _e: on_open_workspace(),
                )
            )

        has_selected = bool(workspace_name)
        picker_controls: list[ft.Control] = [
            ft.Icon(
                ft.Icons.FOLDER_ROUNDED if has_selected else ft.Icons.FOLDER_OUTLINED,
                size=13.5,
                color=palette.accent if has_selected else (
                    palette.accent if hovered else palette.text_tertiary
                ),
            ),
            ft.Text(
                workspace_name if has_selected else "Choose project",
                size=palette.fs(12),
                weight=ft.FontWeight.W_600 if has_selected else ft.FontWeight.W_500,
                color=(
                    (palette.accent if hovered else palette.text)
                    if has_selected
                    else (palette.accent if hovered else palette.text_secondary)
                ),
                max_lines=1,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
            ft.Icon(
                ft.Icons.KEYBOARD_ARROW_DOWN_ROUNDED,
                size=15,
                color=palette.accent if hovered else palette.text_tertiary,
            ),
        ]
        picker_pill = ft.Container(
            data="workspace-picker",
            content=ft.Row(
                picker_controls,
                spacing=4.5,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            bgcolor=(palette.surface_hover if hovered else "transparent"),
            border_radius=RADIUS_CONTROL,
            padding=ft.Padding.only(left=6, right=4, top=4.5, bottom=4.5),
            animate=HOVER_ANIM,
            tooltip=(
                f"Switch project · {workspace_path or workspace_name}"
                if has_selected
                else "Choose a project"
            ),
            on_hover=hover,
        )
        leading: ft.Control = ft.PopupMenuButton(
            data="workspace-menu",
            content=picker_pill,
            items=menu_items,
            tooltip="",
        )
    else:
        leading = ft.Container(
            data="workspace-pill",
            bgcolor="transparent",
            border_radius=RADIUS_CONTROL,
            padding=ft.Padding.only(left=6, right=4, top=4.5, bottom=4.5),
            content=ft.Row(
                [
                    ft.Icon(
                        ft.Icons.FOLDER_OUTLINED,
                        size=13.5,
                        color=palette.accent,
                    ),
                    ft.Text(
                        workspace_name,
                        size=palette.fs(12),
                        weight=ft.FontWeight.W_600,
                        color=palette.text,
                        max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    ),
                ],
                spacing=4.5,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            tooltip=workspace_path or workspace_name,
        )

    strip_controls: list[ft.Control] = [leading]
    strip_controls.append(
        _work_chip(
            palette,
            activity if activity is not None else ActivitySnapshot(),
            usage,
        )
    )
    if trailing:
        strip_controls.append(ft.Container(expand=True))
        strip_controls.extend(trailing)

    return ft.Container(
        data="composer-workspace-bar",
        width=content_width,
        padding=ft.Padding.symmetric(horizontal=2),
        content=ft.Row(
            strip_controls,
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )


def _ArchivedWorkspaceBar(
    palette: Palette,
    *,
    content_width: int,
    workspace_path: str,
    on_delete_session: Callable[[], None] | None = None,
) -> ft.Container:
    """Read-only archive banner shown when a session's workspace folder is missing."""
    label = f"Project folder not found ({workspace_path})." if workspace_path else (
        "Project folder not found."
    )
    controls: list[ft.Control] = [
        ft.Icon(ft.Icons.FOLDER_OFF_OUTLINED, size=18, color=palette.text_tertiary),
        ft.Column(
            [
                ft.Text(
                    label,
                    size=palette.fs(13),
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                    max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS,
                ),
                ft.Text(
                    "This session is a read-only archive. You can browse history or delete it.",
                    size=palette.fs(12),
                    color=palette.text_secondary,
                ),
            ],
            spacing=2,
            expand=True,
        ),
    ]
    if on_delete_session is not None:
        controls.append(
            ft.TextButton(
                "Delete session",
                icon=ft.Icons.DELETE_OUTLINE_ROUNDED,
                on_click=lambda _e: on_delete_session(),
            )
        )
    return ft.Container(
        margin=ft.Margin.only(left=24, right=24, top=4, bottom=18),
        alignment=ft.Alignment.CENTER,
        content=ft.Container(
            width=content_width,
            padding=ft.Padding.symmetric(horizontal=16, vertical=14),
            bgcolor=palette.surface,
            border=ft.Border.all(1, palette.border),
            border_radius=RADIUS_CARD,
            content=ft.Row(
                controls,
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ),
    )


@ft.component
def ComposerView(
    palette: Palette,
    *,
    content_width: int = DEFAULT_CONTENT_WIDTH,
    max_input_lines: int = 8,
    activity: ActivitySnapshot | None = None,
    usage: Any | None = None,
    busy: bool,
    configured: bool,
    agent_names: tuple[str, ...],
    agent_name: str,
    effort: str,
    effort_choices: tuple[str, ...] = (
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ),
    web_search_enabled: bool,
    suggestions_open: bool = False,
    seed_nonce: int,
    seed_text: str,
    on_send: Callable[[], None],
    on_stop: Callable[[], None],
    on_agent: Callable[[str], None],
    on_effort: Callable[[str], None],
    on_web_search: Callable[[bool], None],
    on_change: Callable[[str], None],
    register_input: Callable[[ft.TextField], None],
    connection_name: str = "",
    model_name: str = "",
    context_window: int = 300_000,
    connections: tuple[contracts.ConnectionOutput, ...] = (),
    on_open_model_picker: Callable[[], None] | None = None,
    workspace_name: str = "",
    workspace_path: str = "",
    workspace_missing: bool = False,
    on_delete_session: Callable[[], None] | None = None,
    workspaces: tuple[tuple[str, str], ...] = (),
    is_draft: bool = False,
    on_select_workspace: Callable[[str], None] | None = None,
    on_open_workspace: Callable[[], None] | None = None,
    on_create_workspace: Callable[[], None] | None = None,
    checklist: tuple[contracts.ChecklistItemOutput, ...] = (),
    checklist_expanded: bool = False,
    on_toggle_checklist: Callable[[], None] | None = None,
    tasks: tuple[contracts.TaskOutput, ...] = (),
    tasks_expanded: bool = False,
    on_toggle_tasks: Callable[[], None] | None = None,
    sandbox: contracts.SandboxStatusOutput | None = None,
    sandbox_installing: bool = False,
    on_open_sandbox_settings: Callable[[], None] | None = None,
):
    if workspace_missing:
        return _ArchivedWorkspaceBar(
            palette,
            content_width=content_width,
            workspace_path=workspace_path,
            on_delete_session=on_delete_session,
        )
    # Controlled by App so TranscriptView can render the expanded checklist as
    # an overlay above the composer; falls back to local state when standalone.
    local_checklist_expanded, set_local_checklist_expanded = ft.use_state(False)
    effective_checklist_expanded = (
        checklist_expanded if on_toggle_checklist is not None else local_checklist_expanded
    )
    local_tasks_expanded, set_local_tasks_expanded = ft.use_state(False)
    effective_tasks_expanded = (
        tasks_expanded if on_toggle_tasks is not None else local_tasks_expanded
    )
    composer_hovered, set_composer_hovered = ft.use_state(False)

    def on_composer_hover(event: object) -> None:
        value = getattr(event, "data", None)
        hovered = value if isinstance(value, bool) else str(value).lower() == "true"
        if hovered != composer_hovered:
            set_composer_hovered(hovered)

    def toggle_checklist() -> None:
        if on_toggle_checklist is not None:
            on_toggle_checklist()
        else:
            set_local_checklist_expanded(lambda cur: not cur)

    def toggle_tasks() -> None:
        if on_toggle_tasks is not None:
            on_toggle_tasks()
        else:
            set_local_tasks_expanded(lambda cur: not cur)

    submit_ref = ft.use_ref(lambda: on_send)
    change_ref = ft.use_ref(cast(Callable[[str], None] | None, None))
    register_ref = ft.use_ref(cast(Callable[[ft.TextField], None] | None, None))
    # Text submission always goes through on_send (starts a turn when idle or
    # queues input while running); the Stop button calls on_stop directly.
    submit_ref.current = on_send
    change_ref.current = on_change
    register_ref.current = register_input

    stable_submit = ft.use_callback(
        lambda: submit_ref.current() if submit_ref.current is not None else None,
        [],
    )
    stable_change = ft.use_callback(
        lambda text: change_ref.current(text) if change_ref.current is not None else None,
        [],
    )
    stable_register = ft.use_callback(
        lambda field: register_ref.current(field) if register_ref.current is not None else None,
        [],
    )

    # Runtime chips stay editable during a running turn (the core applies
    # each change at its safe boundary); a missing model or project locks them.
    has_workspace = bool(workspace_name)
    locked = (not configured) or (not has_workspace)
    compact = content_width < 760

    chips: list[ft.Control] = []
    if agent_name:
        chips.append(
            cast(
                ft.Control,
                _ModeMenu(
                    palette,
                    agent_names=agent_names,
                    agent_name=agent_name,
                    sandbox=sandbox,
                    sandbox_installing=sandbox_installing,
                    locked=locked,
                    compact=compact,
                    on_agent=on_agent,
                    on_open_sandbox_settings=on_open_sandbox_settings,
                ),
            )
        )
    # Model & endpoint picker chip. Clicking opens the full modal picker so
    # users can switch saved connection, browse live /models, or enter any id.
    if on_open_model_picker is not None and connections:
        current = next(
            (item for item in connections if item.name == connection_name),
            None,
        )
        active_provider = str(current.provider or "custom") if current is not None else "custom"
        provider_label = str(current.provider_label or "Custom") if current is not None else ""
        ctx_label = format_context_window(context_window)
        model_limit = 14 if compact else 26
        if palette.font_scale > 1.0:
            model_limit = max(8, int(model_limit / palette.font_scale))
        chip_label = truncate(model_name or "Select model", model_limit)
        tooltip_parts = [
            p for p in (model_name or "No model", connection_name, provider_label, ctx_label) if p
        ]
        # Keep the model picker clickable whenever at least one connection exists,
        # even if no model is selected yet (so deleting default_model never deadlocks).
        chips.append(
            ft.Container(
                content=_composer_chip(
                    palette,
                    provider_logo(active_provider, palette, size=14),
                    chip_label,
                    palette.accent,
                    compact=compact,
                    tooltip=" · ".join(tooltip_parts) if tooltip_parts else "Choose a model",
                ),
                opacity=(1.0 if has_workspace else 0.55),
                on_click=(lambda _e: on_open_model_picker()) if has_workspace else None,
            )
        )
    chips.append(
        cast(
            ft.Control,
            _EffortMenu(
                palette,
                effort=effort,
                effort_choices=effort_choices,
                locked=locked,
                compact=compact,
                on_effort=on_effort,
            ),
        )
    )
    chips.append(
        _toggle_chip(
            palette,
            icon=ft.Icons.TRAVEL_EXPLORE_ROUNDED,
            label="Search",
            on=web_search_enabled,
            locked=locked,
            compact=compact,
            tooltip_on="Web search & page fetch on",
            tooltip_off="Web search & page fetch off",
            on_toggle=on_web_search,
            data="composer-web-toggle",
        )
    )
    chips.extend(
        [
            ft.Container(expand=True),
            ft.FilledButton(
                content=ft.Icon(
                    ft.Icons.STOP_ROUNDED if busy else ft.Icons.ARROW_UPWARD_ROUNDED,
                    size=16,
                    color=palette.accent_text,
                ),
                width=32,
                height=32,
                bgcolor=palette.red if busy else palette.accent,
                # Stop stays clickable while busy, even with no model configured.
                disabled=not ((configured and has_workspace) or busy),
                tooltip="Stop" if busy else "Send · Enter",
                style=ft.ButtonStyle(
                    shape=ft.RoundedRectangleBorder(radius=9),
                    padding=0,
                    elevation=0,
                ),
                on_click=lambda _e: on_stop() if busy else on_send(),
            ),
        ]
    )
    input_hint = f"Ask about {workspace_name}…" if workspace_name else "Choose a project to start…"
    composer_controls: list[ft.Control] = [
        # The key kwarg (consumed by @ft.component, absent from the typed
        # signature) makes the call resolve to Unknown; cast it back.
        cast(
            ft.Control,
            _MemoComposerInput(
                seed_text,
                palette,
                locked,
                max_input_lines,
                stable_submit,
                stable_change,
                stable_register,
                input_hint,
                suggestions_open,
                # A new nonce remounts the field: this is how the host clears
                # or fills the input without touching live text.
                key=seed_nonce,  # pyright: ignore[reportCallIssue]
            ),
        ),
        ft.Row(
            chips,
            spacing=4 if compact else 6,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    ]
    input_column = ft.Column(
        composer_controls,
        spacing=7,
        tight=True,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
    composer_box = ft.Container(
        width=content_width,
        padding=ft.Padding.only(left=16, right=12, top=10, bottom=8),
        bgcolor=palette.surface,
        border=ft.Border.all(
            1,
            palette.accent
            if busy
            else (palette.border_strong if composer_hovered else palette.border),
        ),
        border_radius=RADIUS_CARD,
        on_hover=on_composer_hover,
        animate=HOVER_ANIM,
        # STRETCH: under loose width constraints the multiline TextField
        # shrink-wraps to its intrinsic width, so the editable area stays
        # narrow while the chips row below stretches the box wide.
        content=input_column,
    )
    # Merged state + context chip sits beside the project pill; without a
    # project (edge case) it still shows in the header row.
    activity_badge = (
        _work_chip(
            palette,
            activity if activity is not None else ActivitySnapshot(),
            usage,
        )
        if workspace_name == "" and (activity is not None or usage is not None)
        else None
    )
    top_right_controls: list[ft.Control] = []
    if tasks:
        top_right_controls.append(
            TasksTrigger(
                palette,
                tasks=tasks,
                expanded=effective_tasks_expanded,
                on_toggle=toggle_tasks,
                compact=compact,
            )
        )
    if checklist:
        top_right_controls.append(
            ChecklistTrigger(
                palette,
                checklist=checklist,
                expanded=effective_checklist_expanded,
                on_toggle=toggle_checklist,
                compact=compact,
            )
        )
    outer_controls: list[ft.Control] = []
    if workspace_name or workspaces:
        outer_controls.append(
            _WorkspaceStrip(
                palette,
                content_width=content_width,
                workspace_name=workspace_name,
                workspace_path=workspace_path,
                workspaces=workspaces,
                is_draft=is_draft,
                disabled=busy,
                on_select_workspace=on_select_workspace,
                on_open_workspace=on_open_workspace,
                on_create_workspace=on_create_workspace,
                activity=activity,
                usage=usage,
                trailing=top_right_controls,
            )
        )
    elif top_right_controls or activity_badge is not None:
        header_controls: list[ft.Control] = []
        if activity_badge is not None:
            header_controls.append(activity_badge)
        header_controls.extend(top_right_controls)
        outer_controls.append(
            ft.Container(
                width=content_width,
                padding=ft.Padding.symmetric(horizontal=2),
                content=ft.Row(
                    [ft.Container(expand=True), *header_controls],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            )
        )
    outer_controls.append(composer_box)
    outer_content: ft.Control = (
        ft.Column(
            outer_controls,
            spacing=7,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        )
        if len(outer_controls) > 1
        else composer_box
    )
    # Centering aligns the composer with the transcript's reading column; the
    # margins keep it off the window edge when the window is narrow.
    return ft.Container(
        margin=ft.Margin.only(left=24, right=24, top=4, bottom=18),
        alignment=ft.Alignment.CENTER,
        content=outer_content,
    )


# Hide the whole composer from transcript-only App re-renders.
_MemoComposerView = ft.memo(ComposerView)
