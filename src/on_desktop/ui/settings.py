"""Declarative full-page settings surface.

The page is split into General, Connections, Runtime, Skills, Memory,
MCP, and an advanced Permissions panel, reached from a quiet left rail.
Form fields keep their text uncontrolled (value prop mirrors the persisted
config, ``on_change`` only syncs the live instance) so typing never triggers a
value patch; save handlers read the registered instances. Switches and segmented
buttons use local component state. Status lines are local state; persisted
changes flow back through props.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import flet as ft

from on_core import contracts

from ..config import DesktopConfig
from ..state.ui_state import MemoryRow, SettingsPanel
from .connections import ConnectionsPanel
from .mcp import McpPanel
from .memory import MemoryPanel
from .permissions import PermissionsPanel
from .settings_kit import (
    band_bg,
    form_field,
    panel_header,
    section_card,
    status_line,
    switch_row,
    text_field,
)
from .skills import SkillsPanel
from .theme import (
    DEFAULT_CONTENT_WIDTH,
    DISPLAY_FONT,
    DISPLAY_FONT_FALLBACK,
    FONT_SIZE_CHOICES,
    HOVER_ANIM,
    RADIUS_CONTROL,
    Palette,
    font_size_label,
    mono_style,
    normalize_font_size,
    segmented_button_style,
)
from .widgets import action_button
from .widgets import empty_status as _no_status

_NAV_GROUPS: tuple[
    tuple[str, tuple[tuple[SettingsPanel, str, ft.IconData], ...]], ...
] = (
    (
        "App",
        (
            (SettingsPanel.GENERAL, "General", ft.Icons.TUNE_ROUNDED),
            (SettingsPanel.CONNECTION, "Connection", ft.Icons.KEY_OUTLINED),
            (SettingsPanel.RUNTIME, "Runtime", ft.Icons.DATA_USAGE_ROUNDED),
        ),
    ),
    (
        "Extensions",
        (
            (SettingsPanel.SKILLS, "Skills", ft.Icons.EXTENSION_OUTLINED),
            (SettingsPanel.MEMORY, "Memory", ft.Icons.PSYCHOLOGY_ALT_OUTLINED),
            (SettingsPanel.MCP, "MCP", ft.Icons.HUB_OUTLINED),
        ),
    ),
    (
        "Security",
        (
            (SettingsPanel.PERMISSIONS, "Permissions", ft.Icons.SHIELD_OUTLINED),
        ),
    ),
)

# Below this width the left rail folds into a compact top tab row.
_RAIL_MIN_WIDTH = 820
_RAIL_WIDTH = 188
_RAIL_GAP = 24


def _hover_on(event: object) -> bool:
    data = getattr(event, "data", None)
    if isinstance(data, bool):
        return data
    return str(data).lower() == "true"


@ft.component
def _NavItem(
    palette: Palette,
    *,
    tab_id: str,
    label: str,
    icon: ft.IconData,
    active: bool,
    on_select: Callable[[], None],
):
    """One quiet navigation row in the settings rail."""
    hovered, set_hovered = ft.use_state(False)

    def on_hover(event: object) -> None:
        value = _hover_on(event)
        if value != hovered:
            set_hovered(value)

    if active:
        bg = palette.accent_soft
        fg = palette.accent
        icon_color = palette.accent
    elif hovered:
        bg = palette.surface_hover
        fg = palette.text
        icon_color = palette.text_secondary
    else:
        bg = ft.Colors.TRANSPARENT
        fg = palette.text_secondary
        icon_color = palette.text_tertiary
    return ft.Container(
        data=f"settings-nav-{tab_id}",
        content=ft.Row(
            [
                ft.Icon(icon, size=15, color=icon_color),
                ft.Text(
                    label,
                    size=palette.fs(12.5),
                    weight=(ft.FontWeight.W_600 if active else ft.FontWeight.W_500),
                    color=fg,
                    max_lines=1,
                ),
            ],
            spacing=9,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=bg,
        border_radius=RADIUS_CONTROL,
        padding=ft.Padding.symmetric(horizontal=10, vertical=8),
        animate=HOVER_ANIM,
        ink=not active,
        on_hover=on_hover,
        on_click=None if active else (lambda _e: on_select()),
    )


def _nav_rail(
    palette: Palette,
    panel: str,
    set_panel: Callable[[str], None],
) -> list[ft.Control]:
    """Grouped vertical navigation used on regular and wide windows."""
    rows: list[ft.Control] = []
    for index, (caption, items) in enumerate(_NAV_GROUPS):
        if index:
            rows.append(
                ft.Container(
                    height=1,
                    bgcolor=palette.border,
                    margin=ft.Margin.only(top=10, bottom=10),
                )
            )
        rows.append(
            ft.Container(
                content=ft.Text(
                    caption,
                    size=palette.fs(11),
                    weight=ft.FontWeight.W_600,
                    color=palette.text_tertiary,
                    font_family=DISPLAY_FONT,
                    font_family_fallback=DISPLAY_FONT_FALLBACK,
                    style=ft.TextStyle(letter_spacing=0.3),
                ),
                padding=ft.Padding.only(left=10, top=2, bottom=5),
            )
        )
        for tab_id, tab_label, tab_icon in items:
            rows.append(
                _NavItem(
                    palette,
                    tab_id=tab_id,
                    label=tab_label,
                    icon=tab_icon,
                    active=panel == tab_id,
                    on_select=lambda k=tab_id: set_panel(k),
                    key=f"settings-nav-item-{tab_id}",  # pyright: ignore[reportCallIssue]
                )
            )
    return rows


def _nav_tabs(
    palette: Palette,
    panel: str,
    set_panel: Callable[[str], None],
) -> ft.Row:
    """Compact wrapped tabs used when the window is too narrow for the rail."""
    items: list[ft.Control] = []
    for _caption, group in _NAV_GROUPS:
        for tab_id, tab_label, tab_icon in group:
            items.append(
                _NavItem(
                    palette,
                    tab_id=tab_id,
                    label=tab_label,
                    icon=tab_icon,
                    active=panel == tab_id,
                    on_select=lambda k=tab_id: set_panel(k),
                    key=f"settings-tab-item-{tab_id}",  # pyright: ignore[reportCallIssue]
                )
            )
    return ft.Row(items, spacing=4, run_spacing=4, wrap=True)


def _status_text(palette: Palette, status: tuple[str, bool]) -> ft.Control:
    text, error = status
    if not text:
        return ft.Container(width=0, height=0)
    return status_line(palette, text, error=error)


@ft.component
def SettingsView(
    palette: Palette,
    *,
    content_width: int = DEFAULT_CONTENT_WIDTH,
    core: Any,
    desktop: DesktopConfig,
    compact_at_percent_max: int = 90,
    context_window_max: int = 1_000_000,
    mcp_transport_choices: tuple[str, ...] = tuple(contracts.McpTransport),
    on_appearance: Callable[[DesktopConfig], None],
    on_chat_options: Callable[[DesktopConfig], None],
    on_save_context: Callable[[dict[str, object]], None],
    skills: tuple[contracts.SkillOutput, ...],
    user_skills_path: str,
    config_dir: str,
    on_open_config_folder: Callable[[], None],
    on_open_skills_folder: Callable[[], None] | None = None,
    on_refresh_skills: Callable[[], tuple[str, bool]] | None = None,
    memories: tuple[MemoryRow, ...] = (),
    memory_projects: tuple[str, ...] = (),
    on_save_memory: Callable[[dict[str, object], str | None], tuple[str, bool]] | None = None,
    on_delete_memory: Callable[[str], tuple[str, bool]] | None = None,
    on_refresh_memories: Callable[[], tuple[str, bool]] | None = None,
    capabilities: contracts.SettingsCapabilitiesOutput | None = None,
    connections: tuple[contracts.ConnectionOutput, ...] = (),
    initial_panel: str = "",
    provider_presets: tuple[contracts.ProviderPresetOutput, ...] = (),
    on_save_connection: Callable[[dict[str, object], str | None, bool], tuple[str, bool]]
    | None = None,
    on_delete_connection: Callable[[str], tuple[str, bool]] | None = None,
    on_set_default_connection: Callable[[str], tuple[str, bool]] | None = None,
    on_pick_default_model: Callable[[str], None] | None = None,
    mcp_servers: tuple[contracts.McpServerOutput, ...] = (),
    mcp_config_path: str = "",
    on_save_mcp_server: Callable[[dict[str, object], str | None], Awaitable[tuple[str, bool]]]
    | None = None,
    on_set_mcp_server_enabled: Callable[[str, bool], Awaitable[tuple[str, bool]]] | None = None,
    on_delete_mcp_server: Callable[[str], Awaitable[tuple[str, bool]]] | None = None,
    on_reload_mcp: Callable[[], Awaitable[tuple[str, bool]]] | None = None,
    permissions: contracts.PermissionsOutput | None = None,
    sandbox: contracts.SandboxStatusOutput | None = None,
    sandbox_installing: bool = False,
    sandbox_install_message: str = "",
    on_install_sandbox: Callable[[], None] | None = None,
    on_save_permissions: Callable[[Mapping[str, Sequence[str]]], tuple[str, bool]] | None = None,
    on_reload_permissions: Callable[[], tuple[str, bool]] | None = None,
    on_preview_shell_permission: Callable[[str, Mapping[str, Sequence[str]]], Any] | None = None,
    on_validate_shell_permission_rule: Callable[[str, str], Any] | None = None,
):
    # Local form state: toggles, active settings panel, and per-section status lines.
    # First run: land on the form that unblocks chatting.
    panel, set_panel = ft.use_state(
        initial_panel
        or (SettingsPanel.GENERAL if connections else SettingsPanel.CONNECTION)
    )

    def _sync_initial_panel() -> None:
        if initial_panel:
            set_panel(initial_panel)

    ft.use_effect(_sync_initial_panel, [initial_panel])
    show_work, set_show_work = ft.use_state(desktop.show_work)
    markdown, set_markdown = ft.use_state(desktop.markdown)
    chat_status, set_chat_status = ft.use_state(_no_status)
    context_status, set_context_status = ft.use_state(_no_status)
    config_status, set_config_status = ft.use_state(_no_status)
    skills_status, set_skills_status = ft.use_state(_no_status)

    compact_max = max(1, int(compact_at_percent_max))
    initial_compact = min(
        max(int(core.compact_at_percent), 1),
        compact_max,
    )
    compact_percent, set_compact_percent = ft.use_state(initial_compact)

    # Live instances of the uncontrolled text fields, for save handlers.
    # MutableRef.current is typed Optional; normalize it once per render.
    field_map_init: dict[str, ft.TextField] = {}
    fields = ft.use_ref(field_map_init)
    field_map = fields.current or {}
    fields.current = field_map

    preview_field = text_field(
        palette,
        "preview",
        str(desktop.tool_result_preview_chars),
        hint="500",
        mono=True,
    )
    field_map.update(preview=preview_field)

    def save_chat() -> None:
        try:
            preview = int((field_map["preview"].value or "").strip())
        except ValueError:
            set_chat_status(("Preview must be an integer", True))
            return
        if preview < 1:
            set_chat_status(("Preview must be at least 1", True))
            return
        on_chat_options(
            replace(
                desktop,
                show_work=show_work,
                markdown=markdown,
                tool_result_preview_chars=preview,
            )
        )
        set_chat_status(("Saved", False))

    def save_context() -> None:
        if not 1 <= compact_percent <= compact_max:
            set_context_status(
                (
                    f"Compact percent must be between 1 and {compact_max}",
                    True,
                )
            )
            return
        try:
            on_save_context({"compact_at_percent": compact_percent})
        except Exception as exc:  # noqa: BLE001 - surface persistence errors
            set_context_status((f"Save failed: {exc}", True))
            return
        set_context_status(("Saved", False))

    def compact_slider_changed(event: object) -> None:
        control = getattr(event, "control", None)
        raw = getattr(control, "value", initial_compact)
        try:
            value = int(round(float(raw)))
        except (TypeError, ValueError):
            return
        set_compact_percent(max(1, min(compact_max, value)))

    def open_folder_with_status(
        opener: Callable[[], None],
        set_line: Callable[[tuple[str, bool]], None],
    ) -> None:
        try:
            opener()
        except Exception as exc:  # noqa: BLE001 - surface platform errors
            set_line((f"Could not open folder: {exc}", True))
            return
        set_line(("Opened in file manager", False))

    def open_config_folder() -> None:
        open_folder_with_status(on_open_config_folder, set_config_status)

    open_skills_folder = (
        (lambda: open_folder_with_status(on_open_skills_folder, set_skills_status))
        if on_open_skills_folder is not None
        else None
    )

    def refresh_skills() -> None:
        if on_refresh_skills is not None:
            set_skills_status(on_refresh_skills())

    def font_size_changed(event: ft.Event[ft.SegmentedButton]) -> None:
        selected = list(event.control.selected or [])
        if not selected:
            return
        font_size = normalize_font_size(selected[0])
        if font_size != desktop.font_size:
            on_appearance(replace(desktop, font_size=font_size))

    def save_button(label: str, on_click) -> ft.Container:
        return action_button(
            palette,
            label,
            primary=True,
            on_click=lambda _e: on_click(),
        )

    seg_style = segmented_button_style(palette)

    reserve_percent = max(0, 100 - compact_percent)
    compact_presets = tuple(
        value for value in (50, 70, 80, compact_max) if 1 <= value <= compact_max
    )

    def _preset_chip(value: int) -> ft.Container:
        active = compact_percent == value
        return ft.Container(
            content=ft.Text(
                f"{value}%",
                style=mono_style(
                    palette,
                    size=11.5,
                    weight=(ft.FontWeight.W_600 if active else ft.FontWeight.W_500),
                    color=(palette.accent if active else palette.text_secondary),
                ),
            ),
            bgcolor=(palette.accent_soft if active else "transparent"),
            border=ft.Border.all(1, palette.accent if active else palette.border),
            border_radius=RADIUS_CONTROL,
            padding=ft.Padding.symmetric(horizontal=12, vertical=5),
            animate=HOVER_ANIM,
            ink=not active,
            on_click=lambda _e, v=value: set_compact_percent(v),
        )

    def _chat_status_control() -> list[ft.Control]:
        return [_status_text(palette, chat_status)] if chat_status[0] else []

    def _context_status_control() -> list[ft.Control]:
        return [_status_text(palette, context_status)] if context_status[0] else []

    appearance_card = section_card(
        palette,
        title="Appearance",
        icon=ft.Icons.PALETTE_OUTLINED,
        controls=[
            ft.Row(
                [
                    ft.Text(
                        "Font size",
                        size=palette.fs(13.5),
                        weight=ft.FontWeight.W_600,
                        color=palette.text,
                        style=ft.TextStyle(letter_spacing=-0.1),
                        expand=True,
                    ),
                    ft.SegmentedButton(
                        data="font-size-selector",
                        segments=[
                            ft.Segment(
                                value=choice,
                                label=ft.Text(font_size_label(choice)),
                            )
                            for choice in FONT_SIZE_CHOICES
                        ],
                        selected={normalize_font_size(desktop.font_size)},
                        show_selected_icon=False,
                        style=seg_style,
                        on_change=font_size_changed,
                    ),
                ],
                spacing=16,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ],
    )
    conversation_card = section_card(
        palette,
        title="Conversation",
        icon=ft.Icons.CHAT_BUBBLE_OUTLINE_ROUNDED,
        controls=[
            switch_row(
                palette,
                title="Expand internal work by default",
                description="Show reasoning and tool activity.",
                value=show_work,
                on_change=lambda e: set_show_work(bool(e.control.value)),
            ),
            ft.Divider(height=1, thickness=1, color=palette.border),
            switch_row(
                palette,
                title="Render Markdown answers",
                description="Format with headings, lists, and code.",
                value=markdown,
                on_change=lambda e: set_markdown(bool(e.control.value)),
            ),
            ft.Divider(height=1, thickness=1, color=palette.border),
            form_field(
                palette,
                "Tool result preview",
                ft.Row([ft.Container(width=150, content=preview_field)]),
                hint="characters",
                helper="Max characters shown per tool result.",
            ),
            ft.Row(
                [
                    ft.Container(expand=True),
                    *_chat_status_control(),
                    save_button("Save", save_chat),
                ],
                spacing=10,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ],
    )
    config_card = section_card(
        palette,
        title="Data folder",
        icon=ft.Icons.FOLDER_OPEN_OUTLINED,
        controls=[
            ft.Row(
                [
                    ft.Container(
                        content=ft.SelectionArea(
                            content=ft.Text(
                                config_dir or "~/.on-harness",
                                style=mono_style(
                                    palette,
                                    size=11.5,
                                    color=palette.text_secondary,
                                ),
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                                tooltip=config_dir or "~/.on-harness",
                            ),
                        ),
                        bgcolor=band_bg(palette),
                        border_radius=8,
                        padding=ft.Padding.symmetric(horizontal=11, vertical=9),
                        expand=True,
                    ),
                    *(
                        [
                            ft.Text(
                                config_status[0],
                                size=palette.fs(11.5),
                                weight=ft.FontWeight.W_500,
                                color=palette.red if config_status[1] else palette.green,
                                no_wrap=True,
                            )
                        ]
                        if config_status[0]
                        else []
                    ),
                    ft.Container(
                        data="settings-open-data-folder",
                        content=action_button(
                            palette,
                            "Open folder",
                            icon=ft.Icons.OPEN_IN_NEW_ROUNDED,
                            on_click=lambda _e: open_config_folder(),
                        ),
                    ),
                ],
                spacing=10,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ],
    )
    config_card.data = "settings-data-folder"
    context_card = section_card(
        palette,
        title="Auto-compaction",
        icon=ft.Icons.DATA_USAGE_ROUNDED,
        description="Summarize history at this share of the context window.",
        controls=[
            ft.Row(
                [
                    ft.Row(
                        [
                            ft.Text(
                                "Compact at",
                                size=palette.fs(13.5),
                                weight=ft.FontWeight.W_600,
                                color=palette.text,
                                style=ft.TextStyle(letter_spacing=-0.1),
                            ),
                            ft.Text(
                                f"{compact_percent}%",
                                size=palette.fs(13.5),
                                weight=ft.FontWeight.W_700,
                                color=palette.accent,
                            ),
                            ft.Text(
                                f"· {reserve_percent}% headroom left",
                                size=palette.fs(12),
                                color=palette.text_secondary,
                            ),
                        ],
                        spacing=6,
                        tight=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    ft.Container(expand=True),
                    ft.Row(
                        [_preset_chip(value) for value in compact_presets],
                        spacing=6,
                        tight=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                ],
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Column(
                [
                    ft.Slider(
                        data="compact-slider",
                        value=compact_percent,
                        min=1,
                        max=compact_max,
                        active_color=palette.accent,
                        inactive_color=palette.surface_hover,
                        thumb_color=palette.accent,
                        on_change=compact_slider_changed,
                    ),
                    ft.Row(
                        [
                            ft.Text(
                                "1%",
                                style=mono_style(
                                    palette, size=10.5, color=palette.text_tertiary
                                ),
                            ),
                            ft.Container(expand=True),
                            ft.Text(
                                f"{compact_max}%",
                                style=mono_style(
                                    palette, size=10.5, color=palette.text_tertiary
                                ),
                            ),
                        ],
                        spacing=0,
                    ),
                ],
                spacing=2,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            ft.Divider(height=1, thickness=1, color=palette.border),
            ft.Row(
                [
                    ft.Container(expand=True),
                    *_context_status_control(),
                    save_button("Save", save_context),
                ],
                spacing=10,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ],
    )

    service_idle = bool(capabilities.mcp_servers) if capabilities is not None else True
    panel_cards: dict[str, list[ft.Control]] = {
        SettingsPanel.GENERAL: [
            panel_header(
                palette,
                title="General",
                description="Appearance, conversation, and local data.",
            ),
            appearance_card,
            conversation_card,
            config_card,
        ],
        SettingsPanel.CONNECTION: [
            ConnectionsPanel(
                palette,
                connections=connections,
                presets=provider_presets,
                context_window_max=max(1, int(context_window_max)),
                on_save=on_save_connection,
                on_delete=on_delete_connection,
                on_set_default=on_set_default_connection,
                on_pick_default_model=on_pick_default_model,
            )
        ],
        SettingsPanel.RUNTIME: [
            panel_header(
                palette,
                title="Runtime",
                description="Context compaction for long conversations.",
            ),
            context_card,
        ],
        SettingsPanel.PERMISSIONS: [
            PermissionsPanel(
                palette,
                permissions=permissions,
                sandbox=sandbox,
                sandbox_installing=sandbox_installing,
                sandbox_install_message=sandbox_install_message,
                on_install_sandbox=on_install_sandbox,
                on_open_config_folder=on_open_config_folder,
                on_save=on_save_permissions,
                on_reload=on_reload_permissions,
                on_preview=on_preview_shell_permission,
                on_validate_rule=on_validate_shell_permission_rule,
            )
        ],
        SettingsPanel.SKILLS: [
            SkillsPanel(
                palette,
                skills=skills,
                user_skills_path=user_skills_path,
                on_refresh=refresh_skills if on_refresh_skills is not None else None,
                on_open_folder=open_skills_folder,
                status=skills_status,
            )
        ],
        SettingsPanel.MEMORY: [
            MemoryPanel(
                palette,
                memories=memories,
                projects=memory_projects,
                on_save=on_save_memory,
                on_delete=on_delete_memory,
                on_refresh=on_refresh_memories,
            )
        ],
        SettingsPanel.MCP: [
            McpPanel(
                palette,
                servers=mcp_servers,
                transport_choices=mcp_transport_choices,
                config_path=mcp_config_path,
                service_idle=service_idle,
                on_open_config_folder=on_open_config_folder,
                on_save_server=on_save_mcp_server,
                on_set_server_enabled=on_set_mcp_server_enabled,
                on_delete_server=on_delete_mcp_server,
                on_reload=on_reload_mcp,
            )
        ],
    }

    use_rail = content_width >= _RAIL_MIN_WIDTH
    panel_width = (
        max(360, content_width - _RAIL_WIDTH - _RAIL_GAP) if use_rail else content_width
    )
    panel_column = ft.Column(
        panel_cards.get(panel, []),
        width=panel_width,
        spacing=16,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
    if use_rail:
        rail = ft.Container(
            width=_RAIL_WIDTH,
            content=ft.Column(_nav_rail(palette, panel, set_panel), spacing=1, tight=True),
        )
        layout: ft.Control = ft.Row(
            [rail, panel_column],
            width=content_width,
            spacing=_RAIL_GAP,
            vertical_alignment=ft.CrossAxisAlignment.START,
        )
    else:
        layout = ft.Column(
            [_nav_tabs(palette, panel, set_panel), panel_column],
            width=content_width,
            spacing=18,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
    return ft.Container(
        bgcolor=palette.sidebar,
        expand=True,
        content=ft.ListView(
            [
                ft.Row(
                    [layout],
                    alignment=ft.MainAxisAlignment.CENTER,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                )
            ],
            expand=True,
            padding=ft.Padding.symmetric(horizontal=24, vertical=28),
        ),
    )
