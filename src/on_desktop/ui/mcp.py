"""MCP settings panel: compact server management, live status, and tools."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

import flet as ft

from on_core import contracts

from .settings_kit import (
    card_shell,
    collection_card,
    collection_header,
    empty_state,
    form_field,
    form_section,
    leading_icon,
    list_divider,
    panel_header,
    path_line,
    status_line,
    subtle_tag,
    text_field,
)
from .theme import (
    DISPLAY_FONT,
    DISPLAY_FONT_FALLBACK,
    HOVER_ANIM,
    Palette,
    mono_style,
)
from .widgets import (
    action_button,
    empty_status,
    icon_action_button,
    pill_tabs,
    setting_switch,
)

_DEFAULT_TIMEOUT_S = 60.0
_DEFAULT_TRANSPORTS: tuple[str, ...] = tuple(contracts.McpTransport)

_TRANSPORT_LABELS: dict[str, str] = {
    contracts.McpTransport.STDIO: "Stdio",
    contracts.McpTransport.STREAMABLE_HTTP: "HTTP",
    contracts.McpTransport.SSE: "SSE",
}

_TRANSPORT_HELP: dict[str, str] = {
    contracts.McpTransport.STDIO: "Runs a local process.",
    contracts.McpTransport.STREAMABLE_HTTP: "Calls a remote HTTP endpoint.",
    contracts.McpTransport.SSE: "Calls a remote SSE endpoint.",
}


def _parse_args_json(text: str) -> tuple[str, ...]:
    """Parse a JSON array of argument strings without losing embedded newlines."""
    raw_text = text.strip()
    if not raw_text:
        return ()
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Arguments must be valid JSON: {exc.msg}") from exc
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError("Arguments must be a JSON array of strings")
    return tuple(str(item) for item in data)


def _parse_pairs_json(text: str, label: str) -> tuple[tuple[str, str], ...]:
    """Parse a JSON object of string keys and values without lossy line splitting."""
    raw_text = text.strip()
    if not raw_text:
        return ()
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object with string values")
    pairs: list[tuple[str, str]] = []
    for raw_key, value in data.items():
        key = str(raw_key).strip()
        if not key:
            raise ValueError(f"{label} key cannot be empty")
        if not isinstance(value, str):
            raise ValueError(f"{label} value for '{key}' must be a string")
        pairs.append((key, value))
    return tuple(pairs)


def _status_parts(
    status: contracts.McpServerOutput,
    palette: Palette,
) -> tuple[str, str]:
    """Resolve (color, label) for one server's live state."""
    state = status.state
    if state == contracts.McpServerState.CONNECTED:
        count = len(status.tools)
        return palette.green, f"Connected · {count} tool{'s' if count != 1 else ''}"
    if state == contracts.McpServerState.ERROR:
        return palette.red, "Connection failed"
    if state == contracts.McpServerState.CONNECTING:
        return palette.yellow, "Connecting…"
    return palette.text_tertiary, "Disabled"


@ft.component
def McpPanel(
    palette: Palette,
    *,
    servers: tuple[contracts.McpServerOutput, ...] = (),
    transport_choices: tuple[str, ...] = _DEFAULT_TRANSPORTS,
    config_path: str = "",
    service_idle: bool = True,
    on_open_config_folder: Callable[[], None] | None = None,
    on_save_server: Callable[[dict[str, object], str | None], Awaitable[tuple[str, bool]]]
    | None = None,
    on_set_server_enabled: Callable[[str, bool], Awaitable[tuple[str, bool]]] | None = None,
    on_delete_server: Callable[[str], Awaitable[tuple[str, bool]]] | None = None,
    on_reload: Callable[[], Awaitable[tuple[str, bool]]] | None = None,
):
    editing_target, set_editing_target = ft.use_state(cast(str | None, None))  # None|""|name
    form_nonce, set_form_nonce = ft.use_state(0)
    transport, set_transport = ft.use_state("stdio")
    enabled_val, set_enabled_val = ft.use_state(False)
    advanced_open, set_advanced_open = ft.use_state(False)
    working, set_working = ft.use_state(False)
    status, set_status = ft.use_state(empty_status)

    # Form values live in a ref (not use_state) so typing never triggers a
    # component re-render (protecting IME composition and cursor position),
    # while any real re-render (toggle, transport switch, validation error,
    # save in flight) keeps the user's draft intact instead of resetting fields.
    draft_init: dict[str, str] = {}
    draft_ref = ft.use_ref(draft_init)
    draft = draft_ref.current
    if draft is None:
        draft = {}
        draft_ref.current = draft

    server_by_name = {str(item.name): item for item in servers}

    def timeout_text(timeout_s: float) -> str:
        return str(int(timeout_s)) if timeout_s.is_integer() else str(timeout_s)

    def seed_draft(seed: Any | None) -> None:
        draft.clear()
        if seed is None:
            draft.update(
                {
                    "name": "",
                    "timeout": timeout_text(_DEFAULT_TIMEOUT_S),
                    "command": "",
                    "cwd": "",
                    "args": "",
                    "env": "",
                    "url": "",
                    "headers": "",
                }
            )
            return
        draft.update(
            {
                "name": str(seed.name),
                "timeout": timeout_text(float(seed.timeout_s)),
                "command": str(seed.command) if seed.command else "",
                "cwd": str(seed.cwd or ""),
                "args": json.dumps(list(seed.args), ensure_ascii=False),
                "env": json.dumps(dict(seed.env), ensure_ascii=False),
                "url": str(seed.url) if seed.url else "",
                "headers": json.dumps(dict(seed.headers), ensure_ascii=False),
            }
        )

    def field_change(key: str) -> Callable[[object], None]:
        def on_change(event: object) -> None:
            control = getattr(event, "control", None)
            draft[key] = str(getattr(control, "value", "") or "")

        return on_change

    def draft_value(key: str) -> str:
        return str(draft.get(key, "") or "")

    def open_new(_e: object = None) -> None:
        set_editing_target("")
        set_transport("stdio")
        set_enabled_val(False)
        set_advanced_open(False)
        seed_draft(None)
        set_form_nonce(lambda n: n + 1)
        set_status(empty_status())

    def open_edit(srv: Any) -> None:
        set_editing_target(str(srv.name))
        set_transport(str(srv.transport))
        set_enabled_val(bool(srv.enabled))
        has_extra = bool(srv.cwd or srv.env) or float(srv.timeout_s) != _DEFAULT_TIMEOUT_S
        set_advanced_open(has_extra)
        seed_draft(srv)
        set_form_nonce(lambda n: n + 1)
        set_status(empty_status())

    def cancel_edit(_e: object = None) -> None:
        set_editing_target(None)
        set_status(empty_status())

    async def handle_reload(_e: object = None) -> None:
        if on_reload is None or working:
            return
        set_working(True)
        set_status(("Reloading MCP servers…", False))
        try:
            set_status(await on_reload())
        finally:
            set_working(False)

    async def handle_set_enabled(name: str, enabled: bool) -> None:
        if on_set_server_enabled is None or working:
            return
        set_working(True)
        try:
            set_status(await on_set_server_enabled(name, enabled))
        finally:
            set_working(False)

    async def handle_delete(name: str) -> None:
        if on_delete_server is None or working:
            return
        set_working(True)
        try:
            result = await on_delete_server(name)
            set_status(result)
            if not result[1] and editing_target == name:
                set_editing_target(None)
        finally:
            set_working(False)

    async def handle_save(_e: object = None) -> None:
        if on_save_server is None or working:
            return
        name = draft_value("name").strip()
        if not name:
            set_status(("Server name is required", True))
            return
        existing_name = editing_target if editing_target else None
        if name in server_by_name and name != existing_name:
            set_status((f"Server '{name}' already exists", True))
            return

        raw_timeout = draft_value("timeout").strip()
        try:
            timeout_s = float(raw_timeout) if raw_timeout else _DEFAULT_TIMEOUT_S
        except ValueError:
            set_status(("Timeout must be a number", True))
            return

        selected_transport = (
            transport if transport in transport_choices else contracts.McpTransport.STDIO
        )
        try:
            if selected_transport == contracts.McpTransport.STDIO:
                command = draft_value("command").strip()
                if not command:
                    raise ValueError(f"stdio MCP server '{name}' requires command")
                args = _parse_args_json(draft_value("args"))
                cwd_text = draft_value("cwd").strip()
                env = _parse_pairs_json(draft_value("env"), "Environment")
                updated: dict[str, object] = {
                    "name": name,
                    "transport": contracts.McpTransport.STDIO,
                    "command": command,
                    "args": args,
                    "cwd": cwd_text or None,
                    "env": env,
                    "enabled": enabled_val,
                    "timeout_s": timeout_s,
                }
            else:
                url = draft_value("url").strip()
                if not url:
                    raise ValueError(f"{selected_transport} MCP server '{name}' requires url")
                headers = _parse_pairs_json(draft_value("headers"), "Headers")
                updated = {
                    "name": name,
                    "transport": selected_transport,
                    "url": url,
                    "headers": headers,
                    "enabled": enabled_val,
                    "timeout_s": timeout_s,
                }
        except ValueError as exc:
            set_status((str(exc), True))
            return

        set_working(True)
        set_status(("Saving and connecting…", False))
        try:
            result = await on_save_server(updated, existing_name)
            set_status(result)
            if not result[1]:
                set_editing_target(None)
        finally:
            set_working(False)

    top_actions: list[ft.Control] = []
    top_actions.append(
        icon_action_button(
            palette,
            ft.Icons.REFRESH_ROUNDED,
            tooltip="Reload MCP servers",
            disabled=working or not service_idle or on_reload is None,
            on_click=handle_reload,
        )
    )
    if on_open_config_folder is not None:
        top_actions.append(
            icon_action_button(
                palette,
                ft.Icons.FOLDER_OPEN_OUTLINED,
                tooltip="Open config folder",
                on_click=lambda _e: on_open_config_folder(),
            )
        )
    top_actions.append(
        action_button(
            palette,
            "Add server",
            icon=ft.Icons.ADD_ROUNDED,
            primary=True,
            disabled=working or not service_idle,
            on_click=open_new,
        )
    )

    status_text, status_error = status
    notice: tuple[str, str] | None = None
    if not service_idle:
        notice = (
            "Stop active conversations before changing or reloading MCP servers.",
            palette.yellow,
        )
    elif status_text and editing_target is None:
        notice = (status_text, palette.red if status_error else palette.green)

    body: list[ft.Control] = [
        panel_header(
            palette,
            title="MCP",
            description="Connect external tool servers for the assistant.",
            actions=top_actions,
            notice=notice,
            children=[
                path_line(
                    palette,
                    config_path or "~/.on-harness/mcp.json",
                    icon=ft.Icons.DESCRIPTION_OUTLINED,
                )
            ],
        )
    ]

    # Inline Add / Edit form.
    if editing_target is not None:
        name_field = text_field(
            palette,
            "name",
            draft_value("name"),
            hint="filesystem",
            on_change=field_change("name"),
        )
        timeout_field = text_field(
            palette,
            "timeout",
            draft_value("timeout"),
            hint="60",
            mono=True,
            on_change=field_change("timeout"),
        )
        command_field = text_field(
            palette,
            "command",
            draft_value("command"),
            hint="npx / uvx",
            mono=True,
            on_change=field_change("command"),
        )
        cwd_field = text_field(
            palette,
            "cwd",
            draft_value("cwd"),
            hint="/optional/working/dir",
            mono=True,
            on_change=field_change("cwd"),
        )
        args_field = text_field(
            palette,
            "args",
            draft_value("args"),
            hint='["-y", "server"]',
            mono=True,
            multiline=True,
            min_lines=2,
            max_lines=6,
            on_change=field_change("args"),
        )
        env_field = text_field(
            palette,
            "env",
            draft_value("env"),
            hint='{"API_KEY": "..."}',
            mono=True,
            multiline=True,
            min_lines=2,
            max_lines=4,
            on_change=field_change("env"),
        )
        url_field = text_field(
            palette,
            "url",
            draft_value("url"),
            hint="https://example.com/mcp",
            mono=True,
            on_change=field_change("url"),
        )
        headers_field = text_field(
            palette,
            "headers",
            draft_value("headers"),
            hint='{"Authorization": "Bearer ..."}',
            mono=True,
            multiline=True,
            min_lines=2,
            max_lines=4,
            on_change=field_change("headers"),
        )

        is_stdio = transport == contracts.McpTransport.STDIO
        if is_stdio:
            primary_fields: list[ft.Control] = [
                form_field(
                    palette,
                    "Command",
                    command_field,
                ),
                form_field(
                    palette,
                    "Arguments",
                    args_field,
                    hint="JSON array",
                ),
            ]
            advanced_fields: list[ft.Control] = [
                ft.Row(
                    [
                        form_field(
                            palette,
                            "Timeout",
                            timeout_field,
                            hint="seconds",
                            expand=1,
                        ),
                        form_field(
                            palette,
                            "Working directory",
                            cwd_field,
                            hint="optional",
                            expand=2,
                        ),
                    ],
                    spacing=12,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
                form_field(
                    palette,
                    "Environment",
                    env_field,
                    hint="JSON object",
                ),
            ]
            advanced_summary = "Timeout, directory, environment"
        else:
            primary_fields = [
                form_field(
                    palette,
                    "URL",
                    url_field,
                ),
                form_field(
                    palette,
                    "Headers",
                    headers_field,
                    hint="optional JSON object",
                ),
            ]
            advanced_fields = [
                form_field(
                    palette,
                    "Timeout",
                    timeout_field,
                    hint="seconds",
                ),
            ]
            advanced_summary = "Timeout"

        chevron = (
            ft.Icons.KEYBOARD_ARROW_UP_ROUNDED
            if advanced_open
            else ft.Icons.KEYBOARD_ARROW_DOWN_ROUNDED
        )
        connection_type = ft.Column(
            [
                ft.Row(
                    [
                        pill_tabs(
                            palette,
                            transport,
                            [
                                (choice, _TRANSPORT_LABELS.get(choice, choice))
                                for choice in transport_choices
                            ],
                            set_transport,
                        )
                    ]
                ),
                ft.Text(
                    _TRANSPORT_HELP.get(transport, ""),
                    size=palette.fs(11.5),
                    color=palette.text_tertiary,
                    style=ft.TextStyle(height=1.4),
                ),
            ],
            spacing=6,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        server_section = ft.Column(
            [
                form_section(palette, "Server" if is_stdio else "Endpoint"),
                form_field(palette, "Name", name_field),
                *primary_fields,
            ],
            spacing=10,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        advanced_section = ft.Container(
            content=ft.Column(
                [
                    ft.Container(
                        content=ft.Row(
                            [
                                ft.Text(
                                    "Advanced options",
                                    size=palette.fs(12.5),
                                    weight=ft.FontWeight.W_600,
                                    color=palette.text,
                                    font_family=DISPLAY_FONT,
                                    font_family_fallback=DISPLAY_FONT_FALLBACK,
                                ),
                                ft.Text(
                                    advanced_summary,
                                    size=palette.fs(11),
                                    color=palette.text_tertiary,
                                    expand=True,
                                    max_lines=1,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                                ft.Icon(chevron, size=17, color=palette.text_tertiary),
                            ],
                            spacing=8,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        padding=ft.Padding.symmetric(vertical=4),
                        animate=HOVER_ANIM,
                        ink=True,
                        on_click=lambda _e: set_advanced_open(not advanced_open),
                    ),
                    ft.Container(
                        content=ft.Column(
                            advanced_fields,
                            spacing=12,
                            tight=True,
                            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                        ),
                        visible=advanced_open,
                        padding=ft.Padding.only(top=8),
                    ),
                ],
                spacing=0,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            border=ft.Border(
                top=ft.BorderSide(1, palette.border),
                bottom=ft.BorderSide(1, palette.border),
            ),
            padding=ft.Padding.symmetric(vertical=4),
        )
        enabled_row = ft.Row(
            [
                ft.Column(
                    [
                        ft.Text(
                            "Enabled",
                            size=palette.fs(12.8),
                            weight=ft.FontWeight.W_500,
                            color=palette.text,
                        ),
                        ft.Text(
                            "Auto-runs in Build mode without OS sandboxing. "
                            "Plan mode blocks MCP calls.",
                            size=palette.fs(11.5),
                            color=palette.text_tertiary,
                            style=ft.TextStyle(height=1.4),
                        ),
                    ],
                    spacing=2,
                    tight=True,
                    expand=True,
                ),
                setting_switch(
                    palette,
                    value=enabled_val,
                    disabled=working,
                    on_change=lambda e: set_enabled_val(bool(e.control.value)),
                ),
            ],
            spacing=16,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        footer_row = ft.Row(
            [
                ft.Container(
                    content=(
                        status_line(
                            palette,
                            status_text,
                            color=palette.red if status_error else palette.green,
                        )
                        if status_text
                        else None
                    ),
                    expand=True,
                ),
                action_button(
                    palette,
                    "Cancel",
                    disabled=working,
                    on_click=cancel_edit,
                ),
                action_button(
                    palette,
                    "Save",
                    primary=True,
                    disabled=working or not service_idle,
                    on_click=handle_save,
                ),
            ],
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        form_card = card_shell(
            palette,
            header=ft.Text(
                f"Edit {editing_target}" if editing_target else "Add MCP server",
                size=palette.fs(14.5),
                weight=ft.FontWeight.W_600,
                color=palette.text,
                font_family=DISPLAY_FONT,
                font_family_fallback=DISPLAY_FONT_FALLBACK,
                style=ft.TextStyle(letter_spacing=-0.2),
            ),
            body=[
                ft.Column(
                    [form_section(palette, "Connection"), connection_type],
                    spacing=8,
                    tight=True,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                server_section,
                advanced_section,
                enabled_row,
                ft.Divider(height=1, thickness=1, color=palette.border),
                footer_row,
            ],
            spacing=14,
        )
        form_card.key = f"mcp-form-{form_nonce}"
        body.append(form_card)

    # Configured servers list.
    if not servers:
        body.append(
            empty_state(
                palette,
                icon=ft.Icons.HUB_OUTLINED,
                title="No MCP servers yet",
                description="Add a server to give the assistant extra tools.",
            )
        )
    else:
        rows: list[ft.Control] = []
        for index, st in enumerate(servers):
            if index:
                rows.append(list_divider(palette, indent=52))
            srv_name = str(st.name)
            st_transport = str(st.transport)
            st_state = str(st.state)
            state_color, state_label = _status_parts(st, palette)

            def _make_set_enabled(server_name: str):
                async def _on_change(e: ft.Event[ft.Switch]) -> None:
                    await handle_set_enabled(server_name, bool(e.control.value))

                return _on_change

            def _make_delete(server_name: str):
                async def _on_click(_e: object = None) -> None:
                    await handle_delete(server_name)

                return _on_click

            card_actions: list[ft.Control] = [
                setting_switch(
                    palette,
                    value=bool(st.enabled),
                    scale=0.72,
                    disabled=(working or not service_idle or on_set_server_enabled is None),
                    on_change=_make_set_enabled(srv_name),
                ),
                icon_action_button(
                    palette,
                    ft.Icons.EDIT_OUTLINED,
                    tooltip="Edit",
                    disabled=working or not service_idle,
                    on_click=lambda _e, s=st: open_edit(s),
                ),
                icon_action_button(
                    palette,
                    ft.Icons.DELETE_OUTLINE,
                    tooltip="Remove",
                    disabled=(working or not service_idle or on_delete_server is None),
                    on_click=_make_delete(srv_name),
                ),
            ]

            transport_icon = (
                ft.Icons.TERMINAL_ROUNDED
                if st_transport == contracts.McpTransport.STDIO
                else ft.Icons.LINK_ROUNDED
            )
            card_lines: list[ft.Control] = [
                ft.Row(
                    [
                        ft.Text(
                            srv_name,
                            size=palette.fs(14),
                            weight=ft.FontWeight.W_600,
                            color=palette.text,
                            style=ft.TextStyle(letter_spacing=-0.15),
                        ),
                        subtle_tag(
                            palette,
                            _TRANSPORT_LABELS.get(st_transport, st_transport),
                        ),
                    ],
                    spacing=8,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    expand=True,
                ),
                ft.Text(
                    state_label,
                    size=palette.fs(12),
                    weight=ft.FontWeight.W_500,
                    color=state_color,
                ),
            ]
            args_text = " ".join(str(a) for a in st.args)
            target_text = (
                f"{st.command} {args_text}".strip()
                if st_transport == contracts.McpTransport.STDIO
                else str(st.url)
            )
            if target_text:
                card_lines.append(
                    ft.Text(
                        target_text,
                        size=palette.fs(11.5),
                        color=palette.text_secondary,
                        style=mono_style(palette, size=11.5, color=palette.text_secondary),
                        max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS,
                        selectable=True,
                    )
                )
            st_error = str(st.error)
            if st_state == contracts.McpServerState.ERROR and st_error:
                card_lines.append(
                    ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.ERROR_OUTLINE_ROUNDED,
                                size=14,
                                color=palette.red,
                            ),
                            ft.Text(
                                st_error,
                                size=palette.fs(11.5),
                                color=palette.red,
                                selectable=True,
                                expand=True,
                                style=ft.TextStyle(height=1.4),
                            ),
                        ],
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    )
                )
            st_tools = st.tools
            if st_tools:
                tool_names = ", ".join(str(t) for t in st_tools)
                card_lines.append(
                    ft.Text(
                        f"Tools · {tool_names}",
                        size=palette.fs(11.5),
                        color=palette.text_tertiary,
                        max_lines=2,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    )
                )

            rows.append(
                ft.Container(
                    content=ft.Row(
                        [
                            leading_icon(palette, transport_icon),
                            ft.Column(
                                card_lines,
                                spacing=5,
                                tight=True,
                                expand=True,
                                horizontal_alignment=ft.CrossAxisAlignment.START,
                            ),
                            ft.Row(
                                card_actions,
                                spacing=2,
                                tight=True,
                                vertical_alignment=ft.CrossAxisAlignment.START,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    ),
                    padding=ft.Padding.symmetric(horizontal=16, vertical=15),
                )
            )
        body.append(
            collection_card(
                palette,
                header=collection_header(
                    palette,
                    title="Configured servers",
                    meta=str(len(servers)),
                    icon=ft.Icons.HUB_OUTLINED,
                ),
                rows=rows,
            )
        )

    return ft.Column(
        body,
        spacing=16,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
