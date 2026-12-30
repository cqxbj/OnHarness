"""MCP settings panel: compact server management, live status, and tools."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

import flet as ft

from on_core import contracts

from .theme import (
    MONO_FONT,
    RADIUS_CARD,
    RADIUS_CONTROL,
    Palette,
    mono_style,
)
from .widgets import (
    action_button,
    compact_input,
    compact_toggle,
    empty_status,
    icon_action_button,
    icon_tile,
    labeled_field,
    pill_tabs,
    setting_switch,
    settings_header,
    tag,
)

_DEFAULT_TIMEOUT_S = 60.0
_DEFAULT_TRANSPORTS: tuple[str, ...] = tuple(contracts.McpTransport)

_TRANSPORT_LABELS: dict[str, str] = {
    contracts.McpTransport.STDIO: "Stdio",
    contracts.McpTransport.STREAMABLE_HTTP: "HTTP",
    contracts.McpTransport.SSE: "SSE",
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


def _status_dot_and_label(status: contracts.McpServerOutput, palette: Palette) -> ft.Container:
    state = status.state
    if state == contracts.McpServerState.CONNECTED:
        count = len(status.tools)
        color = palette.green
        label = f"Connected · {count} tool{'s' if count != 1 else ''}"
    elif state == contracts.McpServerState.ERROR:
        color = palette.red
        label = "Error"
    elif state == contracts.McpServerState.CONNECTING:
        color = palette.yellow
        label = "Connecting"
    else:
        color = palette.text_tertiary
        label = "Disabled"
    return ft.Container(
        content=ft.Row(
            [
                ft.Container(width=6, height=6, bgcolor=color, border_radius=999),
                ft.Text(label, size=palette.fs(10.5), weight=ft.FontWeight.W_600, color=color),
            ],
            spacing=5,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=ft.Colors.with_opacity(0.11, color),
        border_radius=999,
        padding=ft.Padding.symmetric(horizontal=8, vertical=2.5),
    )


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
        seed_draft(None)
        set_form_nonce(lambda n: n + 1)
        set_status(empty_status())

    def open_edit(srv: Any) -> None:
        set_editing_target(str(srv.name))
        set_transport(str(srv.transport))
        set_enabled_val(bool(srv.enabled))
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

    # Top bar: accent header + compact actions + config path line.
    top_actions: list[ft.Control] = [
        action_button(
            palette,
            "Add server",
            icon=ft.Icons.ADD_ROUNDED,
            primary=True,
            disabled=working or not service_idle,
            on_click=open_new,
        ),
        icon_action_button(
            palette,
            ft.Icons.REFRESH_ROUNDED,
            tooltip="Reload MCP servers",
            disabled=working or not service_idle or on_reload is None,
            on_click=handle_reload,
        ),
    ]
    if on_open_config_folder is not None:
        top_actions.append(
            icon_action_button(
                palette,
                ft.Icons.FOLDER_OPEN_ROUNDED,
                tooltip="Open config folder",
                on_click=lambda _e: on_open_config_folder(),
            )
        )

    status_text, status_error = status
    notice: tuple[str, str] | None = None
    if not service_idle:
        notice = (
            "Stop active conversations before changing or reloading MCP servers.",
            palette.yellow,
        )
    elif status_text:
        notice = (
            status_text,
            palette.red if status_error else palette.green,
        )
    body: list[ft.Control] = [
        settings_header(
            palette,
            icon=ft.Icons.HUB_ROUNDED,
            title="MCP Servers",
            meta=(f"{len(servers)} configured" if servers else ""),
            description=(
                "Enabling a server trusts it to run tool calls automatically in "
                "Build mode (no per-call prompt; not OS-sandboxed). "
                "MCP calls are denied in Plan mode."
            ),
            actions=top_actions,
            notice=notice,
            children=[
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.DESCRIPTION_OUTLINED,
                                size=13.5,
                                color=palette.text_tertiary,
                            ),
                            ft.Text(
                                config_path or "~/.on-harness/mcp.json",
                                size=palette.fs(11),
                                color=palette.text_tertiary,
                                font_family=MONO_FONT,
                                style=mono_style(
                                    palette,
                                    size=11,
                                    color=palette.text_tertiary,
                                ),
                                selectable=True,
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                                expand=True,
                            ),
                        ],
                        spacing=7,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    bgcolor=(palette.code_bg if palette.is_dark else palette.surface),
                    border=ft.Border.all(1, palette.border),
                    border_radius=RADIUS_CONTROL,
                    padding=ft.Padding.symmetric(horizontal=11, vertical=7),
                )
            ],
        )
    ]

    # Compact 2-column inline Add / Edit form.
    if editing_target is not None:
        name_field = compact_input(
            palette,
            "name",
            draft_value("name"),
            hint="filesystem",
            on_change=field_change("name"),
        )
        timeout_field = compact_input(
            palette,
            "timeout",
            draft_value("timeout"),
            hint="60",
            mono=True,
            on_change=field_change("timeout"),
        )
        command_field = compact_input(
            palette,
            "command",
            draft_value("command"),
            hint="npx / uvx",
            mono=True,
            on_change=field_change("command"),
        )
        cwd_field = compact_input(
            palette,
            "cwd",
            draft_value("cwd"),
            hint="/optional/working/dir",
            mono=True,
            on_change=field_change("cwd"),
        )
        args_field = compact_input(
            palette,
            "args",
            draft_value("args"),
            hint='["-y", "server"]',
            multiline=True,
            on_change=field_change("args"),
        )
        env_field = compact_input(
            palette,
            "env",
            draft_value("env"),
            hint='{"API_KEY": "..."}',
            multiline=True,
            on_change=field_change("env"),
        )
        url_field = compact_input(
            palette,
            "url",
            draft_value("url"),
            hint="https://example.com/mcp",
            mono=True,
            on_change=field_change("url"),
        )
        headers_field = compact_input(
            palette,
            "headers",
            draft_value("headers"),
            hint='{"Authorization": "Bearer ..."}',
            multiline=True,
            on_change=field_change("headers"),
        )

        form_rows: list[ft.Control] = [
            ft.Row(
                [
                    ft.Text(
                        f"Edit · {editing_target}" if editing_target else "New MCP Server",
                        size=palette.fs(13.5),
                        weight=ft.FontWeight.W_600,
                        color=palette.text,
                        style=ft.TextStyle(letter_spacing=-0.15),
                    ),
                    pill_tabs(
                        palette,
                        transport,
                        [
                            (choice, _TRANSPORT_LABELS.get(choice, choice))
                            for choice in transport_choices
                        ],
                        set_transport,
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Divider(height=1, thickness=1, color=palette.border),
            ft.Row(
                [
                    labeled_field(palette, "Name", name_field, expand=3),
                    labeled_field(palette, "Timeout", timeout_field, hint="sec", expand=1),
                ],
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.START,
            ),
        ]

        if transport == contracts.McpTransport.STDIO:
            form_rows.extend(
                [
                    ft.Row(
                        [
                            labeled_field(palette, "Command", command_field, expand=2),
                            labeled_field(
                                palette,
                                "Working dir",
                                cwd_field,
                                hint="optional",
                                expand=2,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    ),
                    ft.Row(
                        [
                            labeled_field(
                                palette,
                                "Arguments",
                                args_field,
                                hint="JSON array",
                                expand=1,
                            ),
                            labeled_field(
                                palette,
                                "Environment",
                                env_field,
                                hint="JSON object",
                                expand=1,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    ),
                ]
            )
        else:
            form_rows.extend(
                [
                    labeled_field(palette, "Server URL", url_field, expand=False),
                    labeled_field(
                        palette,
                        "Headers",
                        headers_field,
                        hint="JSON object",
                        expand=False,
                    ),
                ]
            )

        form_rows.extend(
            [
                ft.Divider(height=1, thickness=1, color=palette.border),
                ft.Row(
                    [
                        ft.Row(
                            [
                                compact_toggle(
                                    palette,
                                    "Enabled",
                                    enabled_val,
                                    set_enabled_val,
                                    disabled=working,
                                ),
                                ft.Text(
                                    "Auto-runs in Build (not sandboxed)",
                                    size=palette.fs(11),
                                    color=palette.text_tertiary,
                                ),
                            ],
                            spacing=14,
                            tight=True,
                        ),
                        ft.Row(
                            [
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
                            spacing=7,
                            tight=True,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            ]
        )

        body.append(
            ft.Container(
                key=f"mcp-form-{form_nonce}",
                content=ft.Column(
                    form_rows,
                    spacing=13,
                    tight=True,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                bgcolor=(palette.surface if palette.is_dark else palette.surface_raised),
                border=ft.Border(
                    left=ft.BorderSide(1, palette.border),
                    right=ft.BorderSide(1, palette.border),
                    bottom=ft.BorderSide(1, palette.border),
                    top=ft.BorderSide(2.5, palette.accent),
                ),
                border_radius=RADIUS_CARD,
                padding=ft.Padding.all(18),
            )
        )

    # Configured servers list.
    if not servers:
        body.append(
            ft.Container(
                content=ft.Row(
                    [
                        icon_tile(
                            palette,
                            ft.Icons.HUB_ROUNDED,
                            size=28,
                        ),
                        ft.Text(
                            "No MCP servers configured yet. Click 'Add server' to connect one.",
                            size=palette.fs(12),
                            color=palette.text_secondary,
                            expand=True,
                        ),
                    ],
                    spacing=10,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                bgcolor=(palette.surface if palette.is_dark else palette.surface_raised),
                border=ft.Border.all(1, palette.border),
                border_radius=RADIUS_CARD,
                padding=ft.Padding.symmetric(horizontal=16, vertical=14),
            )
        )
    else:
        for st in servers:
            srv_name = str(st.name)
            st_transport = str(st.transport)
            st_state = str(st.state)
            meta: list[ft.Control] = [
                ft.Text(
                    srv_name,
                    size=palette.fs(13.5),
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                    style=ft.TextStyle(letter_spacing=-0.15),
                ),
                tag(
                    _TRANSPORT_LABELS.get(st_transport, st_transport),
                    palette.accent,
                    palette.accent_soft,
                    palette=palette,
                ),
                _status_dot_and_label(st, palette),
            ]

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

            card_lines: list[ft.Control] = [
                ft.Row(
                    [
                        ft.Row(
                            meta,
                            spacing=8,
                            wrap=True,
                            expand=True,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        ft.Row(card_actions, spacing=0, tight=True),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                )
            ]
            args_text = " ".join(str(a) for a in st.args)
            target_text = (
                f"{st.command} {args_text}".strip()
                if st_transport == contracts.McpTransport.STDIO
                else str(st.url)
            )
            if target_text:
                card_lines.append(
                    ft.Container(
                        content=ft.Text(
                            target_text,
                            size=palette.fs(11),
                            color=palette.text_secondary,
                            font_family=MONO_FONT,
                            style=mono_style(palette, size=11, color=palette.text_secondary),
                            max_lines=1,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                        bgcolor=(palette.code_bg if palette.is_dark else palette.surface),
                        border_radius=6,
                        padding=ft.Padding.symmetric(horizontal=10, vertical=6),
                    )
                )
            st_error = str(st.error)
            if st_state == contracts.McpServerState.ERROR and st_error:
                card_lines.append(
                    ft.Container(
                        content=ft.Text(
                            st_error,
                            size=palette.fs(11),
                            color=palette.red,
                            font_family=MONO_FONT,
                            style=mono_style(palette, size=11, color=palette.red),
                            selectable=True,
                        ),
                        bgcolor=ft.Colors.with_opacity(0.09, palette.red),
                        border_radius=6,
                        padding=ft.Padding.symmetric(horizontal=10, vertical=7),
                    )
                )
            st_tools = st.tools
            if st_tools:
                tool_names = ", ".join(str(t) for t in st_tools)
                card_lines.append(
                    ft.Text(
                        f"Tools: {tool_names}",
                        size=palette.fs(11),
                        color=palette.text_secondary,
                        font_family=MONO_FONT,
                        style=mono_style(palette, size=11, color=palette.text_secondary),
                        max_lines=3,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    )
                )

            left_accent = (
                palette.red
                if st_state == contracts.McpServerState.ERROR
                else palette.green
                if st_state == contracts.McpServerState.CONNECTED
                else None
            )
            body.append(
                ft.Container(
                    content=ft.Column(
                        card_lines,
                        spacing=8,
                        tight=True,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    ),
                    bgcolor=(palette.surface if palette.is_dark else palette.surface_raised),
                    border=ft.Border(
                        left=(
                            ft.BorderSide(3, left_accent)
                            if left_accent is not None
                            else ft.BorderSide(1, palette.border)
                        ),
                        top=ft.BorderSide(1, palette.border),
                        right=ft.BorderSide(1, palette.border),
                        bottom=ft.BorderSide(1, palette.border),
                    ),
                    border_radius=RADIUS_CARD,
                    padding=ft.Padding.symmetric(horizontal=16, vertical=13),
                )
            )

    return ft.Column(
        body,
        spacing=14,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
