"""Permissions settings panel: Shell Sandbox policy tiles and Shell Rules editor."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import flet as ft

from on_core import contracts

from ..formatting import format_sandbox_backend
from .theme import (
    RADIUS_CARD,
    RADIUS_CONTROL,
    Palette,
    mono_style,
)
from .widgets import (
    action_button,
    empty_status,
    pill_tabs,
    tag,
)

_BUCKETS: tuple[contracts.PermissionAction, ...] = (
    contracts.PermissionAction.DENY,
    contracts.PermissionAction.CONFIRM,
)

_BUCKET_META: dict[contracts.PermissionAction, tuple[str, str, str]] = {
    contracts.PermissionAction.DENY: (
        "Deny",
        (
            "Blocked immediately in Build "
            "(wildcard phrase; * matches args on the same line)."
        ),
        "e.g. terraform destroy or rm -rf /",
    ),
    contracts.PermissionAction.CONFIRM: (
        "Ask",
        "Always asks for one-time confirmation in Build.",
        "e.g. git push * --force* or npm publish",
    ),
}

_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("plan", "Plan"),
    ("build", "Build"),
)


def _normalize_commands(raw: object) -> dict[str, tuple[str, ...]]:
    commands = raw if isinstance(raw, Mapping) else {}
    return {
        bucket: tuple(
            str(item).strip()
            for item in commands.get(bucket, ())
            if isinstance(item, str) and item.strip()
        )
        if isinstance(commands.get(bucket, ()), (list, tuple))
        else ()
        for bucket in _BUCKETS
    }


def _copy_commands(commands: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    return {bucket: tuple(commands.get(bucket, ())) for bucket in _BUCKETS}


def _card(palette: Palette, controls: Sequence[ft.Control]) -> ft.Container:
    return ft.Container(
        content=ft.Column(
            list(controls),
            spacing=13,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
        bgcolor=palette.surface if palette.is_dark else palette.surface_raised,
        border=ft.Border.all(1, palette.border),
        border_radius=RADIUS_CARD,
        padding=ft.Padding.all(20),
    )


def _action_colors(action: str, palette: Palette) -> tuple[str, str]:
    if action == "allow":
        return palette.green, ft.Colors.with_opacity(0.12, palette.green)
    if action == "confirm":
        return palette.yellow, ft.Colors.with_opacity(0.12, palette.yellow)
    return palette.red, ft.Colors.with_opacity(0.12, palette.red)


def _action_label(action: str) -> str:
    return "Ask" if action == "confirm" else action.title()


def _status_badge(palette: Palette, *, is_default: bool, dirty: bool) -> ft.Container:
    if dirty:
        fg = palette.yellow
        bg = ft.Colors.with_opacity(0.12, palette.yellow)
        label = "Unsaved draft"
    elif is_default:
        fg = palette.green
        bg = ft.Colors.with_opacity(0.12, palette.green)
        label = "Defaults active"
    else:
        fg = palette.accent
        bg = palette.accent_soft
        label = "Custom rules"
    return tag(label, fg, bg, palette=palette)


def _rule_text_field(
    palette: Palette,
    *,
    key: str,
    data: str,
    hint_text: str,
    on_change: Callable[[object], None],
    on_submit: Callable[[object], None] | None = None,
) -> ft.TextField:
    return ft.TextField(
        key=key,
        data=data,
        value="",
        hint_text=hint_text,
        hint_style=ft.TextStyle(size=palette.fs(11.5), color=palette.text_tertiary),
        multiline=False,
        min_lines=1,
        max_lines=1,
        dense=True,
        text_size=palette.fs(12),
        text_style=mono_style(palette, size=11.5, color=palette.text),
        color=palette.text,
        filled=True,
        fill_color=palette.code_bg if palette.is_dark else palette.surface,
        border_radius=7,
        border_color=palette.border,
        border_width=1,
        focused_border_color=palette.accent,
        focused_border_width=1.4,
        content_padding=ft.Padding.symmetric(horizontal=11, vertical=9),
        on_submit=on_submit,
        on_change=on_change,
    )


@ft.component
def _ProbeField(palette: Palette, on_change: Callable[[str], None]):
    """Uncontrolled memoized probe field so typing never resets input text."""
    return ft.Container(
        content=_rule_text_field(
            palette,
            key="perm-probe",
            data="perm-probe",
            hint_text="Test a shell command across Plan / Build (e.g. git push --force)…",
            on_change=lambda e: on_change(str(e.control.value or "")),
        )
    )


@ft.component
def _RuleAddField(
    palette: Palette,
    bucket: str,
    nonce: int,
    hint: str,
    on_submit: Callable[[], None],
    register: Callable[[ft.TextField], None],
):
    """Uncontrolled memoized rule input so updates keep draft text intact."""
    field = _rule_text_field(
        palette,
        key=f"perm-add-{bucket}-{nonce}",
        data="perm-add",
        hint_text=hint,
        on_change=lambda _e: None,
        on_submit=lambda _e: on_submit(),
    )
    register(field)
    return ft.Container(content=field)


_MemoProbeField = ft.memo(_ProbeField)
_MemoRuleAddField = ft.memo(_RuleAddField)


@dataclass(frozen=True, slots=True)
class _SandboxTileSpec:
    key: str
    icon: ft.IconData
    label: str
    value: str


_SANDBOX_POLICY_TILES: tuple[_SandboxTileSpec, ...] = (
    _SandboxTileSpec("writable", ft.Icons.FOLDER_OPEN_ROUNDED, "PROJECT & TMP", "Read / Write"),
    _SandboxTileSpec("outside", ft.Icons.LOCK_OUTLINE_ROUNDED, "OUTSIDE", "Read only"),
    _SandboxTileSpec("network", ft.Icons.PUBLIC_ROUNDED, "NETWORK", "Allowed"),
)


def _sandbox_tile(
    palette: Palette,
    *,
    spec: _SandboxTileSpec,
    active: bool,
    action: ft.Control | None = None,
) -> ft.Container:
    """One compact policy tile; ``action`` reserves the top-right control slot."""
    header_row: list[ft.Control] = [
        ft.Row(
            [
                ft.Icon(
                    spec.icon,
                    size=13.5,
                    color=palette.text_secondary if active else palette.text_tertiary,
                ),
                ft.Text(
                    spec.label,
                    size=palette.fs(10),
                    weight=ft.FontWeight.W_600,
                    color=palette.text_tertiary,
                    style=ft.TextStyle(letter_spacing=0.6),
                ),
            ],
            spacing=6,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            expand=True,
        ),
    ]
    if action is not None:
        header_row.append(action)
    return ft.Container(
        key=f"sandbox-tile-{spec.key}",
        expand=True,
        bgcolor=palette.code_bg,
        border=ft.Border.all(1, palette.border),
        border_radius=10,
        padding=ft.Padding.symmetric(horizontal=14, vertical=12),
        opacity=1.0 if active else 0.55,
        content=ft.Column(
            [
                ft.Row(
                    header_row,
                    spacing=6,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                ft.Text(
                    spec.value if active else "Inactive",
                    size=palette.fs(13.5),
                    weight=ft.FontWeight.W_600,
                    color=palette.text if active else palette.text_secondary,
                ),
            ],
            spacing=6,
            tight=True,
        ),
    )


def _sandbox_card(
    palette: Palette,
    *,
    sandbox: contracts.SandboxStatusOutput | None,
    installing: bool = False,
    install_message: str = "",
    on_install: Callable[[object], None] | None = None,
) -> ft.Container:
    available = bool(sandbox is not None and sandbox.enabled)
    installable = bool(sandbox is not None and sandbox.installable)
    backend = format_sandbox_backend(sandbox.backend) if sandbox is not None else ""
    reason = sandbox.reason.strip() if sandbox is not None else ""
    can_install = (not available) and installable and (on_install is not None)

    if available:
        icon_data = ft.Icons.SHIELD_OUTLINED
        icon_color = palette.text_secondary
        icon_bg = palette.code_bg
        badge = backend or "Active"
        badge_fg = palette.text_secondary
        badge_bg = palette.code_bg
        subtitle = ""
    else:
        icon_data = ft.Icons.WARNING_AMBER_ROUNDED
        icon_color = palette.yellow
        icon_bg = ft.Colors.with_opacity(0.12, palette.yellow)
        badge = "Not installed" if installable else "Unavailable"
        badge_fg = palette.yellow
        badge_bg = ft.Colors.with_opacity(0.14, palette.yellow)
        subtitle = f"{reason} · Plan only" if reason else "Plan mode only"

    info_controls: list[ft.Control] = [
        ft.Row(
            [
                ft.Text(
                    "Shell Sandbox",
                    size=palette.fs(15),
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                ),
                tag(badge, badge_fg, badge_bg, palette=palette),
            ],
            spacing=8,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
    ]
    if subtitle:
        info_controls.append(ft.Text(subtitle, size=palette.fs(11.5), color=palette.text_secondary))
    if install_message and not installing and not available:
        info_controls.append(
            ft.Text(
                install_message,
                size=palette.fs(11.5),
                weight=ft.FontWeight.W_500,
                color=palette.red,
            )
        )

    header_controls: list[ft.Control] = [
        ft.Container(
            width=30,
            height=30,
            border_radius=8,
            bgcolor=icon_bg,
            border=ft.Border.all(
                1,
                palette.border if available else ft.Colors.with_opacity(0.28, palette.yellow),
            ),
            alignment=ft.Alignment.CENTER,
            content=ft.Icon(icon_data, size=15.5, color=icon_color),
        ),
        ft.Column(info_controls, spacing=2, tight=True, expand=True),
    ]
    if can_install:
        header_controls.append(
            ft.FilledButton(
                (install_message or "Downloading MXC…") if installing else "Install MXC",
                icon=(None if installing else ft.Icons.DOWNLOAD_ROUNDED),
                bgcolor=palette.accent,
                color=palette.accent_text,
                disabled=installing,
                style=ft.ButtonStyle(
                    elevation=0,
                    overlay_color=ft.Colors.TRANSPARENT,
                    shape=ft.RoundedRectangleBorder(radius=RADIUS_CONTROL),
                    padding=ft.Padding.symmetric(horizontal=14, vertical=8),
                    text_style=ft.TextStyle(
                        size=palette.fs(12),
                        weight=ft.FontWeight.W_600,
                    ),
                ),
                on_click=on_install,
            )
        )

    return _card(
        palette,
        [
            ft.Row(
                header_controls,
                spacing=11,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Row(
                [
                    _sandbox_tile(palette, spec=spec, active=available)
                    for spec in _SANDBOX_POLICY_TILES
                ],
                spacing=10,
            ),
        ],
    )


@ft.component
def PermissionsPanel(
    palette: Palette,
    *,
    permissions: Any | None = None,
    sandbox: Any | None = None,
    sandbox_installing: bool = False,
    sandbox_install_message: str = "",
    on_install_sandbox: Callable[[], None] | None = None,
    on_open_config_folder: Callable[[], None] | None = None,
    on_save: Callable[[Mapping[str, Sequence[str]]], tuple[str, bool]] | None = None,
    on_reload: Callable[[], tuple[str, bool]] | None = None,
    on_preview: Callable[[str, Mapping[str, Sequence[str]]], Any] | None = None,
    on_validate_rule: Callable[[str, str], Any] | None = None,
):
    if permissions is not None:
        raw_commands = {
            "deny": permissions.shell_rules.deny,
            "confirm": permissions.shell_rules.confirm,
        }
        raw_defaults = {
            "deny": permissions.default_shell_rules.deny,
            "confirm": permissions.default_shell_rules.confirm,
        }
        config_path = str(permissions.path or "~/.on-harness/permissions.json")
        load_warnings = tuple(str(w) for w in permissions.warnings)
        is_default = bool(permissions.is_default)
    else:
        raw_commands = None
        raw_defaults = None
        config_path = "~/.on-harness/permissions.json"
        load_warnings = ()
        is_default = True

    saved_commands = _normalize_commands(raw_commands)
    default_commands = _normalize_commands(raw_defaults) if raw_defaults is not None else None

    draft, set_draft = ft.use_state(lambda: _copy_commands(saved_commands))
    bucket, set_bucket = ft.use_state("confirm")
    add_nonce, set_add_nonce = ft.use_state(0)
    sync_nonce, set_sync_nonce = ft.use_state(0)
    probe_cmd, set_probe_cmd = ft.use_state("")
    status, set_status = ft.use_state(empty_status)

    last_saved_ref = ft.use_ref(saved_commands)
    force_sync_ref = ft.use_ref(False)
    add_field_ref: ft.Ref[ft.TextField | None] = ft.use_ref(None)
    probe_handler_ref: ft.Ref[Callable[[str], None] | None] = ft.use_ref(None)
    probe_handler_ref.current = set_probe_cmd
    add_submit_ref: ft.Ref[Callable[[], None] | None] = ft.use_ref(None)

    on_probe_change = ft.use_callback(
        lambda val: (
            probe_handler_ref.current(val) if probe_handler_ref.current is not None else None
        ),
        [],
    )
    on_add_submit = ft.use_callback(
        lambda: add_submit_ref.current() if add_submit_ref.current is not None else None,
        [],
    )
    register_add_field = ft.use_callback(
        lambda field: setattr(add_field_ref, "current", field),
        [],
    )

    def _sync_saved() -> None:
        prev = last_saved_ref.current
        last_saved_ref.current = saved_commands
        if force_sync_ref.current or draft == prev:
            force_sync_ref.current = False
            set_draft(_copy_commands(saved_commands))

    ft.use_effect(_sync_saved, [saved_commands, sync_nonce])

    dirty = draft != saved_commands
    status_text, status_error = status

    def handle_add(_e: object = None) -> None:
        field = add_field_ref.current
        raw_text = field.value if field is not None and field.value else ""
        if on_validate_rule is None:
            set_status(("Rule validation is unavailable", True))
            return
        result = on_validate_rule(bucket, raw_text)
        if not result.valid:
            set_status((str(result.error or "Invalid rule"), True))
            return
        pattern = str(result.pattern or "")
        current_list = draft.get(bucket, ())
        if pattern in current_list:
            set_status((f"Rule already exists in {_action_label(bucket)}", True))
            return
        updated = dict(draft)
        updated[bucket] = (*current_list, pattern)
        set_draft(updated)
        set_add_nonce(lambda n: n + 1)
        set_status(empty_status())

    add_submit_ref.current = handle_add

    def handle_remove(target_bucket: str, index: int) -> None:
        items = list(draft.get(target_bucket, ()))
        if not (0 <= index < len(items)):
            return
        del items[index]
        updated = dict(draft)
        updated[target_bucket] = tuple(items)
        set_draft(updated)
        set_status(empty_status())

    def handle_discard(_e: object = None) -> None:
        set_draft(_copy_commands(saved_commands))
        set_status(("Changes discarded", False))

    def handle_save(_e: object = None) -> None:
        if on_save is None or not dirty:
            return
        force_sync_ref.current = True
        result = on_save(draft)
        set_status(result)
        if result[1]:
            force_sync_ref.current = False

    def handle_reset(_e: object = None) -> None:
        if default_commands is None:
            return
        if draft == default_commands:
            set_status(("Already matching built-in defaults", False))
            return
        set_draft(_copy_commands(default_commands))
        set_status(("Defaults loaded into draft — click Save to apply", False))

    def handle_reload(_e: object = None) -> None:
        if on_reload is None:
            return
        force_sync_ref.current = True
        result = on_reload()
        set_status(result)
        if not result[1]:
            set_sync_nonce(lambda n: n + 1)
        else:
            force_sync_ref.current = False

    # --- Preview card ---
    preview_results: list[ft.Control] = []
    if probe_cmd.strip() and on_preview is not None:
        outcomes = on_preview(probe_cmd, draft)
        for mode_id, mode_label in _MODE_OPTIONS:
            info = getattr(outcomes, mode_id, None)
            if info is None:
                continue
            action = str(info.action)
            fg, bg = _action_colors(action, palette)
            preview_results.append(
                ft.Row(
                    [
                        ft.Container(
                            width=64,
                            content=ft.Text(
                                mode_label,
                                size=palette.fs(12),
                                weight=ft.FontWeight.W_600,
                                color=palette.text,
                                max_lines=1,
                            ),
                        ),
                        tag(_action_label(action), fg, bg, palette=palette),
                        ft.Text(
                            str(info.reason),
                            size=palette.fs(11.5),
                            color=palette.text_secondary,
                            expand=True,
                        ),
                    ],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                )
            )

    preview_controls: list[ft.Control] = [
        ft.Text(
            "Test a Command",
            size=palette.fs(12.5),
            weight=ft.FontWeight.W_600,
            color=palette.text_secondary,
        ),
        cast(ft.Control, _MemoProbeField(palette, on_probe_change)),
    ]
    if preview_results:
        preview_controls.append(
            ft.Container(
                data="perm-probe-verdict",
                bgcolor=palette.code_bg,
                border=ft.Border.all(1, palette.border),
                border_radius=8,
                padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                content=ft.Column(preview_results, spacing=7, tight=True),
            )
        )

    # --- Shell rule editor card ---
    _bucket_title, bucket_help, add_hint = _BUCKET_META[bucket]
    entries = draft.get(bucket, ())
    rule_rows: list[ft.Control] = []
    for idx, pattern in enumerate(entries):
        fg, bg = _action_colors(bucket, palette)
        rule_rows.append(
            ft.Container(
                bgcolor=palette.code_bg,
                border=ft.Border.all(1, palette.border),
                border_radius=7,
                padding=ft.Padding.symmetric(horizontal=10, vertical=7),
                content=ft.Row(
                    [
                        tag(_action_label(bucket).lower(), fg, bg, palette=palette),
                        ft.Text(
                            pattern,
                            size=palette.fs(12),
                            style=mono_style(palette, size=11.5, color=palette.text),
                            expand=True,
                        ),
                        ft.IconButton(
                            icon=ft.Icons.CLOSE_ROUNDED,
                            icon_size=15,
                            icon_color=palette.text_tertiary,
                            tooltip="Remove rule",
                            on_click=lambda _e, b=bucket, i=idx: handle_remove(b, i),
                        ),
                    ],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            )
        )
    if not rule_rows:
        rule_rows.append(
            ft.Text(
                f"No {_action_label(bucket).lower()} rules configured.",
                size=palette.fs(12),
                color=palette.text_tertiary,
            )
        )

    header_actions: list[ft.Control] = []
    if on_open_config_folder is not None:
        header_actions.append(
            action_button(palette, "Open folder", on_click=lambda _e: on_open_config_folder())
        )
    if on_reload is not None:
        header_actions.append(action_button(palette, "Reload", on_click=handle_reload))
    if default_commands is not None:
        header_actions.append(action_button(palette, "Reset", on_click=handle_reset))
    if dirty:
        header_actions.append(action_button(palette, "Discard", on_click=handle_discard))
    header_actions.append(
        action_button(palette, "Save", primary=True, disabled=not dirty, on_click=handle_save)
    )

    rules_controls: list[ft.Control] = [
        ft.Row(
            [
                ft.Container(
                    width=30,
                    height=30,
                    border_radius=8,
                    bgcolor=palette.code_bg,
                    border=ft.Border.all(1, palette.border),
                    alignment=ft.Alignment.CENTER,
                    content=ft.Icon(
                        ft.Icons.TERMINAL_ROUNDED,
                        size=15.5,
                        color=palette.text_secondary,
                    ),
                ),
                ft.Column(
                    [
                        ft.Row(
                            [
                                ft.Text(
                                    "Shell Rules",
                                    size=palette.fs(15),
                                    weight=ft.FontWeight.W_600,
                                    color=palette.text,
                                ),
                                _status_badge(palette, is_default=is_default, dirty=dirty),
                            ],
                            spacing=8,
                            tight=True,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        ft.Text(
                            config_path,
                            size=palette.fs(11),
                            style=mono_style(palette, size=10.5, color=palette.text_tertiary),
                        ),
                    ],
                    spacing=2,
                    tight=True,
                    expand=True,
                ),
                ft.Row(header_actions, spacing=6, tight=True),
            ],
            spacing=11,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        ft.Row(
            [
                pill_tabs(
                    palette,
                    bucket,
                    tuple((b, _BUCKET_META[b][0]) for b in _BUCKETS),
                    set_bucket,
                    data_prefix="perm-tab-",
                ),
            ],
        ),
        ft.Text(bucket_help, size=palette.fs(12), color=palette.text_secondary),
        ft.Row(
            [
                ft.Container(
                    content=cast(
                        ft.Control,
                        _MemoRuleAddField(
                            palette,
                            bucket,
                            add_nonce,
                            add_hint,
                            on_add_submit,
                            register_add_field,
                        ),
                    ),
                    expand=True,
                ),
                action_button(
                    palette,
                    "Add",
                    icon=ft.Icons.ADD_ROUNDED,
                    on_click=handle_add,
                ),
            ],
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        ft.Column(rule_rows, spacing=6, tight=True),
        ft.Divider(height=1, thickness=1, color=palette.border),
        *preview_controls,
    ]
    if load_warnings:
        rules_controls.insert(
            1,
            ft.Text(
                " · ".join(load_warnings),
                size=palette.fs(11.5),
                color=palette.red,
                weight=ft.FontWeight.W_500,
            ),
        )
    if status_text:
        rules_controls.append(
            ft.Text(
                status_text,
                size=palette.fs(11.5),
                weight=ft.FontWeight.W_500,
                color=palette.red if status_error else palette.green,
            )
        )

    return ft.Column(
        [
            _sandbox_card(
                palette,
                sandbox=sandbox,
                installing=sandbox_installing,
                install_message=sandbox_install_message,
                on_install=(
                    (lambda _e: on_install_sandbox())
                    if on_install_sandbox is not None
                    else None
                ),
            ),
            _card(palette, rules_controls),
        ],
        spacing=16,
        tight=True,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
