"""Connections settings panel: saved OpenAI-compatible endpoints and API keys.

Each connection owns its endpoint credentials (provider preset, name, base URL,
and API key) and its own default model. Context windows come from each model's
``/models`` metadata (falling back to the runtime default when unreported).
Adding or editing a connection opens an imperative modal ``AlertDialog`` mounted
via ``page.show_dialog`` outside the ``@ft.component`` render tree.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import flet as ft

from on_core import contracts

from ...formatting import format_context_window
from ..theme import (
    DISPLAY_FONT,
    DISPLAY_FONT_FALLBACK,
    MONO_FONT,
    Palette,
    mono_style,
)
from ..widgets import (
    action_button,
    icon_action_button,
    pill_tabs,
    provider_badge,
    provider_logo,
)
from .settings_kit import (
    collection_card,
    collection_header,
    empty_state,
    field_bg,
    form_field,
    list_divider,
    panel_header,
    subtle_tag,
    text_field,
    use_status,
)


def build_connection_dialog(
    palette: Palette,
    *,
    presets: tuple[contracts.ProviderPresetOutput, ...],
    existing: contracts.ConnectionOutput | None = None,
    default_provider: str = contracts.ProviderId.CUSTOM,
    initial_set_default: bool = False,
    context_window_max: int = 1_000_000,  # noqa: ARG001 - kept for caller compatibility
    on_save: Callable[[dict[str, object], str | None, bool], tuple[str, bool]],
    on_close: Callable[[], None],
) -> ft.AlertDialog:
    """Build a clean, minimalist modal ``AlertDialog`` to add or edit a connection."""
    preset_by_provider = {str(item.provider): item for item in presets}
    first_provider = str(presets[0].provider) if presets else contracts.ProviderId.CUSTOM

    def _preset_base(provider_id: str) -> str:
        preset = preset_by_provider.get(provider_id)
        return str(preset.base_url) if preset is not None else ""

    def _preset_label(provider_id: str) -> str:
        preset = preset_by_provider.get(provider_id)
        if preset is not None:
            return str(preset.provider_label or provider_id.title() or "Custom")
        return provider_id.title() or "Custom"

    def _base_hint(provider_id: str) -> str:
        if provider_id == contracts.ProviderId.OPENAI:
            return "OpenAI default (https://api.openai.com/v1)"
        return "https://api.example.com/v1"

    is_edit = existing is not None
    existing_name = str(existing.name) if is_edit else None
    existing_has_key = bool(existing.has_api_key) if is_edit else False
    is_current_default = bool(existing.is_default) if is_edit else False

    existing_base = str(existing.base_url).strip() if is_edit else ""
    start_provider = (
        str(existing.provider or contracts.ProviderId.CUSTOM)
        if is_edit
        else (default_provider if default_provider in preset_by_provider else first_provider)
    )
    if start_provider not in preset_by_provider:
        start_provider = (
            contracts.ProviderId.CUSTOM
            if contracts.ProviderId.CUSTOM in preset_by_provider
            else first_provider
        )
    # Preset providers are strictly fixed to their default URLs; if an existing
    # connection stores a non-default URL, open it in editable "custom" so the
    # saved endpoint is never silently overwritten or hidden under a preset tab.
    if (
        is_edit
        and start_provider != contracts.ProviderId.CUSTOM
        and contracts.ProviderId.CUSTOM in preset_by_provider
        and existing_base
        and existing_base.rstrip("/") != _preset_base(start_provider).rstrip("/")
    ):
        start_provider = contracts.ProviderId.CUSTOM

    start_base = (
        existing_base
        if (is_edit and start_provider == contracts.ProviderId.CUSTOM)
        else _preset_base(start_provider)
    )

    state: dict[str, Any] = {
        "provider": start_provider,
        "set_default": bool(existing.is_default) if is_edit else bool(initial_set_default),
        "error": "",
        "closed": False,
    }

    badge_host = ft.Container()
    tabs_host = ft.Container()
    base_hint_label = ft.Text(
        "",
        size=palette.fs(10.5),
        color=palette.text_tertiary,
        font_family=MONO_FONT,
    )
    error_text = ft.Text("", size=palette.fs(11.5), color=palette.red, visible=False)

    name_field = text_field(
        palette,
        "name",
        str(existing.name) if is_edit else "",
        hint="Work · OpenCode",
    )
    base_field = text_field(
        palette,
        "base_url",
        start_base,
        hint=_base_hint(start_provider),
        mono=True,
        read_only=(start_provider != contracts.ProviderId.CUSTOM),
    )
    key_field = text_field(
        palette,
        "api_key",
        "",
        hint=("Leave blank to keep the stored key" if existing_has_key else "sk-…"),
        password=True,
        mono=True,
    )

    default_check_box = ft.Container(
        width=15,
        height=15,
        border_radius=4,
        alignment=ft.Alignment.CENTER,
    )
    default_label = ft.Text(
        "Set as default",
        size=palette.fs(12),
        weight=ft.FontWeight.W_500,
    )
    default_toggle = ft.Container(
        data="conn-set-default",
        height=30,
        padding=ft.Padding.symmetric(horizontal=2),
        alignment=ft.Alignment.CENTER,
        opacity=(0.5 if is_current_default else 1.0),
        content=ft.Row(
            [default_check_box, default_label],
            spacing=7,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )

    dialog_ref: dict[str, ft.AlertDialog] = {}

    def _safe_update() -> None:
        if state["closed"]:
            return
        dlg = dialog_ref.get("dialog")
        if dlg is None:
            return
        try:
            dlg.update()
        except Exception:  # noqa: BLE001 - dialog may already be detached
            pass

    def _close() -> None:
        if state["closed"]:
            return
        state["closed"] = True
        on_close()

    def _dismiss() -> None:
        # Flet already removed the dismissed dialog; just stop pending updates.
        if state["closed"]:
            return
        state["closed"] = True

    def _sync_default_toggle() -> None:
        checked = bool(state["set_default"])
        default_check_box.bgcolor = palette.accent if checked else ft.Colors.TRANSPARENT
        default_check_box.border = (
            None if checked else ft.Border.all(1.2, palette.border_strong)
        )
        default_check_box.content = (
            ft.Icon(ft.Icons.CHECK_ROUNDED, size=11, color=palette.accent_text)
            if checked
            else None
        )
        default_label.color = palette.text if checked else palette.text_secondary
        default_label.weight = ft.FontWeight.W_600 if checked else ft.FontWeight.W_500

    def _on_default_toggle(_e: object) -> None:
        if is_current_default:
            return
        state["set_default"] = not bool(state["set_default"])
        _sync_default_toggle()
        _safe_update()

    default_toggle.on_click = None if is_current_default else _on_default_toggle

    def _sync_provider() -> None:
        pid = str(state["provider"])
        base_locked = pid != contracts.ProviderId.CUSTOM
        badge_host.content = provider_badge(pid, palette, size=28)
        base_hint_label.value = "Preset · read-only" if base_locked else ""
        base_hint_label.visible = base_locked
        base_field.read_only = base_locked
        base_field.hint_text = _base_hint(pid)
        base_field.fill_color = (
            palette.code_bg if (base_locked or palette.is_dark) else palette.surface
        )
        base_field.border_color = palette.border
        tabs_host.content = pill_tabs(
            palette,
            pid,
            [
                (
                    str(preset.provider),
                    str(preset.provider_label or str(preset.provider).title()),
                )
                for preset in presets
            ],
            _choose_provider,
            data_prefix="provider:",
            icon_for=lambda key, _active: provider_logo(key, palette, size=13),
        )

    def _choose_provider(pid: str) -> None:
        if pid == state["provider"]:
            return
        state["provider"] = pid
        state["error"] = ""
        error_text.visible = False
        base_field.value = (
            existing_base
            if (is_edit and pid == contracts.ProviderId.CUSTOM and existing_base)
            else _preset_base(pid)
        )
        _sync_provider()
        _safe_update()

    def _set_error(message: str) -> None:
        state["error"] = message
        error_text.value = message
        error_text.visible = bool(message)
        _safe_update()

    def _handle_save(_e: object = None) -> None:
        if state["closed"]:
            return
        pid = str(state["provider"])
        name = (name_field.value or "").strip()
        base_url = (
            _preset_base(pid)
            if pid != contracts.ProviderId.CUSTOM
            else (base_field.value or "").strip()
        )
        api_key = (key_field.value or "").strip()

        connection: dict[str, object] = {
            "name": name,
            "provider": pid,
            "base_url": base_url,
            "api_key": api_key,
        }
        message, is_error = on_save(connection, existing_name, bool(state["set_default"]))
        if is_error:
            _set_error(message)
            return
        _close()

    _sync_default_toggle()
    _sync_provider()

    close_btn = icon_action_button(
        palette,
        ft.Icons.CLOSE_ROUNDED,
        tooltip="Close",
        on_click=lambda _e: _close(),
    )

    header = ft.Row(
        [
            ft.Row(
                [
                    badge_host,
                    ft.Text(
                        f"Edit {existing_name}" if existing_name else "Add connection",
                        size=palette.fs(15.5),
                        weight=ft.FontWeight.W_600,
                        color=palette.text,
                        font_family=DISPLAY_FONT,
                        font_family_fallback=DISPLAY_FONT_FALLBACK,
                        style=ft.TextStyle(letter_spacing=-0.2),
                    ),
                ],
                spacing=9,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            close_btn,
        ],
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )

    # Fold the read-only preset hint into the label row.
    base_hint_row = ft.Row(
        [
            ft.Text(
                "Base URL",
                size=palette.fs(12),
                weight=ft.FontWeight.W_600,
                color=palette.text_secondary,
            ),
            base_hint_label,
        ],
        spacing=6,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    base_section = ft.Column(
        [base_hint_row, base_field],
        spacing=4,
        tight=True,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )

    cancel_btn = ft.Container(
        data="Cancel",
        height=30,
        padding=ft.Padding.symmetric(horizontal=13),
        border=ft.Border.all(1, palette.border),
        border_radius=8,
        alignment=ft.Alignment.CENTER,
        ink=True,
        on_click=lambda _e: _close(),
        content=ft.Text(
            "Cancel",
            size=palette.fs(12),
            weight=ft.FontWeight.W_500,
            color=palette.text_secondary,
        ),
    )
    submit_label = "Save" if is_edit else "Add"
    save_btn = ft.Container(
        data=submit_label,
        height=30,
        bgcolor=palette.accent,
        border_radius=8,
        padding=ft.Padding.symmetric(horizontal=14),
        alignment=ft.Alignment.CENTER,
        on_click=_handle_save,
        content=ft.Text(
            submit_label,
            size=palette.fs(12),
            weight=ft.FontWeight.W_600,
            color=palette.accent_text,
        ),
    )

    footer = ft.Row(
        [
            default_toggle,
            ft.Row([cancel_btn, save_btn], spacing=8, tight=True),
        ],
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )

    dialog = ft.AlertDialog(
        modal=False,
        bgcolor=palette.surface,
        elevation=0,
        shape=ft.RoundedRectangleBorder(
            radius=12,
            side=ft.BorderSide(1, palette.border),
        ),
        actions_padding=0,
        content_padding=ft.Padding.all(20),
        content=ft.Container(
            width=480,
            content=ft.Column(
                [
                    header,
                    tabs_host,
                    form_field(palette, "Name", name_field),
                    base_section,
                    form_field(palette, "API key", key_field),
                    error_text,
                    ft.Divider(height=1, thickness=1, color=palette.border),
                    footer,
                ],
                spacing=14,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
        ),
        on_dismiss=lambda _e: _dismiss(),
    )
    dialog_ref["dialog"] = dialog
    return dialog


@ft.component
def ConnectionsPanel(
    palette: Palette,
    *,
    connections: tuple[Any, ...] = (),
    presets: tuple[Any, ...] = (),
    context_window_max: int = 1_000_000,
    on_save: Callable[[dict[str, object], str | None, bool], tuple[str, bool]] | None = None,
    on_delete: Callable[[str], tuple[str, bool]] | None = None,
    on_set_default: Callable[[str], tuple[str, bool]] | None = None,
    on_pick_default_model: Callable[[str], None] | None = None,
):
    preset_list: tuple[Any, ...] = presets
    preset_by_provider = {str(item.provider): item for item in preset_list}
    first_provider = str(preset_list[0].provider) if preset_list else "custom"
    default_item = next(
        (item for item in connections if item.is_default),
        connections[0] if connections else None,
    )
    default_provider = (default_item.provider or "custom") if default_item else first_provider
    if default_provider not in preset_by_provider:
        default_provider = first_provider

    status, set_status, clear_status = use_status()

    if not preset_list:
        return ft.Container(
            content=ft.Text(
                "Provider presets are unavailable; check the app configuration.",
                size=palette.fs(11.5),
                color=palette.red,
            ),
            bgcolor=palette.surface,
            border=ft.Border.all(1, palette.border),
            border_radius=12,
            padding=ft.Padding.all(18),
        )

    def preset_label(provider_id: str) -> str:
        preset = preset_by_provider.get(provider_id)
        if preset is not None:
            return str(preset.provider_label or provider_id.title() or "Custom")
        return provider_id.title() or "Custom"

    def _open_dialog(existing: Any | None) -> None:
        if on_save is None:
            return
        save_fn = on_save
        try:
            page = ft.context.page
        except RuntimeError:
            return
        closed = False

        def _close() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            page.pop_dialog()

        def _save(
            connection: dict[str, object],
            existing_name: str | None,
            set_default: bool,
        ) -> tuple[str, bool]:
            message, is_error = save_fn(connection, existing_name, set_default)
            set_status((message, is_error))
            if not is_error and existing is None and on_pick_default_model is not None:
                saved_name = str(connection.get("name", "") or "").strip()
                if saved_name:
                    _close()
                    if on_pick_default_model is not None:
                        on_pick_default_model(saved_name)
            return message, is_error

        dialog = build_connection_dialog(
            palette,
            presets=preset_list,
            existing=existing,
            default_provider=default_provider,
            initial_set_default=(not connections if existing is None else False),
            context_window_max=context_window_max,
            on_save=_save,
            on_close=_close,
        )
        page.show_dialog(dialog)

    def handle_delete(name: str) -> None:
        if on_delete is None:
            return
        set_status(on_delete(name))

    def handle_default(name: str) -> None:
        if on_set_default is None:
            return
        set_status(on_set_default(name))

    status_text, status_error = status
    body: list[ft.Control] = [
        panel_header(
            palette,
            title="Connections",
            description="Endpoints and API keys. Pick models from the composer.",
            actions=[
                action_button(
                    palette,
                    "Add connection",
                    icon=ft.Icons.ADD_ROUNDED,
                    primary=True,
                    disabled=on_save is None,
                    on_click=lambda _e: _open_dialog(None),
                )
            ],
            notice=((status_text, palette.red) if status_text and status_error else None),
        )
    ]

    if not connections:
        body.append(
            empty_state(
                palette,
                icon=ft.Icons.KEY_OUTLINED,
                title="No connections yet",
                description="Add an endpoint to start chatting.",
            )
        )
    else:
        rows: list[ft.Control] = []
        for index, item in enumerate(connections):
            if index:
                rows.append(list_divider(palette, indent=52))
            item_name = str(item.name)
            item_provider = str(item.provider or "custom")
            is_default = bool(item.is_default)

            provider_text = str(item.provider_label or preset_label(item_provider))
            title_tags: list[ft.Control] = [
                ft.Text(
                    item_name,
                    size=palette.fs(14),
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                    style=ft.TextStyle(letter_spacing=-0.15),
                ),
            ]
            if provider_text.casefold() != item_name.casefold():
                title_tags.append(subtle_tag(palette, provider_text))
            if not item.has_api_key:
                title_tags.append(
                    subtle_tag(
                        palette,
                        "No API key",
                        color=palette.yellow,
                        bgcolor=ft.Colors.with_opacity(0.12, palette.yellow),
                    )
                )

            header_left = ft.Row(
                [
                    ft.Container(
                        width=24,
                        height=24,
                        alignment=ft.Alignment.CENTER,
                        content=provider_logo(item_provider, palette, size=20),
                    ),
                    ft.Column(
                        [
                            ft.Row(
                                title_tags,
                                spacing=7,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                            ft.Text(
                                str(item.base_url) or "OpenAI default endpoint",
                                size=palette.fs(11.5),
                                color=palette.text_tertiary,
                                font_family=MONO_FONT,
                                style=mono_style(
                                    palette,
                                    size=11.5,
                                    color=palette.text_tertiary,
                                ),
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                        ],
                        spacing=3,
                        tight=True,
                        expand=True,
                    ),
                ],
                spacing=12,
                expand=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

            if is_default:
                default_control: ft.Control = ft.Container(
                    data="conn-default-badge",
                    height=28,
                    bgcolor=palette.accent_soft,
                    border_radius=7,
                    padding=ft.Padding.symmetric(horizontal=9),
                    alignment=ft.Alignment.CENTER,
                    tooltip="Default provider for new conversations",
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.RADIO_BUTTON_CHECKED_ROUNDED,
                                size=14,
                                color=palette.accent,
                            ),
                            ft.Text(
                                "Default",
                                size=palette.fs(11.5),
                                weight=ft.FontWeight.W_600,
                                color=palette.accent,
                            ),
                        ],
                        spacing=5,
                        tight=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            else:
                default_control = ft.Container(
                    data="conn-set-default-btn",
                    height=28,
                    border_radius=7,
                    padding=ft.Padding.symmetric(horizontal=9),
                    alignment=ft.Alignment.CENTER,
                    ink=(on_set_default is not None),
                    opacity=(0.45 if on_set_default is None else 1.0),
                    tooltip="Use as the default provider",
                    on_click=(
                        None
                        if on_set_default is None
                        else (lambda _e, n=item_name: handle_default(n))
                    ),
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.RADIO_BUTTON_UNCHECKED_ROUNDED,
                                size=14,
                                color=palette.text_tertiary,
                            ),
                            ft.Text(
                                "Make default",
                                size=palette.fs(11.5),
                                weight=ft.FontWeight.W_500,
                                color=palette.text_secondary,
                            ),
                        ],
                        spacing=5,
                        tight=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )

            actions: list[ft.Control] = [
                default_control,
                icon_action_button(
                    palette,
                    ft.Icons.EDIT_OUTLINED,
                    tooltip="Edit connection",
                    on_click=lambda _e, s=item: _open_dialog(s),
                ),
                icon_action_button(
                    palette,
                    ft.Icons.DELETE_OUTLINE,
                    tooltip="Delete connection",
                    disabled=on_delete is None,
                    on_click=lambda _e, n=item_name: handle_delete(n),
                ),
            ]

            item_default_model = str(getattr(item, "default_model", "") or "")
            item_ctx = format_context_window(getattr(item, "default_context_window", None))
            select_left: list[ft.Control] = [
                ft.Text(
                    item_default_model or "Select model",
                    size=palette.fs(11.5),
                    color=(palette.text if item_default_model else palette.text_tertiary),
                    font_family=(MONO_FONT if item_default_model else None),
                    weight=(
                        ft.FontWeight.W_500 if item_default_model else ft.FontWeight.W_400
                    ),
                    max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS,
                    expand=True,
                ),
            ]
            select_right: list[ft.Control] = []
            if item_default_model and item_ctx:
                select_right.append(
                    ft.Text(
                        item_ctx,
                        size=palette.fs(10.5),
                        font_family=MONO_FONT,
                        style=mono_style(
                            palette,
                            size=10.5,
                            color=palette.text_tertiary,
                        ),
                    )
                )
            select_right.append(
                ft.Icon(
                    ft.Icons.UNFOLD_MORE_ROUNDED,
                    size=15,
                    color=palette.text_tertiary,
                )
            )

            model_select = ft.Container(
                data=f"conn-pick-model:{item_name}",
                width=260,
                height=32,
                bgcolor=field_bg(palette),
                border_radius=8,
                border=ft.Border.all(1, palette.border),
                padding=ft.Padding.only(left=10, right=7),
                ink=(on_pick_default_model is not None),
                on_click=(
                    None
                    if on_pick_default_model is None
                    else (lambda _e, n=item_name: on_pick_default_model(n))
                ),
                content=ft.Row(
                    [
                        ft.Row(
                            select_left,
                            spacing=7,
                            expand=True,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        ft.Row(
                            select_right,
                            spacing=6,
                            tight=True,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                    ],
                    spacing=8,
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            )

            model_group = ft.Row(
                [
                    ft.Text(
                        "Default model",
                        size=palette.fs(12),
                        weight=ft.FontWeight.W_500,
                        color=palette.text_secondary,
                    ),
                    model_select,
                ],
                spacing=10,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

            rows.append(
                ft.Container(
                    content=ft.Column(
                        [
                            ft.Row(
                                [
                                    header_left,
                                    ft.Row(
                                        actions,
                                        spacing=2,
                                        tight=True,
                                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                    ),
                                ],
                                spacing=10,
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                            ft.Container(
                                padding=ft.Padding.only(left=36),
                                content=ft.Row(
                                    [model_group],
                                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                ),
                            ),
                        ],
                        spacing=10,
                        tight=True,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    ),
                    bgcolor=(
                        ft.Colors.with_opacity(0.03, palette.accent)
                        if is_default
                        else None
                    ),
                    padding=ft.Padding.symmetric(horizontal=16, vertical=15),
                )
            )
        body.append(
            collection_card(
                palette,
                header=collection_header(
                    palette,
                    title="Saved connections",
                    meta=str(len(connections)),
                    icon=ft.Icons.KEY_OUTLINED,
                ),
                rows=rows,
            )
        )

    return ft.Column(
        body,
        spacing=16,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
