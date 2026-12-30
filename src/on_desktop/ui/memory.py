"""Memory settings panel: user/project memories, filters, and inline editing."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any, cast

import flet as ft

from on_core import contracts

from ..formatting import (
    format_local_datetime,
    format_memory_times,
    format_workspace,
)
from .settings_kit import (
    card_shell,
    collection_card,
    empty_state,
    form_field,
    leading_icon,
    list_divider,
    panel_header,
    status_line,
    subtle_tag,
    text_field,
)
from .theme import (
    DISPLAY_FONT,
    DISPLAY_FONT_FALLBACK,
    HOVER_ANIM,
    RADIUS_CONTROL,
    Palette,
)
from .widgets import (
    action_button,
    compact_toggle,
    empty_status,
    icon_action_button,
    pill_tabs,
)

_KIND_OPTIONS: tuple[tuple[str, str], ...] = (
    (contracts.MemoryKind.PREFERENCE, "Preference"),
    (contracts.MemoryKind.FACT, "Fact"),
    (contracts.MemoryKind.DECISION, "Decision"),
)
_KIND_LABELS: dict[str, str] = dict(_KIND_OPTIONS)
_KIND_ICONS: dict[str, ft.IconData] = {
    contracts.MemoryKind.PREFERENCE: ft.Icons.TUNE_ROUNDED,
    contracts.MemoryKind.FACT: ft.Icons.BOOKMARK_OUTLINE,
    contracts.MemoryKind.DECISION: ft.Icons.DONE_ALL_ROUNDED,
}
_SCOPE_OPTIONS: tuple[tuple[str, str], ...] = (
    (contracts.MemoryScope.USER, "User"),
    (contracts.MemoryScope.PROJECT, "Project"),
)
_SCOPE_FILTER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "All scopes"),
    (contracts.MemoryScope.USER, "User"),
    (contracts.MemoryScope.PROJECT, "Project"),
)
_KIND_FILTER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "All types"),
    *_KIND_OPTIONS,
)
_SORT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("updated", "Recently updated"),
    ("created", "Recently created"),
)


def _scope_of(item: Any) -> str:
    scope = str(item.scope or contracts.MemoryScope.USER)
    return (
        scope
        if scope in (contracts.MemoryScope.USER, contracts.MemoryScope.PROJECT)
        else contracts.MemoryScope.USER
    )


def _project_of(item: Any) -> str:
    return str(item.project or "")


def _timestamp(item: Any, key: str) -> float:
    value = getattr(item, key, 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _tags_of(item: Any) -> tuple[str, ...]:
    return tuple(str(entry) for entry in item.tags if str(entry))


def _source_label(item: Any) -> str:
    if str(item.source or contracts.MemorySource.MANUAL) != contracts.MemorySource.AGENT:
        return "Added manually"
    title = str(item.source_session_title or "").strip()
    if title:
        return f"From {title}"
    source_id = str(item.source_session_id or "").strip()
    if source_id:
        return f"From conversation {source_id[:8]}…"
    return "Added by the assistant"


def _project_display(path: str) -> str:
    if not path:
        return "Unknown project"
    shown = format_workspace(path)
    if len(shown) <= 36:
        return shown
    return "…" + shown[-35:]


def _matches(item: Any, query: str) -> bool:
    haystack = " ".join(
        (
            str(item.content),
            str(item.kind),
            str(item.id),
            _scope_of(item),
            _project_of(item),
            " ".join(_tags_of(item)),
            _source_label(item),
        )
    ).casefold()
    return all(token in haystack for token in query.split())


def _menu_button(
    palette: Palette,
    *,
    data: str,
    label: str,
    value: str,
    options: Sequence[tuple[str, str]],
    on_select: Callable[[str], None],
    active: bool = False,
) -> ft.PopupMenuButton:
    """Compact dropdown: current value and chevron, tooltip names the facet."""
    labels = dict(options)
    items: list[ft.PopupMenuItem] = []
    for key, text in options:
        selected = key == value
        items.append(
            ft.PopupMenuItem(
                data=f"{data}:{key}",
                height=34,
                padding=ft.Padding.symmetric(horizontal=9, vertical=2),
                on_click=lambda _e, chosen=key: on_select(chosen),
                content=ft.Row(
                    [
                        ft.Icon(
                            (
                                ft.Icons.CHECK_ROUNDED
                                if selected
                                else ft.Icons.CIRCLE_OUTLINED
                            ),
                            size=13,
                            color=(palette.accent if selected else palette.text_tertiary),
                        ),
                        ft.Text(
                            text,
                            size=palette.fs(12),
                            weight=(ft.FontWeight.W_500 if selected else ft.FontWeight.W_400),
                            color=(palette.text if selected else palette.text_secondary),
                        ),
                    ],
                    spacing=7,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            )
        )
    trigger = ft.Container(
        content=ft.Row(
            [
                ft.Text(
                    labels.get(value, value),
                    size=palette.fs(12),
                    weight=(ft.FontWeight.W_600 if active else ft.FontWeight.W_500),
                    color=(palette.accent if active else palette.text_secondary),
                    max_lines=1,
                ),
                ft.Icon(
                    ft.Icons.KEYBOARD_ARROW_DOWN_ROUNDED,
                    size=15,
                    color=(palette.accent if active else palette.text_tertiary),
                ),
            ],
            spacing=3,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=(palette.accent_soft if active else ft.Colors.TRANSPARENT),
        border_radius=RADIUS_CONTROL,
        padding=ft.Padding.symmetric(horizontal=9, vertical=6.5),
        animate=HOVER_ANIM,
    )
    return ft.PopupMenuButton(
        data=data,
        content=trigger,
        items=items,
        padding=0,
        menu_padding=ft.Padding.all(4),
        tooltip=label,
    )


def _meta_item(
    icon: ft.IconData,
    text: str,
    palette: Palette,
    *,
    tooltip: str = "",
) -> ft.Control:
    return ft.Container(
        content=ft.Row(
            [
                ft.Icon(
                    icon,
                    size=12,
                    color=palette.text_tertiary,
                ),
                ft.Text(
                    text,
                    size=palette.fs(11),
                    color=palette.text_secondary,
                    max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS,
                ),
            ],
            spacing=4,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        tooltip=tooltip or None,
    )


def _icon_action(
    palette: Palette,
    *,
    icon: ft.IconData,
    tooltip: str,
    on_click: Callable[[object], None],
    disabled: bool = False,
    color: str | None = None,
) -> ft.IconButton:
    return icon_action_button(
        palette,
        icon,
        tooltip=tooltip,
        on_click=on_click,
        disabled=disabled,
        color=color,
    )


@ft.component
def MemoryPanel(
    palette: Palette,
    *,
    memories: tuple[Any, ...] = (),
    projects: tuple[str, ...] = (),
    on_save: Callable[[dict[str, object], str | None], tuple[str, bool]] | None = None,
    on_delete: Callable[[str], tuple[str, bool]] | None = None,
    on_refresh: Callable[[], tuple[str, bool]] | None = None,
):
    # Editing target: None = list only, "" = new memory, id = edit.
    editing, set_editing = ft.use_state(cast(str | None, None))
    content_seed, set_content_seed = ft.use_state("")
    tags_seed, set_tags_seed = ft.use_state("")
    kind_val, set_kind_val = ft.use_state("fact")
    pinned_val, set_pinned_val = ft.use_state(False)
    scope_val, set_scope_val = ft.use_state("user")
    project_val, set_project_val = ft.use_state("")
    form_nonce, set_form_nonce = ft.use_state(0)
    status, set_status = ft.use_state(empty_status)
    query, set_query = ft.use_state("")
    kind_filter, set_kind_filter = ft.use_state("all")
    scope_filter, set_scope_filter = ft.use_state("all")
    sort_by, set_sort_by = ft.use_state("updated")
    confirm_delete, set_confirm_delete = ft.use_state("")

    fields_init: dict[str, ft.TextField] = {}
    fields_ref = ft.use_ref(fields_init)
    field_map = fields_ref.current or {}
    fields_ref.current = field_map

    memory_by_id = {str(item.id): item for item in memories}

    def open_new(_e: object = None) -> None:
        set_editing("")
        set_content_seed("")
        set_tags_seed("")
        set_kind_val("fact")
        set_pinned_val(False)
        set_scope_val("user")
        set_project_val(projects[0] if projects else "")
        set_form_nonce(lambda n: n + 1)
        set_status(empty_status())
        set_confirm_delete("")

    def open_edit(item: Any) -> None:
        set_editing(str(item.id))
        set_content_seed(str(item.content))
        set_tags_seed(", ".join(_tags_of(item)))
        kind = str(item.kind)
        set_kind_val(kind if kind in _KIND_LABELS else contracts.MemoryKind.FACT)
        set_pinned_val(bool(item.pinned))
        set_scope_val(_scope_of(item))
        set_project_val(_project_of(item))
        set_form_nonce(lambda n: n + 1)
        set_status(empty_status())
        set_confirm_delete("")

    def choose_scope(scope: str) -> None:
        set_scope_val(scope)
        if scope == contracts.MemoryScope.PROJECT and not project_val and projects:
            set_project_val(projects[0])

    def cancel_edit(_e: object = None) -> None:
        set_editing(None)
        set_status(empty_status())

    def handle_refresh(_e: object = None) -> None:
        if on_refresh is None:
            return
        set_status(on_refresh())

    def handle_save(_e: object = None) -> None:
        if on_save is None:
            return
        content = (field_map["content"].value or "").strip()
        raw_tags = field_map["tags"].value or ""
        # Seed first: a status update re-renders and would otherwise reset the
        # uncontrolled inputs to their previous values.
        set_content_seed(content)
        set_tags_seed(raw_tags)
        tags = [part.strip() for part in re.split(r"[,，]", raw_tags) if part.strip()]
        memory: dict[str, object] = {
            "content": content,
            "kind": kind_val,
            "tags": tags,
            "pinned": pinned_val,
        }
        existing_id = editing if editing else None
        if existing_id is None:
            memory["scope"] = scope_val
            if scope_val == contracts.MemoryScope.PROJECT:
                memory["project"] = project_val
        message, is_error = on_save(memory, existing_id)
        set_status((message, is_error))
        if not is_error:
            set_editing(None)
            set_confirm_delete("")
            set_query("")
            set_kind_filter("all")
            set_scope_filter("all")
            set_scope_val(contracts.MemoryScope.USER)
            set_project_val("")

    def handle_pin(item: Any) -> None:
        if on_save is None:
            return
        memory_id = str(item.id)
        message, is_error = on_save(
            {"pinned": not bool(item.pinned)},
            memory_id,
        )
        set_status((message, is_error))

    def handle_delete(memory_id: str) -> None:
        if on_delete is None:
            return
        message, is_error = on_delete(memory_id)
        set_status((message, is_error))
        if not is_error:
            set_confirm_delete("")
            if editing == memory_id:
                set_editing(None)

    total = len(memories)
    pinned_count = sum(1 for item in memories if item.pinned)
    count_parts = [f"{total} {'entry' if total == 1 else 'entries'}"]
    if pinned_count:
        count_parts.append(f"{pinned_count} pinned")
    count_label = " · ".join(count_parts)
    status_text, status_error = status

    toolbar: ft.Control | None = None
    if memories:
        search_field = text_field(
            palette,
            "memory-search",
            query,
            hint="Search memories",
            on_change=lambda e: set_query(e.control.value or ""),
        )
        search_field.prefix_icon = ft.Icon(
            ft.Icons.SEARCH_ROUNDED,
            size=15,
            color=palette.text_tertiary,
        )
        search_field.prefix_icon_size_constraints = ft.BoxConstraints(
            min_width=34,
            min_height=28,
        )
        search_field.content_padding = ft.Padding.symmetric(horizontal=10, vertical=6.5)
        toolbar = ft.Row(
            [
                ft.Container(content=search_field, expand=True),
                _menu_button(
                    palette,
                    data="memory-scope-filter",
                    label="Filter by scope",
                    value=scope_filter,
                    options=_SCOPE_FILTER_OPTIONS,
                    on_select=set_scope_filter,
                    active=scope_filter != "all",
                ),
                _menu_button(
                    palette,
                    data="memory-filter",
                    label="Filter by type",
                    value=kind_filter,
                    options=_KIND_FILTER_OPTIONS,
                    on_select=set_kind_filter,
                    active=kind_filter != "all",
                ),
                _menu_button(
                    palette,
                    data="memory-sort",
                    label="Sort memories",
                    value=sort_by,
                    options=_SORT_OPTIONS,
                    on_select=set_sort_by,
                    active=sort_by != "updated",
                ),
            ],
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

    header_actions: list[ft.Control] = [
        icon_action_button(
            palette,
            ft.Icons.REFRESH_ROUNDED,
            tooltip="Refresh",
            on_click=handle_refresh,
            disabled=on_refresh is None,
            color=palette.text_secondary,
        ),
        action_button(
            palette,
            "Add memory",
            icon=ft.Icons.ADD_ROUNDED,
            primary=True,
            disabled=on_save is None,
            on_click=open_new,
        ),
    ]
    header_notice: tuple[str, str] | None = None
    if status_text and editing is None:
        header_notice = (status_text, palette.red if status_error else palette.green)
    body: list[ft.Control] = [
        panel_header(
            palette,
            title="Memory",
            meta=(count_label if total else ""),
            description="Notes remembered across sessions. Avoid secrets.",
            actions=header_actions,
            notice=header_notice,
        )
    ]
    # Inline add / edit form.
    if editing is not None:
        seeded = memory_by_id.get(editing) if editing else None
        content_field = text_field(
            palette,
            "memory-content",
            content_seed,
            hint="A short, self-contained note.",
            multiline=True,
            min_lines=3,
            max_lines=6,
            on_change=lambda e: set_content_seed(getattr(e.control, "value", "") or ""),
        )
        tags_field = text_field(
            palette,
            "memory-tags",
            tags_seed,
            hint="testing, workflow",
            on_change=lambda e: set_tags_seed(getattr(e.control, "value", "") or ""),
        )
        field_map.update(content=content_field, tags=tags_field)
        title = "Edit memory" if seeded is not None else "New memory"

        if seeded is None:
            scope_controls: list[ft.Control] = [
                ft.Row(
                    [
                        pill_tabs(
                            palette,
                            scope_val,
                            list(_SCOPE_OPTIONS),
                            choose_scope,
                            data_prefix="memory-scope:",
                            icon_for=lambda key, active: ft.Icon(
                                (
                                    ft.Icons.FOLDER_OUTLINED
                                    if key == contracts.MemoryScope.PROJECT
                                    else ft.Icons.PERSON_OUTLINE
                                ),
                                size=13,
                                color=palette.accent if active else palette.text_tertiary,
                            ),
                        )
                    ]
                )
            ]
            if scope_val == contracts.MemoryScope.PROJECT:
                if projects:
                    scope_controls.append(
                        ft.Row(
                            [
                                pill_tabs(
                                    palette,
                                    project_val,
                                    [(path, format_workspace(path)) for path in projects],
                                    set_project_val,
                                    data_prefix="memory-project:",
                                )
                            ]
                        )
                    )
                else:
                    scope_controls.append(
                        ft.Text(
                            "No known projects. Open a workspace first, then add a project memory.",
                            size=palette.fs(11.5),
                            color=palette.text_tertiary,
                        )
                    )
            scope_section: ft.Control = form_field(
                palette,
                "Scope",
                ft.Column(
                    scope_controls,
                    spacing=8,
                    tight=True,
                    horizontal_alignment=ft.CrossAxisAlignment.START,
                ),
            )
        else:
            scope_text = (
                "User · visible in every project"
                if scope_val == contracts.MemoryScope.USER
                else f"Project · {format_workspace(project_val)}"
            )
            scope_section = ft.Text(
                scope_text,
                size=palette.fs(11.5),
                color=palette.text_secondary,
            )

        form_controls: list[ft.Control] = [
            form_field(palette, "Content", content_field),
            form_field(palette, "Tags", tags_field, hint="comma-separated"),
            ft.Row(
                [
                    ft.Column(
                        [
                            ft.Text(
                                "Type",
                                size=palette.fs(12.5),
                                weight=ft.FontWeight.W_600,
                                color=palette.text_secondary,
                            ),
                            ft.Row(
                                [
                                    pill_tabs(
                                        palette,
                                        kind_val,
                                        list(_KIND_OPTIONS),
                                        set_kind_val,
                                        data_prefix="memory-kind:",
                                        icon_for=lambda key, active: ft.Icon(
                                            _KIND_ICONS.get(
                                                key, ft.Icons.BOOKMARK_OUTLINE
                                            ),
                                            size=13,
                                            color=(
                                                palette.accent
                                                if active
                                                else palette.text_tertiary
                                            ),
                                        ),
                                    )
                                ]
                            ),
                        ],
                        spacing=4,
                        tight=True,
                    ),
                    ft.Container(expand=True),
                    ft.Container(
                        content=compact_toggle(
                            palette,
                            "Pin to top",
                            pinned_val,
                            set_pinned_val,
                        ),
                        padding=ft.Padding.only(bottom=2),
                    ),
                ],
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.END,
            ),
            scope_section,
            ft.Divider(height=1, thickness=1, color=palette.border),
            ft.Row(
                [
                    ft.Container(
                        content=(
                            status_line(palette, status_text, error=status_error)
                            if status_text
                            else None
                        ),
                        expand=True,
                    ),
                    action_button(
                        palette,
                        "Cancel",
                        on_click=cancel_edit,
                    ),
                    action_button(
                        palette,
                        "Save",
                        primary=True,
                        disabled=on_save is None,
                        on_click=handle_save,
                    ),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ]
        form_card = card_shell(
            palette,
            header=ft.Text(
                title,
                size=palette.fs(14.5),
                weight=ft.FontWeight.W_600,
                color=palette.text,
                font_family=DISPLAY_FONT,
                font_family_fallback=DISPLAY_FONT_FALLBACK,
                style=ft.TextStyle(letter_spacing=-0.2),
            ),
            body=form_controls,
            spacing=16,
        )
        form_card.key = f"memory-form-{form_nonce}"
        body.append(form_card)

    # Filter and order for display.
    cleaned_query = query.strip().casefold()
    visible: list[Any] = []
    for item in memories:
        scope = _scope_of(item)
        if scope_filter != "all" and scope != scope_filter:
            continue
        if kind_filter != "all" and str(item.kind) != kind_filter:
            continue
        if cleaned_query and not _matches(item, cleaned_query):
            continue
        visible.append(item)
    sort_key = "created_at" if sort_by == "created" else "updated_at"
    visible.sort(
        key=lambda item: (_timestamp(item, sort_key), str(item.id)),
        reverse=True,
    )

    if not memories:
        body.append(
            empty_state(
                palette,
                icon=ft.Icons.PSYCHOLOGY_ALT_OUTLINED,
                title="No memories yet",
                description="Add one, or let the assistant save facts as you work.",
            )
        )
    elif not visible:
        body.append(
            collection_card(
                palette,
                header=toolbar,
                rows=[
                    ft.Container(
                        alignment=ft.Alignment.CENTER,
                        padding=ft.Padding.symmetric(vertical=28),
                        content=ft.Column(
                            [
                                ft.Text(
                                    "No matching memories",
                                    size=palette.fs(13),
                                    weight=ft.FontWeight.W_600,
                                    color=palette.text,
                                ),
                                ft.Text(
                                    "Try another search or clear the filters.",
                                    size=palette.fs(11.5),
                                    color=palette.text_secondary,
                                ),
                            ],
                            spacing=3,
                            tight=True,
                            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                    )
                ],
            )
        )
    else:
        list_rows: list[ft.Control] = []
        for index, item in enumerate(visible):
            if index:
                list_rows.append(list_divider(palette, indent=52))
            memory_id = str(item.id)
            content = str(item.content)
            kind = str(item.kind or contracts.MemoryKind.FACT)
            scope = _scope_of(item)
            project = _project_of(item)
            is_pinned = bool(item.pinned)
            tags = _tags_of(item)

            meta_controls: list[ft.Control] = []
            if scope == contracts.MemoryScope.PROJECT:
                full_project = format_workspace(project)
                meta_controls.append(
                    _meta_item(
                        ft.Icons.FOLDER_OUTLINED,
                        _project_display(project),
                        palette,
                        tooltip=(
                            f"Project memory · {full_project}"
                            if project
                            else "Project memory"
                        ),
                    )
                )
            else:
                meta_controls.append(
                    _meta_item(
                        ft.Icons.PERSON_OUTLINE,
                        "User",
                        palette,
                        tooltip="User memory · visible in every project",
                    )
                )
            meta_controls.append(
                subtle_tag(palette, _KIND_LABELS.get(kind, kind.title()))
            )
            for entry in tags:
                meta_controls.append(
                    ft.Text(
                        f"#{entry}",
                        size=palette.fs(11),
                        color=palette.text_tertiary,
                    )
                )

            created_label, updated_tooltip = format_memory_times(
                item.created_at,
                item.updated_at,
            )
            updated_exact = format_local_datetime(item.updated_at)
            updated_display = f"Updated {updated_exact}" if updated_exact else ""
            footnote_tooltip = "\n".join(
                part for part in (updated_tooltip, created_label) if part
            )
            footnote_parts = [part for part in (updated_display, _source_label(item)) if part]

            if confirm_delete == memory_id:
                action_controls: list[ft.Control] = [
                    ft.Text(
                        "Delete this memory?",
                        size=palette.fs(11),
                        color=palette.text_secondary,
                    ),
                    action_button(
                        palette,
                        "Cancel",
                        on_click=lambda _e: set_confirm_delete(""),
                    ),
                    action_button(
                        palette,
                        "Delete",
                        primary=True,
                        disabled=on_delete is None,
                        on_click=lambda _e, mid=memory_id: handle_delete(mid),
                    ),
                ]
            else:
                action_controls = [
                    _icon_action(
                        palette,
                        icon=(
                            ft.Icons.PUSH_PIN_ROUNDED
                            if is_pinned
                            else ft.Icons.PUSH_PIN_OUTLINED
                        ),
                        tooltip="Unpin" if is_pinned else "Pin",
                        on_click=lambda _e, m=item: handle_pin(m),
                        disabled=on_save is None,
                        color=palette.accent if is_pinned else None,
                    ),
                    _icon_action(
                        palette,
                        icon=ft.Icons.EDIT_OUTLINED,
                        tooltip="Edit",
                        on_click=lambda _e, m=item: open_edit(m),
                        disabled=on_save is None,
                    ),
                    _icon_action(
                        palette,
                        icon=ft.Icons.DELETE_OUTLINE,
                        tooltip="Delete",
                        on_click=lambda _e, mid=memory_id: set_confirm_delete(mid),
                        disabled=on_delete is None,
                    ),
                ]

            content_lines: list[ft.Control] = [
                ft.Text(
                    content,
                    size=palette.fs(13.5),
                    weight=(ft.FontWeight.W_600 if is_pinned else ft.FontWeight.W_500),
                    color=palette.text,
                    selectable=True,
                    max_lines=2,
                    overflow=ft.TextOverflow.ELLIPSIS,
                    style=ft.TextStyle(height=1.4, letter_spacing=-0.1),
                ),
                ft.Row(
                    meta_controls,
                    spacing=8,
                    run_spacing=4,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                ft.Container(
                    content=ft.Text(
                        " · ".join(footnote_parts),
                        size=palette.fs(11),
                        color=palette.text_tertiary,
                        max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    ),
                    tooltip=footnote_tooltip or None,
                ),
            ]
            list_rows.append(
                ft.Container(
                    data=f"memory-card-{memory_id}",
                    content=ft.Row(
                        [
                            leading_icon(
                                palette,
                                _KIND_ICONS.get(kind, ft.Icons.BOOKMARK_OUTLINE),
                            ),
                            ft.Column(
                                content_lines,
                                spacing=5,
                                tight=True,
                                expand=True,
                            ),
                            ft.Row(
                                action_controls,
                                spacing=2,
                                tight=True,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    ),
                    bgcolor=(
                        ft.Colors.with_opacity(0.04, palette.accent) if is_pinned else None
                    ),
                    padding=ft.Padding.symmetric(horizontal=16, vertical=15),
                )
            )

        body.append(collection_card(palette, header=toolbar, rows=list_rows))

    return ft.Column(
        body,
        spacing=16,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
