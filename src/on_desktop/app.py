"""Declarative root View: subscribes to the desktop store and composes views.

``App`` contains no business logic. Flet automatically subscribes this
component to the observable ``DesktopController`` passed as an argument; user
events are forwarded to controller methods. Only ephemeral view state
(expanded panels, input seeds) lives locally.
"""

from __future__ import annotations

import sys

import flet as ft

from .config import TOOL_RESULT_PREVIEW_CHARS
from .controller import DesktopController
from .state.ui_state import Page, SettingsPanel
from .ui.chat.composer import _MemoComposerView
from .ui.chat.transcript_view import TranscriptView
from .ui.settings import SettingsView
from .ui.shell.sidebar import SidebarView
from .ui.shell.topbar import TopBarView
from .ui.theme import (
    content_width_for,
    input_max_lines_for,
    normalize_font_size,
    resolve_palette,
)


def _sandbox_notice_bar(
    palette,
    *,
    sandbox,
    installing: bool,
    message: str,
    on_retry,
) -> ft.Container:
    """Compact status bar shown while the OS shell sandbox is unavailable."""
    installable = bool(getattr(sandbox, "installable", False))
    reason = str(getattr(sandbox, "reason", "") or "Shell sandbox unavailable")
    accent = palette.accent if installing else palette.yellow
    bg = ft.Colors.with_opacity(0.10, accent)

    if installing:
        leading: ft.Control = ft.ProgressRing(width=13, height=13, stroke_width=2, color=accent)
        text = f"{message or 'Downloading MXC…'} · Plan mode only until ready"
    else:
        leading = ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED, size=15, color=accent)
        detail = (message or reason) if installable else reason
        text = f"{detail} · Plan mode only"

    controls: list[ft.Control] = [
        leading,
        ft.Text(
            text,
            size=palette.fs(11.5),
            color=palette.text,
            expand=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        ),
    ]
    if installable and not installing:
        controls.append(
            ft.TextButton(
                "Retry",
                style=ft.ButtonStyle(
                    color=palette.accent,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=2),
                    text_style=ft.TextStyle(size=palette.fs(11.5), weight=ft.FontWeight.W_600),
                ),
                on_click=lambda _e: on_retry(),
            )
        )
    return ft.Container(
        bgcolor=bg,
        border=ft.Border.only(bottom=ft.BorderSide(1, ft.Colors.with_opacity(0.25, accent))),
        padding=ft.Padding.symmetric(horizontal=16, vertical=6),
        content=ft.Row(
            controls,
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )


@ft.component
def App(controller: DesktopController):
    state = controller.state
    shell = state.shell
    workspace = state.workspace
    conversation = state.conversation
    composer = state.composer
    settings = state.settings
    transcript = state.transcript
    desktop = state.desktop
    core = state.core
    seed = state.composer_seed
    checklist_expanded, set_checklist_expanded = ft.use_state(False)
    tasks_expanded, set_tasks_expanded = ft.use_state(False)

    def _toggle_checklist() -> None:
        set_tasks_expanded(False)
        set_checklist_expanded(lambda cur: not cur)

    def _toggle_tasks() -> None:
        set_checklist_expanded(False)
        set_tasks_expanded(lambda cur: not cur)

    toggle_checklist_expanded = ft.use_callback(_toggle_checklist, [])
    toggle_tasks_expanded = ft.use_callback(_toggle_tasks, [])

    def _reset_checklist_expanded() -> None:
        set_checklist_expanded(False)

    def _reset_tasks_expanded() -> None:
        set_tasks_expanded(False)

    ft.use_effect(
        _reset_checklist_expanded,
        [conversation.active_session_id, bool(conversation.checklist), shell.page != Page.CHAT],
    )
    ft.use_effect(
        _reset_tasks_expanded,
        [conversation.active_session_id, bool(conversation.tasks), shell.page != Page.CHAT],
    )

    palette = ft.use_memo(
        lambda: resolve_palette(font_size=normalize_font_size(desktop.font_size)),
        [desktop.font_size],
    )
    content_width = ft.use_page_size(
        lambda size: content_width_for(size.width, sidebar_open=shell.sidebar_open)
    )
    input_lines = ft.use_page_size(lambda size: input_max_lines_for(size.height))
    workspaces = ft.use_memo(
        lambda: tuple((project.name, project.path) for project in workspace.projects),
        [workspace.projects],
    )

    def setup() -> None:
        controller.after_bind()

    ft.use_effect(setup, [])

    register_input = ft.use_callback(
        lambda field: setattr(controller, "composer_input", field),
        [controller],
    )

    def _pick_workspace() -> None:
        controller.page.run_task(controller.pick_workspace)

    def _new_chat(workspace: str | None = None) -> None:
        controller.page.run_task(controller.new_chat, workspace)

    def _install_sandbox() -> None:
        controller.page.run_task(controller.install_sandbox)

    def _close_checklist() -> None:
        set_checklist_expanded(False)

    def _close_tasks() -> None:
        set_tasks_expanded(False)

    pick_workspace = ft.use_callback(_pick_workspace, [controller])
    new_chat = ft.use_callback(_new_chat, [controller])
    new_chat_none = ft.use_callback(lambda: new_chat(None), [new_chat])
    install_sandbox = ft.use_callback(_install_sandbox, [controller])
    close_checklist = ft.use_callback(_close_checklist, [])
    close_tasks = ft.use_callback(_close_tasks, [])
    open_sandbox_settings = ft.use_callback(
        lambda: controller.open_settings(panel=SettingsPanel.PERMISSIONS),
        [controller],
    )
    page = shell.page
    if page == Page.SETTINGS:
        content = SettingsView(
            palette,
            content_width=content_width,
            initial_panel=shell.settings_panel,
            core=core,
            desktop=desktop,
            compact_at_percent_max=controller.engine.compact_at_percent_max,
            context_window_max=controller.engine.context_window_max,
            mcp_transport_choices=controller.engine.mcp_transport_choices,
            on_appearance=controller.save_appearance,
            on_chat_options=controller.save_chat_options,
            on_save_context=controller.save_context,
            connections=settings.connections,
            provider_presets=controller.engine.provider_presets(),
            on_save_connection=controller.save_connection,
            on_delete_connection=controller.delete_connection,
            on_set_default_connection=controller.set_default_connection,
            on_pick_default_model=controller.open_default_model_picker,
            skills=settings.skills,
            user_skills_path=settings.user_skills_path,
            on_open_skills_folder=controller.open_skills_folder,
            on_refresh_skills=controller.refresh_skills,
            config_dir=settings.config_dir,
            on_open_config_folder=controller.open_config_folder,
            memories=settings.memories,
            memory_projects=settings.memory_projects,
            on_save_memory=controller.save_memory,
            on_delete_memory=controller.delete_memory,
            on_refresh_memories=controller.refresh_memories,
            capabilities=settings.capabilities,
            mcp_servers=settings.mcp_servers,
            mcp_config_path=settings.mcp_config_path,
            on_save_mcp_server=controller.save_mcp_server,
            on_set_mcp_server_enabled=controller.set_mcp_server_enabled,
            on_delete_mcp_server=controller.delete_mcp_server,
            on_reload_mcp=controller.reload_mcp,
            permissions=settings.permissions,
            sandbox=settings.sandbox,
            sandbox_installing=settings.sandbox_installing,
            sandbox_install_message=settings.sandbox_install_message,
            on_install_sandbox=install_sandbox,
            on_save_permissions=controller.save_permissions,
            on_reload_permissions=controller.reload_permissions,
            on_preview_shell_permission=controller.preview_shell_permission,
            on_validate_shell_permission_rule=(controller.validate_shell_permission_rule),
        )
        title, subtitle = ("Settings", "")
    else:
        # Remount per conversation: the scroll view's own "user scrolled
        # away" state must not leak into the next session, which always opens
        # pinned to the bottom.
        content = TranscriptView(
            transcript.items,
            palette,
            key=f"transcript-{conversation.active_session_id}",  # pyright: ignore[reportCallIssue]
            content_width=content_width,
            markdown=desktop.markdown,
            preview_chars=TOOL_RESULT_PREVIEW_CHARS,
            workspace_name=conversation.workspace_name,
            has_projects=bool(workspace.projects),
            on_prompt=controller.fill_composer,
            configured=(composer.configured or bool(settings.connections)),
            on_connect=controller.open_settings,
            on_open_project=pick_workspace,
            on_create_project=controller.open_new_project_dialog,
            busy=conversation.busy,
            activity=conversation.activity,
            checklist=conversation.checklist,
            pending_inputs=conversation.pending_inputs,
            checklist_expanded=checklist_expanded,
            on_close_checklist=close_checklist,
            tasks=conversation.tasks,
            tasks_now=conversation.tasks_now,
            tasks_expanded=tasks_expanded,
            on_close_tasks=close_tasks,
            on_open_link=controller.request_open_link,
            show_work=desktop.show_work,
        )
        title, subtitle = conversation.title, conversation.workspace_name

    macos_inset = sys.platform == "darwin" and not shell.window_fullscreen

    is_chat = page == Page.CHAT
    has_project = bool(conversation.workspace_name)
    has_projects = bool(workspace.projects)
    if is_chat:
        back_handler = new_chat_none
        back_tooltip = "Back to new session"
    else:
        back_handler = controller.close_page
        back_tooltip = "Back to conversation"
    # STRETCH on every column in the chain: without it a Column sizes to
    # its widest child and left-aligns, which pins the shared content column
    # to the sidebar edge instead of centering it in the main area.
    # Explicit list[ft.Control]: list is invariant, so an inferred
    # list[Container | Column] would not match the controls parameter.
    sandbox_missing = settings.sandbox is not None and not settings.sandbox.enabled
    main_controls: list[ft.Control] = [
        TopBarView(
            palette,
            content_width=content_width,
            title=title,
            subtitle=subtitle,
            show_back=(not is_chat) or (has_project and not conversation.is_draft),
            on_back=back_handler,
            back_tooltip=back_tooltip,
            is_chat=is_chat,
            sidebar_open=shell.sidebar_open,
            on_toggle_sidebar=controller.toggle_sidebar,
            on_open_settings=(None if page == Page.SETTINGS else controller.open_settings),
            on_new_session=new_chat_none,
            macos_inset=macos_inset,
        ),
        *(
            [
                _sandbox_notice_bar(
                    palette,
                    sandbox=settings.sandbox,
                    installing=settings.sandbox_installing,
                    message=settings.sandbox_install_message,
                    on_retry=install_sandbox,
                )
            ]
            if sandbox_missing
            else []
        ),
        ft.Container(content=content, expand=True),
        # Hidden, not unmounted: the composer draft survives a trip through
        # settings.
        ft.Container(
            content=_MemoComposerView(
                palette,
                content_width=content_width,
                max_input_lines=input_lines,
                activity=conversation.activity,
                usage=conversation.usage,
                busy=conversation.busy,
                configured=composer.configured,
                agent_names=composer.agent_names,
                agent_name=composer.agent_name,
                effort=composer.effort,
                effort_choices=controller.engine.reasoning_effort_choices,
                web_search_enabled=composer.web_search_enabled,
                suggestions_open=composer.suggestions_open,
                seed_nonce=seed[0],
                seed_text=seed[1],
                on_send=controller.submit_current,
                on_stop=controller._cancel_current,
                on_agent=controller.set_agent,
                on_effort=controller.set_reasoning_effort,
                on_web_search=controller.set_web_search,
                on_change=controller.on_composer_change,
                register_input=register_input,
                connection_name=composer.connection_name,
                model_name=composer.model_name,
                context_window=composer.context_window,
                connections=settings.connections,
                on_open_model_picker=controller.open_model_picker,
                workspace_name=conversation.workspace_name,
                workspace_path=conversation.workspace_path,
                workspace_missing=conversation.workspace_missing,
                on_delete_session=controller.delete_active_session,
                workspaces=workspaces,
                is_draft=conversation.is_draft,
                checklist=conversation.checklist,
                checklist_expanded=checklist_expanded,
                on_toggle_checklist=toggle_checklist_expanded,
                tasks=conversation.tasks,
                tasks_expanded=tasks_expanded,
                on_toggle_tasks=toggle_tasks_expanded,
                sandbox=settings.sandbox,
                sandbox_installing=settings.sandbox_installing,
                on_open_sandbox_settings=open_sandbox_settings,
                on_select_workspace=new_chat,
                on_open_workspace=pick_workspace,
                on_create_workspace=controller.open_new_project_dialog,
            ),
            visible=(page == Page.CHAT and (has_project or has_projects)),
        ),
    ]
    root_controls: list[ft.Control] = [
        ft.Container(
            content=SidebarView(
                palette,
                version=controller.engine.version_label,
                settings_selected=page == Page.SETTINGS,
                projects=workspace.projects,
                sessions=workspace.sessions,
                active_workspace_path=conversation.workspace_path,
                on_new_chat=new_chat,
                on_workspace=pick_workspace,
                on_create_project=controller.open_new_project_dialog,
                on_remove_project=controller.request_remove_project,
                on_reveal_project=controller.open_project_folder,
                on_settings=controller.open_settings,
                on_select_session=controller.switch_session,
                on_close_session=controller.request_close_session,
                on_toggle_sidebar=controller.toggle_sidebar,
                macos_inset=macos_inset,
                framed=True,
            ),
            visible=shell.sidebar_open,
        ),
        ft.Container(
            expand=True,
            bgcolor=palette.bg,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            content=ft.Column(
                main_controls,
                expand=True,
                spacing=0,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
        ),
    ]
    return ft.Container(
        bgcolor=palette.sidebar,
        expand=True,
        content=ft.Row(root_controls, expand=True, spacing=0),
    )
