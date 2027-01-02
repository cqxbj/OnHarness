"""Declarative root View: binds Flet Contexts and composes isolated @ft.memo panes.

``App`` does not subscribe to any Observable state. Instead, ``AppContexts``
exposes the stable (non-Observable) ``DesktopController`` alongside independent
domain ``ft.Observable`` stores. Each pane subscribes only to the store(s) it
reads via ``ft.use_context``, so 50 ms transcript streaming, 1 s activity ticks,
and autocomplete keystrokes update only their own pane.
"""

from __future__ import annotations

import sys

import flet as ft

from .config import TOOL_RESULT_PREVIEW_CHARS
from .controller import DesktopController
from .state.ui_state import Page, SettingsPanel
from .ui.chat.composer import _MemoComposerView
from .ui.chat.dropdown import AutocompleteOverlay
from .ui.chat.transcript_view import TranscriptView
from .ui.context import (
    AppContexts,
    use_composer,
    use_controller,
    use_conversation,
    use_palette,
    use_settings,
    use_shell,
    use_theme,
    use_transcript,
    use_workspace,
)
from .ui.settings import SettingsView
from .ui.shell.sidebar import SidebarView
from .ui.shell.toast import ToastOverlay
from .ui.shell.topbar import TopBarView
from .ui.theme import content_width_for, input_max_lines_for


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


def _use_content_width() -> int:
    shell = use_shell()
    return ft.use_page_size(
        lambda size: content_width_for(size.width, sidebar_open=shell.sidebar_open)
    )


@ft.memo
@ft.component
def _SidebarPane():
    controller = use_controller()
    shell = use_shell()
    workspace = use_workspace()
    conversation = use_conversation()
    palette = use_palette()
    macos_inset = sys.platform == "darwin" and not shell.window_fullscreen

    pick_workspace = ft.use_callback(
        lambda: controller.run_task(controller.pick_workspace),
        [controller],
    )
    new_chat = ft.use_callback(
        lambda ws=None: controller.run_task(controller.new_chat, ws),
        [controller],
    )
    return ft.Container(
        visible=shell.sidebar_open,
        content=SidebarView(
            palette,
            version=controller.engine.version_label,
            settings_selected=shell.page == Page.SETTINGS,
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
    )


@ft.memo
@ft.component
def _TopBarPane():
    controller = use_controller()
    shell = use_shell()
    conversation = use_conversation()
    palette = use_palette()
    content_width = _use_content_width()

    is_chat = shell.page == Page.CHAT
    has_project = bool(conversation.workspace_name)
    macos_inset = sys.platform == "darwin" and not shell.window_fullscreen
    new_chat_none = ft.use_callback(
        lambda: controller.run_task(controller.new_chat, None),
        [controller],
    )
    if is_chat:
        title, subtitle = conversation.title, conversation.workspace_name
        back_handler = new_chat_none
        back_tooltip = "Back to new session"
    else:
        title, subtitle = ("Settings", "")
        back_handler = controller.close_page
        back_tooltip = "Back to conversation"

    return TopBarView(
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
        on_open_settings=(None if not is_chat else controller.open_settings),
        on_new_session=new_chat_none,
        macos_inset=macos_inset,
    )


@ft.memo
@ft.component
def _SandboxNoticePane():
    controller = use_controller()
    settings = use_settings()
    palette = use_palette()
    sandbox = settings.sandbox
    if sandbox is None or sandbox.enabled:
        return ft.Container(visible=False)
    install_sandbox = ft.use_callback(
        lambda: controller.run_task(controller.install_sandbox),
        [controller],
    )
    return _sandbox_notice_bar(
        palette,
        sandbox=sandbox,
        installing=settings.sandbox_installing,
        message=settings.sandbox_install_message,
        on_retry=install_sandbox,
    )


@ft.memo
@ft.component
def _SettingsPane():
    controller = use_controller()
    shell = use_shell()
    theme = use_theme()
    settings = use_settings()
    palette = use_palette()
    content_width = _use_content_width()

    install_sandbox = ft.use_callback(
        lambda: controller.run_task(controller.install_sandbox),
        [controller],
    )
    provider_presets = ft.use_memo(controller.engine.provider_presets, [controller])
    if shell.page != Page.SETTINGS:
        return ft.Container(visible=False)
    return ft.Container(
        visible=True,
        expand=True,
        content=SettingsView(
            palette,
            content_width=content_width,
            initial_panel=shell.settings_panel,
            core=theme.core,
            desktop=theme.desktop,
            compact_at_percent_max=controller.engine.compact_at_percent_max,
            context_window_max=controller.engine.context_window_max,
            mcp_transport_choices=controller.engine.mcp_transport_choices,
            on_appearance=controller.save_appearance,
            on_chat_options=controller.save_chat_options,
            on_save_context=controller.save_context,
            connections=settings.connections,
            provider_presets=provider_presets,
            on_save_connection=controller.save_connection,
            on_delete_connection=controller.delete_connection,
            on_set_default_connection=controller.set_default_connection,
            on_pick_default_model=controller.open_default_model_picker,
            on_open_connection_dialog=controller.dialogs.open_connection_dialog,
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
            on_validate_shell_permission_rule=controller.validate_shell_permission_rule,
        ),
    )


@ft.memo
@ft.component
def _TranscriptPane():
    controller = use_controller()
    shell = use_shell()
    transcript_store = use_transcript()
    conversation = use_conversation()
    workspace = use_workspace()
    settings = use_settings()
    theme = use_theme()
    palette = use_palette()
    content_width = _use_content_width()

    pick_workspace = ft.use_callback(
        lambda: controller.run_task(controller.pick_workspace),
        [controller],
    )
    # Remount per conversation so scroll-away state never leaks across sessions.
    return ft.Container(
        visible=(shell.page == Page.CHAT),
        expand=True,
        content=TranscriptView(
            transcript_store.transcript.items,
            palette,
            key=f"transcript-{conversation.active_session_id}",  # pyright: ignore[reportCallIssue]
            content_width=content_width,
            markdown=theme.desktop.markdown,
            preview_chars=TOOL_RESULT_PREVIEW_CHARS,
            workspace_name=conversation.workspace_name,
            has_projects=bool(workspace.projects),
            on_prompt=controller.fill_composer,
            configured=(controller.configured or bool(settings.connections)),
            on_connect=controller.open_settings,
            on_open_project=pick_workspace,
            on_create_project=controller.open_new_project_dialog,
            busy=conversation.busy,
            activity=conversation.activity,
            checklist=conversation.checklist,
            pending_inputs=conversation.pending_inputs,
            checklist_expanded=conversation.checklist_expanded,
            on_close_checklist=controller.close_checklist,
            tasks=conversation.tasks,
            tasks_now=conversation.tasks_now,
            tasks_expanded=conversation.tasks_expanded,
            on_close_tasks=controller.close_tasks,
            on_open_link=controller.request_open_link,
            on_open_tool_detail=controller.dialogs.open_tool_detail,
            show_work=theme.desktop.show_work,
        ),
    )


@ft.memo
@ft.component
def _ContentPane():
    # Keep _ContentPane static (zero use_context subscriptions): Flet 1.2's
    # @ft.memo skip path does not rebind child `_parent_component` weakrefs when
    # a parent re-renders, so mounting both panes statically prevents context
    # chains from breaking on sidebar/page/theme updates.
    return ft.Stack(
        [_TranscriptPane(), _SettingsPane()],
        expand=True,
        fit=ft.StackFit.EXPAND,
    )


@ft.memo
@ft.component
def _ComposerPane():
    """Composer region: never subscribes to TranscriptStore or AutocompleteStore."""
    controller = use_controller()
    shell = use_shell()
    workspace = use_workspace()
    conversation = use_conversation()
    composer = use_composer()
    settings = use_settings()
    palette = use_palette()
    content_width = _use_content_width()
    input_lines = ft.use_page_size(lambda size: input_max_lines_for(size.height))

    workspaces = ft.use_memo(
        lambda: tuple((project.name, project.path) for project in workspace.projects),
        [workspace.projects],
    )
    pick_workspace = ft.use_callback(
        lambda: controller.run_task(controller.pick_workspace),
        [controller],
    )
    new_chat = ft.use_callback(
        lambda ws=None: controller.run_task(controller.new_chat, ws),
        [controller],
    )
    open_sandbox_settings = ft.use_callback(
        lambda: controller.open_settings(panel=SettingsPanel.PERMISSIONS),
        [controller],
    )
    has_project = bool(conversation.workspace_name)
    has_projects = bool(workspace.projects)
    # Hidden, not unmounted: the composer draft survives a trip through settings.
    return ft.Container(
        visible=(shell.page == Page.CHAT and (has_project or has_projects)),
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
            seed_nonce=composer.seed_nonce,
            seed_text=composer.seed_text,
            on_send=controller.submit_current,
            on_stop=controller.cancel_current,
            on_agent=controller.set_agent,
            on_effort=controller.set_reasoning_effort,
            on_web_search=controller.set_web_search,
            on_change=controller.on_composer_change,
            register_input=controller.composer.bind_input,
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
            checklist_expanded=conversation.checklist_expanded,
            on_toggle_checklist=controller.toggle_checklist,
            tasks=conversation.tasks,
            tasks_expanded=conversation.tasks_expanded,
            on_toggle_tasks=controller.toggle_tasks,
            sandbox=settings.sandbox,
            sandbox_installing=settings.sandbox_installing,
            on_open_sandbox_settings=open_sandbox_settings,
            on_select_workspace=new_chat,
            on_open_workspace=pick_workspace,
            on_create_workspace=controller.open_new_project_dialog,
        ),
    )


@ft.memo
@ft.component
def _MainSurfaceBg():
    palette = use_palette()
    return ft.Container(expand=True, bgcolor=palette.bg)


@ft.memo
@ft.component
def _MainFrame():
    # Static frame (no context subscriptions) so theme updates never migrate
    # sibling @ft.memo panes or sever their Flet context ancestor chain.
    return ft.Container(
        expand=True,
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        content=ft.Stack(
            [
                _MainSurfaceBg(),
                ft.Column(
                    [
                        _TopBarPane(),
                        _SandboxNoticePane(),
                        _ContentPane(),
                        _ComposerPane(),
                    ],
                    expand=True,
                    spacing=0,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ],
            expand=True,
            fit=ft.StackFit.EXPAND,
        ),
    )


@ft.memo
@ft.component
def _AppShell():
    # Static root shell (page.bgcolor carries palette.sidebar) so no child
    # @ft.memo pane ever loses its AppContexts ancestor on theme changes.
    return ft.Container(
        expand=True,
        content=ft.Stack(
            [
                ft.Row(
                    [_SidebarPane(), _MainFrame()],
                    expand=True,
                    spacing=0,
                ),
                AutocompleteOverlay(),
                ToastOverlay(),
            ],
            expand=True,
        ),
    )


@ft.component
def App(controller: DesktopController):
    ft.on_mounted(controller.after_bind)
    return AppContexts(controller, _AppShell)
