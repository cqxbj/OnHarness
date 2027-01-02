"""Settings mutations and lazy domain-scoped engine projections."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from on_core import contracts

from ..config import DesktopConfig, save_desktop_config
from ..formatting import format_workspace
from ..state.ui_state import MemoryRow, Page, ProjectItem
from .runtime import ControllerRuntime
from .window import _open_directory

logger = logging.getLogger(__name__)


class SettingsController:
    """Owns desktop/core preferences, settings mutations, and lazy engine projections."""

    def __init__(
        self,
        runtime: ControllerRuntime,
        *,
        apply_theme_properties: Callable[[], None],
        sync_composer: Callable[[], None],
    ) -> None:
        self._rt = runtime
        self._apply_theme_properties = apply_theme_properties
        self._sync_composer = sync_composer
        self._memory_cache_dirty = True
        self._cached_memories: tuple[MemoryRow, ...] = ()
        self._cached_memory_projects: tuple[str, ...] = ()
        self._settings_loaded = False

    def on_engine_change(self, domain: str) -> None:
        if domain == contracts.SettingsDomain.MEMORIES:
            self.invalidate_memory_cache()

    def invalidate_memory_cache(self) -> None:
        self._memory_cache_dirty = True

    def memories_snapshot(
        self,
        active_ws_key: str,
        projects: Sequence[ProjectItem],
    ) -> tuple[tuple[MemoryRow, ...], tuple[str, ...]]:
        """Project memories when needed; reuse cache during hot chat refreshes."""
        if self._memory_cache_dirty or self._rt.stores.shell.page == Page.SETTINGS:
            memories = self._memory_rows()
            memory_projects = tuple(
                dict.fromkeys(
                    path
                    for path in (
                        active_ws_key,
                        *(project.raw_path for project in projects),
                        *(row.project for row in memories),
                    )
                    if path
                )
            )
            self._cached_memories = memories
            self._cached_memory_projects = memory_projects
            self._memory_cache_dirty = False
        return self._cached_memories, self._cached_memory_projects

    def _memory_workspaces(self) -> tuple[str, ...]:
        """Known project roots scanned for ``<workspace>/.on-harness/memories``."""
        seen: dict[str, None] = {}
        for project in self._rt.engine.projects():
            if project.path:
                seen[project.path] = None
        for item in self._rt.registry.entries.values():
            ws = item.session.snapshot().workspace
            if ws:
                seen[ws] = None
        return tuple(seen)

    def _memory_rows(self) -> tuple[MemoryRow, ...]:
        """Project Engine memories with frontend-owned source session titles."""
        titles: dict[str, str] = {}
        for item in self._rt.registry.entries.values():
            titles[item.session.session_id] = item.title or "New conversation"
        rows: list[MemoryRow] = []
        for entry in self._rt.engine.memories(workspaces=self._memory_workspaces()):
            source_id = entry.source_session_id
            rows.append(
                MemoryRow(
                    id=entry.id,
                    content=entry.content,
                    scope=entry.scope,
                    project=entry.project,
                    kind=entry.kind,
                    tags=entry.tags,
                    pinned=entry.pinned,
                    source=entry.source,
                    source_session_id=source_id,
                    created_at=entry.created_at,
                    updated_at=entry.updated_at,
                    source_session_title=titles.get(source_id, "") if source_id else "",
                )
            )
        return tuple(rows)

    def sync_essential(self) -> None:
        """Fast sync for chat-visible settings fields (connections + sandbox)."""
        if self._rt.engine.status().state == contracts.EngineState.TERMINATED:
            return
        self._rt.stores.settings.update(
            connections=self._rt.engine.connections(),
            sandbox=self._rt.engine.status().sandbox,
        )

    def sync_all(self, *, force_memories: bool = False) -> None:
        """Full projection for Settings view (connections, skills, memories, MCP, permissions)."""
        if self._rt.engine.status().state == contracts.EngineState.TERMINATED:
            return
        if force_memories:
            self.invalidate_memory_cache()
        workspace = self._rt.active_workspace()
        active_ws_key = str(workspace) if workspace is not None else ""
        perms = self._rt.engine.permissions()
        perms = replace(perms, path=format_workspace(perms.path))
        memories, memory_projects = self.memories_snapshot(
            active_ws_key,
            self._rt.stores.workspace.projects,
        )
        self._rt.stores.settings.update(
            connections=self._rt.engine.connections(),
            skills=self._rt.engine.skills(workspace),
            memories=memories,
            memory_projects=memory_projects,
            user_skills_path=format_workspace(self._rt.engine.skills_dir),
            config_dir=format_workspace(self._rt.engine.config_dir),
            capabilities=self._rt.engine.settings_capabilities(),
            mcp_servers=self._rt.engine.mcp_servers(),
            mcp_config_path=format_workspace(self._rt.engine.mcp_config_path),
            permissions=perms,
            sandbox=self._rt.engine.status().sandbox,
        )
        self._settings_loaded = True

    def sync_for_current_page(self) -> None:
        """Lazily refresh full settings only when Settings is visible or never loaded."""
        if self._rt.stores.shell.page == Page.SETTINGS or not self._settings_loaded:
            self.sync_all()
        else:
            self.sync_essential()

    def save_appearance(self, desktop: DesktopConfig) -> None:
        self.save_chat_options(desktop)
        self._apply_theme_properties()

    def save_chat_options(self, desktop: DesktopConfig) -> None:
        if self._rt.persist:
            save_desktop_config(self._rt.desktop_path, desktop)
        self._rt.stores.theme.set_desktop(desktop)

    def save_window_size(self, width: int, height: int) -> None:
        """Persist resized window dimensions without triggering unnecessary theme renders."""
        current = self._rt.desktop_config
        if current.window_width == width and current.window_height == height:
            return
        updated = replace(current, window_width=width, window_height=height)
        if self._rt.persist:
            try:
                save_desktop_config(self._rt.desktop_path, updated)
            except Exception as exc:  # noqa: BLE001 - best-effort window persistence
                logger.warning("Could not persist window size: %s", exc)
        # Update stored desktop config quietly (UI layout reads use_page_size).
        object.__setattr__(self._rt.stores.theme, "desktop", updated)

    def save_sidebar_open(self, sidebar_open: bool) -> None:
        current = self._rt.desktop_config
        if current.sidebar_open == sidebar_open:
            return
        updated = replace(current, sidebar_open=sidebar_open)
        if self._rt.persist:
            try:
                save_desktop_config(self._rt.desktop_path, updated)
            except Exception as exc:  # noqa: BLE001 - best-effort layout persistence
                logger.warning("Could not persist sidebar state: %s", exc)
        object.__setattr__(self._rt.stores.theme, "desktop", updated)

    def _update_core(self, **changes: object) -> None:
        """Persist selected core config fields; Engine pushes them to live sessions."""
        self._rt.engine.update_runtime_config(**changes)  # type: ignore[arg-type]
        self._rt.stores.theme.update(core=self._rt.engine.config)

    def save_context(self, changes: Mapping[str, object]) -> None:
        self._update_core(compact_at_percent=changes["compact_at_percent"])
        self._sync_composer()

    def _run_settings_action(
        self,
        action: Callable[[], object],
        *,
        success: str,
        closed_message: str = "Settings are not available",
        failure_prefix: str = "",
        returns_warnings: bool = False,
        refresh_composer: bool = False,
    ) -> tuple[str, bool]:
        """Run one synchronous Engine settings mutation and refresh settings slice."""
        if self._rt.closing:
            return (closed_message, True)
        try:
            result = action()
        except Exception as exc:  # noqa: BLE001 - surface validation/save errors
            msg = f"{failure_prefix}: {exc}" if failure_prefix else str(exc)
            return (msg, True)
        self.sync_all()
        if refresh_composer:
            self._sync_composer()
        if returns_warnings and isinstance(result, tuple) and result:
            return ("; ".join(str(item) for item in result), True)
        return (success, False)

    def save_memory(
        self,
        memory: contracts.MemoryInput | contracts.MemoryUpdateInput | Mapping[str, object],
        memory_id: str | None = None,
    ) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self._rt.engine.save_memory(
                memory,
                memory_id=memory_id,
                workspaces=self._memory_workspaces(),
            ),
            success="Memory saved",
            failure_prefix="Save failed",
        )

    def delete_memory(self, memory_id: str) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self._rt.engine.delete_memory(
                memory_id,
                workspaces=self._memory_workspaces(),
            ),
            success="Memory deleted",
            failure_prefix="Delete failed",
        )

    def refresh_memories(self) -> tuple[str, bool]:
        self.invalidate_memory_cache()
        return self._run_settings_action(
            lambda: self._rt.engine.reload_memories(workspaces=self._memory_workspaces()),
            success="Memories refreshed",
            failure_prefix="Refresh failed",
            returns_warnings=True,
        )

    def save_connection(
        self,
        connection: contracts.ConnectionInput | Mapping[str, object],
        existing_name: str | None = None,
        set_default: bool = False,
    ) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self._rt.engine.save_connection(
                connection,
                existing_name=existing_name,
                set_default=set_default,
            ),
            success="Connection saved",
            failure_prefix="Save failed",
            refresh_composer=True,
        )

    async def list_connection_models(
        self,
        connection_name: str,
        force: bool = False,
    ) -> tuple[contracts.ModelOptionOutput, ...]:
        return await self._rt.engine.list_models(connection_name, force=force)

    def delete_connection(self, connection_name: str) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self._rt.engine.delete_connection(connection_name),
            success="Connection deleted",
            failure_prefix="Delete failed",
            refresh_composer=True,
        )

    def set_default_connection(self, connection_name: str) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self._rt.engine.set_default_connection(connection_name),
            success="Default connection updated",
            failure_prefix="Update failed",
            refresh_composer=True,
        )

    def _open_folder(self, folder: Path, *, ignore_errors: bool = False) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            _open_directory(folder)
        except Exception:  # noqa: BLE001 - best-effort OS launcher
            if not ignore_errors:
                raise

    def open_config_folder(self) -> None:
        if not self._rt.engine.config_dir:
            return
        self._open_folder(Path(self._rt.engine.config_dir))

    def open_skills_folder(self) -> None:
        if not self._rt.engine.skills_dir:
            return
        self._open_folder(Path(self._rt.engine.skills_dir))

    def refresh_skills(self) -> tuple[str, bool]:
        workspace = self._rt.active_workspace()
        return self._run_settings_action(
            lambda: self._rt.engine.reload_skills(workspace),
            success="Skills refreshed",
            closed_message="Skills are not available",
            failure_prefix="Refresh failed",
            returns_warnings=True,
        )

    async def run_mcp_action(
        self,
        action: Callable[[], Awaitable[tuple[str, ...]]],
        success_text: str,
    ) -> tuple[str, bool]:
        if self._rt.closing:
            return ("MCP is not available", True)
        try:
            warnings = await action()
        except Exception as exc:  # noqa: BLE001 - surface config/save errors
            if self._rt.closing:
                return ("MCP is not available", True)
            return (f"Could not update MCP servers: {exc}", True)
        if self._rt.closing:
            return ("MCP is not available", True)
        self.sync_all()
        if warnings:
            return ("; ".join(warnings), True)
        return (success_text, False)

    async def save_mcp_server(
        self,
        server: contracts.McpServerInput | Mapping[str, object],
        existing_name: str | None = None,
    ) -> tuple[str, bool]:
        return await self.run_mcp_action(
            lambda: self._rt.engine.save_mcp_server(server, existing_name=existing_name),
            "MCP server saved and connected",
        )

    async def set_mcp_server_enabled(self, server_name: str, enabled: bool) -> tuple[str, bool]:
        return await self.run_mcp_action(
            lambda: self._rt.engine.set_mcp_server_enabled(server_name, enabled),
            "MCP server updated",
        )

    async def delete_mcp_server(self, server_name: str) -> tuple[str, bool]:
        return await self.run_mcp_action(
            lambda: self._rt.engine.delete_mcp_server(server_name),
            "MCP server deleted",
        )

    async def reload_mcp(self) -> tuple[str, bool]:
        return await self.run_mcp_action(self._rt.engine.reload_mcp, "MCP servers reloaded")

    def save_permissions(
        self,
        shell_rules: contracts.ShellRules | Mapping[str, Sequence[str]],
    ) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self._rt.engine.save_permissions(shell_rules),
            success="Permissions saved",
            closed_message="Permissions are not available",
        )

    def reset_permissions(self) -> tuple[str, bool]:
        return self._run_settings_action(
            self._rt.engine.reset_permissions,
            success="Defaults restored",
            closed_message="Permissions are not available",
        )

    def reload_permissions(self) -> tuple[str, bool]:
        return self._run_settings_action(
            self._rt.engine.reload_permissions,
            success="Permissions reloaded",
            closed_message="Permissions are not available",
            returns_warnings=True,
        )

    def preview_shell_permission(
        self,
        shell_command: str,
        shell_rules: Mapping[str, Sequence[str]] | None = None,
    ) -> contracts.ShellPermissionPreviewOutput:
        return self._rt.engine.preview_shell_permission(shell_command, shell_rules=shell_rules)

    def validate_shell_permission_rule(
        self, action: str, pattern: str
    ) -> contracts.RuleValidationOutput:
        return self._rt.engine.validate_shell_permission_rule(action, pattern)

    async def install_sandbox(
        self,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[str, bool]:
        """Download and install Windows MXC (wxc-exec.exe) and refresh status."""
        if self._rt.closing:
            return ("Window is closing", True)
        settings = self._rt.stores.settings
        if settings.sandbox_installing:
            return (settings.sandbox_install_message or "Downloading MXC…", False)
        settings.update(
            sandbox_installing=True,
            sandbox_install_message="Downloading MXC…",
        )
        loop = asyncio.get_running_loop()
        last_pct = -1

        def _update_progress(text: str) -> None:
            if self._rt.closing:
                return
            settings.update(sandbox_install_message=text)
            if on_progress is not None:
                on_progress(text)

        def _report(done: int, total: int) -> None:
            nonlocal last_pct
            if self._rt.closing or total <= 0:
                return
            pct = max(0, min(100, int(done * 100 / total)))
            if pct >= last_pct + 5 or done >= total:
                last_pct = pct
                try:
                    loop.call_soon_threadsafe(_update_progress, f"Downloading MXC… {pct}%")
                except RuntimeError:
                    pass

        try:
            status = await self._rt.engine.install_shell_sandbox(on_progress=_report)
            if self._rt.closing:
                return ("Window is closing", True)
            if status.enabled:
                settings.update(sandbox_install_message="", sandbox=status)
                return ("MXC installed and ready", False)
            msg = status.reason or "Installed, but MXC is unavailable on this host"
            settings.update(sandbox_install_message=msg, sandbox=status)
            return (msg, True)
        except Exception as exc:  # noqa: BLE001 - surface network/disk error inline
            if self._rt.closing:
                return ("Window is closing", True)
            msg = f"MXC download failed: {exc}"
            settings.update(sandbox_install_message=msg)
            return (msg, True)
        finally:
            settings.update(sandbox_installing=False)
            if not self._rt.closing:
                self.sync_essential()
                self._sync_composer()
