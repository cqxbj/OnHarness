# pyright: reportAttributeAccessIssue=false
"""Settings mutations and engine snapshot projections."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path

from on_core import contracts

from ..config import DesktopConfig, save_desktop_config
from ..state.ui_state import (
    MemoryRow,
    Page,
    ProjectItem,
)
from .window import (
    _open_directory,
)

logger = logging.getLogger(__name__)


class SettingsControllerMixin:
    """Settings mutations and engine snapshot projections."""

    def _on_engine_change(self, domain: str) -> None:
        if domain == contracts.SettingsDomain.MEMORIES:
            self._invalidate_memory_cache()

    def _invalidate_memory_cache(self) -> None:
        self._memory_cache_dirty = True

    def _memories_snapshot(
        self,
        active_ws_key: str,
        projects: Sequence[ProjectItem],
    ) -> tuple[tuple[MemoryRow, ...], tuple[str, ...]]:
        """Project memories when needed; reuse cache during hot chat refreshes."""
        if self._memory_cache_dirty or self._page == Page.SETTINGS:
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
        for project in self.engine.projects():
            if project.path:
                seen[project.path] = None
        for item in self._entries.values():
            ws = item.session.snapshot().workspace
            if ws:
                seen[ws] = None
        return tuple(seen)

    def _memory_rows(self) -> tuple[MemoryRow, ...]:
        """Project Engine memories with frontend-owned source session titles."""
        titles: dict[str, str] = {}
        for item in self._entries.values():
            titles[item.session.session_id] = item.title or "New conversation"
        rows: list[MemoryRow] = []
        for entry in self.engine.memories(workspaces=self._memory_workspaces()):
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

    def save_appearance(self, desktop: DesktopConfig) -> None:
        self.save_chat_options(desktop)
        self._apply_theme_properties()
        self.page.update()

    def save_chat_options(self, desktop: DesktopConfig) -> None:
        self.desktop_config = desktop
        save_desktop_config(self.desktop_path, desktop)
        self.set_preferences(desktop=desktop)

    def _update_core(self, **changes: object) -> None:
        """Persist selected core config fields; Engine pushes them to live sessions."""
        self.engine.update_runtime_config(**changes)  # type: ignore[arg-type]
        self.set_preferences(core=self.engine.config)

    def save_context(self, changes: Mapping[str, object]) -> None:
        self._update_core(
            compact_at_percent=changes["compact_at_percent"],
        )
        self._refresh()

    def _run_settings_action(
        self,
        action: Callable[[], object],
        *,
        success: str,
        closed_message: str = "Settings are not available",
        failure_prefix: str = "",
        returns_warnings: bool = False,
    ) -> tuple[str, bool]:
        """Run one synchronous Engine settings mutation and refresh the UI."""
        if self._closing:
            return (closed_message, True)
        try:
            result = action()
        except Exception as exc:  # noqa: BLE001 - surface validation/save errors
            msg = f"{failure_prefix}: {exc}" if failure_prefix else str(exc)
            return (msg, True)
        self._refresh()
        if returns_warnings and isinstance(result, tuple) and result:
            return ("; ".join(str(item) for item in result), True)
        return (success, False)

    def save_memory(
        self,
        memory: contracts.MemoryInput | contracts.MemoryUpdateInput | Mapping[str, object],
        memory_id: str | None = None,
    ) -> tuple[str, bool]:
        """Create or update one long-term memory; returns a status tuple."""
        return self._run_settings_action(
            lambda: self.engine.save_memory(
                memory,
                memory_id=memory_id,
                workspaces=self._memory_workspaces(),
            ),
            success="Memory saved",
            failure_prefix="Save failed",
        )

    def delete_memory(self, memory_id: str) -> tuple[str, bool]:
        """Delete one long-term memory; returns a status tuple."""
        return self._run_settings_action(
            lambda: self.engine.delete_memory(
                memory_id,
                workspaces=self._memory_workspaces(),
            ),
            success="Memory deleted",
            failure_prefix="Delete failed",
        )

    def refresh_memories(self) -> tuple[str, bool]:
        """Re-read memory records from disk and refresh the UI snapshot."""
        return self._run_settings_action(
            lambda: self.engine.reload_memories(workspaces=self._memory_workspaces()),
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
        """Add or update one saved connection; returns a (message, error) status."""
        return self._run_settings_action(
            lambda: self.engine.save_connection(
                connection,
                existing_name=existing_name,
                set_default=set_default,
            ),
            success="Connection saved",
            failure_prefix="Save failed",
        )

    async def list_connection_models(
        self,
        connection_name: str,
        force: bool = False,
    ) -> tuple[contracts.ModelOptionOutput, ...]:
        """Fetch compatible model options for one saved connection via on_core."""
        return await self.engine.list_models(connection_name, force=force)

    def delete_connection(self, connection_name: str) -> tuple[str, bool]:
        """Delete one saved connection; returns a (message, error) status."""
        return self._run_settings_action(
            lambda: self.engine.delete_connection(connection_name),
            success="Connection deleted",
            failure_prefix="Delete failed",
        )

    def set_default_connection(self, connection_name: str) -> tuple[str, bool]:
        """Mark one saved connection as the default; returns a status tuple."""
        return self._run_settings_action(
            lambda: self.engine.set_default_connection(connection_name),
            success="Default connection updated",
            failure_prefix="Update failed",
        )

    def _open_folder(self, folder: Path, *, ignore_errors: bool = False) -> None:
        # The directory may not exist before first use; create it so opening works.
        folder.mkdir(parents=True, exist_ok=True)
        try:
            _open_directory(folder)
        except Exception:  # noqa: BLE001 - best-effort OS launcher
            if not ignore_errors:
                raise

    def open_config_folder(self) -> None:
        """Open the folder holding config.json and desktop.json."""
        if not self.engine.config_dir:
            return
        self._open_folder(Path(self.engine.config_dir))

    def open_skills_folder(self) -> None:
        """Open the user skills folder."""
        if not self.engine.skills_dir:
            return
        self._open_folder(Path(self.engine.skills_dir))

    def refresh_skills(self) -> tuple[str, bool]:
        """Re-scan skill files from disk and refresh the UI snapshot."""
        active_entry = self._entries.get(self._active_id)
        workspace = (
            Path(active_entry.session.snapshot().workspace) if active_entry is not None else None
        )
        return self._run_settings_action(
            lambda: self.engine.reload_skills(workspace),
            success="Skills refreshed",
            closed_message="Skills are not available",
            failure_prefix="Refresh failed",
            returns_warnings=True,
        )

    async def _run_mcp_action(
        self,
        action: Callable[[], Awaitable[tuple[str, ...]]],
        success_text: str,
    ) -> tuple[str, bool]:
        if self._closing:
            return ("MCP is not available", True)
        try:
            warnings = await action()
        except Exception as exc:  # noqa: BLE001 - surface config/save errors
            if self._closing:
                return ("MCP is not available", True)
            return (f"Could not update MCP servers: {exc}", True)
        if self._closing:
            return ("MCP is not available", True)
        self._refresh()
        if warnings:
            return ("; ".join(warnings), True)
        return (success_text, False)

    async def save_mcp_server(
        self,
        server: contracts.McpServerInput | Mapping[str, object],
        existing_name: str | None = None,
    ) -> tuple[str, bool]:
        return await self._run_mcp_action(
            lambda: self.engine.save_mcp_server(server, existing_name=existing_name),
            "MCP server saved and connected",
        )

    async def set_mcp_server_enabled(self, server_name: str, enabled: bool) -> tuple[str, bool]:
        return await self._run_mcp_action(
            lambda: self.engine.set_mcp_server_enabled(server_name, enabled),
            "MCP server updated",
        )

    async def delete_mcp_server(self, server_name: str) -> tuple[str, bool]:
        return await self._run_mcp_action(
            lambda: self.engine.delete_mcp_server(server_name),
            "MCP server deleted",
        )

    async def reload_mcp(self) -> tuple[str, bool]:
        return await self._run_mcp_action(self.engine.reload_mcp, "MCP servers reloaded")

    def save_permissions(
        self,
        shell_rules: contracts.ShellRules | Mapping[str, Sequence[str]],
    ) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self.engine.save_permissions(shell_rules),
            success="Permissions saved",
            closed_message="Permissions are not available",
        )

    def reset_permissions(self) -> tuple[str, bool]:
        return self._run_settings_action(
            self.engine.reset_permissions,
            success="Defaults restored",
            closed_message="Permissions are not available",
        )

    def reload_permissions(self) -> tuple[str, bool]:
        return self._run_settings_action(
            self.engine.reload_permissions,
            success="Permissions reloaded",
            closed_message="Permissions are not available",
            returns_warnings=True,
        )

    def preview_shell_permission(
        self,
        shell_command: str,
        shell_rules: Mapping[str, Sequence[str]] | None = None,
    ) -> contracts.ShellPermissionPreviewOutput:
        return self.engine.preview_shell_permission(shell_command, shell_rules=shell_rules)

    def validate_shell_permission_rule(
        self, action: str, pattern: str
    ) -> contracts.RuleValidationOutput:
        return self.engine.validate_shell_permission_rule(action, pattern)

    async def install_sandbox(
        self,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[str, bool]:
        """Download and install Windows MXC (wxc-exec.exe) and refresh status."""
        if self._closing:
            return ("Window is closing", True)
        if self._sandbox_installing:
            return (self._sandbox_install_message or "Downloading MXC…", False)
        self._sandbox_installing = True
        self._sandbox_install_message = "Downloading MXC…"
        self.update_settings(
            sandbox_installing=True,
            sandbox_install_message=self._sandbox_install_message,
        )
        loop = asyncio.get_running_loop()
        last_pct = -1

        def _update_progress(text: str) -> None:
            if self._closing:
                return
            self._sandbox_install_message = text
            self.update_settings(sandbox_install_message=text)
            if on_progress is not None:
                on_progress(text)

        def _report(done: int, total: int) -> None:
            nonlocal last_pct
            if self._closing or total <= 0:
                return
            pct = max(0, min(100, int(done * 100 / total)))
            if pct >= last_pct + 5 or done >= total:
                last_pct = pct
                try:
                    loop.call_soon_threadsafe(_update_progress, f"Downloading MXC… {pct}%")
                except RuntimeError:
                    # Event loop may already be closed if window exited mid-download.
                    pass

        try:
            status = await self.engine.install_shell_sandbox(on_progress=_report)
            if self._closing:
                return ("Window is closing", True)
            if status.enabled:
                self._sandbox_install_message = ""
                return ("MXC installed and ready", False)
            msg = status.reason or "Installed, but MXC is unavailable on this host"
            self._sandbox_install_message = msg
            return (msg, True)
        except Exception as exc:  # noqa: BLE001 - surface network/disk error inline
            if self._closing:
                return ("Window is closing", True)
            msg = f"MXC download failed: {exc}"
            self._sandbox_install_message = msg
            return (msg, True)
        finally:
            self._sandbox_installing = False
            if not self._closing:
                self._refresh()
