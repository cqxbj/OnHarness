"""Application-level coordinator: public Engine facade.

Query and configuration results are frozen dataclasses from :mod:`on_core.contracts`,
input specs also accept typed dataclasses from :mod:`on_core.contracts` (or plain
mappings), and hook events are frozen dataclasses from :mod:`on_core.events`.
Frontends never import ``on_core._internal``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from enum import Enum
from pathlib import Path

from . import _internal, _projectors, contracts, events
from . import version as _version
from .session import Session

# Internal modules used by this public facade (see on_core/_internal/__init__.py).
_session = _internal.loop
_session_store = _internal.session_store
_mcp = _internal.mcp
_permissions = _internal.permissions
_permissions_store = _internal.permissions_store
_HookDispatcher = _internal.HookDispatcher
_memory = _internal.memory
_projects = _internal.projects
_skills = _internal.skills
_config = _internal.config
_constants = _internal.constants
_persistence = _internal.persistence
_sandbox = _internal.sandbox

__all__ = ["Engine"]

_logger = logging.getLogger(__name__)


class _MutationScope(Enum):
    """Gate controlling whether a settings mutator may run while sessions are busy."""

    LIVE = "live"
    IDLE = "idle"


_SETTINGS_CAPABILITY_SCOPES = (
    ("runtime_config", _MutationScope.LIVE),
    ("connections", _MutationScope.LIVE),
    ("permissions", _MutationScope.LIVE),
    ("skills", _MutationScope.LIVE),
    ("mcp_servers", _MutationScope.IDLE),
    ("memories", _MutationScope.LIVE),
)


class Engine:
    """Single application-level coordinator over ``on_core._internal``.

    Owns configuration, user paths, session creation/persistence, long-term
    memory, and MCP lifecycle. Frontends construct one ``Engine``, await
    :meth:`start` (or use ``async with Engine() as engine:``), and await
    :meth:`shutdown` on exit.

    Lifecycle: ``created -> running -> terminated``. Read-only config/path/static
    queries and :meth:`status` work in any state; mutating and session operations
    require ``running``. ``terminated`` is terminal; create a new ``Engine`` for
    another run.

    Settings mutation contract:
      * runtime config, connections, permissions, skills, and memories are
        live-safe; MCP server mutations require no active conversation
      * :meth:`settings_capabilities` reads the same scope gate enforced on writes
      * pure writes return ``None`` and raise on error; warning-producing calls
        (``start``, ``reload_*``, MCP mutations) return ``tuple[str, ...]``
      * :meth:`subscribe` emits domain change notices (config/connections emit
        via ``ConfigStore``, memories via ``_memory.subscribe_changes``, and
        permissions/skills/MCP emit explicitly after each mutation)
    """

    version_label = _version.DISPLAY_VERSION
    reasoning_effort_choices = _constants.EFFORT_CHOICES
    mcp_transport_choices = _mcp.MCP_TRANSPORT_CHOICES
    compact_at_percent_max = _config.COMPACT_PERCENT_MAX
    context_window_max = _constants.WINDOW_MAX

    def __init__(self, data_dir: Path | str | None = None) -> None:
        """Initialize a persisted engine backed by ``data_dir`` (or default ``.on-harness``)."""
        if data_dir is not None and not isinstance(data_dir, (str, Path)):
            raise TypeError(
                f"data_dir must be str, Path, or None, got {type(data_dir).__name__}"
            )
        paths = (
            _persistence.DataPaths.from_dir(data_dir)
            if data_dir is not None
            else _persistence.DataPaths.default()
        )
        self._init_engine(paths=paths)

    def _init_engine(self, *, paths: _persistence.DataPaths) -> None:
        self._paths = paths
        self._config_store = _config.ConfigStore(paths.config_path)
        self._last_config = self._config_store.config
        self._change_listeners: list[Callable[[contracts.SettingsDomain], None]] = []
        self._unsubscribe_config_store = self._config_store.subscribe(
            self._on_config_store_changed
        )
        self._unsubscribe_memory_changes = _memory.subscribe_changes(
            paths.memories_dir,
            lambda: self._emit_change(contracts.SettingsDomain.MEMORIES),
        )
        self._mcp = _mcp.McpManager(config_path=paths.mcp_path)
        self._hooks = _HookDispatcher()
        self._environment = _session.SessionEnvironment(
            paths=paths,
            config_store=self._config_store,
            hooks=self._hooks,
            mcp_manager=self._mcp,
        )
        self._sessions: dict[str, Session] = {}
        self._state: contracts.EngineState = contracts.EngineState.CREATED
        self._lifecycle_lock = asyncio.Lock()
        self._shutdown_complete = False

    def _on_config_store_changed(
        self,
        updated: _config.CoreInternal,
        _renamed: tuple[str, str] | None,
    ) -> None:
        previous = self._last_config
        self._last_config = updated
        if updated.compact_at_percent != previous.compact_at_percent:
            self._emit_change(contracts.SettingsDomain.CONFIG)
        if (
            updated.connections != previous.connections
            or updated.default_connection != previous.default_connection
        ):
            self._emit_change(contracts.SettingsDomain.CONNECTIONS)

    def subscribe(self, listener: Callable[[contracts.SettingsDomain], None]) -> Callable[[], None]:
        """Subscribe to settings/domain change notices; listener errors are isolated."""
        if not callable(listener):
            raise TypeError("listener must be callable")
        self._change_listeners.append(listener)

        def unsubscribe() -> None:
            try:
                self._change_listeners.remove(listener)
            except ValueError:
                pass

        return unsubscribe

    def _emit_change(self, domain: contracts.SettingsDomain) -> None:
        for listener in tuple(self._change_listeners):
            try:
                listener(domain)
            except Exception:  # noqa: BLE001 - isolate subscriber errors
                pass

    def _require_running(self) -> None:
        if self._state == contracts.EngineState.TERMINATED:
            raise RuntimeError("Engine is terminated")
        if self._state != contracts.EngineState.RUNNING:
            raise RuntimeError("Engine is not running; await engine.start() first")

    def _mutation_scope_allows(self, scope: _MutationScope) -> bool:
        """Return whether one mutation scope is currently allowed."""
        if scope is _MutationScope.LIVE:
            return True
        if scope is _MutationScope.IDLE:
            return not any(session.busy for session in list(self._sessions.values()))
        raise ValueError(f"unknown mutation scope: {scope!r}")

    def _ensure_mutation_allowed(self, scope: _MutationScope, action: str) -> None:
        """Enforce lifecycle and busy-session scope; shared by every settings mutator."""
        self._require_running()
        if not self._mutation_scope_allows(scope):
            raise RuntimeError(f"Cannot {action} while a conversation is running")

    def _default_connection_configured(self) -> bool:
        conn = self._config_store.config.default_connection_config
        return bool(conn is not None and conn.api_key.strip() and conn.default_model.strip())

    def status(self) -> contracts.EngineStatusOutput:
        """Return read-only lifecycle, default-model, and sandbox status in any state."""
        return contracts.EngineStatusOutput(
            state=self._state,
            model_configured=self._default_connection_configured(),
            sandbox=_projectors.sandbox_status_view(_sandbox.sandbox_status()),
        )

    async def install_shell_sandbox(
        self,
        *,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> contracts.SandboxStatusOutput:
        """Download and install the Windows MXC shell sandbox binary, then re-probe.

        Only supported on Windows; raises ``RuntimeError`` on other platforms.
        """
        sb = await asyncio.to_thread(_sandbox.install_windows_sandbox, on_progress=on_progress)
        self._emit_change(contracts.SettingsDomain.PERMISSIONS)
        return _projectors.sandbox_status_view(sb)

    def settings_capabilities(self) -> contracts.SettingsCapabilitiesOutput:
        """Return mutation availability flags derived from the live scope gate."""
        self._require_running()
        values = {
            capability_name: self._mutation_scope_allows(scope)
            for capability_name, scope in _SETTINGS_CAPABILITY_SCOPES
        }
        return contracts.SettingsCapabilitiesOutput(
            runtime_config=values["runtime_config"],
            connections=values["connections"],
            permissions=values["permissions"],
            skills=values["skills"],
            mcp_servers=values["mcp_servers"],
            memories=values["memories"],
        )

    # -- lifecycle -------------------------------------------------------

    async def start(self, *, include_sandbox_warning: bool = True) -> tuple[str, ...]:
        """Start shared services (permissions, memory check, MCP). Idempotent while running.

        On startup failure, MCP resources are rolled back and the engine remains
        ``created`` so ``start()`` can be retried. Returns non-fatal warnings.
        """
        async with self._lifecycle_lock:
            if self._state == contracts.EngineState.TERMINATED:
                raise RuntimeError("Engine is terminated")
            if self._state == contracts.EngineState.RUNNING:
                return ()
            perm_warnings = _permissions_store.ensure_and_load_permissions(
                self._paths.permissions_path
            )
            memory_warnings = _memory.load_warnings(self._paths.memories_dir)
            sb = await asyncio.to_thread(_sandbox.sandbox_status)
            sb_warn = _sandbox.sandbox_warning(sb) if include_sandbox_warning else ""
            sandbox_warnings = (sb_warn,) if sb_warn else ()
            if self._state == contracts.EngineState.TERMINATED:
                raise RuntimeError("Engine is terminated")
            try:
                mcp_warnings = await self._mcp.start()
            except BaseException:
                try:
                    await self._mcp.reset()
                except Exception:  # noqa: BLE001 - best-effort startup rollback
                    pass
                raise
            if self._state == contracts.EngineState.TERMINATED:
                try:
                    await self._mcp.close()
                except Exception:  # noqa: BLE001 - best-effort shutdown rollback
                    pass
                raise RuntimeError("Engine is terminated")
            self._state = contracts.EngineState.RUNNING
            return (*sandbox_warnings, *perm_warnings, *memory_warnings, *mcp_warnings)

    async def shutdown(self) -> None:
        """Close all tracked sessions and shared services. Idempotent and terminal."""
        self._state = contracts.EngineState.TERMINATED
        async with self._lifecycle_lock:
            if self._shutdown_complete:
                return
            for session_id, session in list(self._sessions.items()):
                try:
                    await session.close()
                except Exception:  # noqa: BLE001 - best-effort cleanup across sessions
                    pass
                self._sessions.pop(session_id, None)
            self._unsubscribe_config_store()
            self._unsubscribe_memory_changes()
            self._change_listeners.clear()
            try:
                await self._mcp.close()
            finally:
                await _internal.drain_retired_clients()
            self._shutdown_complete = True

    async def __aenter__(self) -> Engine:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.shutdown()

    # -- config & paths --------------------------------------------------

    @property
    def config(self) -> contracts.RuntimeOutput:
        """Return a snapshot of the active core runtime configuration."""
        config = self._config_store.config
        return contracts.RuntimeOutput(
            default_connection=config.default_connection,
            compact_at_percent=config.compact_at_percent,
        )

    @property
    def config_dir(self) -> str:
        """Directory holding ``config.json`` and sibling frontend configs."""
        return str(self._paths.root)

    @property
    def skills_dir(self) -> str:
        """User-level skills directory as a string."""
        return str(self._paths.skills_dir)

    @property
    def mcp_config_path(self) -> str:
        """Path to ``mcp.json`` as a string."""
        return str(self._paths.mcp_path)

    @property
    def permissions_config_path(self) -> str:
        """Path to ``permissions.json`` as a string."""
        return str(self._paths.permissions_path)

    def update_runtime_config(
        self,
        *,
        compact_at_percent: int | None = None,
    ) -> None:
        """Update global runtime compaction threshold, persist, and sync live sessions."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "update runtime configuration")
        self._config_store.update(compact_at_percent=compact_at_percent)

    # -- connections -----------------------------------------------------

    def _require_connection(self, connection_name: str) -> _config.ConnectionInternal:
        self._require_running()
        conn = _config.find_connection(self._config_store.config.connections, connection_name)
        if conn is None:
            raise ValueError(f"unknown connection '{connection_name}'")
        return conn

    def provider_presets(self) -> tuple[contracts.ProviderPresetOutput, ...]:
        """Return built-in LLM provider presets (default ``base_url`` per preset)."""
        return tuple(_projectors.provider_preset_view(p) for p in _config.PROVIDER_PRESETS)

    def connections(self) -> tuple[contracts.ConnectionOutput, ...]:
        """Return saved LLM connections in config order (never exposing API keys)."""
        self._require_running()
        config = self._config_store.config
        default = config.default_connection_config
        default_name = default.name if default is not None else ""
        return tuple(
            _projectors.connection_view(conn, is_default=conn.name == default_name)
            for conn in config.connections
        )

    def set_connection_default_model(
        self,
        connection_name: str,
        model: str,
        *,
        context_window: int | None = None,
    ) -> None:
        """Set one saved connection's default model and optional context window."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "update connection default model")
        self._config_store.set_connection_default_model(
            connection_name,
            model,
            context_window=context_window,
        )

    async def list_models(
        self,
        connection_name: str,
        *,
        force: bool = False,
    ) -> tuple[contracts.ModelOptionOutput, ...]:
        """Fetch available models for one saved connection using its stored key."""
        conn = self._require_connection(connection_name)
        models = await _internal.list_connection_models(conn, force=force)
        return tuple(_projectors.model_option_view(item) for item in models)

    async def get_connection_usage(
        self,
        connection_name: str,
        *,
        force: bool = False,
    ) -> contracts.ConnectionUsageOutput | None:
        """Fetch rolling quota usage for one saved connection when supported."""
        conn = self._require_connection(connection_name)
        usage = await _internal.fetch_connection_usage(conn, force=force)
        return None if usage is None else _projectors.connection_usage_view(usage)

    def save_connection(
        self,
        connection: contracts.ConnectionInput | Mapping[str, object],
        *,
        existing_name: str | None = None,
        set_default: bool = False,
    ) -> None:
        """Add or update a saved connection (see :class:`contracts.ConnectionInput`).

        When ``existing_name`` is set, omitted/``None`` fields and blank ``api_key``
        keep their stored values. Busy sessions switch at the next safe boundary.
        """
        self._ensure_mutation_allowed(_MutationScope.LIVE, "update connections")
        self._config_store.save_connection(
            _projectors.spec_mapping(connection, omit_none=existing_name is not None),
            existing_name=existing_name,
            set_default=set_default,
        )

    def delete_connection(self, connection_name: str) -> None:
        """Delete a saved connection; pinned sessions fall back to the new default."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "delete connections")
        self._config_store.delete_connection(connection_name)

    def set_default_connection(self, connection_name: str) -> None:
        """Mark one saved connection as the default for new conversations."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "change default connection")
        self._config_store.set_default_connection(connection_name)

    # -- sessions & persistence ------------------------------------------

    def _wrap(self, runtime: _session.SessionOrchestrator) -> Session:
        def _detach(closed: Session) -> None:
            if self._sessions.get(closed.session_id) is closed:
                self._sessions.pop(closed.session_id, None)

        session = Session(runtime, _detach=_detach)
        self._sessions[session.session_id] = session
        return session

    def _create_session_orchestrator(
        self,
        state: _session.SessionArchive,
        *,
        ephemeral_connection: _config.ConnectionInternal | None = None,
        model: str | None = None,
        context_window: int | None = None,
    ) -> _session.SessionOrchestrator:
        return _session.SessionOrchestrator(
            self._environment,
            state,
            overrides=_session.SessionOverrides(
                ephemeral_connection=ephemeral_connection,
                model=model,
                context_window=context_window,
            ),
        )

    def create_session(
        self,
        workspace: Path | str,
        *,
        connection: contracts.ConnectionInput | Mapping[str, object] | None = None,
        model: str | None = None,
        context_window: int | None = None,
    ) -> Session:
        """Create a new ``created`` primary :class:`Session` with optional ephemeral overrides."""
        self._require_running()
        ephemeral = (
            _config.validate_connection_spec(_projectors.spec_mapping(connection))
            if connection is not None
            else None
        )
        state = _session.new_session_archive(workspace)
        return self._wrap(
            self._create_session_orchestrator(
                state,
                ephemeral_connection=ephemeral,
                model=model,
                context_window=context_window,
            )
        )

    def restore_sessions(self) -> contracts.RestoreSessionsOutput:
        """Load persisted sessions newest-first; skip corrupt records with warnings.

        Reuses already-tracked live handles. Sessions whose workspace no longer
        exists keep their original path, are clamped to ``plan`` mode, and emit
        a warning.
        """
        self._require_running()
        warnings: list[str] = []
        sessions_dir = self._paths.sessions_dir
        order = _session_store.discover_session_ids(sessions_dir)
        sessions: list[contracts.RestoredSessionOutput] = []

        for session_id in order:
            loaded = _session_store.read_record(sessions_dir, session_id, warnings)
            if loaded is None:
                continue
            workspace, archive, metadata = loaded

            existing = self._sessions.get(session_id)
            if existing is not None:
                sessions.append(_projectors.restored_session_view(existing, metadata))
                continue

            if not workspace.is_dir():
                warnings.append(
                    f"Workspace for saved session {session_id} is "
                    f"missing ({workspace}); opened as read-only archive."
                )

            try:
                state = _session.decode_archive(archive)
                state = replace(state, workspace=Path(workspace).expanduser())
                session = self._wrap(self._create_session_orchestrator(state))
            except Exception as exc:  # noqa: BLE001 - skip one bad archive
                warnings.append(
                    f"Could not restore session {session_id}: {type(exc).__name__}: {exc}"
                )
                continue
            sessions.append(_projectors.restored_session_view(session, metadata))

        return _projectors.restore_result_view(sessions, warnings)

    def projects(self) -> tuple[contracts.ProjectOutput, ...]:
        """Return tracked project directories managed by this ``Engine``."""
        self._require_running()
        return tuple(
            _projectors.project_view(path)
            for path in _projects.load_projects(self._paths.projects_path)
        )

    def add_project(self, path: str | Path) -> contracts.ProjectOutput:
        """Idempotently register a project directory in ``projects.json``."""
        self._require_running()
        key = _persistence.normalize_project_path(path)
        _projects.add_project(self._paths.projects_path, key)
        return _projectors.project_view(key)

    def remove_project(
        self,
        path: str | Path,
        *,
        delete_sessions: bool = False,
    ) -> None:
        """Unregister a project directory from ``projects.json`` without touching project files.

        With ``delete_sessions=True``, refuses if any live session for that
        project is busy, then deletes its persisted session records first.
        """
        self._require_running()
        target = _persistence.normalize_project_path(path)
        if delete_sessions:
            for live in self._sessions.values():
                if not live.busy:
                    continue
                try:
                    live_key = _persistence.normalize_project_path(
                        live._session_orchestrator.snapshot().workspace
                    )
                except ValueError:
                    continue
                if live_key == target:
                    raise RuntimeError(
                        "Stop running conversations in this project before removing it."
                    )
            for session_id in _session_store.session_ids_for_workspace(
                self._paths.sessions_dir, target
            ):
                _session_store.remove(self._paths.sessions_dir, session_id)
        _projects.remove_project(self._paths.projects_path, target)

    def save_session(
        self,
        session: Session | str,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Atomically persist one tracked idle primary session and opaque frontend ``metadata``."""
        self._require_running()
        live = self._require_live_session(session)
        if live.busy:
            raise RuntimeError("Cannot save a session while a turn is running")
        workspace = live._session_orchestrator.snapshot().workspace
        _session_store.save(
            self._paths.sessions_dir,
            live.session_id,
            workspace,
            live._session_orchestrator.export_archive(),
            metadata,
        )
        try:
            _projects.add_project(self._paths.projects_path, workspace)
        except (OSError, ValueError) as exc:
            _logger.warning("Could not register project %s in projects.json: %s", workspace, exc)

    def delete_session(self, session_id: str) -> None:
        """Delete a persisted session record unless its tracked live session is busy."""
        self._require_running()
        live = self._sessions.get(session_id)
        if live is not None and live.busy:
            raise RuntimeError("Cannot delete a session while a turn is running")
        _session_store.remove(self._paths.sessions_dir, session_id)

    def _require_live_session(self, session: Session | str) -> Session:
        """Resolve a Session handle or id to this Engine's tracked live handle."""
        if isinstance(session, Session):
            live = self._sessions.get(session.session_id)
            if live is None or live is not session:
                raise ValueError(f"Unknown session: {session.session_id!r}")
            return live
        live = self._sessions.get(session)
        if live is None:
            raise ValueError(f"Unknown session: {session!r}")
        return live

    # -- permissions -----------------------------------------------------

    def permissions(self) -> contracts.PermissionsOutput:
        """Return configured shell command rules from ``permissions.json`` or memory."""
        self._require_running()
        exists, is_default, shell_rules, defaults, warnings = (
            _permissions_store.read_permissions_shell(self._paths.permissions_path)
        )
        return _projectors.permissions_view(
            path=self.permissions_config_path,
            exists=exists,
            is_default=is_default,
            shell_rules=shell_rules,
            default_shell_rules=defaults,
            warnings=warnings,
        )

    def save_permissions(
        self,
        shell_rules: contracts.ShellRules | Mapping[str, Sequence[str]],
    ) -> None:
        """Validate and save shell command rules (see :class:`contracts.ShellRules`).

        Raises ``ValueError`` without overwriting if rules are invalid or the
        existing ``permissions.json`` cannot be parsed.
        """
        self._ensure_mutation_allowed(_MutationScope.LIVE, "update permissions")
        _permissions_store.save_permissions_shell(
            self._paths.permissions_path,
            _projectors.shell_rules_mapping(shell_rules),
        )
        self._emit_change(contracts.SettingsDomain.PERMISSIONS)

    def reset_permissions(self) -> None:
        """Reset global shell permission rules to built-in defaults."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "reset permissions")
        _permissions_store.reset_permissions_shell(self._paths.permissions_path)
        self._emit_change(contracts.SettingsDomain.PERMISSIONS)

    def reload_permissions(self) -> tuple[str, ...]:
        """Re-read ``permissions.json`` from disk and return non-fatal parse warnings."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "reload permissions")
        warnings = _permissions_store.reload_permissions_file(self._paths.permissions_path)
        self._emit_change(contracts.SettingsDomain.PERMISSIONS)
        return warnings

    def preview_shell_permission(
        self,
        shell_command: str,
        *,
        shell_rules: contracts.ShellRules | Mapping[str, Sequence[str]] | None = None,
    ) -> contracts.ShellPermissionPreviewOutput:
        """Evaluate ``shell_command`` across ``plan`` and ``build`` (ignoring invalid drafts)."""
        self._require_running()
        draft = _projectors.shell_rules_mapping(shell_rules) if shell_rules is not None else None
        raw = _permissions_store.preview_shell_permissions(
            self._paths.permissions_path,
            shell_command,
            shell_rules=draft,
        )
        return _projectors.shell_preview_view(raw)

    def validate_shell_permission_rule(
        self,
        action: str,
        pattern: str,
    ) -> contracts.RuleValidationOutput:
        """Validate one shell ``deny`` / ``confirm`` rule without writing."""
        self._require_running()
        try:
            normalized = _permissions.validate_shell_pattern(action, pattern)
        except ValueError as exc:
            return contracts.RuleValidationOutput(valid=False, pattern="", error=str(exc))
        return contracts.RuleValidationOutput(valid=True, pattern=normalized, error="")

    # -- skills ----------------------------------------------------------

    def skills(
        self,
        workspace: str | Path | None = None,
    ) -> tuple[contracts.SkillOutput, ...]:
        """Return user skills and (when ``workspace`` is given) overriding project skills."""
        self._require_running()
        return tuple(
            _projectors.skill_view(info)
            for info in _skills.entries(workspace, directory=self._paths.skills_dir)
        )

    def reload_skills(
        self,
        workspace: str | Path | None = None,
    ) -> tuple[str, ...]:
        """Re-scan skill files from disk and return skipped-entry warnings."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "reload skills")
        warnings = _skills.reload_skills(workspace, directory=self._paths.skills_dir)
        self._emit_change(contracts.SettingsDomain.SKILLS)
        return warnings

    def save_skill(
        self,
        spec: contracts.SkillInput | Mapping[str, object],
        *,
        workspace: str | Path | None = None,
    ) -> None:
        """Create or update a skill's ``SKILL.md`` (preserving bundled files)."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "change skills")
        _skills.save_skill(
            _projectors.spec_mapping(spec),
            workspace=workspace,
            directory=self._paths.skills_dir,
        )
        self._emit_change(contracts.SettingsDomain.SKILLS)

    def delete_skill(
        self,
        name: str,
        *,
        scope: str = "user",
        workspace: str | Path | None = None,
    ) -> None:
        """Delete one skill directory from the selected scope."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "delete skills")
        _skills.delete_skill(
            name,
            scope=scope,
            workspace=workspace,
            directory=self._paths.skills_dir,
        )
        self._emit_change(contracts.SettingsDomain.SKILLS)

    # -- memories --------------------------------------------------------
    # Note: create/update/delete emit SettingsDomain.MEMORIES automatically via
    # ``_memory.subscribe_changes`` rather than calling ``_emit_change`` here.

    def _memory_workspaces(
        self,
        workspace: str | Path | None = None,
        workspaces: Sequence[str | Path] = (),
    ) -> tuple[str | Path, ...]:
        roots: list[str | Path] = []
        if workspace is not None:
            roots.append(workspace)
        roots.extend(workspaces)
        for live in self._sessions.values():
            roots.append(live.snapshot().workspace)
        return tuple(roots)

    def memories(
        self,
        workspace: str | Path | None = None,
        *,
        workspaces: Sequence[str | Path] = (),
    ) -> tuple[contracts.MemoryOutput, ...]:
        """Return persisted memories, newest update first."""
        self._require_running()
        return tuple(
            _projectors.memory_view(entry)
            for entry in _memory.entries(
                self._paths.memories_dir,
                workspaces=self._memory_workspaces(workspace, workspaces),
            )
        )

    def reload_memories(
        self,
        workspace: str | Path | None = None,
        *,
        workspaces: Sequence[str | Path] = (),
    ) -> tuple[str, ...]:
        """Re-read memory records from disk and return non-fatal load warnings."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "reload memories")
        warnings = _memory.load_warnings(
            self._paths.memories_dir,
            workspaces=self._memory_workspaces(workspace, workspaces),
        )
        self._emit_change(contracts.SettingsDomain.MEMORIES)
        return warnings

    def save_memory(
        self,
        spec: contracts.MemoryInput | contracts.MemoryUpdateInput | Mapping[str, object],
        memory_id: str | None = None,
        *,
        workspace: str | Path | None = None,
        workspaces: Sequence[str | Path] = (),
    ) -> contracts.MemoryOutput:
        """Create (``memory_id=None``) or partially update a manual memory."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "change memories")
        payload = _projectors.spec_mapping(spec, omit_none=memory_id is not None)
        if memory_id is None:
            entry = _memory.create_manual(self._paths.memories_dir, payload)
        else:
            entry = _memory.update_manual(
                self._paths.memories_dir,
                memory_id,
                payload,
                workspaces=self._memory_workspaces(workspace, workspaces),
            )
        return _projectors.memory_view(entry)

    def delete_memory(
        self,
        memory_id: str,
        *,
        workspace: str | Path | None = None,
        workspaces: Sequence[str | Path] = (),
    ) -> None:
        """Delete one long-term memory permanently."""
        self._ensure_mutation_allowed(_MutationScope.LIVE, "delete memories")
        _memory.delete(
            self._paths.memories_dir,
            memory_id,
            workspaces=self._memory_workspaces(workspace, workspaces),
        )

    # -- MCP -------------------------------------------------------------

    async def _run_mcp_mutation(
        self,
        action: str,
        operation: Callable[[], Awaitable[tuple[str, ...]]],
    ) -> tuple[str, ...]:
        self._ensure_mutation_allowed(_MutationScope.IDLE, action)
        warnings = await operation()
        self._emit_change(contracts.SettingsDomain.MCP)
        return warnings

    def mcp_servers(self) -> tuple[contracts.McpServerOutput, ...]:
        """Return configured MCP servers merged with their live runtime status."""
        self._require_running()
        status_by_name = {st.name: st for st in self._mcp.statuses()}
        return tuple(
            _projectors.mcp_server_view(cfg, status_by_name.get(cfg.name))
            for cfg in self._mcp.configs()
        )

    async def save_mcp_server(
        self,
        server: contracts.McpServerInput | Mapping[str, object],
        *,
        existing_name: str | None = None,
    ) -> tuple[str, ...]:
        """Validate, persist, and reload one MCP server while all sessions are idle."""
        payload = _projectors.spec_mapping(server)
        return await self._run_mcp_mutation(
            "change MCP servers",
            lambda: self._mcp.save_server_spec(payload, existing_name=existing_name),
        )

    async def set_mcp_server_enabled(self, server_name: str, enabled: bool) -> tuple[str, ...]:
        """Toggle one MCP server's enabled flag and reload while all sessions are idle."""
        return await self._run_mcp_mutation(
            "change MCP servers",
            lambda: self._mcp.toggle_server(server_name, enabled),
        )

    async def delete_mcp_server(self, server_name: str) -> tuple[str, ...]:
        """Delete one MCP server from ``mcp.json`` and reload while all sessions are idle."""
        return await self._run_mcp_mutation(
            "change MCP servers",
            lambda: self._mcp.delete_server(server_name),
        )

    async def reload_mcp(self) -> tuple[str, ...]:
        """Re-read ``mcp.json`` and reconnect enabled servers while all sessions are idle."""
        return await self._run_mcp_mutation("reload MCP servers", self._mcp.reload)

    # -- hooks -----------------------------------------------------------

    def _require_hook_mutable(self) -> None:
        if self._state == contracts.EngineState.TERMINATED:
            raise RuntimeError("Engine is terminated")

    def hook_events(self) -> tuple[contracts.HookEventOutput, ...]:
        """Return supported app-global hook events and their field names in any state."""
        return tuple(
            _projectors.hook_event_view(spec, event_fields)
            for spec, event_fields in self._hooks.event_specs()
        )

    def add_hook(
        self,
        event: str,
        handler: Callable[[events.HookEvent], object],
        *,
        prepend: bool = False,
    ) -> None:
        """Register a sync or async app-global hook handler (allowed before ``shutdown``).

        Handlers receive frozen event objects from ``on_core.events``. Veto
        events (``pre_tool_use``, ``pre_compact``) stop on the first truthy
        return value; handler errors are isolated into :meth:`hook_errors`.
        """
        self._require_hook_mutable()
        self._hooks.register(event, handler, prepend=prepend)

    def remove_hook(
        self,
        event: str,
        handler: Callable[[events.HookEvent], object] | None = None,
    ) -> None:
        """Remove one hook handler, or all handlers for ``event`` when omitted."""
        self._require_hook_mutable()
        self._hooks.unregister(event, handler)

    def hook_errors(self) -> tuple[str, ...]:
        """Return recorded hook-handler failures (oldest first, bounded by ``HOOK_ERROR_MAX``)."""
        return self._hooks.errors
