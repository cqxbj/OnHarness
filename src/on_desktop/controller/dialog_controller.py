# pyright: reportAttributeAccessIssue=false
"""Modal dialogs, workspace pickers, approvals, and model pickers."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from on_core import contracts

from ..formatting import (
    format_workspace,
)
from ..state.transcript import (
    add_note,
)
from ..state.ui_state import (
    ActivityPhase,
)
from ..ui.dialogs import (
    DialogSlot,
    build_approval_dialog,
    build_ask_user_dialog,
    build_link_confirm_dialog,
    build_new_project_dialog,
    build_remove_project_dialog,
    build_workspace_confirm_dialog,
)
from ..ui.dialogs.model_picker import build_model_picker_dialog
from .session_registry import SessionEntry
from .window import (
    _open_target,
)

logger = logging.getLogger(__name__)


def _resolve_new_project_dir(parent: str | Path, name: str) -> Path:
    """Validate and resolve a new project folder path without creating it."""
    folder_name = name.strip()
    if not folder_name:
        raise ValueError("Enter a project name.")
    if folder_name in {".", ".."} or "/" in folder_name or "\\" in folder_name:
        raise ValueError("Use a single folder name without path separators.")
    parent_dir = Path(parent).expanduser()
    if not parent_dir.is_dir():
        raise ValueError("Choose an existing parent folder.")
    target = parent_dir / folder_name
    if target.exists():
        raise ValueError(f"'{folder_name}' already exists in this folder.")
    return target


class DialogControllerMixin:
    """Dialogs and modal coordination for page-level interactions."""

    def _notify_active_change(self) -> None:
        """Wake session-bound modal requests waiting for their turn to show."""
        waiters = self._active_waiters
        if not waiters:
            return
        self._active_waiters = []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)

    async def _wait_for_active_session(self, entry: SessionEntry) -> bool:
        """Block until ``entry`` is the active session, or it is closing."""
        loop = asyncio.get_running_loop()
        while not self._closing and not entry.closing:
            if entry.session.session_id == self._active_id:
                return True
            waiter: asyncio.Future[None] = loop.create_future()
            self._active_waiters.append(waiter)
            try:
                await waiter
            finally:
                try:
                    self._active_waiters.remove(waiter)
                except ValueError:
                    pass
        return False

    def _new_dialog_slot(self) -> DialogSlot:
        """Create a tracked modal slot; navigation is blocked while it is open."""

        def changed(opened: bool) -> None:
            self._open_modal_count = max(0, self._open_modal_count + (1 if opened else -1))

        return DialogSlot(self.page, on_state_change=changed)

    def _modal_dialog_open(self) -> bool:
        """Whether any page-level modal dialog is currently visible."""
        if self._open_modal_count > 0:
            return True
        # Tool-detail dialogs are mounted by transcript_view directly; inspect
        # Flet's dialog stack defensively so shortcuts cannot switch sessions
        # behind them.
        dialogs = getattr(self.page, "_dialogs", None)
        controls = getattr(dialogs, "controls", ())
        return any(bool(getattr(control, "open", False)) for control in controls)

    def request_open_link(self, url: str) -> None:
        """Confirm a Markdown link's real target before handing it to the OS."""
        if self._closing:
            return
        target = url.strip()
        if not target:
            return
        slot = self._new_dialog_slot()

        def close_dialog() -> None:
            slot.close()

        def confirm() -> None:
            close_dialog()
            self._open_link(target)

        slot.show(
            build_link_confirm_dialog(
                self._palette(),
                url=target,
                on_cancel=close_dialog,
                on_confirm=confirm,
                on_dismiss=slot.dismissed,
            )
        )

    def _open_link(self, url: str) -> None:
        try:
            _open_target(url)
        except Exception as exc:  # noqa: BLE001 - best-effort OS launcher
            logger.warning("Could not open link %s: %s", url, exc)
            entry = self._entries.get(self._active_id)
            if entry is not None and not entry.closing:
                self._event(entry, add_note, f"Could not open link: {exc}")

    def request_remove_project(self, path: str | Path) -> None:
        """Remove a project from OnHarness (never deletes files on disk).

        Empty projects are removed immediately; projects with saved
        conversations show a confirmation dialog first.
        """
        if self._closing:
            return
        target = self._project_key(path)
        matching = self._entries_for_project(target)
        if any(item.has_live_work() for _, item in matching):
            active = self._active_entry()
            if active is not None:
                self._event(
                    active,
                    add_note,
                    "Stop running conversations or background tasks in this project "
                    "before removing it.",
                )
            return
        committed = [item for _, item in matching if not item.draft and not item.closing]
        if not committed:
            self.page.run_task(self.remove_project, target)
            return

        name = Path(target).name or target
        slot = self._new_dialog_slot()

        def confirm() -> None:
            slot.close()
            self.page.run_task(self.remove_project, target)

        slot.show(
            build_remove_project_dialog(
                self._palette(),
                name=name,
                display_path=format_workspace(target),
                session_count=len(committed),
                on_cancel=lambda: slot.close(),
                on_confirm=confirm,
                on_dismiss=lambda: slot.dismissed(),
            )
        )

    async def _confirm_workspace_access(self, workspace: Path) -> bool:
        """Ask the user to confirm opening ``workspace`` before activating it."""
        async with self._modal_lock:
            if self._closing:
                return False
            loop = asyncio.get_running_loop()
            confirmed: asyncio.Future[bool] = loop.create_future()
            slot = self._new_dialog_slot()

            def finish(allow: bool, *, close: bool) -> None:
                if confirmed.done():
                    return
                if close:
                    slot.close()
                else:
                    slot.dismissed()
                confirmed.set_result(allow)

            try:
                dialog = build_workspace_confirm_dialog(
                    self._palette(),
                    display_path=format_workspace(workspace),
                    on_cancel=lambda: finish(False, close=True),
                    on_confirm=lambda: finish(True, close=True),
                    on_dismiss=lambda: finish(False, close=False),
                )
                slot.show(dialog)
                return await confirmed
            finally:
                slot.close()

    async def pick_workspace(self) -> None:
        if self._closing or self._modal_dialog_open() or self._picker is None:
            return
        active_entry = self._entries.get(self._active_id)
        initial_dir = (
            active_entry.session.snapshot().workspace
            if active_entry is not None
            else str(Path.home())
        )
        try:
            path = await self._picker.get_directory_path(
                dialog_title="Choose a workspace",
                initial_directory=initial_dir,
            )
        except Exception as exc:  # noqa: BLE001 - platform picker failures
            if active_entry is not None:
                self._event(
                    active_entry,
                    add_note,
                    f"Workspace picker failed: {type(exc).__name__}: {exc}",
                )
            return
        if not path:
            return
        workspace = Path(path).expanduser()
        if not workspace.is_dir():
            if active_entry is not None:
                self._event(active_entry, add_note, f"Not a directory: {workspace}")
            return
        if not await self._confirm_workspace_access(workspace):
            return
        await self._activate_workspace(workspace)

    async def create_workspace(self, parent: str | Path, name: str) -> Path:
        """Create a brand-new project directory and open it as the active workspace."""
        target = _resolve_new_project_dir(parent, name)
        target.mkdir(parents=False, exist_ok=False)
        await self._activate_workspace(target)
        return target

    def open_new_project_dialog(self) -> None:
        """Open a modal dialog to create a new project folder and open it."""
        if self._closing:
            return
        active_entry = self._active_entry()
        if active_entry is not None:
            current_ws = Path(active_entry.session.snapshot().workspace).expanduser()
            parent_dir = (
                current_ws.parent
                if current_ws.parent != current_ws and current_ws.parent.is_dir()
                else Path.home()
            )
        else:
            parent_dir = Path.home()
        slot = self._new_dialog_slot()

        async def browse_parent() -> None:
            nonlocal parent_dir
            if self._picker is None:
                return
            try:
                picked = await self._picker.get_directory_path(
                    dialog_title="Choose parent folder",
                    initial_directory=str(parent_dir),
                )
            except Exception as exc:  # noqa: BLE001 - platform picker failures
                set_error(f"Could not open folder picker: {exc}")
                return
            if not picked:
                return
            chosen = Path(picked).expanduser()
            if not chosen.is_dir():
                set_error("Choose an existing parent folder.")
                return
            parent_dir = chosen
            set_location(format_workspace(parent_dir), str(parent_dir))

        def submit(name: str) -> None:
            try:
                target = _resolve_new_project_dir(parent_dir, name)
                target.mkdir(parents=False, exist_ok=False)
            except (ValueError, OSError) as exc:
                set_error(str(exc))
                return
            slot.close()
            self.page.run_task(self._activate_workspace, target)

        dialog, set_location, set_error = build_new_project_dialog(
            self._palette(),
            initial_location=format_workspace(parent_dir),
            initial_tooltip=str(parent_dir),
            can_browse=self._picker is not None,
            on_browse=lambda: self.page.run_task(browse_parent),
            on_submit=submit,
            on_cancel=lambda: slot.close(),
            on_update=self.page.update,
            on_dismiss=lambda: slot.dismissed(),
        )
        slot.show(dialog)

    def open_model_picker(self) -> None:
        """Open the modal model picker dialog for the active conversation."""
        if self._closing or self._active_id not in self._entries:
            return
        connections = self.engine.connections()
        if not connections:
            return
        target_entry = self.active
        snap = self.session.snapshot()
        ctx_window = self.session.context_usage().context_window
        slot = self._new_dialog_slot()

        def open_connections() -> None:
            self.open_settings(panel="connection")

        def apply_selection(
            conn_name: str,
            model_id: str,
            window: int | None,
        ) -> None:
            # Session-only: defaults for new sessions are managed in Settings -> Connections.
            # Apply to the session that opened the picker, never whichever is active later.
            self._set_entry_connection(
                target_entry,
                conn_name,
                model=model_id,
                context_window=window,
            )
            slot.close()

        dialog = build_model_picker_dialog(
            self._palette(),
            page=self.page,
            connections=connections,
            initial_connection=snap.connection_name,
            active_connection=snap.connection_name,
            active_model=snap.model,
            active_context_window=ctx_window,
            context_window_max=self.engine.context_window_max,
            on_list_models=lambda conn, force: self.engine.list_models(conn, force=force),
            on_get_usage=lambda conn, force: self.engine.get_connection_usage(conn, force=force),
            on_open_connections=open_connections,
            on_apply=apply_selection,
            on_close=lambda: slot.close(),
            on_dismiss=lambda: slot.dismissed(),
        )
        slot.show(dialog)

    def open_default_model_picker(self, connection_name: str) -> None:
        """Open the model picker in Settings mode to set one connection's default model/window."""
        if self._closing:
            return
        conn = next(
            (item for item in self.engine.connections() if item.name == connection_name),
            None,
        )
        if conn is None:
            return
        slot = self._new_dialog_slot()

        def apply_default(
            conn_name: str,
            model_id: str,
            window: int | None,
        ) -> None:
            # Defaults-only: updates config.json for future sessions; existing ones stay put.
            try:
                self.engine.set_connection_default_model(
                    conn_name,
                    model_id,
                    context_window=window,
                )
            except (RuntimeError, ValueError) as exc:
                self._note_active_failure("Could not save default model", exc)
            self._refresh()
            slot.close()

        dialog = build_model_picker_dialog(
            self._palette(),
            page=self.page,
            connections=(conn,),
            initial_connection=conn.name,
            active_connection=conn.name,
            active_model=conn.default_model,
            active_context_window=conn.default_context_window,
            context_window_max=self.engine.context_window_max,
            on_list_models=lambda name, force: self.engine.list_models(name, force=force),
            on_apply=apply_default,
            on_close=lambda: slot.close(),
            on_dismiss=lambda: slot.dismissed(),
            title=f"Default model · {conn.name}",
            confirm_label="Set default",
            show_tabs=False,
        )
        slot.show(dialog)

    async def confirm_tool(
        self,
        entry: SessionEntry,
        name: str,
        args: dict[str, object],
    ) -> str:
        """Ask the active session's user to approve a tool call (deny or allow_once).

        A background session's request waits until that session is activated;
        a dialog is never shown over a different session.
        """
        while True:
            if not await self._wait_for_active_session(entry):
                return contracts.ConfirmDecision.DENY
            async with self._modal_lock:
                if self._closing or entry.closing:
                    return contracts.ConfirmDecision.DENY
                if entry.session.session_id != self._active_id:
                    # Active session changed while waiting for the modal lock.
                    continue
                previous_phase = entry.activity_phase
                previous_detail = entry.activity_phase_detail
                self._update_activity(
                    entry,
                    phase=ActivityPhase.AWAITING_CONFIRM,
                    phase_detail=name,
                    waiting=True,
                )
                palette = self._palette()
                loop = asyncio.get_running_loop()
                decision: asyncio.Future[str] = loop.create_future()
                slot = self._new_dialog_slot()

                def dismiss_dialog() -> None:
                    if decision.done():
                        return
                    # Flet already removed the dismissed dialog from the stack.
                    slot.dismissed()
                    decision.set_result(contracts.ConfirmDecision.DENY)

                def resolve(choice: str) -> None:
                    if decision.done():
                        return
                    decision.set_result(choice)
                    slot.close()

                try:
                    view = entry.session.snapshot()
                    dialog = build_approval_dialog(
                        palette,
                        name=name,
                        args=args,
                        workspace=Path(view.workspace),
                        on_decision=resolve,
                        on_dismiss=dismiss_dialog,
                    )
                    slot.show(dialog)
                    return await decision
                finally:
                    # Stop (or a shutdown) cancels this await. Without closing here
                    # the modal dialog would stay on screen and block the window.
                    slot.close()
                    self._update_activity(
                        entry,
                        phase=previous_phase,
                        phase_detail=previous_detail,
                        waiting=False,
                    )

    async def ask_user(
        self,
        entry: SessionEntry,
        request: contracts.AskUserRequest,
    ) -> contracts.AskUserResponse:
        """Show the active session's ask_user modal and wait for its answer."""
        while True:
            if not await self._wait_for_active_session(entry):
                return contracts.AskUserResponse(
                    answer=request.default_if_no_answer,
                    selected_option=None,
                    timed_out=True,
                )
            async with self._modal_lock:
                if self._closing or entry.closing:
                    return contracts.AskUserResponse(
                        answer=request.default_if_no_answer,
                        selected_option=None,
                        timed_out=True,
                    )
                if entry.session.session_id != self._active_id:
                    continue
                previous_phase = entry.activity_phase
                previous_detail = entry.activity_phase_detail
                self._update_activity(
                    entry,
                    phase=ActivityPhase.AWAITING_ANSWER,
                    waiting=True,
                )
                palette = self._palette()
                loop = asyncio.get_running_loop()
                response: asyncio.Future[contracts.AskUserResponse] = loop.create_future()
                slot = self._new_dialog_slot()

                def finish(result: dict[str, object], *, close: bool) -> None:
                    if response.done():
                        return
                    if close:
                        slot.close()
                    else:
                        # Flet already removed the dismissed dialog from the stack.
                        slot.dismissed()
                    selected = result.get("selected_option")
                    response.set_result(
                        contracts.AskUserResponse(
                            answer=str(result.get("answer") or ""),
                            selected_option=str(selected) if isinstance(selected, str) else None,
                            timed_out=result.get("timed_out") is True,
                        )
                    )

                def resolve(result: dict[str, object]) -> None:
                    finish(result, close=True)

                def dismiss_dialog(result: dict[str, object]) -> None:
                    finish(result, close=False)

                try:
                    options = [
                        {"label": option.label, "detail": option.detail}
                        for option in request.options
                    ]
                    dialog = build_ask_user_dialog(
                        palette,
                        question=request.question,
                        options=options,
                        allow_free_text=request.allow_free_text,
                        default_if_no_answer=request.default_if_no_answer,
                        on_answer=resolve,
                        on_dismiss=dismiss_dialog,
                    )
                    slot.show(dialog)
                    return await response
                finally:
                    # Stop (or shutdown/timeout) cancels this await. Without closing
                    # here the modal would stay on screen and block the window.
                    slot.close()
                    self._update_activity(
                        entry,
                        phase=previous_phase,
                        phase_detail=previous_detail,
                        waiting=False,
                    )
