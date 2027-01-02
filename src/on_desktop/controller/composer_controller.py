"""Composer input, declarative autocomplete state, shortcuts, and turn submission."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import flet as ft
from flet.controls.page import KeyboardEvent

from ..state.transcript import add_note
from ..state.ui_state import Page, Suggestion, SuggestionMode, Suggestions
from .commands import (
    CLEAR_CONVERSATION_COMMAND as _CLEAR_CONVERSATION_COMMAND,
)
from .commands import (
    DELETE_SESSION_COMMAND as _DELETE_SESSION_COMMAND,
)
from .commands import (
    HOST_COMMANDS as _HOST_COMMANDS,
)
from .dialog_controller import DialogController
from .runtime import ControllerRuntime
from .session_controller import SessionController
from .session_registry import SessionEntry
from .workspace_controller import WorkspaceController


class ComposerController:
    """Owns composer input binding, autocomplete state, shortcuts, and submission."""

    def __init__(
        self,
        runtime: ControllerRuntime,
        sessions: SessionController,
        workspace: WorkspaceController,
        dialogs: DialogController,
        *,
        open_settings: Callable[..., None],
        close_page: Callable[[], None],
        toggle_sidebar: Callable[[], None],
    ) -> None:
        self._rt = runtime
        self._sessions = sessions
        self._workspace = workspace
        self._dialogs = dialogs
        self._open_settings = open_settings
        self._close_page = close_page
        self._toggle_sidebar = toggle_sidebar
        self._input_field: ft.TextField | None = None

    @property
    def input_field(self) -> ft.TextField | None:
        return self._input_field

    def bind_input(self, field: ft.TextField | None) -> None:
        """Store the live uncontrolled TextField without notifying any Observable."""
        self._input_field = field

    def _read_composer_text(self) -> str:
        field = self._input_field
        if field is None:
            return ""
        return str(field.value or "").strip()

    def _is_local_command_text(self, text: str) -> bool:
        return text in (_CLEAR_CONVERSATION_COMMAND, _DELETE_SESSION_COMMAND)

    async def handle_local_command(self, entry: SessionEntry, text: str) -> bool:
        """Handle desktop-local slash commands at their queue boundary."""
        if text == _CLEAR_CONVERSATION_COMMAND:
            if not entry.draft:
                await self._sessions.clear_conversation(entry)
            return True
        if text == _DELETE_SESSION_COMMAND:
            if not entry.draft:
                await self._workspace.remove_session_entry(entry.session.session_id, entry)
            return True
        return False

    def _submit_entry_text(
        self,
        entry: SessionEntry,
        text: str,
    ) -> asyncio.Future[str | None]:
        completion = entry.session.submit(text)
        if not self._is_local_command_text(text):
            entry.promote()
        return completion

    def submit_current(self) -> None:
        """Queue the composer text with core; rendering follows core callbacks."""
        entry = self._rt.active_entry()
        if self._rt.closing or entry is None:
            return
        ac = self._rt.stores.autocomplete
        if ac.suggestions is not None and ac.suggestions.items:
            self.pick_suggestion(ac.suggestions.items[ac.highlight].value)
            return
        if entry.closing or not entry.session.status().workspace_available:
            return
        text = self._read_composer_text()
        if not text:
            return
        if not self._rt.configured and not self._is_local_command_text(text):
            self._open_settings()
            return
        self.seed_composer("")
        try:
            self._submit_entry_text(entry, text)
        except Exception as exc:  # noqa: BLE001 - surface submit rejection
            self._sessions.emit_event(entry, add_note, f"{type(exc).__name__}: {exc}")
        self._workspace.sync_workspace()
        self._sessions.sync_active_chat()

    async def send_current(self) -> None:
        """Compatibility helper: enqueue composer text and wait until idle."""
        entry = self._rt.active_entry()
        if self._rt.closing or entry is None:
            return
        ac = self._rt.stores.autocomplete
        if ac.suggestions is not None and ac.suggestions.items:
            self.pick_suggestion(ac.suggestions.items[ac.highlight].value)
            return
        if self._rt.stores.shell.page != Page.CHAT:
            self._close_page()
        if entry.closing or not entry.session.status().workspace_available:
            return
        text = self._read_composer_text()
        if not text:
            return
        if not self._is_local_command_text(text) and not self._rt.configured:
            self._open_settings()
            return
        self.seed_composer("")
        completion = self._submit_entry_text(entry, text)
        self._workspace.sync_workspace()
        self._sessions.sync_active_chat()
        try:
            await completion
        except Exception:  # noqa: BLE001 - turn errors are reported via callbacks
            pass

    def fill_composer(self, prompt: str) -> None:
        if self._rt.stores.shell.page != Page.CHAT:
            self._close_page()
        self.seed_composer(prompt)

    def on_composer_change(self, text: str) -> None:
        """Detect a trailing /command or @file token and update autocomplete state.

        Only ``AutocompleteStore`` (and ``ComposerStore.suggestions_open`` on
        open/close transitions) notifies, keeping ``ComposerInput`` untouched so
        IME composition is never interrupted.
        """
        if self._rt.stores.shell.page != Page.CHAT:
            return
        suggestions = self.compute_suggestions(text)
        self._publish_autocomplete(suggestions, highlight=0, composer_text=text)

    def compute_suggestions(self, text: str) -> Suggestions | None:
        entry = self._rt.active_entry()
        if not text or text[-1].isspace() or entry is None:
            return None
        token = text.rsplit(maxsplit=1)[-1]
        if token.startswith("/") and text.strip() == token:
            host_commands = () if entry.draft else _HOST_COMMANDS
            infos = (*entry.session.commands(), *host_commands)
            *parents, query = token[1:].split("/")
            for parent in parents:
                group = next(
                    (info for info in infos if info.name == parent and not info.executable),
                    None,
                )
                if group is None:
                    return None
                infos = group.children
            needle = query.lower()
            items = [
                Suggestion(
                    f"/{info.path}{'' if info.executable else '/'}  ·  {info.description}",
                    str(info.path),
                    bool(info.executable),
                )
                for info in infos
                if needle in info.name.lower() and (info.executable or info.children)
            ]
            return Suggestions(SuggestionMode.COMMAND, token, tuple(items)) if items else None
        if token.startswith("@"):
            items = tuple(
                Suggestion(path, path) for path in entry.session.suggest_files(token[1:])
            )[:8]
            return Suggestions(SuggestionMode.FILE, token, items) if items else None
        return None

    def pick_suggestion(self, value: str) -> None:
        """Complete a leaf, or enter a command group and show its children."""
        ac = self._rt.stores.autocomplete
        if self._rt.closing or ac.suggestions is None:
            return
        suggestions = ac.suggestions
        item = next((item for item in suggestions.items if item.value == value), None)
        if item is None:
            return
        current = ac.composer_text
        token = suggestions.token
        head = current[: len(current) - len(token)] if current.endswith(token) else current
        if suggestions.mode == SuggestionMode.COMMAND:
            completed = f"{head}/{item.value}"
            if not item.executable:
                completed += "/"
        else:
            completed = f"{head}@{item.value} "
        self.clear_suggestions()
        self.fill_composer(completed)
        if suggestions.mode == SuggestionMode.COMMAND and not item.executable:
            self.on_composer_change(completed)

    def clear_suggestions(self) -> None:
        ac = self._rt.stores.autocomplete
        self._publish_autocomplete(None, highlight=0, composer_text=ac.composer_text)

    def _publish_autocomplete(
        self,
        suggestions: Suggestions | None,
        *,
        highlight: int,
        composer_text: str,
    ) -> None:
        open_now = suggestions is not None and bool(suggestions.items)
        self._rt.stores.autocomplete.update(
            suggestions=suggestions if open_now else None,
            highlight=highlight if open_now else 0,
            composer_text=composer_text,
        )
        self._rt.stores.composer.update(suggestions_open=open_now)

    def on_keyboard(self, e: KeyboardEvent) -> None:
        """Global shortcuts plus autocomplete highlight movement."""
        if self._dialogs.modal_dialog_open():
            return
        command = getattr(e, "meta", False) or getattr(e, "ctrl", False)
        if command and e.key.lower() == "b":
            self._toggle_sidebar()
            return
        if command and e.key.lower() == "n":
            self._rt.run_task(self._workspace.new_chat)
            return
        if command and e.key.lower() == "o":
            self._rt.run_task(self._dialogs.pick_workspace)
            return
        if command and e.key.isdigit() and e.key != "0":
            ids = self._workspace.ordered_session_ids()
            index = int(e.key) - 1
            if 0 <= index < len(ids):
                self._workspace.switch_session(ids[index])
            return
        ac = self._rt.stores.autocomplete
        if (
            self._rt.stores.shell.page != Page.CHAT
            or ac.suggestions is None
            or not ac.suggestions.items
        ):
            return
        key = e.key.lower().replace(" ", "")
        count = len(ac.suggestions.items)
        if key in ("arrowdown", "down"):
            ac.update(highlight=(ac.highlight + 1) % count)
        elif key in ("arrowup", "up"):
            ac.update(highlight=(ac.highlight - 1) % count)

    def seed_composer(self, text: str) -> None:
        composer = self._rt.stores.composer
        composer.update(seed_nonce=composer.seed_nonce + 1, seed_text=text)
        self._publish_autocomplete(None, highlight=0, composer_text=text)

    async def focus_composer(self) -> None:
        """Best-effort focus; the client may already be gone."""
        if self._rt.closing or self._input_field is None:
            return
        try:
            await self._input_field.focus()
        except Exception:  # noqa: BLE001 - focus is best-effort
            pass
