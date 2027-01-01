# pyright: reportAttributeAccessIssue=false
"""Composer input, autocomplete, shortcut handling, and turn submission."""

from __future__ import annotations

import asyncio
import logging

from flet.controls.page import KeyboardEvent

from ..state.transcript import (
    add_note,
)
from ..state.ui_state import (
    Page,
    Suggestion,
    SuggestionMode,
    Suggestions,
)
from ..ui.chat.dropdown import build_autocomplete_dropdown
from .commands import (
    CLEAR_CONVERSATION_COMMAND as _CLEAR_CONVERSATION_COMMAND,
)
from .commands import (
    DELETE_SESSION_COMMAND as _DELETE_SESSION_COMMAND,
)
from .commands import (
    HOST_COMMANDS as _HOST_COMMANDS,
)
from .session_registry import SessionEntry

logger = logging.getLogger(__name__)


class ComposerControllerMixin:
    """Composer input, autocomplete, shortcut, and turn submission logic."""

    def _read_composer_text(self) -> str:
        field = self.composer_input
        if field is None:
            return ""
        return str(field.value or "").strip()

    def _is_local_command_text(self, text: str) -> bool:
        return text in (
            _CLEAR_CONVERSATION_COMMAND,
            _DELETE_SESSION_COMMAND,
        )

    async def _handle_local_command(self, entry: SessionEntry, text: str) -> bool:
        """Handle desktop-local slash commands at their queue boundary."""
        if text == _CLEAR_CONVERSATION_COMMAND:
            if not entry.draft:
                await self._clear_conversation(entry)
            return True
        if text == _DELETE_SESSION_COMMAND:
            if not entry.draft:
                await self._remove_session_entry(entry.session.session_id, entry)
            return True
        return False

    def _submit_entry_text(
        self,
        entry: SessionEntry,
        text: str,
    ) -> asyncio.Future[str | None]:
        """Enqueue input and promote a draft before the async turn starts.

        ``Session.submit()`` schedules the queue drain asynchronously. Promoting
        here closes the window where a just-submitted draft still looked
        discardable to ``switch_session``/``_discard_drafts`` (#44).
        """
        completion = entry.session.submit(text)
        if not self._is_local_command_text(text):
            entry.promote()
        return completion

    def submit_current(self) -> None:
        """Queue the composer text with core; rendering follows core callbacks."""
        if self._closing or self._active_id not in self._entries:
            return
        if self._suggestions is not None and self._suggestions.items:
            self.pick_suggestion(self._suggestions.items[self._highlight].value)
            return
        entry = self.active
        if entry.closing or not entry.session.status().workspace_available:
            return
        text = self._read_composer_text()
        if not text:
            return
        if not self.configured and not self._is_local_command_text(text):
            self.open_settings()
            return
        self._seed_composer("")
        try:
            self._submit_entry_text(entry, text)
        except Exception as exc:  # noqa: BLE001 - surface submit rejection
            self._event(entry, add_note, f"{type(exc).__name__}: {exc}")
        self._refresh()

    async def send_current(self) -> None:
        """Compatibility helper: enqueue composer text and wait until idle."""
        if self._closing or self._active_id not in self._entries:
            return
        if self._suggestions is not None and self._suggestions.items:
            self.pick_suggestion(self._suggestions.items[self._highlight].value)
            return
        if self._page != Page.CHAT:
            self.close_page()
        entry = self.active
        if entry.closing or not entry.session.status().workspace_available:
            return
        text = self._read_composer_text()
        if not text:
            return
        if not self._is_local_command_text(text) and not self.configured:
            self.open_settings()
            return
        self._seed_composer("")
        completion = self._submit_entry_text(entry, text)
        self._refresh()
        try:
            await completion
        except Exception:  # noqa: BLE001 - turn errors are reported via callbacks
            pass

    def fill_composer(self, prompt: str) -> None:
        if self._page != Page.CHAT:
            self.close_page()
        # Remount the input with the prompt as its seed; autofocus focuses it.
        self._seed_composer(prompt)

    def on_composer_change(self, text: str) -> None:
        """Detect a trailing /command or @file token and push autocomplete.

        Reads the live text only; the input stays uncontrolled (value prop is
        the seed), so IME composition is never disturbed. Suggestions render as
        a separate list, not by patching the field.
        """
        if self._page != Page.CHAT:
            return
        self._composer_text = text
        self._suggestions = self._compute_suggestions(text)
        self._highlight = 0
        self._render_dropdown()

    def _compute_suggestions(self, text: str) -> Suggestions | None:
        if not text or text[-1].isspace() or self._active_id not in self._entries:
            return None
        token = text.rsplit(maxsplit=1)[-1]
        if token.startswith("/") and text.strip() == token:
            # Commands complete one path segment at a time. Selecting a group
            # inserts its trailing slash and reopens this menu for its children.
            host_commands = () if self.active.draft else _HOST_COMMANDS
            infos = (*self.session.commands(), *host_commands)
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
            items = tuple(Suggestion(path, path) for path in self.session.suggest_files(token[1:]))[
                :8
            ]
            return Suggestions(SuggestionMode.FILE, token, items) if items else None
        return None

    def pick_suggestion(self, value: str) -> None:
        """Complete a leaf, or enter a command group and show its children."""
        if self._closing or self._suggestions is None:
            return
        suggestions = self._suggestions
        item = next((item for item in suggestions.items if item.value == value), None)
        if item is None:
            return
        current = self._composer_text
        token = suggestions.token
        head = current[: len(current) - len(token)] if current.endswith(token) else current
        if suggestions.mode == SuggestionMode.COMMAND:
            completed = f"{head}/{item.value}"
            if not item.executable:
                completed += "/"
        else:
            completed = f"{head}@{item.value} "
        self._suggestions = None
        self._render_dropdown()
        self.fill_composer(completed)
        if suggestions.mode == SuggestionMode.COMMAND and not item.executable:
            self.on_composer_change(completed)

    def _on_keyboard(self, e: KeyboardEvent) -> None:
        """Global shortcuts plus autocomplete highlight movement."""
        if self._modal_dialog_open():
            return
        command = getattr(e, "meta", False) or getattr(e, "ctrl", False)
        if command and e.key.lower() == "b":
            self.toggle_sidebar()
            return
        if command and e.key.lower() == "n":
            self.page.run_task(self.new_chat)
            return
        if command and e.key.lower() == "o":
            self.page.run_task(self.pick_workspace)
            return
        if command and e.key.isdigit() and e.key != "0":
            ids = [sid for sid, item in self._entries.items() if not item.draft]
            index = int(e.key) - 1
            if 0 <= index < len(ids):
                self.switch_session(ids[index])
            return
        if self._page != Page.CHAT or self._suggestions is None or not self._suggestions.items:
            return
        key = e.key.lower().replace(" ", "")
        count = len(self._suggestions.items)
        if key in ("arrowdown", "down"):
            self._highlight = (self._highlight + 1) % count
        elif key in ("arrowup", "up"):
            self._highlight = (self._highlight - 1) % count
        else:
            return
        self._render_dropdown()

    def _render_dropdown(self) -> None:
        """Show/hide the autocomplete as a page overlay, imperatively.

        The dropdown lives in ``page.overlay``, NOT in the composer's render
        tree, so showing it never re-renders (and thus never remounts or resets)
        the IME-sensitive TextField. Only page-level overlay + update here.
        """
        overlay = self.page.overlay
        if self._dropdown is not None:
            if self._dropdown in overlay:
                overlay.remove(self._dropdown)
            self._dropdown = None
        suggestions = self._suggestions
        open_now = suggestions is not None and bool(suggestions.items)
        if open_now != self._suggestions_open:
            self._suggestions_open = open_now
            self.update_composer(suggestions_open=open_now)
        if open_now and suggestions is not None:
            self._dropdown = build_autocomplete_dropdown(
                self._palette(),
                suggestions=suggestions,
                highlight=self._highlight,
                page_width=float(getattr(self.page, "width", 0) or 0),
                sidebar_open=self._sidebar_open,
                composer_text=self._composer_text,
                on_pick=self.pick_suggestion,
            )
            overlay.append(self._dropdown)
        self.page.update()

    def _seed_composer(self, text: str) -> None:
        current_seed = self.state.composer_seed
        self.set_composer_seed((current_seed[0] + 1, text))
        # A programmatic clear/fill remounts the field, so it never fires
        # on_change — dismiss the autocomplete explicitly here (send, fill,
        # pick all route through this).
        self._composer_text = text
        if self._suggestions is not None:
            self._suggestions = None
            self._render_dropdown()

    async def _focus_composer(self) -> None:
        """Best-effort focus; the client may already be gone."""
        if self._closing or self.composer_input is None:
            return
        try:
            await self.composer_input.focus()
        except Exception:  # noqa: BLE001 - focus is best-effort
            pass
