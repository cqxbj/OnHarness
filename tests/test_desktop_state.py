"""Unit tests for domain Observable state slices and Flet Context isolation."""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError
from pathlib import Path

import flet as ft
import pytest

from on_core import Engine, contracts
from on_desktop.config import DesktopConfig
from on_desktop.controller import DesktopController
from on_desktop.state.desktop_state import DesktopState
from on_desktop.state.transcript import StreamKind, Transcript, TranscriptStream, UserItem
from on_desktop.state.ui_state import (
    ComposerViewState,
    ConversationViewState,
    Page,
    SettingsViewState,
    ShellState,
    WorkspaceViewState,
)
from on_desktop.ui.context import (
    AppContexts,
    use_autocomplete,
    use_conversation,
    use_palette,
    use_shell,
    use_transcript,
)


class _Window:
    async def destroy(self) -> None:
        pass


class _Page:
    def __init__(self) -> None:
        self.window = _Window()
        self.services: list[object] = []

    def update(self) -> None:
        pass

    def run_task(self, handler, *args, **kwargs):
        return asyncio.create_task(handler(*args, **kwargs))


def _initial_state() -> DesktopState:
    return DesktopState(
        shell=ShellState(),
        workspace=WorkspaceViewState(),
        conversation=ConversationViewState(),
        composer=ComposerViewState(),
        settings=SettingsViewState(),
        transcript=Transcript([]),
        desktop=DesktopConfig(),
        core=contracts.RuntimeOutput(default_connection="", compact_at_percent=80),
    )


def test_desktop_state_is_frozen_and_slices_default_independently() -> None:
    state = _initial_state()
    with pytest.raises(FrozenInstanceError):
        state.shell = ShellState()  # type: ignore[misc]
    assert state.shell.page == Page.CHAT
    assert state.workspace.projects == ()
    assert state.conversation.title == "New conversation"
    assert state.composer.suggestions_open is False
    assert state.settings.sandbox_installing is False
    assert state.composer_seed == (0, "")


async def test_controller_observable_state_updates_only_changed_slices(tmp_path: Path) -> None:
    async with Engine(tmp_path / "data") as engine:
        host = DesktopController(
            _Page(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "data" / "desktop.json",
        )
        try:
            # DesktopController itself is NOT an Observable (binding composer_input
            # or internal fields must never trigger UI notifications).
            assert not isinstance(host, ft.Observable)

            snapshots: list[DesktopState] = []

            def listener(sender: object, field: str | None) -> None:
                snapshots.append(host.state)

            unsub = host.subscribe(listener)
            initial = host.state

            # Binding the live TextField never notifies any subscriber.
            host.composer_input = ft.TextField()
            assert len(snapshots) == 0

            host.update_shell(page=Page.SETTINGS, sidebar_open=True)
            assert len(snapshots) == 1
            updated = snapshots[0]
            assert updated.shell.page == Page.SETTINGS
            assert updated.shell.sidebar_open is True
            assert updated.conversation is initial.conversation
            assert updated.settings is initial.settings

            host.update_conversation(busy=True, title="Working")
            host.update_composer(suggestions_open=True)
            host.update_workspace(sessions_busy=True)
            host.update_settings(sandbox_installing=True)
            assert len(snapshots) == 5
            final = snapshots[-1]
            assert final.conversation.busy is True
            assert final.conversation.title == "Working"
            assert final.composer.suggestions_open is True
            assert final.workspace.sessions_busy is True
            assert final.settings.sandbox_installing is True

            # Unchanged slice updates do not notify.
            host.update_shell(page=Page.SETTINGS)
            host.update_conversation()
            assert len(snapshots) == 5

            transcript = Transcript([UserItem(1, "hello")])
            host.set_transcript(transcript)
            assert host.state.transcript is transcript
            assert len(snapshots) == 6
            host.set_transcript(transcript)
            assert len(snapshots) == 6

            desktop = DesktopConfig(font_size="large")
            host.set_preferences(desktop=desktop)
            assert host.state.desktop == desktop
            host.set_preferences(desktop=desktop)
            assert len(snapshots) == 7

            host.set_composer_seed((1, "draft"))
            assert host.state.composer_seed == (1, "draft")
            host.set_composer_seed((1, "draft"))
            assert len(snapshots) == 8
            unsub()
        finally:
            await host._shutdown()  # noqa: SLF001


async def test_flet_context_isolates_domain_store_updates_through_memo(tmp_path: Path) -> None:
    """Each @ft.memo pane subscribes only to its own Observable Context slice."""
    from flet.components.component import Renderer
    from flet.controls.context import _context_page

    class _Session:
        def __init__(self) -> None:
            self.scheduled: list[object] = []

        def schedule_update(self, control: object) -> None:
            self.scheduled.append(control)

        def patch_control(self, **_kwargs: object) -> None:
            pass

    class _RenderPage:
        def __init__(self) -> None:
            self.session = _Session()

    @ft.memo
    @ft.component
    def ShellProbe():
        shell = use_shell()
        return ft.Text(f"page={shell.page}")

    @ft.memo
    @ft.component
    def TranscriptProbe():
        tr = use_transcript()
        return ft.Text(f"items={len(tr.transcript.items)}")

    @ft.memo
    @ft.component
    def ConversationProbe():
        conv = use_conversation()
        return ft.Text(conv.title)

    @ft.memo
    @ft.component
    def AutocompleteProbe():
        ac = use_autocomplete()
        return ft.Text(f"hi={ac.highlight}")

    @ft.memo
    @ft.component
    def ThemeProbe():
        palette = use_palette()
        return ft.Text(f"scale={palette.font_scale}")

    @ft.component
    def Root(controller: DesktopController):
        return AppContexts(
            controller,
            lambda: ft.Column(
                [
                    ShellProbe(),
                    TranscriptProbe(),
                    ConversationProbe(),
                    AutocompleteProbe(),
                    ThemeProbe(),
                ]
            ),
        )

    async with Engine(tmp_path / "data") as engine:
        host = DesktopController(
            _Page(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "data" / "desktop.json",
        )
        try:
            page = _RenderPage()
            root = Renderer(None).render(Root, host)
            root._state.mounted = True
            token = _context_page.set(page)
            try:
                root.update()
                probes = root._b.controls
                for probe in probes:
                    probe._state.mounted = True
                    probe.before_update()
                page.session.scheduled.clear()

                # 50 ms transcript streaming schedules ONLY TranscriptProbe — not Root or siblings.
                host.set_transcript(Transcript([UserItem(1, "hi")]))
                assert [c.fn.__name__ for c in page.session.scheduled] == ["TranscriptProbe"]
                probes[1].update()
                assert probes[1]._b.value == "items=1"

                # Autocomplete highlight schedules ONLY AutocompleteProbe.
                page.session.scheduled.clear()
                host.stores.autocomplete.update(highlight=2)
                assert [c.fn.__name__ for c in page.session.scheduled] == ["AutocompleteProbe"]

                # ThemeStore update penetrates @ft.memo and updates ONLY ThemeProbe.
                page.session.scheduled.clear()
                host.save_chat_options(DesktopConfig(font_size="large"))
                assert [c.fn.__name__ for c in page.session.scheduled] == ["ThemeProbe"]
                probes[4].update()
                assert probes[4]._b.value != "scale=1.0"

                # Conversation update schedules ONLY ConversationProbe.
                page.session.scheduled.clear()
                host.update_conversation(title="Streaming")
                assert [c.fn.__name__ for c in page.session.scheduled] == ["ConversationProbe"]
                probes[2].update()
                assert probes[2]._b.value == "Streaming"
            finally:
                _context_page.reset(token)
        finally:
            await host._shutdown()  # noqa: SLF001


async def test_transcript_stream_close_cancels_pending_flush() -> None:
    applied: list[Transcript] = []
    current = Transcript([])

    def apply(mutator) -> None:
        nonlocal current
        current = mutator(current)
        applied.append(current)

    stream = TranscriptStream(apply)
    stream.emit_text(StreamKind.ANSWER, "buffered")
    assert stream._flusher is not None
    stream.close()
    assert stream._flusher is None
    await asyncio.sleep(0.08)
    assert applied == []


async def test_shutdown_unsubscribes_engine_listener(tmp_path: Path) -> None:
    async with Engine(tmp_path / "data") as engine:
        host = DesktopController(
            _Page(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "data" / "desktop.json",
        )
        assert host._unsubscribe_engine is not None
        await host.shutdown()
        assert host._unsubscribe_engine is None
