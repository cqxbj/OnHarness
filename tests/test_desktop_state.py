"""Unit tests for desktop state slices and Flet Observable controller updates."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from on_core import Engine, contracts
from on_desktop.config import DesktopConfig
from on_desktop.controller import DesktopController
from on_desktop.state.desktop_state import DesktopState
from on_desktop.state.transcript import Transcript, UserItem
from on_desktop.state.ui_state import (
    ComposerViewState,
    ConversationViewState,
    Page,
    SettingsViewState,
    ShellState,
    WorkspaceViewState,
)


class _Window:
    async def destroy(self) -> None:
        pass


class _Page:
    def __init__(self) -> None:
        self.window = _Window()

    async def run_task(self, *_args: object) -> None:
        pass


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
            snapshots: list[DesktopState] = []

            def listener(sender: object, field: str | None) -> None:
                snapshots.append(host.state)

            host.subscribe(listener)
            initial = host.state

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

            transcript = Transcript([UserItem("hello", "now")])
            host.set_transcript(transcript)
            assert host.state.transcript is transcript
            assert len(snapshots) == 6
            host.set_transcript(transcript)
            assert len(snapshots) == 6

            desktop = DesktopConfig(font_size=15)
            host.set_preferences(desktop=desktop)
            assert host.state.desktop == desktop
            host.set_preferences(desktop=desktop)
            assert len(snapshots) == 7

            host.set_composer_seed((1, "draft"))
            assert host.state.composer_seed == (1, "draft")
            host.set_composer_seed((1, "draft"))
            assert len(snapshots) == 8
        finally:
            await host._shutdown()  # noqa: SLF001


async def test_flet_component_auto_subscribes_to_observable_controller(tmp_path: Path) -> None:
    """Flet auto-subscribes components to the observable controller argument."""
    import flet as ft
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

    @ft.component
    def Probe(controller: DesktopController):
        return ft.Text(controller.state.conversation.title)

    async with Engine(tmp_path / "data") as engine:
        host = DesktopController(
            _Page(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "data" / "desktop.json",
        )
        try:
            page = _RenderPage()
            component = Renderer(None).render(Probe, host)
            component._state.mounted = True
            token = _context_page.set(page)
            try:
                component.update()
                assert isinstance(component._b, ft.Text)
                assert component._b.value == "OnHarness"

                host.update_conversation(title="Working")
                assert component in page.session.scheduled
                assert component._state.is_dirty is True

                component.update()
                assert isinstance(component._b, ft.Text)
                assert component._b.value == "Working"
            finally:
                _context_page.reset(token)
        finally:
            await host._shutdown()  # noqa: SLF001
