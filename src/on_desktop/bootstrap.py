"""Desktop bootstrap: composition root and Flet page lifecycle.

Owns the app-level Engine singleton, startup restoration, and mounting the
declarative ``App`` view with a ``DesktopController`` instance.
"""

from __future__ import annotations

from pathlib import Path

import flet as ft

from on_core import Engine, contracts

from .app import App
from .config import (
    DESKTOP_CONFIG_NAME,
    DesktopConfig,
    load_desktop_config,
)
from .controller import DesktopController, configure_window
from .restore import load_restored

# App-level singleton: one Engine per running desktop process. Engine is
# terminal after shutdown(), so a later page/startup gets a fresh instance.
_runtime_engine: Engine | None = None
_runtime_host: DesktopController | None = None


def _get_runtime_engine() -> Engine:
    global _runtime_engine
    if (
        _runtime_engine is None
        or _runtime_engine.status().state == contracts.EngineState.TERMINATED
    ):
        _runtime_engine = Engine()
    return _runtime_engine


async def _restart_runtime_engine(engine: Engine) -> Engine:
    """Release a previous page's controller and return a clean engine for a new page.

    A live session is bound to the handlers of the page that started it, so a
    second page registration (for example a client reconnect) cannot reuse the
    previous engine's started sessions. Shut the old controller down so sessions
    are saved, then build a fresh engine over the same data directory; the new
    page restores sessions from disk.
    """
    global _runtime_engine, _runtime_host
    previous_host = _runtime_host
    _runtime_host = None
    if previous_host is not None:
        try:
            await previous_host.shutdown()
        except BaseException:  # noqa: BLE001 - the new page must still start
            pass
    state = engine.status().state
    if state != contracts.EngineState.RUNNING and previous_host is None:
        return engine
    if state == contracts.EngineState.RUNNING:
        try:
            await engine.shutdown()
        except BaseException:  # noqa: BLE001 - best-effort release
            pass
    replacement = Engine(engine.config_dir)
    _runtime_engine = replacement
    return replacement


def _prepare_runtime() -> tuple[Engine, Path, DesktopConfig]:
    engine = _get_runtime_engine()
    desktop_path = Path(engine.config_dir) / DESKTOP_CONFIG_NAME
    desktop_config = load_desktop_config(desktop_path)
    return engine, desktop_path, desktop_config


async def _startup(
    page: ft.Page,
    engine: Engine,
    desktop_path: Path,
    desktop_config: DesktopConfig,
) -> None:
    """Start the engine, restore stable sessions, and mount the controller/view."""
    global _runtime_host
    # Restore the last stable sessions on startup (and on a page
    # reconnect); the controller opens a fresh conversation when nothing is
    # restorable. Restore policy lives in .restore, lifecycle in .controller.
    #
    # Do not substitute Path.home() when a saved session's folder vanished:
    # Engine.restore_sessions() keeps the original path clamped to plan mode
    # so the home directory never becomes a silent Build-mode workspace.
    startup_warnings = list(await engine.start(include_sandbox_warning=False))
    restored, warnings = await load_restored(engine)
    warnings = [*startup_warnings, *warnings]
    controller = DesktopController(
        page,
        engine,
        desktop_config,
        desktop_path,
        restored=restored,
        startup_warnings=warnings,
    )
    await controller.mount()
    page.render(App, controller=controller)
    _runtime_host = controller


async def _shutdown_failed_startup(page: ft.Page, engine: Engine) -> None:
    """Clean up a failed startup so the window closes and the app lock frees."""
    try:
        page.window.prevent_close = False
    except Exception:  # noqa: BLE001 - the window may not be attached yet
        pass
    try:
        await engine.shutdown()
    except BaseException:  # noqa: BLE001 - best-effort cleanup before re-raise
        pass
    try:
        await page.window.destroy()
    except BaseException:  # noqa: BLE001 - the client may be gone
        pass


def main() -> None:
    """Launch the desktop app with the user-level config files."""
    boot_state: dict[int, tuple[Engine, Path, DesktopConfig]] = {}

    def before_main(page: ft.Page) -> None:
        engine, desktop_path, desktop_config = _prepare_runtime()
        configure_window(page, desktop_config)
        boot_state[id(page)] = (engine, desktop_path, desktop_config)

    async def app_main(page: ft.Page) -> None:
        engine, desktop_path, desktop_config = boot_state.pop(id(page), None) or _prepare_runtime()
        had_host = _runtime_host is not None
        engine = await _restart_runtime_engine(engine)
        if had_host:
            desktop_config = load_desktop_config(desktop_path)
        try:
            await _startup(page, engine, desktop_path, desktop_config)
        except BaseException:
            await _shutdown_failed_startup(page, engine)
            raise

    ft.run(app_main, before_main=before_main)


if __name__ == "__main__":
    main()
