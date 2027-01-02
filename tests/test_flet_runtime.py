"""Tests for official Flet client provisioning in the root ``start.py`` launcher."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_start_module() -> Any:
    spec = importlib.util.spec_from_file_location("on_harness_start_launcher", ROOT / "start.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_macos_app(root: Path) -> Path:
    app = root / "Flet.app"
    (app / "Contents" / "MacOS").mkdir(parents=True, exist_ok=True)
    (app / "Contents" / "MacOS" / "Flet").write_bytes(b"binary")
    return app


def test_respects_explicit_flet_view_path_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _load_start_module()
    custom = tmp_path / "custom-view"
    monkeypatch.setenv("FLET_VIEW_PATH", str(custom))

    resolved = start._ensure_flet_client(
        Path(sys.executable),
        runtime_dir=tmp_path / "runtime",
    )
    assert resolved == custom
    assert not (tmp_path / "runtime").exists()


def test_uses_existing_runtime_without_calling_downloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _load_start_module()
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)

    runtime_dir = tmp_path / ".on-harness" / "runtime"
    target = runtime_dir / "flet-macos-1.2.0"
    _make_macos_app(target)

    monkeypatch.setattr(start, "_query_flet_spec", lambda _py: ("1.2.0", "flet-macos.tar.gz"))

    def fail_download(_py: Path) -> Path:
        raise AssertionError("downloader should not run when runtime already exists")

    monkeypatch.setattr(start, "_run_official_flet_download", fail_download)

    resolved = start._ensure_flet_client(
        Path(sys.executable),
        runtime_dir=runtime_dir,
        platform="darwin",
    )
    assert resolved == target


def test_moves_newly_downloaded_official_client_and_prunes_stale_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _load_start_module()
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)

    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    runtime_dir = tmp_path / ".on-harness" / "runtime"
    stale_dir = runtime_dir / "flet-macos-1.1.4"
    stale_dir.mkdir(parents=True)
    (stale_dir / "old.txt").write_text("old", encoding="utf-8")

    # Broken/empty leftover directory must be cleanly replaced.
    (runtime_dir / "flet-macos-1.2.0").mkdir(parents=True)

    monkeypatch.setattr(start, "_query_flet_spec", lambda _py: ("1.2.0", "flet-macos.tar.gz"))

    def fake_official_download(_py: Path) -> Path:
        cached = fake_home / ".flet" / "client" / "flet-desktop-full-1.2.0"
        app = _make_macos_app(cached)
        if os.name != "nt":
            (app / "Contents" / "MacOS" / "Current").symlink_to("Flet")
        return cached

    monkeypatch.setattr(start, "_run_official_flet_download", fake_official_download)

    resolved = start._ensure_flet_client(
        Path(sys.executable),
        runtime_dir=runtime_dir,
        platform="darwin",
    )

    assert resolved == runtime_dir / "flet-macos-1.2.0"
    assert (resolved / "Flet.app" / "Contents" / "MacOS" / "Flet").is_file()
    if os.name != "nt":
        assert (resolved / "Flet.app" / "Contents" / "MacOS" / "Current").is_symlink()
    assert not stale_dir.exists()
    # Freshly downloaded temp cache in ~/.flet/client was moved, not duplicated.
    assert not (fake_home / ".flet" / "client" / "flet-desktop-full-1.2.0").exists()


def test_preserves_preexisting_user_flet_cache_on_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _load_start_module()
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)

    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    preexisting = fake_home / ".flet" / "client" / "flet-desktop-full-1.2.0"
    (preexisting / "flet").mkdir(parents=True)
    (preexisting / "flet" / "flet.exe").write_bytes(b"MZ-fake")

    monkeypatch.setattr(start, "_query_flet_spec", lambda _py: ("1.2.0", "flet-windows.zip"))
    monkeypatch.setattr(start, "_run_official_flet_download", lambda _py: preexisting)

    runtime_dir = tmp_path / "runtime"
    resolved = start._ensure_flet_client(
        Path(sys.executable),
        runtime_dir=runtime_dir,
        platform="win32",
    )

    assert resolved == runtime_dir / "flet-windows-1.2.0" / "flet"
    assert (resolved / "flet.exe").is_file()
    # Pre-existing ~/.flet/client cache is left untouched for other Flet apps.
    assert (preexisting / "flet" / "flet.exe").is_file()


def test_launch_detached_passes_process_only_flet_view_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _load_start_module()
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)
    monkeypatch.setattr(start, "STARTUP_CHECK_SECONDS", 0)

    captured_env: dict[str, str] = {}

    class _FakeProc:
        def poll(self) -> int | None:
            return None

    def fake_popen(_cmd: list[str], **kwargs: Any) -> _FakeProc:
        captured_env.update(kwargs["env"])
        return _FakeProc()

    monkeypatch.setattr(start.subprocess, "Popen", fake_popen)

    view_path = tmp_path / ".on-harness" / "runtime" / "flet-macos-1.2.0"
    rc = start._launch_detached(Path(sys.executable), [], flet_view_path=view_path)

    assert rc == 0
    assert captured_env["FLET_VIEW_PATH"] == str(view_path)
    assert "FLET_VIEW_PATH" not in os.environ


def test_install_client_dir_falls_back_to_copy_on_cross_volume_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _load_start_module()
    flet_root = tmp_path / "home" / ".flet" / "client"
    source = flet_root / "flet-desktop-light-ubuntu24.04-1.2.1"
    (source / "flet").mkdir(parents=True)
    (source / "flet" / "flet").write_bytes(b"#!/bin/sh\n")

    target = tmp_path / "other-drive" / "runtime" / "flet-linux-ubuntu24.04-light-amd64-1.2.1"
    target.parent.mkdir(parents=True)

    real_rename = Path.rename

    def fake_rename(self: Path, dest: Path) -> Path:
        if self == source:
            raise OSError("EXDEV: cross-device link")
        return real_rename(self, dest)

    monkeypatch.setattr(Path, "rename", fake_rename)

    start._install_client_dir(source, target, move_source=True)
    assert (target / "flet" / "flet").is_file()
    assert not source.exists()
    assert not flet_root.exists()
    assert not flet_root.parent.exists()


def test_query_flet_spec_ignores_noisy_stdout_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    start = _load_start_module()

    class _FakeCompleted:
        returncode = 0
        stdout = (
            "some third-party warning line\n"
            'ONH_FLET_SPEC=["1.2.1", "flet-linux-ubuntu24.04-light-amd64.tar.gz"]\n'
        )

    monkeypatch.setattr(start.subprocess, "run", lambda *a, **kw: _FakeCompleted())
    assert start._query_flet_spec(Path(sys.executable)) == (
        "1.2.1",
        "flet-linux-ubuntu24.04-light-amd64.tar.gz",
    )


def test_unknown_future_layout_leaves_official_cache_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _load_start_module()
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    cached = fake_home / ".flet" / "client" / "flet-desktop-full-2.0.0"
    (cached / "unexpected-layout").mkdir(parents=True)

    monkeypatch.setattr(start, "_query_flet_spec", lambda _py: ("2.0.0", "flet-macos.tar.gz"))
    monkeypatch.setattr(start, "_run_official_flet_download", lambda _py: cached)

    assert (
        start._ensure_flet_client(
            Path(sys.executable),
            runtime_dir=tmp_path / "runtime",
            platform="darwin",
        )
        is None
    )
    assert (cached / "unexpected-layout").is_dir()
