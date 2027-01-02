"""Cross-platform launcher for OnHarness.

Ensures Python 3.11+, creates ``.venv`` on first run, installs or refreshes
``requirements.txt`` only when the file changes, provisions the official Flet
desktop client under ``.on-harness/runtime`` via ``flet_desktop``, enforces a
single running instance via OS file locks, then starts ``src/main.py``
detached from the terminal.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

MIN_PYTHON = (3, 11)
ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
RUNTIME_DIR = ROOT / ".on-harness" / "runtime"
REQUIREMENTS = ROOT / "requirements.txt"
STAMP_FILE = VENV_DIR / ".requirements.sha256"
LAUNCHER_LOCK = VENV_DIR / ".launcher.lock"
APP_LOCK = VENV_DIR / ".app.lock"
ENTRY_SCRIPT = ROOT / "src" / "main.py"
RUN_APP_FLAG = "--run-app"
STARTUP_CHECK_SECONDS = 0.5


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _gui_python(py: Path) -> Path:
    if os.name == "nt":
        pythonw = py.with_name("pythonw.exe")
        if pythonw.is_file():
            return pythonw
    return py


def _try_acquire_lock(path: Path) -> BinaryIO | None:
    """Acquire a non-blocking exclusive OS file lock; return None if busy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _is_locked(path: Path) -> bool:
    handle = _try_acquire_lock(path)
    if handle is None:
        return True
    handle.close()
    return False


def _requirements_hash() -> str:
    # Normalize CRLF/LF so cross-platform checkouts produce the same hash.
    content = REQUIREMENTS.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def _check_python_version() -> None:
    if sys.version_info < MIN_PYTHON:
        found = f"{sys.version_info.major}.{sys.version_info.minor}"
        needed = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"
        raise SystemExit(f"[OnHarness] Python {needed}+ is required, found {found}.")


def _run(cmd: list[str]) -> int:
    try:
        return subprocess.call(cmd, cwd=str(ROOT))
    except OSError as exc:
        print(f"[OnHarness] Failed to run {cmd[0]}: {exc}")
        return 1


def _ensure_venv() -> Path:
    py = _venv_python()
    if py.is_file():
        return py
    print("[OnHarness] Creating virtual environment (.venv)...")
    code = _run([sys.executable, "-m", "venv", str(VENV_DIR)])
    if code != 0 or not py.is_file():
        hint = (
            " (on Debian/Ubuntu: sudo apt install python3-venv)"
            if sys.platform == "linux"
            else ""
        )
        raise SystemExit(f"[OnHarness] Failed to create .venv{hint}.")
    return py


def _ensure_dependencies(py: Path) -> None:
    if not REQUIREMENTS.is_file():
        raise SystemExit(f"[OnHarness] Missing {REQUIREMENTS.name}.")
    expected = _requirements_hash()
    if STAMP_FILE.is_file():
        try:
            current = STAMP_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            current = ""
        if current == expected:
            return
    print("[OnHarness] Installing dependencies from requirements.txt...")
    code = _run([str(py), "-m", "pip", "install", "-r", str(REQUIREMENTS)])
    if code != 0:
        raise SystemExit(
            "[OnHarness] Failed to install dependencies. "
            "Check your network connection or delete .venv and try again."
        )
    try:
        STAMP_FILE.write_text(expected, encoding="utf-8")
    except OSError as exc:
        print(f"[OnHarness] Warning: could not write dependency stamp: {exc}")


def _preflight(py: Path) -> None:
    if not ENTRY_SCRIPT.is_file():
        raise SystemExit(f"[OnHarness] Missing entry script: {ENTRY_SCRIPT}")
    check = "import sys; sys.path.insert(0, 'src'); import on_desktop.app"
    code = _run([str(py), "-c", check])
    if code != 0:
        raise SystemExit(
            "[OnHarness] Startup check failed. See error above. "
            "If dependencies look broken, delete .venv/.requirements.sha256 and retry."
        )


def _artifact_stem(artifact: str) -> str:
    if artifact.endswith(".tar.gz"):
        return artifact.removesuffix(".tar.gz")
    if artifact.endswith(".zip"):
        return artifact.removesuffix(".zip")
    return Path(artifact).stem


def _resolve_flet_view_dir(install_dir: Path, *, platform: str | None = None) -> Path | None:
    """Return the directory ``FLET_VIEW_PATH`` expects inside ``install_dir``."""
    if not install_dir.is_dir():
        return None
    plat = platform or sys.platform
    if plat == "darwin":
        try:
            for entry in sorted(install_dir.iterdir()):
                if entry.name.endswith(".app") and entry.is_dir():
                    return install_dir
        except OSError:
            return None
        return None
    exe_name = "flet.exe" if plat in ("win32", "cygwin", "msys") else "flet"
    nested = install_dir / "flet"
    if (nested / exe_name).is_file():
        return nested
    if (install_dir / exe_name).is_file():
        return install_dir
    return None


def _prune_stale_runtimes(runtime_dir: Path, keep_name: str) -> None:
    """Best-effort removal of older ``flet-*`` clients inside ``runtime_dir``."""
    try:
        entries = list(runtime_dir.iterdir())
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith("flet-") or entry.name == keep_name or not entry.is_dir():
            continue
        trash = runtime_dir / f".trash-{uuid4().hex[:8]}"
        try:
            entry.rename(trash)
        except OSError:
            continue
        shutil.rmtree(trash, ignore_errors=True)


_FLET_SPEC_PREFIX = "ONH_FLET_SPEC="


def _query_flet_spec(py: Path) -> tuple[str, str] | None:
    """Ask ``py`` for ``(flet_desktop_version, artifact_filename)``."""
    probe = (
        "import json, flet_desktop, flet_desktop.version; "
        f"print({_FLET_SPEC_PREFIX!r} + json.dumps("
        "[str(flet_desktop.version.version), str(flet_desktop.get_artifact_filename())]))"
    )
    try:
        proc = subprocess.run(
            [str(py), "-c", probe],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if not stripped.startswith(_FLET_SPEC_PREFIX):
            continue
        try:
            parsed = json.loads(stripped.removeprefix(_FLET_SPEC_PREFIX))
        except ValueError:
            return None
        if (
            isinstance(parsed, list)
            and len(parsed) == 2
            and all(isinstance(v, str) for v in parsed)
        ):
            return parsed[0], parsed[1]
        return None
    return None


def _run_official_flet_download(py: Path) -> Path:
    """Invoke ``flet_desktop.ensure_client_cached()`` in the foreground terminal."""
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        result_file = Path(tmp.name)
    script = (
        "import sys; from pathlib import Path; "
        "import flet_desktop; "
        "Path(sys.argv[1]).write_text(str(flet_desktop.ensure_client_cached()), encoding='utf-8')"
    )
    try:
        code = _run([str(py), "-c", script, str(result_file)])
        if code != 0:
            raise SystemExit(
                "[OnHarness] Failed to download the official Flet desktop client. "
                "Check your network connection, or set FLET_CLIENT_URL / FLET_VIEW_PATH and retry."
            )
        cached = result_file.read_text(encoding="utf-8").strip()
        if not cached:
            raise SystemExit("[OnHarness] Flet did not return a desktop client path.")
        return Path(cached)
    finally:
        with contextlib.suppress(OSError):
            result_file.unlink()


def _cleanup_empty_flet_parents(source_parent: Path) -> None:
    """Remove empty ``~/.flet/client`` (and ``~/.flet``) after moving a fresh client."""
    with contextlib.suppress(OSError):
        source_parent.rmdir()
    if source_parent.parent.name == ".flet":
        with contextlib.suppress(OSError):
            source_parent.parent.rmdir()


def _install_client_dir(source: Path, target: Path, *, move_source: bool) -> None:
    """Place ``source`` at ``target`` atomically while preserving bundle symlinks."""
    if target.exists():
        broken = target.parent / f".broken-{uuid4().hex[:8]}"
        try:
            target.rename(broken)
            shutil.rmtree(broken, ignore_errors=True)
        except OSError:
            shutil.rmtree(target, ignore_errors=True)

    # Fast path: atomic same-volume rename avoids copying ~150 MB (critical on
    # Windows Defender real-time scans and preserves all macOS bundle metadata).
    if move_source:
        try:
            source.rename(target)
            _cleanup_empty_flet_parents(source.parent)
            return
        except OSError:
            # Cross-volume move (e.g. C: -> D: on Windows) falls back to copy+delete.
            pass

    temp_dir = target.parent / f".{target.name}.{uuid4().hex[:8]}"
    try:
        shutil.copytree(source, temp_dir, symlinks=True)
        try:
            temp_dir.rename(target)
        except OSError:
            if not target.exists():
                raise
            shutil.rmtree(temp_dir, ignore_errors=True)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    if move_source:
        shutil.rmtree(source, ignore_errors=True)
        _cleanup_empty_flet_parents(source.parent)


def _ensure_flet_client(
    py: Path,
    *,
    runtime_dir: Path | None = None,
    platform: str | None = None,
) -> Path | None:
    """Keep the official Flet desktop client inside ``.on-harness/runtime``.

    Delegates downloading and extraction entirely to ``flet_desktop`` so URL
    formats, progress bars, and platform archive handling stay upstream.
    """
    override = os.environ.get("FLET_VIEW_PATH", "").strip()
    if override:
        return Path(override)

    spec = _query_flet_spec(py)
    if spec is None:
        return None
    version, artifact = spec

    base_dir = runtime_dir if runtime_dir is not None else RUNTIME_DIR
    base_dir.mkdir(parents=True, exist_ok=True)
    target_dir = base_dir / f"{_artifact_stem(artifact)}-{version}"

    existing = _resolve_flet_view_dir(target_dir, platform=platform)
    if existing is not None:
        return existing

    # Snapshot ~/.flet/client before invoking Flet's official downloader:
    # if Flet downloads a fresh client just for us, move it into
    # .on-harness/runtime so ~/.flet/client stays clean; if it already existed
    # beforehand, copy it without disturbing other local Flet apps.
    flet_client_root = Path.home() / ".flet" / "client"
    try:
        before_entries = (
            {entry.name for entry in flet_client_root.iterdir()}
            if flet_client_root.is_dir()
            else set()
        )
    except OSError:
        before_entries = set()
    cached_dir = _run_official_flet_download(py)
    if _resolve_flet_view_dir(cached_dir, platform=platform) is None:
        # Unknown future client layout: keep Flet's cached directory intact.
        return None
    newly_created = (
        cached_dir.parent.resolve() == flet_client_root.resolve()
        and cached_dir.name not in before_entries
    )
    _install_client_dir(cached_dir, target_dir, move_source=newly_created)
    _prune_stale_runtimes(base_dir, target_dir.name)
    return _resolve_flet_view_dir(target_dir, platform=platform)


def _run_app_locked(args: list[str]) -> int:
    lock = _try_acquire_lock(APP_LOCK)
    if lock is None:
        return 0
    try:
        sys.path.insert(0, str(ROOT / "src"))
        sys.argv = [str(ENTRY_SCRIPT), *args]
        runpy.run_path(str(ENTRY_SCRIPT), run_name="__main__")
        return 0
    finally:
        lock.close()


def _launch_detached(
    py: Path,
    args: list[str],
    *,
    flet_view_path: Path | None = None,
) -> int:
    gui_py = _gui_python(py)
    env = os.environ.copy()
    if flet_view_path is not None and not env.get("FLET_VIEW_PATH", "").strip():
        env["FLET_VIEW_PATH"] = str(flet_view_path)
    kwargs: dict[str, object] = {
        "cwd": str(ROOT),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        detached = getattr(subprocess, "DETACHED_PROCESS", 0)
        new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        kwargs["creationflags"] = detached | new_group
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            [str(gui_py), str(Path(__file__).resolve()), RUN_APP_FLAG, *args],
            **kwargs,  # type: ignore[arg-type]
        )
    except OSError as exc:
        print(f"[OnHarness] Failed to start app: {exc}")
        return 1
    time.sleep(STARTUP_CHECK_SECONDS)
    exit_code = proc.poll()
    if exit_code is not None and exit_code != 0:
        print(
            f"[OnHarness] App exited immediately (code {exit_code}). "
            f'Run "{py}" src/main.py to see details.'
        )
        return exit_code
    print("[OnHarness] App started.")
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == RUN_APP_FLAG:
        return _run_app_locked(sys.argv[2:])

    _check_python_version()
    launcher_lock = _try_acquire_lock(LAUNCHER_LOCK)
    if launcher_lock is None:
        print("[OnHarness] Already starting or running.")
        return 0
    try:
        if _is_locked(APP_LOCK):
            print("[OnHarness] Already running.")
            return 0
        py = _ensure_venv()
        _ensure_dependencies(py)
        _preflight(py)
        flet_view_path = _ensure_flet_client(py)
        print("[OnHarness] Starting app...")
        return _launch_detached(py, sys.argv[1:], flet_view_path=flet_view_path)
    finally:
        launcher_lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
