"""Unit tests for Layer-0 confined_fs primitives and confined persistence writes."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from on_core._internal.primitives import confined_fs, persistence
from on_core._internal.state import skills


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink / FIFO semantics")
def test_confined_fs_strict_vs_workspace_modes_and_fifo(tmp_path: Path) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "real.txt").write_text("hello", encoding="utf-8")
    (outside / "secret.txt").write_text("secret", encoding="utf-8")

    # 1. Internal symlink: rejected in strict mode, allowed in workspace mode.
    internal_link = root / "link.txt"
    internal_link.symlink_to(root / "real.txt")
    with pytest.raises(PermissionError, match="symlink"):
        confined_fs.read_confined_bytes(root, internal_link, allow_internal_symlinks=False)
    assert (
        confined_fs.read_confined_bytes(root, internal_link, allow_internal_symlinks=True)
        == b"hello"
    )

    # 2. External symlink: rejected in BOTH modes.
    escape_link = root / "escape.txt"
    escape_link.symlink_to(outside / "secret.txt")
    with pytest.raises(PermissionError):
        confined_fs.read_confined_bytes(root, escape_link, allow_internal_symlinks=False)
    with pytest.raises(PermissionError):
        confined_fs.read_confined_bytes(root, escape_link, allow_internal_symlinks=True)

    # 3. Lexical ".." traversal rejected in strict mode.
    with pytest.raises(PermissionError, match="outside root"):
        confined_fs.read_confined_bytes(root, Path("../outside/secret.txt"))

    # 4. Bounded read enforces max_bytes strictly.
    with pytest.raises(ValueError, match="exceeds 3 bytes"):
        confined_fs.read_confined_bytes(root, root / "real.txt", max_bytes=3)
    assert confined_fs.read_confined_bytes(root, root / "real.txt", max_bytes=5) == b"hello"

    # 5. FIFO does not block and is rejected as non-regular.
    fifo = root / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular file"):
        confined_fs.read_confined_bytes(root, fifo)

    # 6. resolve_confined_dir works on missing subdirs and rejects symlinked ancestors.
    assert confined_fs.resolve_confined_dir(root, Path("a/b")) == (root.resolve() / "a" / "b")
    sym_dir = root / "sym_dir"
    sym_dir.symlink_to(root / "other")
    assert confined_fs.resolve_confined_dir(root, Path("sym_dir/sub")) is None
    assert confined_fs.resolve_confined_dir(root, Path("../outside")) is None


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink semantics")
def test_persistence_confined_writes_reject_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "store"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret = outside / "secret.json"
    secret.write_text('{"keep": true}\n', encoding="utf-8")

    # Confined write succeeds for normal nested files.
    ok_path = root / "sub" / "item.json"
    persistence.write_json(ok_path, {"ok": 1}, confined_root=root)
    assert persistence.read_json_object(ok_path) == {"ok": 1}

    # Confined merge updates existing file cleanly.
    persistence.write_json(ok_path, {"extra": 2}, mode="merge", confined_root=root)
    assert persistence.read_json_object(ok_path) == {"ok": 1, "extra": 2}

    # Symlinked leaf target is rejected without touching outside secret.
    sym_leaf = root / "sym.json"
    sym_leaf.symlink_to(secret)
    with pytest.raises(PermissionError, match="symlink"):
        persistence.write_json(sym_leaf, {"evil": 1}, confined_root=root)
    assert "keep" in secret.read_text(encoding="utf-8")

    # Symlinked parent dir is rejected without touching outside dir.
    sym_parent = root / "sym_parent"
    sym_parent.symlink_to(outside)
    with pytest.raises(PermissionError, match="symlink"):
        persistence.write_text(sym_parent / "new.txt", "evil", confined_root=root)
    assert not (outside / "new.txt").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink semantics")
def test_skills_read_bundled_file_and_agents_md_follow_unified_policy(tmp_path: Path) -> None:
    # 1. skills.read_bundled_file strictly rejects internal symlinks.
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "note.txt").write_text("ok", encoding="utf-8")
    (skill_dir / "alias.txt").symlink_to(skill_dir / "note.txt")
    with pytest.raises(ValueError, match="symlink"):
        skills.read_bundled_file(skill_dir, "alias.txt", 1024)
    _, data = skills.read_bundled_file(skill_dir, "note.txt", 1024)
    assert data == b"ok"

    # 2. AGENTS.md allows internal symlinks (e.g. AGENTS.md -> CLAUDE.md) but rejects escapes.
    from on_core._internal.input.agent import load_project_instructions

    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (ws / "CLAUDE.md").write_text("project rule", encoding="utf-8")
    (ws / "AGENTS.md").symlink_to(ws / "CLAUDE.md")
    assert load_project_instructions(ws) == "project rule"

    (outside / "secret.md").write_text("nope", encoding="utf-8")
    (ws / "AGENTS.md").unlink()
    (ws / "AGENTS.md").symlink_to(outside / "secret.md")
    assert load_project_instructions(ws) == ""


def test_skill_roots_skips_project_root_when_workspace_resolve_raises_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #94: OSError while resolving workspace skips project root cleanly."""
    ws = tmp_path / "unresolvable-ws"
    ws.mkdir()
    user_skills = tmp_path / "user-skills"
    user_skills.mkdir()

    orig_resolve = Path.resolve

    def fail_ws_resolve(self: Path, strict: bool = False) -> Path:
        if self == ws:
            raise OSError("permission denied")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fail_ws_resolve)
    roots = skills.skill_roots(ws, user_skills_dir=user_skills)
    assert roots == [(user_skills, skills.SKILL_SCOPE_USER)]


def test_confined_fs_typed_errors_replace_message_matching(tmp_path: Path) -> None:
    """Oversized reads raise FileTooLargeError; symlink rejections raise SymlinkPathError."""
    from on_core._internal.primitives.confined_fs import (
        FileTooLargeError,
        SymlinkPathError,
        read_confined_bytes,
    )
    from on_core._internal.state import skills

    root = tmp_path / "root"
    root.mkdir()
    big = root / "big.txt"
    big.write_bytes(b"x" * 32)
    with pytest.raises(FileTooLargeError):
        read_confined_bytes(root, big, max_bytes=16)

    user_skills = tmp_path / "skills"
    skill_dir = user_skills / "demo"
    skill_dir.mkdir(parents=True)
    outside = tmp_path / "outside.md"
    outside.write_text("---\nname: demo\ndescription: d\n---\nbody\n", encoding="utf-8")
    link = skill_dir / "SKILL.md"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    with pytest.raises(SymlinkPathError):
        skills.load_skill("demo", directory=user_skills)


def test_relative_to_root_and_workspace_writes_respect_volume_case_sensitivity(
    tmp_path: Path,
) -> None:
    """Issue #137: confined_fs and write/edit follow OS directory identity semantics."""
    from on_core._internal.actions.tools.files.edit import edit_file, write_file

    ws = tmp_path / "Project"
    ws.mkdir()
    variant_dir = tmp_path / "project"
    case_insensitive = False
    try:
        case_insensitive = variant_dir.exists() and variant_dir.samefile(ws)
    except OSError:
        case_insensitive = False

    ws_resolved = ws.resolve()
    variant_resolved = variant_dir.resolve(strict=False)
    inside_new = variant_resolved / "sub" / "new.txt"
    sibling = tmp_path / "Projects"
    sibling.mkdir()
    outside_variant = (tmp_path / "projects" / "file.txt").resolve(strict=False)

    assert confined_fs.relative_to_root(outside_variant, ws_resolved) is None

    if case_insensitive:
        assert confined_fs.relative_to_root(variant_resolved, ws_resolved) == Path(".")
        assert confined_fs.relative_to_root(inside_new, ws_resolved) == Path("sub/new.txt")
        assert (
            confined_fs.resolve_confined_dir(
                ws, variant_dir / "sub", allow_internal_symlinks=True
            )
            == variant_resolved / "sub"
        )
        write_file(str(variant_dir / "sub" / "new.txt"), "hello", workspace=ws)
        assert (ws / "sub" / "new.txt").read_text(encoding="utf-8") == "hello"
        edit_file(
            str(variant_dir / "sub" / "new.txt"),
            "hello",
            "world",
            workspace=ws,
        )
        assert (ws / "sub" / "new.txt").read_text(encoding="utf-8") == "world"
    else:
        assert confined_fs.relative_to_root(inside_new, ws_resolved) is None
        assert (
            confined_fs.resolve_confined_dir(
                ws, variant_dir / "sub", allow_internal_symlinks=True
            )
            is None
        )
        with pytest.raises(PermissionError):
            write_file(str(variant_dir / "sub" / "new.txt"), "hello", workspace=ws)


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlinks")
def test_relative_to_root_does_not_follow_symlink_ancestor(tmp_path: Path) -> None:
    ws = tmp_path / "Project"
    ws.mkdir()
    link = tmp_path / "alias_link"
    try:
        link.symlink_to(ws)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    assert confined_fs.relative_to_root(link / "file.txt", ws.resolve()) is None


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlinks and dir_fd")
def test_pinned_root_blocks_root_and_ancestor_swap_for_write_and_edit(
    tmp_path: Path,
) -> None:
    """Issue #200: swapping workspace root or ancestor fails closed for write/edit."""
    from on_core._internal.actions.tools.files.edit import edit_file, write_file

    parent = tmp_path / "proj"
    ws = parent / "ws"
    victim = tmp_path / "victim"
    fake = tmp_path / "fake"
    ws.mkdir(parents=True)
    victim.mkdir()
    fake.mkdir()
    target_real = ws / "note.txt"
    target_real.write_text("real", encoding="utf-8")
    (victim / "note.txt").write_text("victim", encoding="utf-8")
    (fake / "note.txt").write_text("fake", encoding="utf-8")

    pin = confined_fs.pin_directory(ws)
    assert pin is not None

    # 1. Replace workspace root with a symlink to victim.
    ws_backup = parent / "ws.real"
    ws.rename(ws_backup)
    ws.symlink_to(victim)
    with pytest.raises(PermissionError):
        write_file(str(ws / "pwn.txt"), "bad", workspace=pin)
    with pytest.raises(PermissionError):
        edit_file(str(ws / "note.txt"), "victim", "bad", workspace=pin)
    assert not (victim / "pwn.txt").exists()
    assert (victim / "note.txt").read_text(encoding="utf-8") == "victim"

    # 2. Replace workspace root with a different real directory (no symlink).
    ws.unlink()
    fake.rename(ws)
    with pytest.raises(PermissionError):
        write_file(str(ws / "pwn.txt"), "bad", workspace=pin)
    assert not (ws / "pwn.txt").exists()

    # Restore real workspace, then swap its parent directory with a symlink.
    ws.rename(fake)
    ws_backup.rename(ws)
    parent_backup = tmp_path / "proj.real"
    victim_parent = tmp_path / "victim_parent"
    (victim_parent / "ws").mkdir(parents=True)
    parent.rename(parent_backup)
    parent.symlink_to(victim_parent)
    with pytest.raises(PermissionError):
        confined_fs.verify_pinned_root(pin)
    with pytest.raises(PermissionError):
        write_file(str(ws / "pwn.txt"), "bad", workspace=pin)
    assert not (victim_parent / "ws" / "pwn.txt").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlinks and dir_fd")
def test_pinned_root_write_survives_concurrent_swap_race(tmp_path: Path) -> None:
    """Issue #200: concurrent root swap loop can never redirect writes into victim."""
    import threading

    from on_core._internal.actions.tools.files.edit import write_file

    ws = tmp_path / "ws"
    ws_real = tmp_path / "ws.real"
    victim = tmp_path / "victim"
    ws.mkdir()
    victim.mkdir()
    pin = confined_fs.pin_directory(ws)
    assert pin is not None

    stop = threading.Event()

    def churn() -> None:
        while not stop.is_set():
            try:
                ws.rename(ws_real)
                ws.symlink_to(victim)
                ws.unlink()
                ws_real.rename(ws)
            except OSError:
                if not ws.exists() and ws_real.exists():
                    try:
                        ws_real.rename(ws)
                    except OSError:
                        pass

    worker = threading.Thread(target=churn, daemon=True)
    worker.start()
    try:
        for index in range(150):
            try:
                write_file(str(ws / f"ok_{index}.txt"), "ok", workspace=pin)
            except PermissionError:
                pass
    finally:
        stop.set()
        worker.join(timeout=2.0)

    assert list(victim.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlinks and dir_fd")
def test_list_confined_names_enforces_pin_and_nofollow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """list_confined_names reads via verified dir_fd, rejects symlinks/swaps, leaks 0 fds."""
    ws = tmp_path / "ws"
    ws_real = tmp_path / "ws.real"
    victim = tmp_path / "victim"
    sub = ws / "a" / "b"
    sub.mkdir(parents=True)
    victim.mkdir()
    (sub / "one.json").write_text("{}", encoding="utf-8")
    (sub / "two.json").write_text("{}", encoding="utf-8")
    (victim / "secret.json").write_text("{}", encoding="utf-8")
    (ws / "link_dir").symlink_to(victim)
    (ws / "regular_file").write_text("not a dir", encoding="utf-8")

    pin = confined_fs.pin_directory(ws)
    assert pin is not None

    for use_dir_fd in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(confined_fs, "_SUPPORTS_DIR_FD_NOFOLLOW", use_dir_fd)
            assert confined_fs.list_confined_names(pin, "a/b") == ("one.json", "two.json")
            assert confined_fs.list_confined_names(pin, "missing/dir") == ()
            assert confined_fs.list_confined_names(pin, "regular_file/sub") == ()
            assert confined_fs.list_confined_names(ws / "regular_file", ".") == ()
            assert confined_fs.list_confined_names(tmp_path / "no_such_root", ".") == ()
            with pytest.raises(confined_fs.ConfinedSymlinkError):
                confined_fs.list_confined_names(pin, "link_dir")
            with pytest.raises(confined_fs.ConfinedSymlinkError):
                confined_fs.list_confined_names(ws / "link_dir", ".")
            with pytest.raises(PermissionError):
                confined_fs.list_confined_names(pin, "../victim")

    ws.rename(ws_real)
    ws.symlink_to(victim)
    for use_dir_fd in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(confined_fs, "_SUPPORTS_DIR_FD_NOFOLLOW", use_dir_fd)
            with pytest.raises(confined_fs.PinnedRootError, match="Root directory"):
                confined_fs.list_confined_names(pin, ".")


def test_read_confined_bytes_truncate_returns_bounded_prefix(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    big = root / "big.txt"
    big.write_bytes(b"abcdefghij")
    assert (
        confined_fs.read_confined_bytes(root, big, max_bytes=4, truncate=True)
        == b"abcd"
    )
    assert (
        confined_fs.read_confined_bytes(root, big, max_bytes=20, truncate=True)
        == b"abcdefghij"
    )
    with pytest.raises(ValueError, match="truncate requires max_bytes"):
        confined_fs.read_confined_bytes(root, big, truncate=True)
    with pytest.raises(ValueError, match="exceeds 4 bytes"):
        confined_fs.read_confined_bytes(root, big, max_bytes=4)


def _write_sparse(path: Path, prefix: bytes, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(prefix)
        handle.truncate(size)


def test_issue_202_oversized_workspace_reads_are_bounded(tmp_path: Path) -> None:
    """Issue #202: AGENTS.md, memory records, and edit never load huge files whole."""
    import tracemalloc

    from on_core._internal.actions.tools.files.edit import EDIT_MAX_FILE_BYTES, edit_file
    from on_core._internal.input.agent import (
        AGENTS_MAX_BYTES,
        AGENTS_MAX_CHARS,
        load_project_instructions,
    )
    from on_core._internal.state import memory as memory_mod
    from on_core._internal.state.constants import MEMORY_RECORD_MAX_BYTES

    ws = tmp_path / "ws"
    ws.mkdir()
    marker = f"... (truncated at {AGENTS_MAX_CHARS} characters)"

    # 1. Oversized AGENTS.md is read with a bounded prefix and truncated.
    agents = ws / "AGENTS.md"
    _write_sparse(agents, b"# rules\n", 64 * 1024 * 1024)
    tracemalloc.start()
    try:
        instructions = load_project_instructions(ws)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert instructions.startswith("# rules\n")
    assert instructions.endswith(marker)
    assert peak < 16 * 1024 * 1024

    # A multi-byte UTF-8 character cut at the byte cap still decodes.
    agents.write_bytes(b"a" * (AGENTS_MAX_BYTES - 1) + "é".encode("utf-8") * 1024)
    instructions = load_project_instructions(ws)
    assert instructions == "a" * AGENTS_MAX_CHARS + "\n\n" + marker

    # 2. Oversized memory records are skipped with a warning, never read whole.
    memories = ws / ".on-harness" / "memories"
    memories.mkdir(parents=True)
    _write_sparse(memories / "000000000000.json", b"{", 64 * 1024 * 1024)
    tracemalloc.start()
    try:
        entries, warnings = memory_mod.load_entries(memories)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert entries == ()
    assert any(
        "000000000000.json" in w and f"exceeds {MEMORY_RECORD_MAX_BYTES} bytes" in w
        for w in warnings
    )
    assert peak < 16 * 1024 * 1024

    # 3. edit rejects oversized files before reading them.
    big = ws / "big.txt"
    _write_sparse(big, b"hello\n", EDIT_MAX_FILE_BYTES + 1)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="too large to edit"):
            edit_file(str(big), "hello", "world", workspace=ws)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 16 * 1024 * 1024
    with open(big, "rb") as handle:
        assert handle.read(6) == b"hello\n"


def test_normalize_project_path_canonicalizes_below_unreadable_ancestor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #236: PermissionError on an ancestor must not abort descendant canonicalization."""
    from types import SimpleNamespace

    parent = tmp_path / "LockedParent"
    app = parent / "MyApp"
    sub = app / "SubDir"
    sub.mkdir(parents=True)

    # 1. Cross-platform simulation: ancestor scandir raises PermissionError while
    #    descendant directories remain listable on a case-insensitive filesystem.
    locked_resolved = parent.resolve()
    real_scandir = os.scandir

    def selective_scandir(path: object) -> object:
        if Path(str(path)) == locked_resolved:
            raise PermissionError("traverse-only ancestor")
        return real_scandir(path)  # type: ignore[arg-type]

    fake_os = SimpleNamespace(
        path=SimpleNamespace(
            samefile=lambda _left, _right: True,
            lexists=os.path.lexists,
        ),
        scandir=selective_scandir,
    )
    monkeypatch.setattr(persistence, "os", fake_os)
    # Without F_GETPATH (fake_os lacks os.open), the traverse-only component
    # keeps its spelling while readable descendants below it still canonicalize.
    assert persistence.normalize_project_path(parent / "MyApp" / "subdir") == str(sub.resolve())
    assert persistence.normalize_project_path(parent / "MyApp" / "subdir" / "NewDir") == str(
        sub.resolve() / "NewDir"
    )
    monkeypatch.undo()

    # 2. Real POSIX 0111 traverse-only ancestor on case-insensitive volumes (macOS APFS).
    if sys.platform != "win32":
        alias = parent / "myapp" / "subdir"
        same_fs = False
        try:
            same_fs = os.path.samefile(sub, alias)
        except OSError:
            same_fs = False
        if same_fs and sys.platform == "darwin":
            os.chmod(parent, 0o111)
            try:
                assert persistence.normalize_project_path(alias) == str(sub.resolve())
                assert persistence.normalize_project_path(alias / "NewDir") == str(
                    sub.resolve() / "NewDir"
                )
            finally:
                os.chmod(parent, 0o755)

