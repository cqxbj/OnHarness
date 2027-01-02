"""Internal skills module: one feature in one file (data, rules, storage, entry)."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from on_core.contracts import SkillScope

from ..primitives import persistence as _persistence
from ..primitives.confined_fs import (
    ConfinedSymlinkError,
    FileTooLargeError,
    PinnedRoot,
    RootInput,
    SymlinkPathError,
    is_symlink_or_reparse,
    read_confined_bytes,
    resolve_confined_dir,
    verify_pinned_root,
)

SKILL_FILENAME = "SKILL.md"
SKILL_SCOPE_USER = SkillScope.USER
SKILL_SCOPE_PROJECT = SkillScope.PROJECT
PROJECT_SKILLS_PATH = Path(".on-harness") / "skills"
SKILL_STRUCTURE_MAX_ENTRIES = 100
SKILL_STRUCTURE_MAX_DEPTH = 4
SKILL_STRUCTURE_IGNORED_DIRS = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache"}
)


@dataclass(frozen=True, slots=True)
class SkillInternal:
    """One discovered skill exposed through the public contract."""

    name: str
    description: str
    scope: SkillScope


@dataclass(frozen=True)
class SkillMeta:
    """Parsed skill metadata used for prompt indexing."""

    name: str
    description: str
    scope: str = "unknown"


@dataclass(frozen=True)
class SkillStructure:
    """Bounded listing of a skill's bundled paths."""

    entries: tuple[str, ...]
    truncated: bool = False
    depth_truncated: bool = False


@dataclass(frozen=True, slots=True)
class SkillLoadResult:
    """Raw loaded skill document for an input-layer formatter."""

    name: str
    scope: SkillScope
    directory: Path
    structure: SkillStructure
    body: str
    body_line: int


@dataclass(frozen=True, slots=True)
class SkillFileResult:
    """Raw loaded bundled file for an input-layer formatter."""

    name: str
    scope: SkillScope
    base: Path
    file: str
    content: str


def skill_info_payload(info: SkillInternal) -> dict[str, str]:
    """Project one discovered skill to the public plain-data contract."""
    return {
        "name": info.name,
        "description": info.description,
        "scope": info.scope,
    }


FRONTMATTER_MAX_CHARS = 64_000
SKILL_NAME_MAX_CHARS = 64
_SKILL_NAME_RE = re.compile(
    rf"^[A-Za-z0-9](?:[A-Za-z0-9._-]{{0,{SKILL_NAME_MAX_CHARS - 2}}}[A-Za-z0-9_-])?$"
)
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{index}" for index in range(1, 10)}
    | {f"LPT{index}" for index in range(1, 10)}
)
SKILL_FILE_MAX_BYTES = 1_000_000


class _FrontmatterLoader(yaml.BaseLoader):
    """Recognize YAML nulls while keeping other scalars such as on and 001 as text."""

    yaml_implicit_resolvers = yaml.SafeLoader.yaml_implicit_resolvers


_FrontmatterLoader.add_constructor("tag:yaml.org,2002:null", yaml.SafeLoader.construct_yaml_null)


def split_frontmatter(text: str) -> tuple[dict[str, str], str, int]:
    """Split SKILL.md into fields, body, and the body's 1-based start line."""
    text = text.removeprefix("\ufeff")
    lines = re.split(r"\r\n?|\n", text)
    if lines[0].rstrip() != "---":
        raise ValueError("missing opening '---' frontmatter delimiter")
    closing = None
    for index in range(1, len(lines)):
        if lines[index].rstrip() == "---":
            closing = index
            break
    if closing is None:
        raise ValueError("missing closing '---' frontmatter delimiter")
    raw = "\n".join(lines[1:closing])
    if len(raw) > FRONTMATTER_MAX_CHARS:
        raise ValueError("frontmatter is too large")
    try:
        data = yaml.load(raw, Loader=_FrontmatterLoader) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid frontmatter: {exc}") from exc
    except RecursionError as exc:
        raise ValueError("frontmatter is too deeply nested") from exc
    if not isinstance(data, dict):
        raise ValueError("frontmatter must be a mapping")
    fields: dict[str, str] = {
        str(key): value for key, value in data.items() if isinstance(value, str)
    }
    body_start = closing + 1
    while body_start < len(lines) and not lines[body_start].strip():
        body_start += 1
    body = "\n".join(lines[closing + 1 :]).strip()
    return fields, body, body_start + 1


def _check_skill_name(name: str) -> None:
    if not _SKILL_NAME_RE.fullmatch(name):
        raise ValueError(
            "skill name must be 1-64 characters using letters, numbers, '.', '_' or '-'"
            " and must not end with '.'"
        )
    if name.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"skill name '{name}' is a reserved device name on Windows")


def validate_skill_fields(fields: dict[str, str], body: str, directory: Path) -> None:
    """Validate parsed SKILL.md frontmatter fields and body."""
    name = fields.get("name", "").strip()
    description = fields.get("description", "").strip()
    if not name:
        raise ValueError("frontmatter field 'name' is required")
    _check_skill_name(name)
    if name != directory.name:
        raise ValueError(f"skill name '{name}' must match directory name '{directory.name}'")
    if not description:
        raise ValueError("frontmatter field 'description' is required")
    if not body:
        raise ValueError("skill body must not be empty")


def skill_body_from_markdown(text: str, directory: Path) -> tuple[str, int]:
    """Parse and validate, returning the Markdown body and its start line."""
    fields, body, body_line = split_frontmatter(text)
    validate_skill_fields(fields, body, directory)
    return body, body_line


def parse_skill_meta(text: str, directory: Path, scope: str) -> SkillMeta:
    """Parse one SKILL.md document into prompt metadata."""
    fields, body, _line = split_frontmatter(text)
    validate_skill_fields(fields, body, directory)
    return SkillMeta(
        name=fields["name"].strip(),
        description=" ".join(fields["description"].split()),
        scope=scope,
    )


def validate_load_args(name: object, file: object, offset: object, limit: object) -> None:
    """Validate skill load arguments (raises ValueError on bad input)."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"unknown skill '{name}'")
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"unknown skill '{name}'")
    if file is not None and not isinstance(file, str):
        raise ValueError("file must be a string")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 1:
        raise ValueError("offset must be an integer >= 1")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be an integer >= 1")


DEFAULT_USER_SKILLS_DIR: object = object()


def default_skills_dir() -> Path:
    return _persistence.skills_dir()


def skill_roots(
    workspace: Path | None,
    user_skills_dir: Path | None | object = DEFAULT_USER_SKILLS_DIR,
) -> list[tuple[Path, SkillScope]]:
    roots: list[tuple[Path, SkillScope]] = []
    raw_user: Path | None = None
    if user_skills_dir is DEFAULT_USER_SKILLS_DIR:
        raw_user = default_skills_dir().expanduser()
    elif isinstance(user_skills_dir, (Path, str)):
        raw_user = Path(user_skills_dir).expanduser()
    if raw_user is not None and not is_symlink_or_reparse(raw_user):
        roots.append((raw_user, SKILL_SCOPE_USER))
    if workspace is None:
        return roots
    project_root = resolve_confined_dir(
        Path(workspace).expanduser(),
        PROJECT_SKILLS_PATH,
        allow_internal_symlinks=False,
    )
    if project_root is not None:
        roots.append((project_root, SKILL_SCOPE_PROJECT))
    return roots


def _has_visible_children(directory: Path) -> bool:
    """Return True if ``directory`` contains an entry worth listing."""
    try:
        children = list(directory.iterdir())
    except OSError:
        return False
    for child in children:
        if child.name.startswith(".") or child.name in SKILL_STRUCTURE_IGNORED_DIRS:
            continue
        if is_symlink_or_reparse(child):
            continue
        if child.is_dir() or child.is_file():
            return True
    return False


def list_skill_structure(directory: Path) -> SkillStructure:
    """Return a bounded, deterministic listing of bundled paths."""
    base = Path(directory).resolve()
    entries: list[str] = []
    queue: list[tuple[Path, str, int]] = [(base, "", 0)]
    depth_truncated = False
    while queue:
        current, prefix, depth = queue.pop(0)
        try:
            children = list(current.iterdir())
        except OSError:
            continue
        directories: list[Path] = []
        files: list[Path] = []
        for child in children:
            if child.name.startswith(".") or child.name in SKILL_STRUCTURE_IGNORED_DIRS:
                continue
            if is_symlink_or_reparse(child):
                continue
            if child.is_dir():
                directories.append(child)
            elif child.is_file():
                if depth == 0 and child.name == SKILL_FILENAME:
                    continue
                files.append(child)
        visible: list[tuple[Path, bool]] = [
            (child, True) for child in sorted(directories, key=lambda item: item.name)
        ] + [(child, False) for child in sorted(files, key=lambda item: item.name)]
        for index, (child, is_directory) in enumerate(visible):
            relative = f"{prefix}{child.name}"
            if is_directory:
                entries.append(f"{relative}/")
                if depth + 1 < SKILL_STRUCTURE_MAX_DEPTH:
                    queue.append((child, f"{relative}/", depth + 1))
                elif _has_visible_children(child):
                    depth_truncated = True
            else:
                entries.append(relative)
            if len(entries) >= SKILL_STRUCTURE_MAX_ENTRIES:
                more_visible = index + 1 < len(visible) or any(
                    _has_visible_children(queued) for queued, _prefix, _depth in queue
                )
                return SkillStructure(tuple(entries), more_visible, depth_truncated)
    return SkillStructure(tuple(entries), False, depth_truncated)


def read_bundled_file(
    skill_directory: Path,
    file: str,
    max_bytes: int,
) -> tuple[Path, bytes]:
    """Read one bundled file strictly inside ``skill_directory`` (no symlinks)."""
    if not file or Path(file).is_absolute():
        raise ValueError("file must be a relative path inside the skill directory")
    if ".." in Path(file).parts:
        raise ValueError("file escapes the skill directory")
    if is_symlink_or_reparse(skill_directory):
        raise SymlinkPathError("skill directory must not be a symlink")
    base = skill_directory.resolve()
    target = base / file
    try:
        data = read_confined_bytes(
            base,
            target,
            max_bytes=max_bytes,
            allow_internal_symlinks=False,
        )
    except PermissionError as exc:
        raise ValueError(str(exc)) from exc
    except IsADirectoryError as exc:
        raise IsADirectoryError(f"File is a directory: {file}") from exc
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File not found in skill '{file}'") from exc
    except FileTooLargeError as exc:
        raise FileTooLargeError(
            f"File is too large to read (max {max_bytes} bytes): {file}"
        ) from exc
    return base, data


logger = logging.getLogger(__name__)


def _normalize_workspace(workspace: object, *, require_absolute: bool = True) -> Path | None:
    if workspace is None:
        return None
    if isinstance(workspace, PinnedRoot):
        try:
            return verify_pinned_root(workspace)
        except PermissionError as exc:
            raise ValueError(str(exc)) from exc
    if isinstance(workspace, Path):
        raw = str(workspace)
    elif isinstance(workspace, str):
        raw = workspace.strip()
    else:
        raise ValueError("workspace must be an absolute path string")
    if not raw:
        raise ValueError("workspace must be an absolute path")
    path = Path(raw).expanduser()
    if require_absolute and not path.is_absolute():
        raise ValueError("workspace must be an absolute path")
    try:
        return path.resolve()
    except OSError:
        return path


def _resolve_directory(directory: Path | None | object) -> Path | None:
    if directory is DEFAULT_USER_SKILLS_DIR:
        return default_skills_dir()
    if directory is None:
        return None
    if isinstance(directory, (Path, str)):
        return Path(directory)
    raise ValueError("directory must be a Path or None")


def _resolved_skill_roots(
    workspace: Path | None,
    directory: Path | None | object,
) -> list[tuple[Path, SkillScope]]:
    resolved: list[tuple[Path, SkillScope]] = []
    for raw_root, scope in skill_roots(workspace, _resolve_directory(directory)):
        try:
            resolved.append((Path(raw_root).expanduser().resolve(), scope))
        except OSError:
            continue
    return resolved


def _find_skill_directory(root: Path, name: str) -> tuple[Path | None, str | None]:
    """Resolve one skill directory by its exact on-disk entry name.

    Returns ``(directory, None)`` when ``root`` has an entry named exactly
    ``name``; ``(None, existing)`` when ``root / name`` still resolves to an
    existing entry on case- or normalization-insensitive filesystems, where
    ``existing`` is the real entry name when identity lookup finds it and
    ``""`` otherwise; and ``(None, None)`` when no such path exists.
    """
    try:
        if not root.is_dir():
            return None, None
        entries = list(root.iterdir())
    except OSError as exc:
        raise ValueError(f"could not read skills directory: {exc}") from exc
    for entry in entries:
        if entry.name == name:
            return entry.absolute(), None
    candidate = root / name
    if not os.path.lexists(candidate):
        return None, None
    return None, _filesystem_entry_name(entries, candidate)


def _filesystem_entry_name(entries: Sequence[Path], candidate: Path) -> str:
    """Return the entry name sharing ``candidate``'s dev/ino, else ``""``."""
    try:
        candidate_stat = os.lstat(candidate)
    except OSError:
        return ""
    if not candidate_stat.st_ino:
        return ""
    for entry in entries:
        try:
            entry_stat = os.lstat(entry)
        except OSError:
            continue
        if os.path.samestat(entry_stat, candidate_stat):
            return entry.name
    return ""


def entries(
    workspace: RootInput | None = None,
    *,
    warnings: list[str] | None = None,
    directory: Path | None | object = DEFAULT_USER_SKILLS_DIR,
) -> tuple[SkillInternal, ...]:
    """Return discovered user skills plus project skills for workspace."""
    workspace_path = _normalize_workspace(workspace, require_absolute=False)
    found: dict[str, SkillInternal] = {}
    for root, scope in _resolved_skill_roots(workspace_path, directory):
        try:
            if not root.is_dir():
                continue
            directories = sorted(root.iterdir(), key=lambda item: item.name)
        except OSError:
            continue
        for entry in directories:
            if entry.name.startswith(".") or is_symlink_or_reparse(entry) or not entry.is_dir():
                continue
            skill_md_path = entry / SKILL_FILENAME
            try:
                text = _read_skill_md(root, skill_md_path)
                if text is None:
                    continue
                meta = parse_skill_meta(text, entry, scope)
                skill = SkillInternal(meta.name, meta.description, scope)
            except (OSError, UnicodeError, ValueError) as exc:
                logger.warning("skill %s skipped: %s", skill_md_path, exc)
                if warnings is not None:
                    warnings.append(f"skills/{entry.name}: {exc}; skipped")
                continue
            found[skill.name] = skill
    return tuple(found[name] for name in sorted(found))


def load_skill(
    name: str,
    workspace: RootInput | None = None,
    *,
    file: str | None = None,
    directory: Path | None | object = DEFAULT_USER_SKILLS_DIR,
) -> SkillLoadResult | SkillFileResult:
    """Load one skill body or one of its bundled files as raw data."""
    validate_load_args(name, file, 1, 1)
    workspace_path = _normalize_workspace(workspace, require_absolute=False)
    errors: list[Exception] = []
    for root, scope in reversed(_resolved_skill_roots(workspace_path, directory)):
        try:
            skill_directory, _collision = _find_skill_directory(root, name)
        except ValueError:
            # Unreadable root: skip it rather than failing the whole lookup.
            continue
        if (
            skill_directory is None
            or is_symlink_or_reparse(skill_directory)
            or not skill_directory.is_dir()
        ):
            continue
        try:
            text = _read_skill_md(root, skill_directory / SKILL_FILENAME)
            if text is None:
                continue
            body, body_line = skill_body_from_markdown(text, skill_directory)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(exc)
            continue
        if file is not None:
            base, data = read_bundled_file(skill_directory, file, SKILL_FILE_MAX_BYTES)
            if b"\x00" in data:
                raise ValueError(f"Cannot read binary file: {file}")
            content = data.decode("utf-8", errors="replace")
            return SkillFileResult(
                name=name,
                scope=scope,
                base=base,
                file=file,
                content=content,
            )
        structure = list_skill_structure(skill_directory)
        return SkillLoadResult(
            name=name,
            scope=scope,
            directory=skill_directory,
            structure=structure,
            body=body,
            body_line=body_line,
        )
    if errors:
        raise errors[-1]
    raise ValueError(f"unknown skill '{name}'")


def reload_skills(
    workspace: RootInput | None = None,
    *,
    directory: Path | None | object = DEFAULT_USER_SKILLS_DIR,
) -> tuple[str, ...]:
    """Re-scan skill files from disk and return skipped-entry warnings."""
    warnings: list[str] = []
    entries(workspace, warnings=warnings, directory=directory)
    return tuple(warnings)


def _read_skill_md(root: Path, skill_file: Path) -> str | None:
    """Read ``SKILL.md`` strictly inside ``root``; return ``None`` if absent.

    Translates confinement ``PermissionError`` (symlinks / escapes) into
    ``ValueError`` to preserve the module's existing error contract.
    """
    try:
        data = read_confined_bytes(
            root,
            skill_file,
            max_bytes=SKILL_FILE_MAX_BYTES,
            allow_internal_symlinks=False,
        )
    except FileNotFoundError:
        return None
    except ConfinedSymlinkError as exc:
        raise SymlinkPathError(str(exc)) from exc
    except PermissionError as exc:
        raise ValueError(str(exc)) from exc
    return data.decode("utf-8")
