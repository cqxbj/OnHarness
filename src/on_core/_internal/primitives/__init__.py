"""Primitives layer: pure, domain-agnostic OS, filesystem, and async primitives.

Zero business domain logic (Python standard library only):
- confined_fs.py: root-pinned, symlink/TOCTOU-safe bounded filesystem I/O
- persistence.py: `.on-harness/` path layout (``DataPaths``) and atomic
  JSON/text read-write primitives shared by every domain store above
- shell_env.py: cached login-shell environment snapshot for subprocesses
- tasks.py: generic in-memory background asyncio task registry
"""
