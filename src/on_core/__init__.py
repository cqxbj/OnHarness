"""OnHarness core: minimal public entry point for all frontends and hosts.

Frontends depend on ``Engine`` (app coordinator), ``Session`` (one coding
conversation), ``events`` (typed event dataclasses used by frontends / hook
handlers), ``contracts`` (public enums, read-only outputs, input specs, and
interactive request/response dataclasses), and ``__version__``. Simple values
(warnings, paths, counts) stay plain Python built-ins.
"""

from . import contracts, events
from .engine import Engine
from .session import Session
from .version import __version__

__all__ = [
    "__version__",
    "Engine",
    "Session",
    "contracts",
    "events",
]
