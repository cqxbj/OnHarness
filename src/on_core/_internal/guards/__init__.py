"""Guardrails layer.

Owns security enforcement, permission policy, and lifecycle guardrails:
- permissions.py: mode table, shell wildcard matcher, and 5-step decision engine
- permissions_store.py: permissions.json I/O and stat cache
- hooks.py: app-global lifecycle hooks with veto and error isolation
- sandbox.py: OS-level shell sandbox facade dispatching to `_sandbox_macos.py`
  (Seatbelt), `_sandbox_linux.py` (Bubblewrap), and `_sandbox_windows.py` (MXC)
"""
