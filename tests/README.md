# OnHarness Test Suite (CI-ready)

Focused, deterministic, offline tests covering `on_core` and `on_desktop`
(intentionally excludes the gitignored `on_tui/` prototype).

## Layout

| File | What it protects |
| --- | --- |
| `test_architecture.py` | 6-layer downward-only imports, single-file feature modules, tool/prompt isolation |
| `test_boundaries.py` | Minimal public API (`Engine`, `Session`, `events`, `contracts`, `__version__`), frontend boundaries |
| `test_engine_modes.py` | `Engine(data_dir)`, local persistence, lifecycle, `subscribe()`, `SettingsDomain` |
| `test_connections.py` | Provider presets, CRUD, duplicate-name errors, blank-key edit preservation, `set_connection` / `set_ephemeral_connection` / `reset_connection`, busy deferral |
| `test_permissions.py` | `trust`/`confirm`/`plan` matrix, shell wildcard rules and precedence, exact `session_allow_key` scoping, serialized parallel `CONFIRM` + `allow_session` re-evaluation, store/preview, legacy archive/MCP compatibility, `memory_write` scope resolution |
| `test_sandbox.py` | Cross-platform shell sandbox facade (`ON_HARNESS_SANDBOX=off`), macOS Seatbelt / Linux Bubblewrap / Windows MXC probing, wrapping, HTTP Range installer, and real-host isolation tests |
| `test_project_store.py` | Per-project store layout, normalization/order, payload/manifest rollback, corrupt/symlink guards, delete/remove ordering, and Engine integration |
| `test_session_persistence.py` | `SessionArchive` round-trip, per-project store commit ordering, corrupt-record skipping, missing-workspace restore, `TurnQueue` wakeup/cancel/`local_command`, closed tombstone |
| `test_tasks.py` | Background `TaskRegistry` lifecycle, concurrency caps, `<task-result>` delivery, `manage_tasks` tool inspect/cancel, and turn/compaction integration |
| `test_context_and_turn.py` | Full turn streaming events, `tool_args` deep copy, `id=None` index tracking, cancel salvage, prompt-cache `<harness-notice>`, compaction, checklist lifecycle |
| `test_llm.py` | Streaming chunk assembly, DeepSeek reasoning replay, transient retry & `Retry-After`, retired HTTP client draining |
| `test_tools_and_safety.py` | `read`/`write`/`edit`/`glob`/`grep`, CRLF, edit errors, output spill, shell timeout, `web_fetch` SSRF/redirect/downgrade guards |
| `test_host_tools.py` | Removed host-tool API guard |
| `test_extensions.py` | Hooks (veto, prepend, error ring, remove), Memory (`user`/`project`, dedup, `subscribe()`), Skills (override, separate data dirs), MCP spec/meta-tools/permissions |
| `test_desktop_host.py` | `DesktopController` with `Engine()`, memory cache invalidation, `AskUser`/`Confirm` modal serialization, `transcript_codec` round-trip |
| `test_desktop_ui.py` | Headless Flet component regression: MCP form drafts survive re-renders and save the edited values |

## Running

```bash
bash tests/run.sh all   # pytest + ruff
bash tests/run.sh test  # pytest only
bash tests/run.sh lint  # ruff only
```
