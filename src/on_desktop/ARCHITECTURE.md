# Desktop Architecture

`on_desktop` follows a strict **3-layer** architecture tailored to Flet 1.2's
native reactive primitives (`@ft.observable`, `ft.create_context` /
`ft.use_context`, `@ft.memo`, and Flet's batched session scheduler).

```text
bootstrap.py (Composition Root: Engine lifecycle + DesktopController + page.render(App))

  ui/         Declarative @ft.component views
              · App binds AppContexts and mounts isolated @ft.memo panes
              · Each pane subscribes only to its own Observable slice via use_context
      ▲                                            │
      │ Flet scheduler batches updates             │ user events / actions
      │ (only subscribed @ft.memo panes re-render) ▼
  state/      Single source of truth          controller/   Typed composition (no Mixins)
  · models & reducers (Flet-free)             · DesktopController (plain facade, non-Observable)
  · stores.py: domain ft.Observable slices    · sessions / workspace / settings / composer / dialogs
                                                   │
                                                   ▼
                                                on_core
```

## Layers

### 1. State (`state/`, `config.py`, `restore.py`)

- Pure, Flet-free models and reducers:
  - `ui_state.py` — immutable value models (`Page`, `SettingsPanel`,
    `ActivitySnapshot`, `SessionTab`, `ProjectItem`, `MemoryRow`, `Suggestions`,
    `ToastMessage`) and frozen snapshot slices.
  - `desktop_state.py` — immutable `DesktopState` snapshot assembled on demand.
  - `transcript.py` / `transcript_codec.py` — copy-on-write transcript reducers,
    `TranscriptStream` (with explicit `close()`), and versioned archive codec.
- `stores.py` — the single reactive bridge in `state/`. `DesktopStores` owns 8
  independent `ft.Observable` domain slices (`shell`, `theme`, `workspace`,
  `conversation`, `transcript`, `composer`, `autocomplete`, `settings`).
  - All collection fields use `tuple` or frozen dataclasses (never bare
    `list`/`dict`) so Flet passes them through in O(1) without recursive
    `ObservableList`/`ObservableDict` wrapping.
  - Each slice supports atomic multi-field `update(**changes)` and caches its
    immutable snapshot until mutated.

### 2. Controller (`controller/`)

- `DesktopController` is a plain composition root (not an `ft.Observable` and
  not a Mixin hierarchy). It never keeps duplicate mutable mirror fields —
  `DesktopStores` is the single source of truth.
- Feature responsibilities live in 5 standalone, strongly typed controllers
  sharing a small `ControllerRuntime`:
  - `session_controller.py` — session entries, typed `on_core` event routing,
    50 ms transcript streaming, 1 s activity ticker, per-session settings
  - `workspace_controller.py` — project/workspace lifecycle, tab switching,
    sidebar ordering, closing/removing sessions
  - `settings_controller.py` — preferences persistence and lazy settings
    projections (chat hot paths never query MCP/skills/permissions/memories)
  - `dialog_controller.py` — single owner of all page-level modal dialogs
    (`DialogSlot`, modal lock, tool details, connection editor, model picker,
    approvals, ask-user, link/workspace confirmations)
  - `composer_controller.py` — input binding, submission, local commands,
    declarative autocomplete state, keyboard shortcuts
  - `window.py` / `session_registry.py` / `commands.py` — window lifecycle,
    debounced resize persistence, tracked background tasks (`_TaskTracker`),
    `SessionPhase`/`SessionRegistry` state machine, and local slash commands.

### 3. View (`ui/`, `app.py`)

- `ui/context.py` provides stable Flet Contexts:
  - `ControllerCtx` holds the non-Observable `DesktopController` (action calls
    never trigger subscriptions).
  - Domain `*Ctx` providers hold the stable `ft.Observable` slices (including
    `ThemeStore`, so theme/font-size updates penetrate `@ft.memo` boundaries).
- `app.py` is a thin root shell: `App` subscribes to no hot state and mounts
  independent `@ft.memo` panes (`_SidebarPane`, `_TopBarPane`,
  `_SandboxNoticePane`, `_ContentPane`, `_ComposerPane`, `AutocompleteOverlay`,
  `ToastOverlay`).
  - 50 ms streaming updates only `_TranscriptPane`.
  - Autocomplete typing and arrow keys update only `AutocompleteOverlay`,
    keeping `ComposerInput` untouched for IME stability.
  - `ft.use_page_size` is scoped to the panes that consume viewport geometry.
- UI modules never call `page.show_dialog`, `page.pop_dialog`, `page.overlay`,
  or `on_core.Engine`/`Session` directly (enforced by `tests/test_boundaries.py`).
