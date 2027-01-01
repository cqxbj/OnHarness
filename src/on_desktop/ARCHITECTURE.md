# Desktop Architecture

`on_desktop` follows a small **Model + Observable Controller + Declarative View**
architecture (unidirectional data flow), using Flet 1.2's native state model.
There is no separate Store layer, no ViewModel interfaces, and no custom
subscription hooks.

```text
View (ui/, Flet @component)
  │  user events / callbacks
  ▼
DesktopController (controller/, Flet Observable)
  │  Engine / Session / page / OS side effects
  ▼
DesktopState snapshot (state/desktop_state.py)
  │  immutable named state slices
  ▼
Flet auto-subscription (controller passed to App as a component argument)
```

## Layers

### Model (`on_core`, `config.py`, `restore.py`, `state/`)

- `on_core` owns the agent runtime (`Engine`, `Session`), persistence, and
  typed events/contracts. Desktop imports only the `on_core` root package.
- `state/` contains passive, Flet-free desktop data models and pure reducers:
  - `ui_state.py` — small view-state slices (`ShellState`, `WorkspaceViewState`,
    `ConversationViewState`, `ComposerViewState`, `SettingsViewState`) plus
    shared item/activity/suggestion models. There is intentionally no single
    all-in-one UI state object.
  - `desktop_state.py` — the immutable `DesktopState` snapshot composing those
    slices with the active transcript and persisted preferences.
  - `transcript.py` / `transcript_codec.py` — transcript reducers and the
    versioned archive codec.
- `config.py` persists desktop preferences; `restore.py` restores archives.

### Controller (`controller/`)

- `DesktopController` is the root application controller. It subclasses Flet's
  native `ft.Observable` and owns the current immutable `DesktopState` snapshot
  (`controller.state`). Updating a slice replaces the snapshot and calls
  `notify()`; Flet automatically re-renders components that received the
  controller as an argument.
- Feature responsibilities are split into cohesive mixin modules that share
  the controller's single state:
  - `session_controller.py` — session entries, transcript events, activity,
    per-session settings, busy lifecycle
  - `workspace_controller.py` — project/workspace opening, tab switching,
    closing and removing sessions
  - `settings_controller.py` — settings mutations and engine projection caches
  - `dialog_controller.py` — approvals, ask-user prompts, link/workspace/model
    dialogs, modal serialization
  - `composer_controller.py` — composer submission, autocomplete, shortcuts
  - `window.py` / `commands.py` — window/OS helpers and desktop-local commands
  - `session_registry.py` — `SessionEntry`/`SessionRegistry` lifecycle state
- Controllers update controller state; they never register UI setters or mirror
  view state. Dialogs still use Flet's imperative page overlay via `ui/dialogs`,
  which is an intentional exception for page-level modals.

### View (`ui/`)

- `ui/` contains declarative `@ft.component` functions and pure control
  builders. Feature components are grouped by area:
  - `shell/` — top bar and sidebar
  - `chat/` — transcript, composer, status bar, dropdown, task/checklist panels
  - `dialogs/` — modal builders (`DialogSlot`, approvals, model picker)
  - `settings/` — settings page and its panels
  - `theme.py`, `widgets.py`, `hooks.py` — shared design tokens, widgets, and
    hooks (`use_hover`)
- `App` receives the controller and reads `controller.state`; Flet subscribes
  it automatically because the controller is Observable. Local component state
  is limited to ephemeral UI concerns (form drafts, hover, expanded panels,
  status text). Layout width and composer height use Flet's `ft.use_page_size`
  hook directly instead of storing viewport values.

## Runtime flow

`bootstrap.py` owns the process-level `Engine` singleton, startup restoration,
and mounting `DesktopController` + `App`. `app.py` is the declarative root View
and contains no business logic; it forwards user events to controller methods.
