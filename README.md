<div align="center">

## OnHarness — Harness the model. Own the loop.

Desktop AI agent harness built from scratch in Python. Bring your own model and let the agent work alongside you.

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white&amp;style=flat-square" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Flet-1.2%2B-02569B?style=flat-square" alt="Flet 1.2+">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991?style=flat-square" alt="OpenAI-compatible APIs">
  <img src="https://img.shields.io/badge/Shell-sandboxed-0F766E?style=flat-square" alt="Sandboxed shell">
  <img src="https://img.shields.io/badge/Features-MCP%20%C2%B7%20Skills%20%C2%B7%20Memory%20%C2%B7%20Web%20Search-0891B2?style=flat-square" alt="MCP, Skills, Memory, Web Search">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License">
  <img src="https://img.shields.io/badge/status-early%20development-orange?style=flat-square" alt="Early development">
</p>

[Features](#features) · [Getting started](#getting-started) · [Architecture](#architecture)

<br>

<img src="docs/assets/demo-result.jpg" alt="Generated pelican bicycle animation" width="860">

<br>

<img src="docs/assets/demo-home.png" alt="OnHarness desktop workspace" width="860">

<br>

<img src="docs/assets/demo-app.jpg" alt="OnHarness writing index.html" width="860">

</div>

---

## Features

| Area | Highlights |
| :--- | :--- |
| Agent loop & tools | Streaming loop with built-in file, shell, web, MCP, memory, skill, and subagent tools |
| Sandboxed permissions | Read-only `plan` mode and workspace-scoped `build` mode backed by OS sandboxes (Seatbelt / Bubblewrap / MXC) and shell `deny` / `confirm` rules |
| MCP & web search | External MCP servers plus opt-in web search and page fetch |
| Memory & skills | User & project long-term memory, project instructions, and on-demand skills |
| Subagents & hooks | Read-only `explore` subagent and app-level lifecycle hooks |
| Desktop app | Multi-conversation Flet UI with streaming transcripts and local session persistence |

---

## Getting started

Prerequisite: [Python 3.11+](https://www.python.org/downloads/)

### 1. Start the app

| macOS | Windows | Linux |
| :---: | :---: | :---: |
| `start_on_mac.command` | `start_on_win.bat` | `start_on_linux.sh` |

Or launch directly with `python start.py`.

### 2. Configure on first run

- Connection: open `Settings → Connection` and add an OpenAI-compatible provider.
- Permissions *(optional)*: customize shell rules in `Settings → Permissions`.

<details>
<summary>Manual setup (venv + pip)</summary>

1. Create a virtual environment & install dependencies

   ```bash
   # macOS / Linux
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

   ```powershell
   # Windows
   py -3 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Launch the app

   ```bash
   # macOS / Linux
   .venv/bin/python src/main.py
   ```

   ```powershell
   # Windows
   .venv\Scripts\python.exe src\main.py
   ```

</details>

<details>
<summary>Data directory layout</summary>

| Scope | Path | Contents |
| :--- | :--- | :--- |
| App data | `<repo>/.on-harness/` *(dev)* / platform user data dir *(packaged)* | `config.json`, `desktop.json`, `mcp.json`, `permissions.json`, `memories/`, `skills/`, `sessions/`, `bin/wxc-exec.exe` *(Windows)* |
| Project data | `<project>/.on-harness/` | `memories/`, `skills/` |

</details>

---

## Architecture

```text
+----------------------------------------------------------+
|                   Host / Desktop / TUI                   |
+--------------------+----------------+--------------------+
                     |                ^
   Engine / Session  |                |  events / requests
   contracts.*Input  |                |  (on_core.events)
                     v                |
+----------------------------------------------------------+
|  on_core (public API: Engine, Session, events, contracts)|
|                                                          |
|       +------------------------------------------+       |
|       |         Engine (app coordinator)         |       |
|       +--------------------+---------------------+       |
|                            | creates                     |
|                            v                             |
|       +------------------------------------------+       |
|       |      Session (conversation handle)       |       |
|       +------------------------------------------+       |
+----------------------------+-----------------------------+
                             |
                             v
+----------------------------------------------------------+
|  on_core/_internal                                       |
|                                                          |
|  primitives -> state -> actions/model -> input           |
|                             -> guards -> loop            |
|                            |                             |
|                            v                             |
|  LLM · Messages · Schemas · Memory · Tools · Permissions |
|  Skills · MCP · Hooks · Subagent · Queue · Persistence   |
+----------------------------------------------------------+
```

`on_core` is UI-agnostic and exposes `Engine`, `Session`, `events`, and `contracts` to any frontend (`src/on_desktop`, TUI, or custom host).

> Full architecture docs: [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)

---

## License

MIT — see [LICENSE](LICENSE) for details.
