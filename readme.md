# Artificial Life

A project on developing an all rounder AI and actually trying to have its own thought process and be usable for future data and not just past.

## Overview

An always-on desktop AI agent for Windows, with each part modelled on how a living organism works. It watches the screen and camera, listens and speaks, controls the PC, and runs its own cycles of idling, curiosity, sleep and dreaming. Reasoning uses Groq-hosted Llama models, with a local fallback when they fail.

`main.py` starts `AgentController` (`agent.py`), which builds every subsystem and hands them to `CognitiveBrain` (`brain.py`), a tick loop with five states: idle, listening, executing, conversing and sleeping.

## Features

| Area | Folder | What it does |
|---|---|---|
| Senses | `image_processing.py`, `voice_recognition.py`, `tts.py` | YOLO object detection, speech-to-text, Kokoro text-to-speech |
| Perception | `perception/` | Screen, camera, audio, system sensors, user idle monitor |
| World state | `world_state.py` | One shared model of what is happening now |
| Memory | `memory/` | Short-term, episodic, semantic, vector and knowledge-graph memory, with compression |
| Associative memory | `pcmdb/` | PCMDB: memories as sparse cue graphs, recalled probabilistically from partial cues and reconstructed by pattern completion (no LLM) |
| Emotion | `emotion/` | Personality, mood and emotion that shape behaviour |
| Reasoning | `reasoning/` | Planner, LLM action policies, scheduler |
| Safety | `decision/` | Rates every action and allows it, asks first, or blocks it |
| Action | `automation/`, `action/` | Browser (Selenium), desktop (pyautogui), app, camera and Office control |
| Learning | `learning/` | Experience logging, datasets, training, skill graph, rewards, sleep-time training |
| Cognition | `cognition/`, `curiosity/` | Attention, dreaming, dialogue tracking, notifications, preferences, self-set goals |

## Getting Started

### Prerequisites
- Windows (desktop control, idle monitor and Office control are Windows-only)
- Python 3.10+
- A Groq API key in `.env` as `GROQ_API_KEY`

### Installation

```bash
git clone <repository-url>
cd artificial_life
pip install -r requirements.txt
pip install ./pcmdb/engine            # the memory engine; needs Rust (https://rustup.rs)
```

## Automation Agent (run tasks)

`run_task.py` gives the agent a task in plain language and it does it with tools, step by step, then reports the result:

```bash
python run_task.py "find the 5 largest files in my Downloads folder"
python run_task.py "write a markdown report of this PC's hostname, Windows version and free disk space to report.md"
python run_task.py "open Notepad and type a shopping list: eggs, milk, bread"
python run_task.py "use the browser: go to duckduckgo.com, search for pywinauto and tell me the first result"
python run_task.py            # interactive: type one task after another
```

What it can use (`automation/tools.py`):

| Kind | Tools |
|---|---|
| System | `run_shell` (PowerShell), `open_app`, `open_url`, clipboard, `wait` |
| Files | `list_dir`, `read_file`, `write_file` |
| Web | `web_search`, `fetch_url` (fast, no browser) |
| Browser | `browser_open/search/read/click/type/press/scroll/back` (controls a real Chrome) |
| Desktop | `list_windows`, `focus_window`, `window_controls` + `click_control` (Windows UI Automation, including dialogs, with `sequence` for several clicks), `set_text` (fill one field and check it), `scroll`, `window_action` (close/minimize/maximize/restore), `wait_for`, `drag`, `type_text`, `press_keys`, `click`, `screen_read` + `click_text` (OCR), `look_at_screen` (vision model) |
| Office | `excel_read`, `excel_write` (cells, formulas), `word_read`, `word_write`: direct through Office's COM interface, no clicking |

Safety (every action is checked before it runs):

- **Runs immediately:** read-only shell commands (`Get-ChildItem`, `git status`, `Get-PSDrive C | Select-Object ...`), reading ordinary files, creating new files, web lookups, GUI actions.
- **Asks you first:** any other shell command, overwriting or appending to an existing file, opening a script or a program by its path, typing or pressing keys in a terminal or the Run dialog, reading files that usually hold secrets (`.env`, SSH keys...), and local-network addresses. After it has read such a file, everything it sends to the web asks too, until the task ends. `--yes` approves all of these automatically, so use it only for tasks you trust.
- **Always blocked:** destructive commands (`rm -rf`, `Remove-Item -Recurse`, `format C:`, `shutdown`, `Stop-Process`...) dangerous hotkeys (`Win+L`, `Alt+F4`), and web addresses or searches containing a known key.
- Typing and key presses must name their target window; the agent refuses to type if it can't bring that window to the front.
- Every tool call and its result is logged to `logs/task_agent.log`.
- Closing a window, clicking an Exit/Quit menu item, saving over an existing Office file and replacing a Word document's text all ask first. Secrets (AWS keys, API keys, tokens, private keys, `NAME_KEY=value` lines) are masked in every tool result before it reaches the model.

These checks catch mistakes and simple tricks; they are not a sandbox. Clicking around in apps can still have side effects, so watch it on tasks that matter.

Speed: on Groq's free tier (8,000 tokens a minute) a step can wait for the quota, so a desktop task takes 1–3 minutes. Browser and Office tools are only sent to the model when the task mentions them (`enable_tools` loads them mid-task), and gpt-oss runs with low reasoning effort (`AGENT_REASONING_EFFORT=medium` for harder tasks). `AGENT_MAX_STEPS` sets the step limit (default 40).

Limits: apps running as administrator (Task Manager, installers, UAC prompts) can't be controlled by a normal-privilege agent. Apps without UI Automation support (games, many canvas or Java apps) fall back to OCR and the vision model, which is slower and less exact.

The full agent (`main.py`, `text_mode.py`) uses the same TaskAgent for requests like "do X on my computer"; it speaks the answer and asks permission out loud (reply yes/no). Set `AGENT_EXECUTOR=legacy` to use the old screen-clicking executor instead.

**Groq free tier:** long tasks can hit the per-minute token limit. The agent then switches to `GROQ_FAST_MODEL` (separate quota) for the rest of the task, which is quicker but less careful.

### Usage

```bash
python main.py
```

Text-only test mode (no voice input):

```bash
python text_mode.py
```

Desktop chat window:

```bash
python gui.py
```

### Choosing models

Model names live in `config.py`. Override them without editing code:

```powershell
$env:GROQ_TEXT_MODEL = "openai/gpt-oss-120b"
$env:GROQ_FAST_MODEL = "openai/gpt-oss-20b"
$env:GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
$env:GROQ_AGENT_MODEL = "openai/gpt-oss-120b"   # drives run_task.py
```

### Running tests

```bash
pip install -r requirements-test.txt   # small set, enough for the unit tests
pip install ./pcmdb/engine             # needs Rust; its own tests: cargo test (in pcmdb/engine)
pytest
```

`requirements-dev.txt` installs everything plus pytest. GitHub Actions runs the unit tests on Windows and starts the demo image on Linux for every push to `main` or `development` and every pull request.

Unit tests replace pyautogui with a no-op stub (see `tests/conftest.py`), so they never move your mouse. The Office integration test runs only on Windows with `RUN_INTEGRATION=1`.

## Associative Memory (PCMDB)

`pcmdb/` is a new kind of memory store: the **Probabilistic Cognitive Memory Database**. It doesn't store whole memories and fetch them by similarity. It stores sparse, weighted **cues** (people, things, places, feelings, times) and the links between them, then works out which memory a partial cue most likely refers to. Its research core is **PCGM** (Probabilistic Cue Graph Memory). It is a database of its own: the engine in `pcmdb/engine` (Rust) has its own log, snapshots and crash recovery and uses no other database. See [`pcmdb/DESIGN.md`](pcmdb/DESIGN.md) for how PCGM and PCMDB differ and for the maths.

- **Recall:** cue matching (exact or fuzzy) → evidence per memory, shared with the memories just before and after it → a posterior with a "no memory matches" option, so weak cues give "I don't remember" instead of a wrong guess. On real conversations (LoCoMo) it finds more of the evidence than BM25: 67% against 61% in the top 10.
- **Strength:** memories that are recent, used often or important are kept longest (ACT-R base-level activation). Recalling a memory strengthens it.
- **Consolidation (during sleep):** links decay, near-duplicates merge, raw text older than 7 days is dropped (the memory becomes cue-only), and weak memories are forgotten.
- **Reconstruction:** mathematical pattern completion. Every cue of the remembered event gets a probability (combining the recall posterior and the association graph) and is marked as supported or inferred.
- **No LLM inside.** The agent's LLM is a consumer: it reads what PCMDB recalls and writes the reply.

The agent stores conversations, task episodes, facts, preferences and knowledge in it, and adds what each input "reminds it of" to its decision and planning prompts. It also sends its current emotion as a cue, which gives mood-congruent recall. Set `PCMDB_ENABLED=0` to switch it off.

The engine has to be built once, which needs [Rust](https://rustup.rs) (the Docker images do this themselves). Without it the agent runs with PCMDB switched off.

Try it with the MQL (Memory Query Language) shell:

```bash
pip install ./pcmdb/engine                          # build the engine; again after changing it
python -m pcmdb                                     # shell on the agent's memory
python -m pcmdb STORE Priya is a doctor in Mumbai IMPORTANCE 0.9
python -m pcmdb RECALL doctor in mumbay RECONSTRUCT  # typo-tolerant, partial cues
python -m pcmdb PREDICT making coffee
python -m pcmdb.bench                               # benchmark vs vector retrieval
python -m pcmdb.bench_locomo locomo10.json          # benchmark on real conversations
python -m pcmdb.server --root stores --add-key ann  # HTTP server with a store per user
```

Operations: `STORE`, `RECALL`, `ASSOCIATE`, `CONSOLIDATE`, `FORGET`, `PREDICT`, plus `GET` and `STATS`. In `text_mode.py`, `/recall <cues>` and `/mql <query>` do the same while the agent runs. Only one process can write to a store, so the shell opens it read-only while the agent is running.

Without `sentence-transformers` installed, cues match by spelling (typos and word forms). With it installed, they also match by meaning ("novel" ~ "book").

## Avatar Runtime (Desktop Overlay + VTube Studio Bridge)

The avatar runtime lives in `avatar/`. **It is currently disconnected** in `agent.py` (`self.avatar = None`) to avoid interference, so the steps below apply once it is re-enabled.

- Desktop overlay: transparent, always-on-top, optional click-through.
- VTube Studio bridge: WebSocket sender for expression/parameter updates.
- Lip movement: text-driven viseme updates synced to TTS speech lifecycle.

### Using The Default VTube Studio Model

You do not need to download a custom model yet.

1. Install and open VTube Studio.
2. Load the built-in sample/default model inside VTube Studio.
3. Start this agent with `AVATAR_VTS_ENABLED=1`.
4. When VTube Studio asks to allow the plugin, approve it.

The current bridge will drive whichever model is currently loaded in VTube Studio.
By default it only uses generic parameters such as mouth open, mouth form, smile, eye open, and angle, so custom expression files are not required.

### Quick controls

- Right-click the overlay to toggle interactive mode vs click-through mode.
- Global toggle hotkey: `Ctrl+Alt+V` (Windows).
- Keep VTube Studio running on `ws://127.0.0.1:8001` (default).
- On first connect, VTube Studio may ask to allow plugin authentication.
- Toggle interaction mode ON, then drag the avatar with left mouse to reposition.

### Environment flags

Set these before launch (PowerShell example):

```powershell
$env:AVATAR_ENABLED = "1"
$env:AVATAR_OVERLAY_ENABLED = "1"
$env:AVATAR_VTS_ENABLED = "1"
$env:AVATAR_OVERLAY_TOPMOST = "1"
$env:AVATAR_OVERLAY_CLICK_THROUGH = "1"
$env:AVATAR_ASSET_DIR = "avatar_assets"
$env:AVATAR_HOTKEY_TOGGLE = "CTRL+ALT+V"
$env:AVATAR_OVERLAY_STATE_PATH = "memory_store/avatar_overlay_state.json"
$env:AVATAR_LOW_FPS = "30"
python main.py
```

Useful optional settings:

- `AVATAR_OVERLAY_SIZE` (default `300`)
- `AVATAR_OVERLAY_X` / `AVATAR_OVERLAY_Y` (default `40`/`40`)
- `AVATAR_ASSET_DIR` (default `avatar_assets`)
- `AVATAR_HOTKEY_TOGGLE` (default `CTRL+ALT+V`)
- `AVATAR_OVERLAY_STATE_PATH` (default `memory_store/avatar_overlay_state.json`)
- `AVATAR_VTS_HOST` / `AVATAR_VTS_PORT` (default `127.0.0.1`/`8001`)
- `AVATAR_VTS_EXPRESSION_MAP` (optional JSON map: emotion -> expression file)

Example expression map in PowerShell:

```powershell
$env:AVATAR_VTS_EXPRESSION_MAP = '{"amusement":"amused.exp3.json","frustration":"angry.exp3.json"}'
```

## Current System Architecture

This is the current system architecture on which this is being built, it is subjected to change as more features and improvements are done in future.

```mermaid
graph TB
    subgraph IO["Layer 1: Input/Output"]
        EYES["Eyes<br/>ObjectDetection"]
        EARS["Ears<br/>SpeechRecognition"]
        MOUTH["Mouth<br/>TextToSpeech"]
        WEB["Web Support"]
    end

    subgraph PERCEPTION["Layer 2: Perception"]
        SCREEN["Screen Perception<br/>OCR + Diff Detection"]
        CAMERA["Camera Perception<br/>Face/Object Detection"]
        AUDIO["Audio Perception<br/>Sound Analysis"]
        SYSTEM["System Perception<br/>CPU/Memory/Battery"]
        IDLE["Idle Monitor<br/>User Activity Tracking"]
        PM["PerceptionManager<br/>Coordinator"]
    end

    subgraph MEMORY_LAYER["Layer 3: Memory"]
        ST["Short-term<br/>Recent Events"]
        EPISODIC["Episodic<br/>Goal Outcomes"]
        SEMANTIC["Semantic<br/>Facts & Knowledge"]
        VECTOR["Vector Memory<br/>Embeddings"]
        MEMORY["MemorySystem<br/>Coordinator"]
    end

    subgraph UNIFIED["Layer 4: Unified World Model"]
        WSM["WorldStateManager<br/>Unified Reality"]
    end

    subgraph EMOTION["Layer 5: Emotion & Personality"]
        PERSONALITY["Personality Model"]
        MOOD["Mood Engine"]
        EMOTION_ENG["Emotion Engine"]
        BEHAVIOR["BehaviorController"]
    end

    subgraph REASONING["Layer 6: Reasoning & Planning"]
        REASONER["ReasoningEngine<br/>Goal Planning"]
        PLANNER["Hierarchical Planner"]
        POLICIES["Policies"]
    end

    subgraph LEARNING["Layer 7: Learning & Self-Improvement"]
        EXP_LOG["ExperienceLogger<br/>Goal Outcomes"]
        DATASET["DatasetBuilder"]
        TRAINER["ModelTrainer"]
        COMPRESSOR["MemoryCompressor<br/>Long-term Consolidation"]
        SELF_IMPROVE["SelfImprover<br/>Strategy Learning"]
        SKILL_GRAPH["SkillGraph<br/>Capability Tracking"]
        REWARD["RewardEngine<br/>Multi-dim Signals"]
        NIGHTLY["NightlyTrainer<br/>Sleep Learning"]
    end

    subgraph COGNITION["Layer 8: Cognition & Autonomy"]
        CURIOSITY["CuriosityEngine<br/>Goal Generation"]
        ATTENTION["AttentionSystem<br/>Focus Management"]
        DREAM["DreamEngine<br/>Memory Consolidation"]
        DIALOGUE["DialogueStateTracker<br/>Conversation"]
        NOTIF["NotificationEngine"]
        PREF["PreferenceLearner"]
        BRAIN["CognitiveBrain<br/>Main Loop"]
    end

    subgraph ACTION["Layer 9: Action Execution"]
        EXECUTOR["AutomationExecutor<br/>Browser + Desktop"]
        BACKGROUND["BackgroundTaskManager<br/>Async Goals"]
    end

    subgraph RUNTIME["Layer 10: Runtime & Persistence"]
        CHECKPOINT["StateCheckpoint<br/>Brain State"]
        HEALTH["HealthMonitor<br/>System Health"]
        AVATAR["Avatar Runtime<br/>VTube Studio Bridge"]
    end

    %% Data Flow
    EYES --> PM
    EARS --> PM
    CAMERA --> PM
    AUDIO --> PM
    SYSTEM --> PM
    IDLE --> PM
    WEB --> PM

    PM --> SCREEN
    PM --> CAMERA
    PM --> AUDIO
    PM --> SYSTEM

    SCREEN --> WSM
    CAMERA --> WSM
    AUDIO --> WSM
    SYSTEM --> WSM

    MEMORY --> WSM
    ST --> MEMORY
    EPISODIC --> MEMORY
    SEMANTIC --> MEMORY
    VECTOR --> MEMORY

    WSM --> BRAIN
    EMOTION --> BRAIN
    REASONING --> BRAIN
    BEHAVIOR --> BRAIN
    CURIOSITY --> BRAIN
    ATTENTION --> BRAIN
    DREAM --> BRAIN

    PERSONALITY --> MOOD
    MOOD --> EMOTION_ENG
    EMOTION_ENG --> BEHAVIOR

    BRAIN --> EXECUTOR
    BRAIN --> BACKGROUND
    EXECUTOR --> EXP_LOG
    BACKGROUND --> EXP_LOG

    EXP_LOG --> DATASET
    EXP_LOG --> COMPRESSOR
    DATASET --> TRAINER
    TRAINER --> SELF_IMPROVE
    SELF_IMPROVE --> REWARD
    REWARD --> SKILL_GRAPH
    SKILL_GRAPH --> CURIOSITY
    MEMORY --> DREAM
    DREAM --> NIGHTLY
    NIGHTLY --> MEMORY

    BRAIN --> DIALOGUE
    BRAIN --> NOTIF
    BRAIN --> PREF
    BRAIN --> MOUTH

    BRAIN --> CHECKPOINT
    BRAIN --> HEALTH
    BRAIN --> AVATAR
```

## Idle-Aware Behavior & Scheduled Tasks

The agent respects your activity and won't interrupt your work with foreground browsing or information gathering.

### How it works

1. **User Activity Monitoring** (Windows only)
   - The agent tracks keyboard + mouse input to determine your activity level
   - Idle threshold: **1 hour of no input** = user is idle

2. **Autonomous Work**
   - The agent only starts its own **curiosity goals** after you have been idle for **an hour**. They run in the foreground (browsing, collecting information).
   - While you are active it only observes and thinks.

3. **Scheduled goals** ("every day at 9, ...")
   - They run on a background thread, so you can keep talking to the agent.
   - Only one goal uses the computer at a time. If you ask for something while a scheduled goal is running, it starts when that goal is done.
   - Goals that are due together run one after another.

4. **Permission questions** are asked out loud and in the console. Only a yes given *after* the question counts; no answer within a minute means no.

### Checking agent activity

```bash
python text_mode.py
you> /status
```

This prints the brain state, mood and current goal.
