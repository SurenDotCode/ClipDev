# ClipDev

Local-first AI video clipping terminal application (TUI) that turns long-form streams and local video files into verified 9:16 (1080×1920) vertical clips with scene-aware dynamic face tracking, word-highlighted captions, and optional mood-matched background music.

## One-Line Quickstart (Planned)

> **Note:** The remote installer scripts (`install.ps1` and `install.sh`) are not yet added to the repository. Once added, ClipDev can be installed and launched with a single command:

### Windows (PowerShell)
```powershell
irm https://raw.githubusercontent.com/SurenDotCode/ClipDev/main/install.ps1 | iex
```

### macOS & Linux
```bash
curl -fsSL https://raw.githubusercontent.com/SurenDotCode/ClipDev/main/install.sh | bash
```

What the installer does:
1. Checks for `git` and `uv` (offers the official user-level `uv` install if missing).
2. Clones (or updates via `git pull`) `SurenDotCode/ClipDev` into a user directory (e.g. `%LOCALAPPDATA%\ClipDevApp` on Windows, `~/.local/share/ClipDevApp` on macOS/Linux) — without touching user data or clips under `<CLIPDEV_HOME>`.
3. Runs `start.bat` (Windows) or `./start.sh` (macOS/Linux) to prepare `.venv`, check dependencies, and launch the TUI.

*Security tip: always review remote scripts before running them, or pin to a release tag once published.*

## Quickstart

### Windows (natively verified)
```bat
start.bat
```

Useful commands:
```bat
start.bat setup     # Prepare environment & run diagnostics
start.bat doctor    # Inspect hardware, tools, storage & local models
start.bat repair    # Repair Python environment (preserves all user data)
```

### macOS & Linux (launcher implemented; path/setup unit-tested, not natively verified here)
```bash
chmod +x start.sh
./start.sh
./start.sh doctor
```

### Direct CLI (installed environment)
```bash
uv run clipdev
uv run clipdev doctor
uv run clipdev doctor --json
uv run clipdev --help
```

## System Requirements

- **Python**: `>=3.11, <3.15` (managed automatically by `uv`; current Windows reference uses Python `3.14.7`)
- **uv**: package & virtual environment manager ([docs.astral.sh/uv](https://docs.astral.sh/uv/))
- **FFmpeg & FFprobe**: `winget install Gyan.FFmpeg` (Windows), `brew install ffmpeg` (macOS), `apt install ffmpeg` (Linux)
- **Ollama** (optional, required for local KEEP/SKIP evaluation): [ollama.com](https://ollama.com) → `ollama serve` and `ollama pull llama3.2:3b`
- **Node.js or Deno** (optional, recommended for YouTube format extraction): passed automatically to `yt-dlp --js-runtimes`
- **Hardware**: CPU-only works (defaults to Whisper `base` INT8 on CPU; tested on 8-thread 16 GB RAM Windows laptop). No GPU required.

## Storage Locations

Override anytime with the **`CLIPDEV_HOME`** environment variable. All caches (`HF_HOME`), temp files (`TEMP`/`TMP`), logs, vision models, and generated clips stay inside this directory — never inside the source repo.

- **Windows**: `D:\ClipDevData` when `D:\` exists, otherwise `%LOCALAPPDATA%\ClipDev`
- **macOS**: `~/Library/Application Support/ClipDev`
- **Linux**: `$XDG_DATA_HOME/clipdev` (default `~/.local/share/clipdev`)

Subdirectories: `cache/`, `output/<video_id>/batch_<N>/clips/`, `logs/clipdev.log`, `models/hf/` (Whisper), `models/vision/` (YuNet), `tmp/`, `config/settings.yaml`, and `music/{hype,funny,tense,chill}/`.

## First-Run & Workflow

1. Run `start.bat` (or `./start.sh`) — prepares `.venv` via `uv sync` from `pyproject.toml` + `uv.lock` without downloading large AI models automatically.
2. Run `start.bat doctor` to verify FFmpeg, FFprobe, yt-dlp, JS runtime, storage space, Ollama service/model, Whisper cache, and YuNet model.
3. Choose **Enter Video / Stream URL** or **Select Local Video File** (metadata-only inspection).
4. Pick a **one-hour batch** (internal boundaries use 2-minute overlap; candidate midpoints prevent duplicates).
5. Confirm or override the detected **content profile** (`Podcast`, `Facecam Stream`, `Gameplay`, `Talking Head`).
6. Active jobs survive navigating away from `ProcessingScreen`; click the running batch again to reconnect. Cancel cleanly transitions `RUNNING → CANCELLING → PAUSED` and preserves checkpoints.
7. Open **KEEP**, **SKIPPED**, and **ALL CLIPS** tabs (verified clips only; failed/missing outputs are separated).

## Optional Background Music

Drop royalty-free instrumental `.mp3` or `.wav` tracks into `<CLIPDEV_HOME>/music/{hype,funny,tense,chill}/`. Missing tracks emit a non-blocking notice and render cleanly without music.

## Troubleshooting & Recovery

- **Corrupt `settings.yaml`**: Automatically backed up to `settings.corrupt.<timestamp>.bak` before loading safe defaults.
- **Broken environment**: Run `start.bat repair` (never deletes user clips, manifests, checkpoints, or original videos).
- **Ollama offline / model missing**: Start `ollama serve`, then run `ollama pull llama3.2:3b`. Completed download/transcription checkpoints are preserved.
- **Uninstall without losing clips**: Remove the `.venv/` folder (or repository directory). Your projects, manifests, and rendered clips remain safely under `<CLIPDEV_HOME>` (`D:\ClipDevData`).

## Running Tests

```bash
uv run --offline pytest -m "not ollama and not network"
uv run --offline pytest -m ollama
```
