<div align="center">

# ClipDev

**Local AI video clipping terminal application (TUI) that turns long-form streams and local video files into verified 9:16 (1080×1920) vertical clips.**

[![Platform](https://img.shields.io/badge/tested%20on-Windows%2011-0078d4?style=for-the-badge&logo=windows&logoColor=white)](https://microsoft.com/windows)
[![Python](https://img.shields.io/badge/python-3.11%20–%203.14-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Local](https://img.shields.io/badge/local-Ollama%20%2B%20Whisper-2ea44f?style=for-the-badge)](#system-requirements)
[![Output](https://img.shields.io/badge/output-1080×1920%20MP4-ff6b35?style=for-the-badge)](#first-run--workflow)

[One-Line Quickstart](#one-line-quickstart) •
[Before &amp; After](#before--after) •
[Quickstart](#quickstart) •
[Requirements](#system-requirements) •
[Storage](#storage-locations) •
[Workflow](#first-run--workflow) •
[Troubleshooting](#troubleshooting--recovery) •
[Tests](#running-tests)

</div>

---

ClipDev turns long-form streams and local video files into verified 9:16 (`1080×1920`) vertical clips with scene aware dynamic face tracking, word highlighted captions, and optional mood-matched background music  all locally on consumer hardware, with optimized framework and resumable batches.

Most of the local ai clippers require high computation power since you have to render hours of streams and then run them through complex pipelines.
"ClipDev" solves this issue and makes local clipping possible in your "potato pc" as well, because it optimizes the hour long videos by dividing them into batches for example if a stream is 3 hrs long it divides into batches of 20mins (9 batches) and only renders the selected batches though pipelines.

<table>
<tr>
<td align="center" width="25%"><b>20 minute batches</b><br><sub>2-min overlap, no duplicate clips</sub></td>
<td align="center" width="25%"><b>100% Local</b><br><sub>faster-whisper + Ollama + FFmpeg</sub></td>
<td align="center" width="25%"><b>1080×1920</b><br><sub>dynamic face crop &amp; facecam stack</sub></td>
<td align="center" width="25%"><b>Resumable</b><br><sub>atomic manifests &amp; checkpoints</sub></td>
</tr>
</table>

## One-Line Quickstart

Install (or update) and launch ClipDev with a single command:

### Windows (PowerShell)

```powershell
irm https://raw.githubusercontent.com/SurenDotCode/ClipDev/main/install.ps1 | iex
```

### macOS & Linux

```bash
curl -fsSL https://raw.githubusercontent.com/SurenDotCode/ClipDev/main/install.sh | bash
```

What the installer does:
1. Checks for `git` and `uv` (offers the official user level `uv` install if missing).
2. Clones (or updates via `git pull`) `SurenDotCode/ClipDev` into a user directory (e.g. `%LOCALAPPDATA%\ClipDevApp` on Windows, `~/.local/share/ClipDevApp` on macOS/Linux) — without touching user data or clips under `<CLIPDEV_HOME>`.
3. Runs `start.bat` (Windows) or `./start.sh` (macOS/Linux) to prepare `.venv`, check dependencies, and launch the TUI.

> [!TIP]
> Always review remote scripts before running them, or pin to a release tag once published.

### Optional: Fast Cloud Clip Picking (Gemini Flash)

To use **Gemini Flash (`gemini-3.5-flash-lite`)** instead of local Ollama for faster, higher-quality moment selection across full 20-minute batches, get an API key from [Google AI Studio](https://aistudio.google.com/apikey) and save it once:

**Windows (PowerShell / CMD):**

```powershell
setx GEMINI_API_KEY "YOUR_API_KEY_HERE"
```

*(Open a new terminal after running `setx`, then switch **LLM Provider** in ClipDev **Settings** to `openai_compat`.)*

**macOS & Linux:**

```bash
export GEMINI_API_KEY="YOUR_API_KEY_HERE"
```

---

## Before & After

ClipDev automatically detects the streamer's webcam and stacks it cleanly above the gameplay in a **9:16 (`1080×1920`)** vertical clip with synced captions.

<table>
<tr>
<th align="center" width="60%">Before (16:9 Source + Webcam Detection)</th>
<th align="center" width="40%">After (9:16 Stacked Output)</th>
</tr>
<tr>
<td align="center"><img src="assets/before_facecam_detection.jpg" alt="Before: 16:9 stream with detected webcam bounding box" width="100%"></td>
<td align="center"><img src="assets/after_facecam_stack.jpg" alt="After: 9:16 facecam stack output with captions" width="100%"></td>
</tr>
<tr>
<td align="center"><sub>Original landscape stream with YuNet webcam detection</sub></td>
<td align="center"><sub>Rendered 1080×1920 vertical clip with captions</sub></td>
</tr>
</table>

---

## Quickstart

### Windows (natively verified)

```bat
start.bat
```

| Command | Purpose |
| :--- | :--- |
| `start.bat setup` | Prepare environment & run diagnostics |
| `start.bat doctor` | Inspect hardware, tools, storage & local models |
| `start.bat repair` | Repair Python environment (preserves all user data) |

### macOS & Linux

*Launcher implemented; path/setup unit-tested, not natively verified here.*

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

---

## System Prerequisites

| Component | Details |
| :--- | :--- |
| **Python** | `>=3.11, <3.15` (managed automatically by `uv`; current Windows reference uses Python `3.14.7`) |
| **uv** | Package & virtual environment manager ([docs.astral.sh/uv](https://docs.astral.sh/uv/)) |
| **FFmpeg & FFprobe** | `winget install Gyan.FFmpeg` (Windows), `brew install ffmpeg` (macOS), `apt install ffmpeg` (Linux) |
| **Ollama** *(optional)* | Required for local KEEP/SKIP evaluation — [ollama.com](https://ollama.com) → `ollama serve` and `ollama pull llama3.2:3b` |
| **Node.js / Deno** *(optional)* | Recommended for YouTube format extraction; passed automatically to `yt-dlp --js-runtimes` |
| **Hardware** | CPU-only works (defaults to Whisper `base` INT8 on CPU; tested on 8-thread 16 GB RAM Windows laptop). No GPU required. |

---

## Storage Locations

Override anytime with the **`CLIPDEV_HOME`** environment variable. All caches (`HF_HOME`), temp files (`TEMP`/`TMP`), logs, vision models, and generated clips stay inside this directory — never inside the source repo.

| Platform | Default Path |
| :--- | :--- |
| **Windows** | `D:\ClipDevData` when `D:\` exists, otherwise `%LOCALAPPDATA%\ClipDev` |
| **macOS** | `~/Library/Application Support/ClipDev` |
| **Linux** | `$XDG_DATA_HOME/clipdev` (default `~/.local/share/clipdev`) |

Subdirectories: `cache/`, `output/<video_id>/batch_<N>/clips/`, `logs/clipdev.log`, `models/hf/` (Whisper), `models/vision/` (YuNet), `tmp/`, `config/settings.yaml`, and `music/{hype,funny,tense,chill}/`.

---

## First-Run & Workflow

1. Run `start.bat` (or `./start.sh`) — prepares `.venv` via `uv sync` from `pyproject.toml` + `uv.lock` without downloading large AI models automatically.
2. Run `start.bat doctor` to verify FFmpeg, FFprobe, yt-dlp, JS runtime, storage space, Ollama service/model, Whisper cache, and YuNet model.
3. Choose **Enter Video / Stream URL** or **Select Local Video File** (metadata-only inspection).
4. Pick a **one-hour batch** (internal boundaries use 2-minute overlap; candidate midpoints prevent duplicates).
5. Confirm or override the detected **content profile** (`Podcast`, `Facecam Stream`, `Gameplay`, `Talking Head`).
6. Active jobs survive navigating away from `ProcessingScreen`; click the running batch again to reconnect. Cancel cleanly transitions `RUNNING → CANCELLING → PAUSED` and preserves checkpoints.
7. Open **KEEP**, **SKIPPED**, and **ALL CLIPS** tabs (verified clips only; failed/missing outputs are separated).

---

## Optional Background Music

Drop royalty-free instrumental `.mp3` or `.wav` tracks into `<CLIPDEV_HOME>/music/{hype,funny,tense,chill}/`. Missing tracks emit a non-blocking notice and render cleanly without music.

---

## Troubleshooting & Recovery

| Issue | Resolution |
| :--- | :--- |
| **Corrupt `settings.yaml`** | Automatically backed up to `settings.corrupt.<timestamp>.bak` before loading safe defaults. |
| **Broken environment** | Run `start.bat repair` (never deletes user clips, manifests, checkpoints, or original videos). |
| **Ollama offline / model missing** | Start `ollama serve`, then run `ollama pull llama3.2:3b`. Completed download/transcription checkpoints are preserved. |
| **Uninstall without losing clips** | Remove the `.venv/` folder (or repository directory). Your projects, manifests, and rendered clips remain safely under `<CLIPDEV_HOME>` (`D:\ClipDevData`). |

---

## Running Tests

```bash
uv run --offline pytest -m "not ollama and not network"
uv run --offline pytest -m ollama
```
