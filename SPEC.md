# ClipDev — Technical Specification & Architecture

## 1. Purpose
ClipDev is a local-first AI-powered video clipping terminal application (TUI) that transforms long-form video streams and local video files into verified 9:16 (1080×1920) vertical clips with intelligent framing, synchronized word-highlighted ASS captions, and optional mood-matched background music.

Target baseline hardware:
- Windows 11, AMD Ryzen 5 3500U (4c/8t), 16 GB RAM, AMD Radeon Vega 8 integrated graphics (no CUDA).
- CPU-first, INT8 inference, sequential heavy stages, explicit resource cleanup.
- Portable to macOS and Linux.

## 2. Architecture
```text
clipdev/
├── pyproject.toml
├── start.bat
├── start.sh
├── README.md
├── SPEC.md
├── .gitignore
├── src/clipdev/
│   ├── __init__.py
│   ├── cli.py              # CLI entry point (clipdev = "clipdev.cli:main")
│   ├── config.py           # Persistent user settings + YAML profile loader
│   ├── hardware.py         # RAM, CPU, CUDA, disk, tool detection + Whisper defaults
│   ├── exceptions.py       # Domain exception hierarchy
│   ├── logging_config.py   # Rotating log setup (~/.clipdev/logs/clipdev.log)
│   ├── models.py           # Dataclasses / canonical state schema
│   ├── profiles/
│   │   ├── podcast.yaml
│   │   ├── facecam_stream.yaml
│   │   ├── gameplay.yaml
│   │   └── talking_head.yaml
│   ├── storage/
│   │   ├── paths.py        # Platform-safe ~/.clipdev/ layout & sanitization
│   │   ├── manifest.py     # Atomic manifest read/write + validation
│   │   └── cache.py        # Stage checkpoints + dependency-aware invalidation
│   ├── integrations/
│   │   ├── media_tools.py  # FFmpeg/FFprobe/yt-dlp resolution, probe, verify, subprocess runner
│   │   └── ollama_client.py# Ollama HTTP client + strict JSON KEEP/SKIP validator
│   ├── pipeline/
│   │   ├── downloader.py   # Metadata inspection, 1h batch math, 2m overlap, section download
│   │   ├── detector.py     # Cheap-to-expensive content profile cascade
│   │   ├── transcriber.py  # Chunked faster-whisper with word timestamps & overlap merge
│   │   ├── candidates.py   # Multi-signal 1s-bin candidate discovery + deduplication
│   │   ├── selector.py     # Ollama binary KEEP/SKIP evaluation + max 8 KEEP cap
│   │   ├── cutter.py       # Word/sentence-safe boundary refinement + fades
│   │   ├── layout.py       # 9:16 layout calculation (podcast, facecam, gameplay, fallback)
│   │   ├── captions.py     # pysubs2 ASS word-highlighted captions + safe-zone placement
│   │   ├── audio.py        # Optional mood-matched music selection + ducking filtergraph
│   │   ├── renderer.py     # Structured FFmpeg 1080×1920 render + FFprobe verification
│   │   └── runner.py       # Sequential 12-stage batch runner with checkpoints & cancellation
│   └── tui/
│       ├── app.py          # Textual App entrypoint
│       ├── screens.py      # Home, Inspect, BatchSelect, ProfileConfirm, Processing, Results, Settings, Projects
│       ├── widgets.py      # Reusable clickable batch cards, clip rows, stage indicator
│       └── styles.tcss     # Clean minimal Textual stylesheet
└── tests/
    ├── unit/
    ├── integration/
    └── test_smoke.py       # Real FFmpeg 16:9 -> 1080x1920 render + FFprobe verification
```

## 3. Core Invariants
1. **Batch Ownership & Overlap**:
   - Logical batch `k` (1-indexed) owns `[ (k-1)*3600, min(k*3600, duration) )`.
   - Download window adds `120s` overlap on internal boundaries only: `[max(0, own_start - 120), min(duration, own_end + 120)]`.
   - A candidate belongs to the logical batch containing its midpoint `(start_sec + end_sec) / 2`.
   - Original source timestamps are preserved end-to-end.
2. **Decision System**:
   - Binary only: `keep` or `skip`. No numerical scores, star ratings, or quality tiers exposed to users.
   - Mood enum: `funny`, `hype`, `tense`, `chill`.
   - Maximum `8` KEEP clips per batch. Excess approved candidates move to `skip` and are still fully rendered.
   - Malformed LLM JSON is retried (bounded) and never silently converted to `keep`.
3. **Rendering & Verification**:
   - Every candidate (KEEP and SKIPPED) is rendered to `1080×1920` MP4 under `~/.clipdev/output/<video_id>/batch_<N>/clips/`.
   - Every output clip is verified with `ffprobe` (exists, non-zero size, video stream `1080×1920`, expected audio stream, positive duration, decodable).
   - No `shell=True` with user-controlled input.
   - Original local source files are never modified or deleted.
4. **Checkpointing & Invalidation**:
   - Stage completions and configuration hashes are persisted atomically to `manifest.json`.
   - Dependency graph ensures caption-style changes do not re-run transcription, music changes do not re-run candidate discovery, and crop/layout changes do not re-download source segments.
5. **Security & Privacy**:
   - Local-first by default (local Ollama + local Whisper + local FFmpeg).
   - Remote OpenAI-compatible LLM provider is strictly opt-in with explicit notice.
   - No secrets or credentials stored in source or logs.

## 4. Environment & Release Readiness Status (M1–M7)
- Workspace: `d:\SurenData\Projects\ClipDev`.
- `uv 0.12.4` installed at `%USERPROFILE%\.local\bin\uv.exe`.
- `ffmpeg 9.0.2-full_build` and `ffprobe 9.0.2-full_build` installed via WinGet (with `libass`, `libx264`, `libfreetype`, `libharfbuzz`, `libfribidi`, `libmp3lame`, `libopus`).
- `ollama` installed with `llama3.2:3b`; `Node.js v24.19.0` detected and passed to `yt-dlp --js-runtimes` + `--remote-components ejs:github`.
- Storage defaults: `D:\ClipDevData` on Windows when `D:\` exists (else `%LOCALAPPDATA%\ClipDev`), `~/Library/Application Support/ClipDev` on macOS, `$XDG_DATA_HOME/clipdev` (default `~/.local/share/clipdev`) on Linux. `CLIPDEV_HOME` overrides all platforms.
- Face detection & tracking: OpenCV `5.1.0` `FaceDetectorYN` (YuNet ONNX, MIT-licensed, 227 KB cached under `<CLIPDEV_HOME>/models/vision/`) behind common `FaceDetector` ABC, paired with zero-dependency scene-aware `FaceTracker` (`tracking.py`) and `CropPlanner` (`crop_planner.py`) using `AdaptiveDetector` (`scenedetect 0.7.4`).
- Orchestration: `ClipDevApp` owns `BatchController` (`orchestration.py`), which owns `ActiveJob` lifecycle, per-batch lock, `RUNNING → CANCELLING → PAUSED` state machine, Windows `CREATE_NEW_PROCESS_GROUP` + `taskkill /T /F` / POSIX `killpg` termination, transactional `ManifestStore.update_batch()`, and verified-only `ProcessingResult.from_manifest()`.
- Bootstrap: thin `start.bat` / `start.sh` → stdlib-only `bootstrap.py` (`launch | setup | doctor | repair`) → `setup_checks.py` (`DependencyStatus`, `pull_ollama_model_with_progress`, `verify_ollama_generation`, `ollama_install_instructions`) → `FirstRunScreen` (shown only when required dependencies are missing).
