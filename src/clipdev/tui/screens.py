"""Textual screens implementing the full ClipDev user workflow."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from clipdev.config import load_config, load_profiles, save_config
from clipdev.exceptions import CancelledError, format_actionable_error
from clipdev.hardware import inspect_hardware
from clipdev.integrations.media_tools import resolve_ollama
from clipdev.integrations.ollama_client import OllamaClient
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    DetectionResult,
    ProgressEvent,
    SourceInfo,
)
from clipdev.orchestration import (
    ActiveJob,
    BatchController,
    DuplicateJobError,
    JobEvent,
    JobState,
    ProcessingRequest,
    ProcessingResult,
)
from clipdev.pipeline.downloader import build_batch_windows, inspect_source
from clipdev.setup_checks import (
    DependencyStatus,
    check_all_dependencies,
    ollama_install_instructions,
    pull_ollama_model_with_progress,
)
from clipdev.storage.manifest import BatchManifest, ManifestStore
from clipdev.storage.paths import get_paths
from clipdev.tui.widgets import BatchButton, format_timestamp


def _get_controller(screen: Screen) -> BatchController:
    ctrl = getattr(screen.app, "controller", None)
    return ctrl if isinstance(ctrl, BatchController) else BatchController()


def _open_path_in_os(path: Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError:
        pass


class FirstRunScreen(Screen):
    """Guided prerequisite check screen shown only when a required dependency is missing."""

    def __init__(self, statuses: list[DependencyStatus]) -> None:
        super().__init__()
        self._statuses = statuses
        self._pull_cancel = threading.Event()

    def _format_table_text(self) -> str:
        lines: list[str] = []
        for st in self._statuses:
            badge = "OK" if st.installed else ("MISSING (REQUIRED)" if st.required else "OPTIONAL")
            lines.append(f"[{badge}] {st.name}: {st.message}")
        return "\n".join(lines)

    def _has_required_missing(self) -> bool:
        return any(s.required and not s.installed for s in self._statuses)

    def _ollama_missing(self) -> bool:
        return any(s.name == "ollama" and not s.installed for s in self._statuses)

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(classes="page"):
            yield Static("ClipDev — First-Run Setup Check", classes="hero-title")
            yield Static(
                "Required dependencies must pass before continuing. Optional AI models are only downloaded with your consent.",
                classes="subtitle",
            )
            with Vertical(classes="card"):
                yield Static(self._format_table_text(), id="setup-summary")
                yield Static(
                    ollama_install_instructions() if self._ollama_missing() else "",
                    id="setup-ollama-help",
                    classes="subtitle",
                )
                yield ProgressBar(total=100, show_eta=False, id="setup-progress")
                yield Static("", id="setup-action-status")
            with Horizontal(classes="actions-bar"):
                yield Button("Re-check Dependencies", id="btn-recheck", variant="primary")
                yield Button(
                    "Pull Configured Ollama Model (Consent Required)",
                    id="btn-pull-ollama",
                    variant="warning",
                    disabled=not self._ollama_missing(),
                )
                yield Button(
                    "Continue to Home",
                    id="btn-continue-home",
                    variant="success",
                    disabled=self._has_required_missing(),
                )
                yield Button("Exit", id="btn-exit-setup", variant="error")
        yield Footer()

    @on(Button.Pressed, "#btn-recheck")
    def recheck(self) -> None:
        self._statuses = check_all_dependencies()
        self.query_one("#setup-summary", Static).update(self._format_table_text())
        self.query_one("#setup-ollama-help", Static).update(
            ollama_install_instructions() if self._ollama_missing() else ""
        )
        self.query_one("#btn-pull-ollama", Button).disabled = not self._ollama_missing()
        self.query_one("#btn-continue-home", Button).disabled = self._has_required_missing()
        self.query_one("#setup-action-status", Static).update("Dependency check updated.")

    @on(Button.Pressed, "#btn-pull-ollama")
    def start_ollama_pull(self) -> None:
        self._pull_cancel = threading.Event()
        self.query_one("#btn-pull-ollama", Button).disabled = True
        self.query_one("#setup-action-status", Static).update("Downloading Ollama model...")
        self._pull_worker()

    @work(thread=True)
    def _pull_worker(self) -> None:
        cfg = load_config()
        try:
            def _prog(done: int, total: int, msg: str) -> None:
                def _ui() -> None:
                    pb = self.query_one("#setup-progress", ProgressBar)
                    if total > 0:
                        pb.update(total=100, progress=int(round((done / total) * 100)))
                    else:
                        pb.update(total=None)
                    self.query_one("#setup-action-status", Static).update(msg)

                self.app.call_from_thread(_ui)

            pull_ollama_model_with_progress(
                model=cfg.ollama_model,
                base_url=cfg.ollama_base_url,
                progress_cb=_prog,
                cancel_event=self._pull_cancel,
            )
            self.app.call_from_thread(self.recheck)
        except Exception as exc:
            err = format_actionable_error(exc)
            self.app.call_from_thread(self.query_one("#setup-action-status", Static).update, err)
            self.app.call_from_thread(setattr, self.query_one("#btn-pull-ollama", Button), "disabled", False)

    @on(Button.Pressed, "#btn-continue-home")
    def go_home(self) -> None:
        if not self._has_required_missing():
            self.app.switch_screen(HomeScreen())

    @on(Button.Pressed, "#btn-exit-setup")
    def exit_setup(self) -> None:
        self._pull_cancel.set()
        self.app.exit()


class HomeScreen(Screen):
    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(classes="page"):
            yield Static("CLIPDEV", classes="hero-title")
            with Vertical(classes="card"):
                yield Label("System Readiness", id="readiness-label")
                yield Static("Checking hardware and tools...", id="readiness-info")
            yield Button("Enter Video / Stream URL", id="btn-url", variant="primary", classes="menu-btn")
            yield Button("Select Local Video File", id="btn-local", variant="primary", classes="menu-btn")
            yield Button("Previously Processed Videos / Batches", id="btn-projects", classes="menu-btn")
            yield Button("Settings", id="btn-settings", classes="menu-btn")
            yield Button("Exit", id="btn-exit", variant="error", classes="menu-btn")
        yield Footer()

    def on_mount(self) -> None:
        self._load_readiness()

    @work(thread=True)
    def _load_readiness(self) -> None:
        import os

        hw = inspect_hardware()
        cfg = load_config()
        if cfg.llm_provider == "openai_compat":
            has_key = bool(os.environ.get(cfg.openai_compat_api_key_env, "").strip())
            llm_line = (
                f"LLM: {cfg.openai_compat_model} (API key set via {cfg.openai_compat_api_key_env})"
                if has_key
                else f"LLM: {cfg.openai_compat_model} (MISSING env var {cfg.openai_compat_api_key_env})"
            )
        else:
            ollama_exe = resolve_ollama()
            status = OllamaClient(cfg).check_status(executable_found=bool(ollama_exe))
            llm_line = f"Ollama: {status.message}"
        text = (
            f"Hardware: {hw.logical_cores} threads | {hw.available_ram_gb:.1f}/{hw.total_ram_gb:.1f} GB RAM | "
            f"{hw.free_disk_gb:.1f} GB disk free\n"
            f"Whisper default: {cfg.whisper_model} ({cfg.whisper_compute_type}, {cfg.whisper_device})\n"
            f"{llm_line}"
        )
        self.app.call_from_thread(self.query_one("#readiness-info", Static).update, text)

    @on(Button.Pressed, "#btn-url")
    def go_url(self) -> None:
        self.app.push_screen(SourceInputScreen(mode="url"))

    @on(Button.Pressed, "#btn-local")
    def go_local(self) -> None:
        self.app.push_screen(SourceInputScreen(mode="local"))

    @on(Button.Pressed, "#btn-projects")
    def go_projects(self) -> None:
        self.app.push_screen(ProjectsScreen())

    @on(Button.Pressed, "#btn-settings")
    def go_settings(self) -> None:
        self.app.push_screen(SettingsScreen())

    @on(Button.Pressed, "#btn-exit")
    def do_exit(self) -> None:
        self.app.exit()


class SourceInputScreen(Screen):
    def __init__(self, mode: str = "url") -> None:
        super().__init__()
        self.mode = mode

    def compose(self) -> ComposeResult:
        yield Header()
        title = "Inspect Video / Stream URL" if self.mode == "url" else "Select Local Video File"
        placeholder = "https://..." if self.mode == "url" else r"C:\path\to\video.mp4"
        with VerticalScroll(classes="page"):
            yield Static(title, classes="hero-title")
            yield Static(
                "Only metadata is read first. The full video is NOT downloaded.",
                classes="subtitle",
            )
            yield Input(placeholder=placeholder, id="locator-input")
            yield Static("", id="inspect-status")
            with Horizontal(classes="actions-bar"):
                yield Button("Inspect Source", id="btn-inspect", variant="primary")
                yield Button("Back", id="btn-back")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#locator-input", Input).focus()

    @on(Button.Pressed, "#btn-back")
    def go_back(self) -> None:
        self.app.pop_screen()

    @on(Input.Submitted, "#locator-input")
    @on(Button.Pressed, "#btn-inspect")
    def start_inspect(self) -> None:
        locator = self.query_one("#locator-input", Input).value.strip()
        if not locator:
            self.query_one("#inspect-status", Static).update("Please enter a valid URL or file path.")
            return
        self.query_one("#inspect-status", Static).update("Inspecting metadata...")
        self.query_one("#btn-inspect", Button).disabled = True
        self._inspect_worker(locator)

    @work(thread=True)
    def _inspect_worker(self, locator: str) -> None:
        try:
            source = inspect_source(locator)
            ManifestStore().save_source(source)
            self.app.call_from_thread(self._on_inspect_ok, source)
        except Exception as exc:
            self.app.call_from_thread(self._on_inspect_err, format_actionable_error(exc))

    def _on_inspect_ok(self, source: SourceInfo) -> None:
        self.query_one("#btn-inspect", Button).disabled = False
        self.app.push_screen(BatchSelectScreen(source))

    def _on_inspect_err(self, error: str) -> None:
        self.query_one("#btn-inspect", Button).disabled = False
        self.query_one("#inspect-status", Static).update(f"Error: {error}")


class BatchSelectScreen(Screen):
    def __init__(self, source: SourceInfo) -> None:
        super().__init__()
        self.source = source
        self.windows = build_batch_windows(source.duration_sec)
        self.store = ManifestStore()

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(classes="page"):
            yield Static(self.source.title, classes="hero-title")
            yield Static(
                f"Duration: {format_timestamp(self.source.duration_sec)} | "
                f"{self.source.width}x{self.source.height} | "
                f"{len(self.windows)} 20-min batch(es) (2-min overlap on internal boundaries)",
                classes="subtitle",
            )
            with Vertical(id="batch-list"):
                for w in self.windows:
                    mf = self.store.load_batch(self.source.source_id, w.batch_index)
                    status_text = mf.status_display() if mf else "NOT STARTED"
                    yield BatchButton(w, status_text, id=f"batch-{w.batch_index}")
            with Horizontal(classes="actions-bar"):
                yield Button("Refresh", id="btn-refresh")
                yield Button("Back", id="btn-back")
        yield Footer()

    def on_screen_resume(self) -> None:
        self._refresh_batches()

    def _refresh_batches(self) -> None:
        container = self.query_one("#batch-list", Vertical)
        for w in self.windows:
            mf = self.store.load_batch(self.source.source_id, w.batch_index)
            status_text = mf.status_display() if mf else "NOT STARTED"
            widget_id = f"batch-{w.batch_index}"
            existing = container.query(f"#{widget_id}")
            if existing:
                btn = existing.first(BatchButton)
                btn.update_status(status_text)
            else:
                container.mount(BatchButton(w, status_text, id=widget_id))

    @on(Button.Pressed, "#btn-refresh")
    def do_refresh(self) -> None:
        self._refresh_batches()

    @on(Button.Pressed, "#btn-back")
    def go_back(self) -> None:
        self.app.pop_screen()

    @on(Button.Pressed, ".batch-btn")
    def select_batch(self, event: Button.Pressed) -> None:
        if not isinstance(event.button, BatchButton):
            return
        window = event.button.window
        controller = _get_controller(self)
        if controller.is_running(self.source.source_id, window.batch_index):
            # Reconnect to the live controller-owned job instead of starting a duplicate
            self.app.push_screen(ProcessingScreen(self.source, window))
            return
        mf = self.store.load_batch(self.source.source_id, window.batch_index)
        if mf and mf.status == BatchStatus.DONE.value:
            self.app.push_screen(ResultsScreen(self.source, mf))
            return
        self.app.push_screen(ProfileConfirmScreen(self.source, window))


class ProfileConfirmScreen(Screen):
    def __init__(self, source: SourceInfo, window: BatchWindow) -> None:
        super().__init__()
        self.source = source
        self.window = window
        self.profiles = load_profiles()

    def compose(self) -> ComposeResult:
        yield Header()
        options = [(f"{p.label} — {p.description}", p.name) for p in self.profiles.values()]
        options.insert(0, ("Auto-detect from batch content (recommended)", ""))
        with VerticalScroll(classes="page"):
            yield Static(f"Confirm Content Profile — {self.window.label}", classes="hero-title")
            yield Static(
                f"Only {self.window.label} "
                f"({format_timestamp(self.window.download_start_sec)} – "
                f"{format_timestamp(self.window.download_end_sec)}) will be processed.",
                classes="subtitle",
            )
            with Vertical(classes="card"):
                yield Label("Select Content Profile (or leave on Auto-detect):")
                yield Select(options, value="", id="profile-select")
            with Horizontal(classes="actions-bar"):
                yield Button("Start Processing", id="btn-start", variant="success")
                yield Button("Back", id="btn-back")
        yield Footer()

    @on(Button.Pressed, "#btn-back")
    def go_back(self) -> None:
        self.app.pop_screen()

    @on(Button.Pressed, "#btn-start")
    def start_processing(self) -> None:
        val = self.query_one("#profile-select", Select).value
        override = str(val) if val not in (Select.BLANK, None) else ""
        self.app.push_screen(ProcessingScreen(self.source, self.window, profile_override=override))


class DetectedProfileModal(ModalScreen[str | None]):
    """Modal confirming or overriding the detected content profile before downstream processing."""

    def __init__(self, detection: DetectionResult) -> None:
        super().__init__()
        self.detection = detection
        self.profiles = load_profiles()

    def compose(self) -> ComposeResult:
        det_label = self.profiles[self.detection.profile].label if self.detection.profile in self.profiles else self.detection.profile
        options = [(f"{p.label} — {p.description}", p.name) for p in self.profiles.values()]
        with Vertical(classes="card"):
            yield Static(f"Detected: {det_label}", classes="hero-title")
            yield Static(self.detection.reason, classes="subtitle")
            yield Static(
                f"Speech ratio: {self.detection.speech_ratio * 100:.1f}%  |  "
                f"Motion: {self.detection.motion_score:.3f}",
            )
            yield Label("Confirm or override content profile:")
            yield Select(options, value=self.detection.profile, id="modal-profile-select")
            with Horizontal(classes="actions-bar"):
                yield Button("Confirm & Continue", id="btn-confirm-profile", variant="success")
                yield Button("Cancel & Pause", id="btn-cancel-profile", variant="error")

    @on(Button.Pressed, "#btn-confirm-profile")
    def confirm_profile(self) -> None:
        val = self.query_one("#modal-profile-select", Select).value
        chosen = str(val) if val not in (Select.BLANK, None) else self.detection.profile
        self.dismiss(chosen)

    @on(Button.Pressed, "#btn-cancel-profile")
    def cancel_profile(self) -> None:
        self.dismiss(None)


class ProcessingScreen(Screen):
    def __init__(self, source: SourceInfo, window: BatchWindow, profile_override: str = "") -> None:
        super().__init__()
        self.source = source
        self.window = window
        self.profile_override = profile_override
        self._job: ActiveJob | None = None
        self._last_seq: int = 0
        self._result: ProcessingResult | None = None
        self._disposed = False

    def on_unmount(self) -> None:
        self._disposed = True
        if self._job is not None:
            _get_controller(self).unsubscribe(self._job.job_id, self._on_job_event)

    def _safe_ui_call(self, fn, *args, **kwargs) -> None:
        if self._disposed:
            return
        try:
            self.app.call_from_thread(lambda: (not self._disposed and self.is_mounted) and fn(*args, **kwargs))
        except Exception:
            pass

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(classes="page"):
            yield Static(f"{self.source.title} — {self.window.label}", classes="hero-title")
            with Vertical(classes="card"):
                yield Label("Status: Running | Stage: Initializing...", id="stage-label")
                yield ProgressBar(total=100, show_eta=False, id="progress-bar")
                yield Static("", id="detail-label")
            yield RichLog(id="stage-log", wrap=True, markup=False)
            with Horizontal(classes="actions-bar"):
                yield Button("Cancel & Preserve Checkpoints", id="btn-cancel", variant="error")
                yield Button("Retry / Resume", id="btn-retry", variant="warning", disabled=True)
                yield Button("View Results", id="btn-results", variant="success", disabled=True)
                yield Button("Back to Batches", id="btn-back")
        yield Footer()

    def on_mount(self) -> None:
        self._attach_or_start_job()

    def _attach_or_start_job(self) -> None:
        controller = _get_controller(self)
        existing = controller.get_active_job(self.source.source_id, self.window.batch_index)
        if existing is not None:
            self._job = existing
            self._last_seq = 0
            controller.subscribe(existing.job_id, self._on_job_event)
            if existing.last_event is not None:
                self._update_progress_ui(existing.last_event)
            if existing.state == JobState.CANCELLING:
                self.query_one("#stage-label", Label).update("Status: Cancelling...")
                self.query_one("#btn-cancel", Button).disabled = True
            return

        req = ProcessingRequest(
            source=self.source,
            window=self.window,
            profile_override=self.profile_override,
            cfg=load_config(),
        )
        try:
            job = controller.start_job(req, profile_confirm_cb=self._confirm_profile_from_worker)
        except DuplicateJobError as exc:
            self._finish_err(str(exc), "Already Running", False)
            return
        self._job = job
        self._last_seq = 0
        controller.subscribe(job.job_id, self._on_job_event)

    def _on_job_event(self, env: JobEvent) -> None:
        if self._job is None:
            return
        if env.job_id != self._job.job_id or env.source_id != self.source.source_id or env.batch_index != self.window.batch_index:
            return
        if env.seq <= self._last_seq:
            return
        self._last_seq = env.seq
        self._safe_ui_call(self._apply_job_event, env)

    def _apply_job_event(self, env: JobEvent) -> None:
        if env.event is not None:
            self._update_progress_ui(env.event)
        if env.state == JobState.CANCELLING:
            self.query_one("#stage-label", Label).update("Status: Cancelling...")
            self.query_one("#btn-cancel", Button).disabled = True
            if env.error:
                self.query_one("#detail-label", Static).update(env.error)
        elif env.state == JobState.DONE and env.result is not None:
            self._result = env.result
            self._finish_ok(env.result)
        elif env.state == JobState.PAUSED:
            self._finish_err(env.error or "Paused by user. Completed checkpoints were preserved.", "Paused", True)
        elif env.state == JobState.FAILED:
            if env.result is not None:
                self._result = env.result
                self._finish_ok(env.result)
            else:
                self._finish_err(env.error or "Processing failed.", "Failed", True)

    def _update_progress_ui(self, event: ProgressEvent) -> None:
        stage_label = event.stage.value.replace("_", " ").title()
        self.query_one("#stage-label", Label).update(f"Stage: {stage_label}")
        pb = self.query_one("#progress-bar", ProgressBar)
        if event.fraction is not None:
            pb.update(total=100, progress=int(round(event.fraction * 100)))
        else:
            pb.update(total=None)
        detail = event.message
        if event.eta_sec is not None:
            detail += f"  (ETA ~{format_timestamp(event.eta_sec)})"
        self.query_one("#detail-label", Static).update(detail)
        log = self.query_one("#stage-log", RichLog)
        log.write(f"[{stage_label}] {event.message}")
        if event.warning:
            log.write(f"  WARNING: {event.warning}")

    def _confirm_profile_from_worker(self, detection: DetectionResult) -> str | None:
        job = self._job
        done = threading.Event()
        holder: dict[str, str | None] = {"choice": None}

        def _show_modal() -> None:
            if self._disposed or not self.is_mounted:
                done.set()
                return

            def _on_dismiss(result: str | None) -> None:
                holder["choice"] = result
                done.set()

            self.app.push_screen(DetectedProfileModal(detection), _on_dismiss)

        self._safe_ui_call(_show_modal)
        while not done.is_set():
            if job is not None and job.cancel_event.is_set():
                return None
            if self._disposed:
                return None
            done.wait(timeout=0.1)
        return holder["choice"]

    def _finish_ok(self, result: ProcessingResult) -> None:
        self.query_one("#stage-label", Label).update(f"Status: {result.status_display}")
        if result.status == BatchStatus.DONE:
            self.query_one("#progress-bar", ProgressBar).update(total=100, progress=100)
        self.query_one("#btn-cancel", Button).disabled = True
        self.query_one("#btn-retry", Button).disabled = not result.resumable
        self.query_one("#btn-results", Button).disabled = result.manifest is None
        self.query_one("#btn-back", Button).disabled = False
        if result.warnings:
            log = self.query_one("#stage-log", RichLog)
            for w in result.warnings:
                log.write(f"WARNING: {w}")
        if result.failed_candidates:
            log = self.query_one("#stage-log", RichLog)
            log.write(f"FAILED CANDIDATES: {len(result.failed_candidates)} (use Retry / Resume to re-render).")

    def _finish_err(self, error: str, state_label: str = "Failed", allow_retry: bool = True) -> None:
        self.query_one("#stage-label", Label).update(f"Status: {state_label}")
        self.query_one("#detail-label", Static).update(error)
        self.query_one("#stage-log", RichLog).write(f"ERROR: {error}")
        self.query_one("#btn-cancel", Button).disabled = True
        self.query_one("#btn-retry", Button).disabled = not allow_retry
        self.query_one("#btn-back", Button).disabled = False

    @on(Button.Pressed, "#btn-cancel")
    def do_cancel(self) -> None:
        if self._job is not None:
            _get_controller(self).cancel(self.source.source_id, self.window.batch_index)
        self.query_one("#btn-cancel", Button).disabled = True
        self.query_one("#stage-label", Label).update("Status: Cancelling...")
        self.query_one("#detail-label", Static).update("Cancelling safely and preserving completed checkpoints...")

    @on(Button.Pressed, "#btn-retry")
    def do_retry(self) -> None:
        if self._job is not None:
            _get_controller(self).unsubscribe(self._job.job_id, self._on_job_event)
        self._job = None
        self.query_one("#btn-cancel", Button).disabled = False
        self.query_one("#btn-retry", Button).disabled = True
        self.query_one("#stage-label", Label).update("Status: Running | Resuming from checkpoint...")
        self._attach_or_start_job()

    @on(Button.Pressed, "#btn-results")
    def go_results(self) -> None:
        if self._result is not None and self._result.manifest is not None:
            self.app.push_screen(ResultsScreen(self.source, self._result.manifest))

    @on(Button.Pressed, "#btn-back")
    def go_back(self) -> None:
        self.app.pop_screen()


class ResultsScreen(Screen):
    def __init__(self, source: SourceInfo, manifest: BatchManifest) -> None:
        super().__init__()
        self.source = source
        self.manifest = manifest
        self.clips_dir = get_paths().batch_clips_dir(source.source_id, manifest.batch_index)

    def _render_clip_card(self, clip: CandidateClip, prefix: str) -> Vertical:
        badge = "KEEP" if clip.decision == "keep" else "SKIPPED"
        if clip.capped_from_keep:
            badge += " (over 8 KEEP cap)"
        ts = f"{format_timestamp(clip.start_sec)} – {format_timestamp(clip.end_sec)} ({clip.duration_sec:.1f}s)"
        status = "VERIFIED" if clip.verified else f"FAILED: {clip.error}"
        info = (
            f"[{badge}] {clip.title or clip.id}\n"
            f"Mood: {clip.mood} | Source: {ts}\n"
            f"File: {clip.filename} | Status: {status}"
        )
        return Vertical(
            Static(info),
            Horizontal(
                Button("Play Clip", id=f"play-{prefix}-{clip.id}", variant="primary"),
                Button("Open Folder", id=f"dir-{prefix}-{clip.id}"),
            ),
            classes="clip-row",
        )

    def compose(self) -> ComposeResult:
        yield Header()
        result = ProcessingResult.from_manifest(self.manifest)
        keep = result.keep_clips
        skipped = result.skipped_clips
        all_clips = result.all_completed_clips
        failed = result.failed_candidates
        with VerticalScroll(classes="page"):
            yield Static(f"{self.source.title} — Batch {self.manifest.batch_index}", classes="hero-title")
            yield Static(f"Status: {result.status_display}", classes="subtitle")
            if failed:
                yield Static(
                    f"Failed candidates ({len(failed)}): not listed as completed clips. Retry the batch to re-render.",
                    classes="status-failed",
                )
            with TabbedContent():
                with TabPane(f"KEEP ({len(keep)})", id="tab-keep"):
                    if not keep:
                        yield Static("No verified KEEP clips in this batch.")
                    for c in keep:
                        yield self._render_clip_card(c, "keep")
                with TabPane(f"SKIPPED ({len(skipped)})", id="tab-skipped"):
                    if not skipped:
                        yield Static("No verified SKIPPED clips in this batch.")
                    for c in skipped:
                        yield self._render_clip_card(c, "skip")
                with TabPane(f"ALL CLIPS ({len(all_clips)})", id="tab-all"):
                    if not all_clips:
                        yield Static("No verified clips in this batch.")
                    for c in all_clips:
                        yield self._render_clip_card(c, "all")
            with Horizontal(classes="actions-bar"):
                yield Button("Open Output Folder", id="btn-open-dir", variant="primary")
                yield Button("Back", id="btn-back")
        yield Footer()

    @on(Button.Pressed, "#btn-open-dir")
    def open_output_dir(self) -> None:
        _open_path_in_os(self.clips_dir)

    @on(Button.Pressed, "#btn-back")
    def go_back(self) -> None:
        self.app.pop_screen()

    @on(Button.Pressed)
    def handle_clip_action(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("dir-"):
            _open_path_in_os(self.clips_dir)
            return
        if bid.startswith("play-"):
            clip_id = bid.split("-", 2)[2]
            clip = next((c for c in self.manifest.clips if c.id == clip_id), None)
            if clip and clip.output_path:
                _open_path_in_os(Path(clip.output_path))


class ProjectsScreen(Screen):
    def compose(self) -> ComposeResult:
        yield Header()
        store = ManifestStore()
        sources = store.list_sources()
        with VerticalScroll(classes="page"):
            yield Static("Previously Processed Videos & Batches", classes="hero-title")
            if not sources:
                yield Static("No previous projects found yet.", classes="subtitle")
            for idx, src in enumerate(sources):
                batches = store.list_batches(src.source_id)
                done_count = sum(1 for b in batches if b.status == BatchStatus.DONE.value)
                paused_count = sum(1 for b in batches if b.status == BatchStatus.PAUSED.value)
                failed_count = sum(1 for b in batches if b.status == BatchStatus.FAILED.value)
                parts = [f"{done_count} done"]
                if paused_count:
                    parts.append(f"{paused_count} paused")
                if failed_count:
                    parts.append(f"{failed_count} failed")
                yield Button(
                    f"{src.title}  |  {', '.join(parts)}",
                    id=f"proj-{idx}",
                    classes="batch-btn",
                )
            yield Button("Back", id="btn-back")
        yield Footer()

    @on(Button.Pressed, "#btn-back")
    def go_back(self) -> None:
        self.app.pop_screen()

    @on(Button.Pressed)
    def open_project(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("proj-"):
            idx = int(bid.split("-", 1)[1])
            sources = ManifestStore().list_sources()
            if 0 <= idx < len(sources):
                self.app.push_screen(BatchSelectScreen(sources[idx]))


class SettingsScreen(Screen):
    def compose(self) -> ComposeResult:
        yield Header()
        cfg = load_config()
        with VerticalScroll(classes="page"):
            yield Static("Settings", classes="hero-title")
            with Vertical(classes="card"):
                yield Label("Whisper Model (base / small / medium):")
                yield Input(value=cfg.whisper_model, id="set-whisper-model")
                yield Label("LLM Provider (ollama / openai_compat):")
                yield Input(value=cfg.llm_provider, id="set-llm-provider")
                yield Label("Remote Model (e.g. gemini-2.5-flash):")
                yield Input(value=cfg.openai_compat_model, id="set-remote-model")
                yield Label("Ollama Model (e.g. llama3.2:3b, qwen2.5:3b):")
                yield Input(value=cfg.ollama_model, id="set-ollama-model")
                yield Label("Ollama Base URL:")
                yield Input(value=cfg.ollama_base_url, id="set-ollama-url")
                yield Label("Background Music Volume (dB, e.g. -23.0):")
                yield Input(value=str(cfg.music.volume_db), id="set-music-db")
                yield Label("Caption Highlight Color (#RRGGBB):")
                yield Input(value=cfg.caption_style.highlight_color, id="set-cap-color")
                yield Static("", id="settings-status")
            with Horizontal(classes="actions-bar"):
                yield Button("Save Settings", id="btn-save", variant="success")
                yield Button("Back", id="btn-back")
        yield Footer()

    @on(Button.Pressed, "#btn-save")
    def save_all(self) -> None:
        cfg = load_config()
        cfg.whisper_model = self.query_one("#set-whisper-model", Input).value.strip() or "base"
        prov = self.query_one("#set-llm-provider", Input).value.strip().lower()
        cfg.llm_provider = prov if prov in ("ollama", "openai_compat") else "ollama"
        cfg.openai_compat_model = self.query_one("#set-remote-model", Input).value.strip() or "gemini-3.5-flash-lite"
        cfg.ollama_model = self.query_one("#set-ollama-model", Input).value.strip() or "llama3.2:3b"
        cfg.ollama_base_url = self.query_one("#set-ollama-url", Input).value.strip() or "http://127.0.0.1:11434"
        try:
            cfg.music.volume_db = float(self.query_one("#set-music-db", Input).value.strip())
        except ValueError:
            self.query_one("#settings-status", Static).update("Invalid music volume dB value.")
            return
        color = self.query_one("#set-cap-color", Input).value.strip()
        if color.startswith("#") and len(color) == 7:
            cfg.caption_style.highlight_color = color
        save_config(cfg)
        self.query_one("#settings-status", Static).update("Settings saved.")

    @on(Button.Pressed, "#btn-back")
    def go_back(self) -> None:
        self.app.pop_screen()
