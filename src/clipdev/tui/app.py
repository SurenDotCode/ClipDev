"""Main Textual application entry class for ClipDev."""

from __future__ import annotations

from textual.app import App

from clipdev.orchestration import BatchController, reconcile_stale_batches
from clipdev.setup_checks import check_all_dependencies
from clipdev.tui.screens import FirstRunScreen, HomeScreen


class ClipDevApp(App):
    TITLE = "ClipDev"
    SUB_TITLE = "Local-First AI Video Clipper"
    CSS_PATH = "styles.tcss"
    BINDINGS = [
        ("q", "quit", "Quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.controller = BatchController()

    def on_mount(self) -> None:
        reconcile_stale_batches(self.controller.store)
        statuses = check_all_dependencies(paths=self.controller.paths)
        if any(s.required and not s.installed for s in statuses):
            self.push_screen(FirstRunScreen(statuses))
        else:
            self.push_screen(HomeScreen())

    def on_unmount(self) -> None:
        self.controller.cancel_all()
        self.controller.wait_for_all(timeout_sec=5.0)
