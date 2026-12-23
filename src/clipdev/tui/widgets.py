"""Reusable Textual widgets for ClipDev."""

from __future__ import annotations

from textual.widgets import Button

from clipdev.models import BatchWindow


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class BatchButton(Button):
    """Clickable batch selector button showing logical range and actual status."""

    def __init__(self, window: BatchWindow, status_text: str, id: str | None = None) -> None:
        self.window = window
        label, variant = self._format_state(window, status_text)
        super().__init__(label, id=id, variant=variant, classes="batch-btn")

    @staticmethod
    def _format_state(window: BatchWindow, status_text: str) -> tuple[str, str]:
        rng = f"{format_timestamp(window.own_start_sec)} – {format_timestamp(window.own_end_sec)}"
        label = f"{window.label}  ({rng})  |  {status_text}"
        variant = "default"
        if status_text.startswith("DONE"):
            variant = "success"
        elif status_text.startswith("FAILED"):
            variant = "error"
        elif status_text.startswith("PAUSED"):
            variant = "warning"
        return label, variant

    def update_status(self, status_text: str) -> None:
        """Update label and visual variant in place without remounting."""
        label, variant = self._format_state(self.window, status_text)
        self.label = label
        self.variant = variant
