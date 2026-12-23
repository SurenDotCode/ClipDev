"""ClipDev CLI entry point (`clipdev = "clipdev.cli:main"`)."""

from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.table import Table

from clipdev import __version__
from clipdev.config import load_config
from clipdev.logging_config import setup_logging
from clipdev.setup_checks import check_all_dependencies, hardware_summary_line
from clipdev.storage.paths import configure_runtime_env


def _cmd_doctor(as_json: bool = False) -> int:
    paths = configure_runtime_env()
    cfg = load_config(paths)
    statuses = check_all_dependencies(cfg=cfg, paths=paths)

    if as_json:
        print(
            json.dumps(
                {
                    "version": __version__,
                    "data_dir": str(paths.root),
                    "hardware": hardware_summary_line(paths),
                    "dependencies": [s.to_dict() for s in statuses],
                },
                indent=2,
            )
        )
        return 0 if all(s.installed for s in statuses if s.required) else 1

    console = Console()
    table = Table(title=f"ClipDev v{__version__} — Environment Check")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row("Hardware", "OK", hardware_summary_line(paths))
    for st in statuses:
        if st.installed:
            badge = "OK"
        elif st.required:
            badge = "MISSING"
        else:
            badge = "OPTIONAL"
        table.add_row(st.name, badge, st.message)

    console.print(table)
    return 0 if all(s.installed for s in statuses if s.required) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipdev",
        description="ClipDev — local-first AI video clipping terminal application (TUI).",
    )
    parser.add_argument("--version", action="version", version=f"clipdev {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("tui", help="Launch the ClipDev terminal interface (default).")
    doc = sub.add_parser("doctor", help="Inspect hardware, storage, FFmpeg, FFprobe, yt-dlp, and local models.")
    doc.add_argument("--json", action="store_true", help="Output dependency diagnostics as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_runtime_env()
    setup_logging()

    if args.command == "doctor":
        return _cmd_doctor(as_json=bool(getattr(args, "json", False)))

    # Default: launch Textual TUI
    from clipdev.tui.app import ClipDevApp

    app = ClipDevApp()
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
