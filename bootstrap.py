"""Cross-platform thin bootstrap for ClipDev (stdlib-only; delegates dependency sync to uv)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MIN_PYTHON = (3, 11)
MAX_PYTHON_EXCL = (3, 15)


def resolve_default_data_root() -> Path:
    env_home = os.environ.get("CLIPDEV_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    if sys.platform.startswith("win"):
        if Path("D:\\").exists():
            return Path(r"D:\ClipDevData")
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            return Path(local_app) / "ClipDev"
        return Path.home() / ".clipdev"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ClipDev"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg_data) / "clipdev") if xdg_data else (Path.home() / ".local" / "share" / "clipdev")


def configure_env(data_root: Path) -> None:
    os.environ.setdefault("CLIPDEV_HOME", str(data_root))
    hf_cache = data_root / "models" / "hf"
    tmp_dir = data_root / "tmp"
    os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_cache))
    os.environ.setdefault("TEMP", str(tmp_dir))
    os.environ.setdefault("TMP", str(tmp_dir))
    for sub in ("cache", "output", "logs", "models", "models/hf", "models/vision", "config", "tmp", "music/hype", "music/funny", "music/tense", "music/chill"):
        (data_root / sub).mkdir(parents=True, exist_ok=True)


def find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    exe = "uv.exe" if os.name == "nt" else "uv"
    local_bin = Path.home() / ".local" / "bin" / exe
    if local_bin.is_file():
        return str(local_bin)
    return None


def sync_environment(uv_exe: str, repair: bool = False) -> int:
    cmd = [uv_exe, "sync", "--extra", "dev"]
    if repair:
        cmd.append("--reinstall-package")
        cmd.append("clipdev")
    print("[ClipDev] Checking Python environment and dependencies...")
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    mode = "launch"
    forward_args = args
    if args and args[0] in ("launch", "setup", "doctor", "repair"):
        mode = args[0]
        forward_args = args[1:]

    if not (MIN_PYTHON <= (sys.version_info.major, sys.version_info.minor) < MAX_PYTHON_EXCL):
        print(
            f"[ClipDev] ERROR: Python {sys.version_info.major}.{sys.version_info.minor} is unsupported. "
            "Requires Python >=3.11 and <3.15."
        )
        return 1

    data_root = resolve_default_data_root()
    try:
        configure_env(data_root)
    except OSError as exc:
        print(f"[ClipDev] ERROR: Cannot create data directory '{data_root}': {exc}")
        return 1

    uv_exe = find_uv()
    if not uv_exe:
        print("[ClipDev] ERROR: 'uv' was not found.")
        if os.name == "nt":
            print('  Install (PowerShell): powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"')
        else:
            print("  Install: curl -LsSf https://astral.sh/uv/install.sh | sh")
        return 1

    if mode == "repair":
        rc = sync_environment(uv_exe, repair=True)
        if rc != 0:
            print("[ClipDev] ERROR: Repair failed. User data under CLIPDEV_HOME was NOT deleted.")
            return rc
        print("[ClipDev] Repair complete. Running doctor check...")
        return subprocess.run([uv_exe, "run", "clipdev", "doctor"], cwd=str(PROJECT_ROOT), check=False).returncode

    # Always sync dependencies cleanly from pyproject.toml + uv.lock (fast no-op when already healthy)
    rc = sync_environment(uv_exe, repair=False)
    if rc != 0:
        print("[ClipDev] ERROR: Dependency sync failed. Check network access and try `start.bat repair` / `./start.sh repair`.")
        return rc

    if mode == "setup":
        print(f"[ClipDev] Setup complete. Data directory: {data_root}")
        print("[ClipDev] Running environment check...")
        return subprocess.run([uv_exe, "run", "clipdev", "doctor"], cwd=str(PROJECT_ROOT), check=False).returncode

    if mode == "doctor":
        return subprocess.run([uv_exe, "run", "clipdev", "doctor", *forward_args], cwd=str(PROJECT_ROOT), check=False).returncode

    print("[ClipDev] Launching ClipDev...")
    return subprocess.run([uv_exe, "run", "clipdev", *forward_args], cwd=str(PROJECT_ROOT), check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
