"""Hardware inspection, disk-space checks, and conservative Whisper defaults."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil

from clipdev.exceptions import DiskSpaceError


@dataclass
class HardwareReport:
    os_name: str
    cpu_model: str
    logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    cuda_available: bool
    cuda_device_name: str
    free_disk_gb: float
    recommended_whisper_model: str
    recommended_compute_type: str
    recommended_device: str
    recommendation_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_cuda() -> tuple[bool, str]:
    """Check whether NVIDIA CUDA is actually usable without forcing heavy imports."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False, ""
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            return True, first.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return False, ""


def recommend_whisper_config(
    total_ram_gb: float,
    available_ram_gb: float,
    cuda_available: bool,
) -> tuple[str, str, str, str]:
    """Return conservative (model, compute_type, device, reason)."""
    if cuda_available:
        return (
            "medium",
            "float16",
            "cuda",
            "NVIDIA CUDA GPU detected; Medium/FP16 recommended after backend verification.",
        )
    if available_ram_gb < 4.5 or total_ram_gb < 10.0:
        return (
            "base",
            "int8",
            "cpu",
            f"Limited available RAM ({available_ram_gb:.1f} GB free / {total_ram_gb:.1f} GB total); using Base INT8 on CPU.",
        )
    return (
        "base",
        "int8",
        "cpu",
        f"CPU-only system ({total_ram_gb:.1f} GB RAM); defaulting to Base INT8 for stability (Small optional).",
    )


def inspect_hardware(target_path: Path | None = None) -> HardwareReport:
    mem = psutil.virtual_memory()
    total_gb = round(mem.total / (1024**3), 2)
    avail_gb = round(mem.available / (1024**3), 2)
    check_path = target_path or Path.home()
    try:
        usage = shutil.disk_usage(check_path)
        free_disk_gb = round(usage.free / (1024**3), 2)
    except OSError:
        free_disk_gb = 0.0

    cuda_ok, cuda_name = _detect_cuda()
    model, compute_type, device, reason = recommend_whisper_config(total_gb, avail_gb, cuda_ok)
    cpu_model = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "Unknown CPU")
    logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 1

    return HardwareReport(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_model=cpu_model,
        logical_cores=logical_cores,
        total_ram_gb=total_gb,
        available_ram_gb=avail_gb,
        cuda_available=cuda_ok,
        cuda_device_name=cuda_name,
        free_disk_gb=free_disk_gb,
        recommended_whisper_model=model,
        recommended_compute_type=compute_type,
        recommended_device=device,
        recommendation_reason=reason,
    )


def ensure_disk_space(target_dir: Path, required_mb: float) -> None:
    """Raise DiskSpaceError if target_dir lacks required free space."""
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    free_mb = free_bytes / (1024**2)
    if free_mb < required_mb:
        raise DiskSpaceError(
            f"Insufficient disk space at {target_dir}: {free_mb:.0f} MB free, need at least {required_mb:.0f} MB."
        )
