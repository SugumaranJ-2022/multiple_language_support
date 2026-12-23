from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import ctranslate2

from app.services.metrics import get_system_ram_mb


@dataclass
class HardwareInfo:
    logical_cores: int
    physical_cores: int
    total_ram_mb: float
    available_ram_mb: float
    cuda_available: bool
    cuda_device_count: int
    supported_cpu_compute_types: list[str]
    recommended_cpu_threads: int

    def to_dict(self) -> dict:
        return asdict(self)


def _detect_physical_cores(logical: int) -> int:
    try:
        import ctypes
        import sys

        if sys.platform == "win32":
            # Fallback heuristic when WMI is unavailable in sandboxed shells
            return max(1, logical // 2) if logical >= 4 else logical
    except Exception:
        pass
    return max(1, logical // 2) if logical >= 4 else logical


def detect_hardware() -> HardwareInfo:
    logical = os.cpu_count() or 4
    physical = _detect_physical_cores(logical)
    total_ram_mb, avail_ram_mb = get_system_ram_mb()

    try:
        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0

    try:
        compute_types = sorted(list(ctranslate2.get_supported_compute_types("cpu")))
    except Exception:
        compute_types = ["int8", "float32"]

    # Avoid thread oversubscription on laptops; physical cores (capped at 6) is typically optimal
    rec_threads = min(max(2, physical), 6) if logical >= 4 else logical

    return HardwareInfo(
        logical_cores=logical,
        physical_cores=physical,
        total_ram_mb=total_ram_mb,
        available_ram_mb=avail_ram_mb,
        cuda_available=cuda_count > 0,
        cuda_device_count=cuda_count,
        supported_cpu_compute_types=compute_types,
        recommended_cpu_threads=rec_threads,
    )
