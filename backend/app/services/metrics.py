from __future__ import annotations

import ctypes
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field


def get_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using OS-native APIs without external deps."""
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel32.GetCurrentProcess()
            fn = getattr(kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if fn(handle, ctypes.byref(counters), counters.cb):
                rss_mb = counters.WorkingSetSize / (1024.0 * 1024.0)
                peak_mb = counters.PeakWorkingSetSize / (1024.0 * 1024.0)
                return round(rss_mb, 1), round(peak_mb, 1)
        except Exception:
            pass
    else:
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
            peak_mb = usage.ru_maxrss / divisor
            return round(peak_mb, 1), round(peak_mb, 1)
        except Exception:
            pass
    return 0.0, 0.0


def get_system_ram_mb() -> tuple[float, float]:
    """Return (total_ram_mb, available_ram_mb)."""
    if sys.platform == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024.0 * 1024.0), 1),
                    round(stat.ullAvailPhys / (1024.0 * 1024.0), 1),
                )
        except Exception:
            pass
    return 0.0, 0.0


class CpuWindowSampler:
    """Measures process CPU utilization % over a wall-clock interval using time.process_time()."""

    def __init__(self) -> None:
        self._wall_start = time.perf_counter()
        self._cpu_start = time.process_time()

    def sample_percent(self) -> float:
        wall = max(1e-6, time.perf_counter() - self._wall_start)
        cpu = max(0.0, time.process_time() - self._cpu_start)
        cores = max(1, os.cpu_count() or 1)
        pct = (cpu / (wall * cores)) * 100.0
        return round(min(100.0, pct), 1)


@dataclass
class UtteranceMetrics:
    timestamp: float = field(default_factory=time.time)
    model_name: str = ""
    device: str = "cpu"
    compute_type: str = "int8"
    detected_language: str = "unknown"
    audio_duration_s: float = 0.0
    preprocess_ms: float = 0.0
    vad_ms: float = 0.0
    queue_wait_ms: float = 0.0
    transcription_ms: float = 0.0
    translation_ms: float = 0.0
    first_partial_ms: float | None = None
    final_response_ms: float = 0.0
    total_processing_ms: float = 0.0
    rtf: float = 0.0
    cpu_percent: float = 0.0
    rss_mb: float = 0.0
    peak_rss_mb: float = 0.0


class PerformanceTracker:
    """Stores recent real-time pipeline latency, RTF, CPU, and RAM measurements."""

    def __init__(self, max_history: int = 50) -> None:
        self.model_cold_load_ms: float | None = None
        self.model_warmup_ms: float | None = None
        self.it2_cold_load_ms: float | None = None
        self._history: deque[UtteranceMetrics] = deque(maxlen=max_history)

    def record(self, item: UtteranceMetrics) -> None:
        self._history.append(item)

    def latest(self) -> dict | None:
        return asdict(self._history[-1]) if self._history else None

    def summary(self) -> dict:
        rss_mb, peak_rss_mb = get_process_memory_mb()
        total_ram_mb, avail_ram_mb = get_system_ram_mb()
        return {
            "logical_cpus": os.cpu_count() or 1,
            "total_ram_mb": total_ram_mb,
            "available_ram_mb": avail_ram_mb,
            "process_rss_mb": rss_mb,
            "peak_rss_mb": peak_rss_mb,
            "model_cold_load_ms": self.model_cold_load_ms,
            "model_warmup_ms": self.model_warmup_ms,
            "it2_cold_load_ms": self.it2_cold_load_ms,
            "latest_utterance": self.latest(),
            "recent_count": len(self._history),
        }


performance_tracker = PerformanceTracker()
