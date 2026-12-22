"""Windows 11 real-time process/thread priority, EcoQoS anti-throttle, and GPU telemetry."""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Windows constants
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
HIGH_PRIORITY_CLASS = 0x00000080
NORMAL_PRIORITY_CLASS = 0x00000020
PROCESS_POWER_THROTTLING_INFORMATION = 4
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
AVRT_PRIORITY_HIGH = 1


class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.ULONG),
        ("ControlMask", wintypes.ULONG),
        ("StateMask", wintypes.ULONG),
    ]


@dataclass
class OptimizationStatus:
    """Tracks active Windows real-time optimizations."""

    priority_class: str = "normal"
    eco_qos_disabled: bool = False
    timer_1ms_active: bool = False
    errors: list[str] = field(default_factory=list)


_opt_status = OptimizationStatus()
_nvml_initialized = False
_nvml_failed = False


def get_optimization_status() -> dict[str, Any]:
    """Return current OS optimization status as a JSON-serializable dict."""
    return {
        "priority_class": _opt_status.priority_class,
        "eco_qos_disabled": _opt_status.eco_qos_disabled,
        "timer_1ms_active": _opt_status.timer_1ms_active,
        "errors": list(_opt_status.errors),
    }


def enable_realtime_process_optimizations(priority: str = "high") -> OptimizationStatus:
    """Configure Windows process priority, disable EcoQoS throttling, and enable 1ms timer."""
    _opt_status.errors.clear()
    if sys.platform != "win32":
        return _opt_status

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetProcessInformation.restype = wintypes.BOOL

    proc = kernel32.GetCurrentProcess()

    prio_map = {
        "normal": NORMAL_PRIORITY_CLASS,
        "above_normal": ABOVE_NORMAL_PRIORITY_CLASS,
        "high": HIGH_PRIORITY_CLASS,
    }
    prio_key = priority if priority in prio_map else "high"
    if kernel32.SetPriorityClass(proc, prio_map[prio_key]):
        _opt_status.priority_class = prio_key
    else:
        err = ctypes.get_last_error()
        _opt_status.errors.append(f"SetPriorityClass failed: {err}")

    # Disable Windows 11 EcoQoS / Efficiency Mode throttling so fullscreen games never demote us to E-cores.
    state = _PROCESS_POWER_THROTTLING_STATE(
        Version=1,
        ControlMask=PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask=0,
    )
    if kernel32.SetProcessInformation(
        proc,
        PROCESS_POWER_THROTTLING_INFORMATION,
        ctypes.byref(state),
        ctypes.sizeof(state),
    ):
        _opt_status.eco_qos_disabled = True
    else:
        err = ctypes.get_last_error()
        _opt_status.errors.append(f"SetProcessInformation(EcoQoS off) failed: {err}")

    if not _opt_status.timer_1ms_active:
        try:
            winmm = ctypes.WinDLL("winmm")
            if winmm.timeBeginPeriod(1) == 0:
                _opt_status.timer_1ms_active = True
        except Exception as exc:
            _opt_status.errors.append(f"timeBeginPeriod(1) failed: {exc}")

    return _opt_status


def disable_timer_resolution() -> None:
    """Restore default Windows timer resolution on shutdown."""
    if sys.platform != "win32" or not _opt_status.timer_1ms_active:
        return
    try:
        winmm = ctypes.WinDLL("winmm")
        winmm.timeEndPeriod(1)
        _opt_status.timer_1ms_active = False
    except Exception:
        pass


def register_pro_audio_thread() -> int | None:
    """Register current thread with Windows MMCSS 'Pro Audio' scheduler."""
    if sys.platform != "win32":
        return None
    try:
        avrt = ctypes.WinDLL("avrt", use_last_error=True)
        avrt.AvSetMmThreadCharacteristicsW.argtypes = [
            wintypes.LPCWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        avrt.AvSetMmThreadCharacteristicsW.restype = wintypes.HANDLE
        avrt.AvSetMmThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        avrt.AvSetMmThreadPriority.restype = wintypes.BOOL

        task_index = wintypes.DWORD(0)
        handle = avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ctypes.byref(task_index))
        if handle:
            avrt.AvSetMmThreadPriority(handle, AVRT_PRIORITY_HIGH)
            return int(handle)
    except Exception as exc:
        logger.debug("MMCSS Pro Audio registration failed: %s", exc)
    return None


def unregister_pro_audio_thread(handle: int | None) -> None:
    """Revert MMCSS 'Pro Audio' registration for current thread."""
    if sys.platform != "win32" or not handle:
        return
    try:
        avrt = ctypes.WinDLL("avrt", use_last_error=True)
        avrt.AvRevertMmThreadCharacteristics.argtypes = [wintypes.HANDLE]
        avrt.AvRevertMmThreadCharacteristics.restype = wintypes.BOOL
        avrt.AvRevertMmThreadCharacteristics(wintypes.HANDLE(handle))
    except Exception:
        pass


def get_hardware_telemetry(
    gpu_index: int = 0,
    active_device: str = "cuda",
    cpu_threads: int | None = None,
    gpu_name_hint: str | None = None,
    vram_total_mb_hint: float = 0.0,
) -> dict[str, Any]:
    """Read GPU VRAM, utilization, and temperature via NVML, DirectML hint, or CPU fallback."""
    global _nvml_initialized, _nvml_failed

    if active_device == "cpu":
        label = f"Modo CPU ({cpu_threads} hilos)" if cpu_threads else "Modo CPU"
        return {
            "gpu_name": label,
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "gpu_util_pct": None,
            "gpu_temp_c": None,
        }

    if active_device == "directml":
        label = gpu_name_hint or "GPU DirectML"
        return {
            "gpu_name": label,
            "vram_used_mb": None,
            "vram_total_mb": round(float(vram_total_mb_hint or 0.0), 1),
            "gpu_util_pct": None,
            "gpu_temp_c": None,
        }

    if not _nvml_failed:
        try:
            import pynvml

            if not _nvml_initialized:
                pynvml.nvmlInit()
                _nvml_initialized = True
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="ignore")
            return {
                "gpu_name": name,
                "vram_used_mb": round(mem.used / (1024**2), 1),
                "vram_total_mb": round(mem.total / (1024**2), 1),
                "gpu_util_pct": int(util.gpu),
                "gpu_temp_c": int(temp),
            }
        except Exception:
            _nvml_failed = True

    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(gpu_index)
            used_b = total_b - free_b
            return {
                "gpu_name": torch.cuda.get_device_name(gpu_index),
                "vram_used_mb": round(used_b / (1024**2), 1),
                "vram_total_mb": round(total_b / (1024**2), 1),
                "gpu_util_pct": None,
                "gpu_temp_c": None,
            }
    except Exception:
        pass

    return {
        "gpu_name": "CPU",
        "vram_used_mb": 0.0,
        "vram_total_mb": 0.0,
        "gpu_util_pct": None,
        "gpu_temp_c": None,
    }
