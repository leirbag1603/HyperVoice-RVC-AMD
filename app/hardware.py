"""Automatic GPU tier detection (AMD DirectML RX 570 4GB+, NVIDIA CUDA, and CPU Lite)."""

from __future__ import annotations

import ctypes
import logging
import math
import os
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

VENDOR_AMD = 0x1002
VENDOR_NVIDIA = 0x10DE
VENDOR_INTEL = 0x8086


@dataclass
class HardwareProfile:
    """Resolved compute profile driving backend selection, precision, and FAISS placement."""

    requested_mode: str
    device_type: str  # "directml" | "cuda" | "cpu"
    gpu_device_id: int
    gpu_name: str
    vram_total_mb: int
    compute_capability: tuple[int, int] | None
    tier: str  # "amd_directml_hybrid" | "rtx_high" | "rtx_mid" | "gtx_turing_low_vram" | "gtx_pascal_legacy" | "cpu_lite"
    tier_label: str
    description: str
    cuda_available: bool
    directml_available: bool
    allow_fp16: bool
    allow_tf32: bool
    allow_cuda_graph: bool
    max_gpu_index_mb: float
    clear_cache_on_switch: bool
    cpu_threads: int
    recommended_preset: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "device_type": self.device_type,
            "gpu_device_id": self.gpu_device_id,
            "gpu_name": self.gpu_name,
            "vram_total_mb": int(self.vram_total_mb),
            "compute_capability": (
                f"{self.compute_capability[0]}.{self.compute_capability[1]}"
                if self.compute_capability is not None
                else None
            ),
            "tier": self.tier,
            "tier_label": self.tier_label,
            "description": self.description,
            "cuda_available": bool(self.cuda_available),
            "directml_available": bool(self.directml_available),
            "allow_fp16": bool(self.allow_fp16),
            "allow_tf32": bool(self.allow_tf32),
            "allow_cuda_graph": bool(self.allow_cuda_graph),
            "max_gpu_index_mb": (
                None if math.isinf(self.max_gpu_index_mb) else float(self.max_gpu_index_mb)
            ),
            "clear_cache_on_switch": bool(self.clear_cache_on_switch),
            "cpu_threads": int(self.cpu_threads),
            "recommended_preset": self.recommended_preset,
        }


def compute_optimal_cpu_threads(cpu_count: int, override: int = 0) -> int:
    """Pick optimal CPU threads without starving Windows or games."""
    total = max(1, int(cpu_count or 4))
    if override > 0:
        return max(1, min(total, int(override)))
    return max(2, min(8, max(2, total // 2)))


# --- Windows DXGI adapter enumeration (matches DirectML device_id ordering) ---


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", wintypes.WCHAR * 128),
        ("VendorId", wintypes.UINT),
        ("DeviceId", wintypes.UINT),
        ("SubSysId", wintypes.UINT),
        ("Revision", wintypes.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", wintypes.UINT),
    ]


_IID_IDXGIFactory1 = _GUID(
    0x770AAE78,
    0xF26F,
    0x4DBA,
    (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
)


def enumerate_dxgi_adapters() -> list[dict[str, Any]]:
    """Enumerate Windows DXGI adapters in exact DirectML device_id order."""
    if sys.platform != "win32":
        return []
    adapters: list[dict[str, Any]] = []
    factory = ctypes.c_void_p()
    try:
        dxgi = ctypes.WinDLL("dxgi.dll")
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(_IID_IDXGIFactory1), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return []

        vtbl = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        # IDXGIFactory1 vtable: IUnknown(3) + IDXGIObject(4) + IDXGIFactory(5) = index 12 is EnumAdapters1
        enum_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
        )(vtbl[12])
        release_factory = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])

        try:
            idx = 0
            while idx < 16:
                adapter = ctypes.c_void_p()
                hr_a = enum_fn(factory, idx, ctypes.byref(adapter))
                if hr_a != 0 or not adapter.value:
                    break
                avtbl = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                # IDXGIAdapter1 vtable: IUnknown(3) + IDXGIObject(4) + IDXGIAdapter(3) = index 10 is GetDesc1
                desc_fn = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(_DXGI_ADAPTER_DESC1),
                )(avtbl[10])
                release_adapter = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(avtbl[2])
                try:
                    desc = _DXGI_ADAPTER_DESC1()
                    if desc_fn(adapter, ctypes.byref(desc)) == 0:
                        is_sw = bool(desc.Flags & 0x2)  # DXGI_ADAPTER_FLAG_SOFTWARE
                        vram_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                        adapters.append(
                            {
                                "device_id": idx,
                                "name": str(desc.Description).strip(),
                                "vendor_id": int(desc.VendorId),
                                "dedicated_vram_mb": vram_mb,
                                "is_software": is_sw,
                            }
                        )
                finally:
                    release_adapter(adapter)
                idx += 1
        finally:
            release_factory(factory)
    except Exception as exc:
        logger.debug("DXGI adapter enumeration failed: %s", exc)
    return adapters


def select_preferred_dml_adapter(adapters: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the best discrete GPU for DirectML, prioritizing AMD Radeon (e.g., RX 570 4GB+)."""
    hw = [a for a in adapters if not a.get("is_software", False)]
    if not hw:
        return None
    amd_discrete = [
        a for a in hw if a.get("vendor_id") == VENDOR_AMD and a.get("dedicated_vram_mb", 0) >= 1500
    ]
    if amd_discrete:
        return max(amd_discrete, key=lambda a: a.get("dedicated_vram_mb", 0))
    # Any discrete AMD (even low dedicated VRAM / APU if nothing else)
    amd_any = [a for a in hw if a.get("vendor_id") == VENDOR_AMD]
    if amd_any and max(a.get("dedicated_vram_mb", 0) for a in hw) < 1500:
        return max(amd_any, key=lambda a: a.get("dedicated_vram_mb", 0))
    # Otherwise pick the highest-VRAM discrete DX12 GPU
    return max(hw, key=lambda a: a.get("dedicated_vram_mb", 0))


def is_directml_provider_available() -> bool:
    """Return True if onnxruntime exposes DmlExecutionProvider."""
    try:
        import onnxruntime as ort

        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def classify_hardware(
    requested_mode: str = "auto",
    cuda_available: bool = False,
    directml_available: bool = False,
    dml_adapter: dict[str, Any] | None = None,
    gpu_name: str = "CPU",
    vram_total_mb: int = 0,
    cc: tuple[int, int] | None = None,
    cpu_count: int = 4,
    cpu_threads_override: int = 0,
    gpu_device_id: int = 0,
    fp16_probe_fn: Callable[[], bool] | None = None,
) -> HardwareProfile:
    """Deterministically classify hardware into a safe execution tier."""
    req = requested_mode if requested_mode in ("auto", "directml", "cuda", "cpu") else "auto"
    threads = compute_optimal_cpu_threads(cpu_count, cpu_threads_override)

    # Explicit CPU mode
    if req == "cpu":
        return HardwareProfile(
            requested_mode=req,
            device_type="cpu",
            gpu_device_id=-1,
            gpu_name=f"CPU ({threads} hilos)",
            vram_total_mb=0,
            compute_capability=None,
            tier="cpu_lite",
            tier_label="CPU LIGERO",
            description=f"Modo Solo CPU activo • FP32 • {threads} hilos • FCPE",
            cuda_available=bool(cuda_available),
            directml_available=bool(directml_available),
            allow_fp16=False,
            allow_tf32=False,
            allow_cuda_graph=False,
            max_gpu_index_mb=0.0,
            clear_cache_on_switch=False,
            cpu_threads=threads,
            recommended_preset="cpu_lite",
        )

    # AMD / DirectML Hybrid Mode (priority when requested or when no CUDA is available)
    use_dml = (
        directml_available
        and dml_adapter is not None
        and (req == "directml" or (req == "auto" and not cuda_available))
    )
    if use_dml and dml_adapter is not None:
        dml_name = str(dml_adapter.get("name") or "GPU DirectML").strip()
        dml_vram = int(dml_adapter.get("dedicated_vram_mb") or 0)
        dml_id = int(dml_adapter.get("device_id") or 0)
        is_amd = int(dml_adapter.get("vendor_id") or 0) == VENDOR_AMD
        label = "AMD DirectML" if is_amd else "DirectML GPU"
        vram_tag = f" ({round(dml_vram / 1024)} GB)" if dml_vram >= 512 else ""
        short = dml_name.replace("AMD ", "").replace("NVIDIA GeForce ", "").strip()
        return HardwareProfile(
            requested_mode=req,
            device_type="directml",
            gpu_device_id=dml_id,
            gpu_name=dml_name,
            vram_total_mb=dml_vram,
            compute_capability=None,
            tier="amd_directml_hybrid",
            tier_label=label,
            description=f"{short}{vram_tag} • ONNX DirectML FP32 + CPU (FCPE + FAISS)",
            cuda_available=bool(cuda_available),
            directml_available=True,
            allow_fp16=False,  # Polaris (RX 570) is safest & clean in FP32
            allow_tf32=False,
            allow_cuda_graph=False,
            max_gpu_index_mb=0.0,  # Keep FAISS on CPU to protect 4 GB VRAM
            clear_cache_on_switch=True,
            cpu_threads=threads,
            recommended_preset="amd_rx570_gaming",
        )

    # Fallback to CPU if neither CUDA nor DirectML is usable
    if not cuda_available:
        return HardwareProfile(
            requested_mode=req,
            device_type="cpu",
            gpu_device_id=-1,
            gpu_name=f"CPU ({threads} hilos)",
            vram_total_mb=0,
            compute_capability=None,
            tier="cpu_lite",
            tier_label="CPU LIGERO",
            description=f"Sin GPU DirectML/CUDA detectada • Solo CPU FP32 • {threads} hilos • FCPE",
            cuda_available=False,
            directml_available=bool(directml_available),
            allow_fp16=False,
            allow_tf32=False,
            allow_cuda_graph=False,
            max_gpu_index_mb=0.0,
            clear_cache_on_switch=False,
            cpu_threads=threads,
            recommended_preset="cpu_lite",
        )

    # NVIDIA CUDA tiers (preserved for compatibility if someone runs on NVIDIA)
    major, minor = cc or (0, 0)
    short_gpu = gpu_name.replace("NVIDIA GeForce ", "").strip()
    is_gtx16 = any(tag in gpu_name for tag in ("1630", "1650", "1660"))

    if (major, minor) >= (7, 5) and vram_total_mb >= 7500 and not is_gtx16:
        allow_tf32 = (major, minor) >= (8, 0)
        arch_tag = "FP16 + TF32 + CUDA Graphs" if allow_tf32 else "FP16 + CUDA Graphs"
        return HardwareProfile(
            requested_mode=req,
            device_type="cuda",
            gpu_device_id=gpu_device_id,
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            compute_capability=(major, minor),
            tier="rtx_high",
            tier_label="RTX FP16",
            description=f"{short_gpu} ({round(vram_total_mb / 1024)} GB) • {arch_tag}",
            cuda_available=True,
            directml_available=bool(directml_available),
            allow_fp16=True,
            allow_tf32=allow_tf32,
            allow_cuda_graph=True,
            max_gpu_index_mb=float("inf"),
            clear_cache_on_switch=False,
            cpu_threads=threads,
            recommended_preset="gaming_balanced",
        )

    if (major, minor) >= (7, 5) and vram_total_mb >= 5500 and not is_gtx16:
        allow_tf32 = (major, minor) >= (8, 0)
        return HardwareProfile(
            requested_mode=req,
            device_type="cuda",
            gpu_device_id=gpu_device_id,
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            compute_capability=(major, minor),
            tier="rtx_mid",
            tier_label="RTX Mid FP16",
            description=f"{short_gpu} ({round(vram_total_mb / 1024)} GB) • FP16 + CUDA Graphs (Index GPU ≤80MB)",
            cuda_available=True,
            directml_available=bool(directml_available),
            allow_fp16=True,
            allow_tf32=allow_tf32,
            allow_cuda_graph=True,
            max_gpu_index_mb=80.0,
            clear_cache_on_switch=(vram_total_mb < 7500),
            cpu_threads=threads,
            recommended_preset="gaming_balanced",
        )

    if (major, minor) >= (7, 0):
        fp16_ok = True
        if fp16_probe_fn is not None:
            try:
                fp16_ok = bool(fp16_probe_fn())
            except Exception as exc:
                logger.warning("FP16 stability probe failed (%s); falling back to FP32.", exc)
                fp16_ok = False
        allow_tf32 = (major, minor) >= (8, 0)
        allow_graph = vram_total_mb >= 5500
        max_idx = 0.0 if vram_total_mb < 5500 else 64.0
        label = "GTX FP16" if fp16_ok else "GTX FP32"
        return HardwareProfile(
            requested_mode=req,
            device_type="cuda",
            gpu_device_id=gpu_device_id,
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            compute_capability=(major, minor),
            tier="gtx_turing_low_vram",
            tier_label=label,
            description=(
                f"{short_gpu} ({round(vram_total_mb / 1024)} GB) • "
                f"{'FP16' if fp16_ok else 'FP32 seguro'} • "
                f"{'Index CPU' if max_idx == 0.0 else 'Index ≤64MB'}"
            ),
            cuda_available=True,
            directml_available=bool(directml_available),
            allow_fp16=fp16_ok,
            allow_tf32=allow_tf32,
            allow_cuda_graph=allow_graph,
            max_gpu_index_mb=max_idx,
            clear_cache_on_switch=True,
            cpu_threads=threads,
            recommended_preset="gaming_ultra",
        )

    max_idx = 0.0 if vram_total_mb < 5500 else 64.0
    return HardwareProfile(
        requested_mode=req,
        device_type="cuda",
        gpu_device_id=gpu_device_id,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        compute_capability=(major, minor),
        tier="gtx_pascal_legacy",
        tier_label="GTX FP32",
        description=(
            f"{short_gpu} ({round(vram_total_mb / 1024)} GB) • "
            f"FP32 nativo sin Tensor Cores • "
            f"{'Index CPU' if max_idx == 0.0 else 'Index ≤64MB'}"
        ),
        cuda_available=True,
        directml_available=bool(directml_available),
        allow_fp16=False,
        allow_tf32=False,
        allow_cuda_graph=False,
        max_gpu_index_mb=max_idx,
        clear_cache_on_switch=True,
        cpu_threads=threads,
        recommended_preset="gaming_ultra",
    )


def _probe_fp16_stability(gpu_device_id: int) -> bool:
    """Quick FP16 sanity check (Conv1d/2d, ConvTranspose1d/2d, GRU) to catch GTX 16xx NaN bugs."""
    import torch

    device = torch.device(f"cuda:{gpu_device_id}")
    with torch.inference_mode():
        conv1 = torch.nn.Conv1d(16, 16, kernel_size=3, padding=1).to(device=device, dtype=torch.float16)
        x1 = torch.randn(1, 16, 64, device=device, dtype=torch.float16)
        if not torch.isfinite(conv1(x1)).all():
            return False

        ct1 = torch.nn.ConvTranspose1d(16, 16, kernel_size=4, stride=2, padding=1).to(
            device=device, dtype=torch.float16
        )
        if not torch.isfinite(ct1(x1)).all():
            return False

        conv2 = torch.nn.Conv2d(8, 8, kernel_size=3, padding=1).to(device=device, dtype=torch.float16)
        x2 = torch.randn(1, 8, 32, 32, device=device, dtype=torch.float16)
        if not torch.isfinite(conv2(x2)).all():
            return False

        ct2 = torch.nn.ConvTranspose2d(8, 8, kernel_size=3, stride=2, padding=1, output_padding=1).to(
            device=device, dtype=torch.float16
        )
        if not torch.isfinite(ct2(x2)).all():
            return False

        gru = torch.nn.GRU(16, 16, num_layers=1, batch_first=True, bidirectional=True).to(
            device=device, dtype=torch.float16
        )
        xg = torch.randn(1, 16, 16, device=device, dtype=torch.float16)
        yg, _ = gru(xg)
        if not torch.isfinite(yg).all():
            return False
    return True


def detect_hardware_profile(
    requested_mode: str = "auto",
    gpu_device_id: int = 0,
    cpu_threads: int = 0,
) -> HardwareProfile:
    """Probe the local machine and return the resolved HardwareProfile."""
    cpu_count = os.cpu_count() or 4
    cuda_ok = False
    gpu_name = "CPU"
    vram_mb = 0
    cc: tuple[int, int] | None = None
    dev_idx = max(0, int(gpu_device_id))

    dml_ok = is_directml_provider_available()
    adapters = enumerate_dxgi_adapters() if dml_ok else []
    dml_adapter = select_preferred_dml_adapter(adapters) if adapters else None

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            if dev_idx >= torch.cuda.device_count():
                dev_idx = 0
            props = torch.cuda.get_device_properties(dev_idx)
            gpu_name = str(props.name)
            vram_mb = int(props.total_memory // (1024 * 1024))
            cc = (int(props.major), int(props.minor))
    except Exception as exc:
        logger.warning("CUDA probe failed (%s); checking DirectML/CPU.", exc)
        cuda_ok = False

    profile = classify_hardware(
        requested_mode=requested_mode,
        cuda_available=cuda_ok,
        directml_available=dml_ok,
        dml_adapter=dml_adapter,
        gpu_name=gpu_name,
        vram_total_mb=vram_mb,
        cc=cc,
        cpu_count=cpu_count,
        cpu_threads_override=cpu_threads,
        gpu_device_id=dev_idx,
        fp16_probe_fn=(lambda: _probe_fp16_stability(dev_idx)) if cuda_ok else None,
    )
    logger.info(
        "Hardware profile: tier=%s device=%s id=%d fp16=%s max_gpu_idx=%s threads=%d (%s)",
        profile.tier,
        profile.device_type,
        profile.gpu_device_id,
        profile.allow_fp16,
        "inf" if math.isinf(profile.max_gpu_index_mb) else f"{profile.max_gpu_index_mb:.0f}MB",
        profile.cpu_threads,
        profile.description,
    )
    return profile
