"""Application configuration, presets, and legacy vcclient resource paths."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
SLOT_OVERRIDES_PATH = PROJECT_ROOT / "slot_overrides.json"
LOCAL_MODELS_DIR = PROJECT_ROOT / "models"


def _resolve_legacy_main_dir() -> Path:
    env_dir = os.environ.get("HYPERVOICE_LEGACY_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    default_legacy = Path.home() / "Downloads" / "Compressed" / "dist" / "main"
    if default_legacy.exists():
        return default_legacy
    return PROJECT_ROOT / "assets"


LEGACY_MAIN_DIR = _resolve_legacy_main_dir()
LEGACY_MODEL_DIR = LEGACY_MAIN_DIR / "model_dir"
LEGACY_MODULES_DIR = LEGACY_MAIN_DIR / "modules"


class HotkeysConfig(BaseModel):
    """Global Windows hotkeys."""

    toggle_passthrough: str = "<ctrl>+<alt>+v"
    toggle_mute: str = "<ctrl>+<alt>+m"
    flush_buffers: str = "<ctrl>+<alt>+r"
    quick_slot_1: str = "<ctrl>+<alt>+1"
    quick_slot_2: str = "<ctrl>+<alt>+2"
    quick_slot_3: str = "<ctrl>+<alt>+3"
    quick_slot_4: str = "<ctrl>+<alt>+4"
    quick_slots: list[int] = Field(default_factory=lambda: [17, 16, 11, 24])


class AppConfig(BaseModel):
    """Persisted HyperVoice RVC settings."""

    # Audio device settings (matched by name + host_api so Windows index shifts don't break setup)
    host_api_preference: str = "Windows WASAPI"
    input_device_name: str = ""
    output_device_name: str = "CABLE Input (VB-Audio Virtual Cable)"
    monitor_device_name: str = ""
    sample_rate: int = 48000
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    monitor_gain_db: float = 0.0
    enable_high_pass: bool = True
    high_pass_hz: float = 80.0
    enable_limiter: bool = True

    # Real-time buffering & latency ceiling
    block_time: float = 0.20
    extra_time: float = 0.45
    crossfade_time: float = 0.035
    sola_search_time: float = 0.010
    max_queue_blocks: float = 1.5
    max_output_blocks: float = 2.3
    noise_gate_db: float = -40.0
    gate_hangover_sec: float = 0.25

    # RVC / ML inference
    current_slot_index: int = 5
    compute_mode: Literal["auto", "directml", "cuda", "cpu"] = "auto"
    cpu_threads: int = 0
    cpu_skip_index: bool = False
    pitch_estimator: Literal["rmvpe", "fcpe"] = "fcpe"
    use_fp16: bool = False
    use_gpu_index: bool = False
    gpu_device_id: int = 0
    rms_mix_rate: float = 1.0
    formant_shift: float = 0.0

    # OS & hotkeys
    process_priority: Literal["normal", "above_normal", "high"] = "high"
    auto_start_audio: bool = False
    hotkeys: HotkeysConfig = Field(default_factory=HotkeysConfig)


class SlotOverride(BaseModel):
    """Per-slot user tuning stored locally without touching legacy model_dir."""

    pitch_shift: int | None = None
    index_ratio: float | None = None
    protect_ratio: float | None = None
    rms_mix_rate: float | None = None
    formant_shift: float | None = None
    favorite: bool | None = None


PRESETS: dict[str, dict[str, Any]] = {
    "amd_rx570_gaming": {
        "label": "AMD RX 570 / 4GB Gaming",
        "description": "Recomendado: 200ms bloque + 450ms contexto • HuBERT/RVC en DirectML FP32 + FCPE/FAISS en CPU.",
        "compute_mode": "auto",
        "block_time": 0.20,
        "extra_time": 0.45,
        "crossfade_time": 0.035,
        "sola_search_time": 0.010,
        "max_queue_blocks": 1.5,
        "max_output_blocks": 2.3,
        "pitch_estimator": "fcpe",
    },
    "amd_low_latency": {
        "label": "AMD Ultra-Bajo Delay",
        "description": "150ms bloque + 350ms contexto + FCPE. Ideal para shooters competitivos si tu CPU va sobrado.",
        "compute_mode": "auto",
        "block_time": 0.15,
        "extra_time": 0.35,
        "crossfade_time": 0.03,
        "sola_search_time": 0.010,
        "max_queue_blocks": 1.35,
        "max_output_blocks": 2.2,
        "pitch_estimator": "fcpe",
    },
    "amd_quality": {
        "label": "AMD Alta Calidad",
        "description": "250ms bloque + 750ms contexto + FCPE en CPU. Voz más estable para Discord/streaming.",
        "compute_mode": "auto",
        "block_time": 0.25,
        "extra_time": 0.75,
        "crossfade_time": 0.045,
        "sola_search_time": 0.012,
        "max_queue_blocks": 1.5,
        "max_output_blocks": 2.4,
        "pitch_estimator": "fcpe",
    },
    "cpu_lite": {
        "label": "Solo CPU (Modo Ligero)",
        "description": "Sin GPU: 280ms bloque + 250ms contexto + FCPE FP32 (tiempo real en CPU, calidad ligera).",
        "compute_mode": "cpu",
        "block_time": 0.28,
        "extra_time": 0.25,
        "crossfade_time": 0.03,
        "sola_search_time": 0.008,
        "max_queue_blocks": 1.6,
        "max_output_blocks": 2.5,
        "pitch_estimator": "fcpe",
    },
}


def load_config_with_meta() -> tuple[AppConfig, bool]:
    """Load config.json or initialize defaults, returning (config, created_new)."""
    LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            return AppConfig.model_validate(data), False
        except Exception as exc:
            logger.warning("Failed to parse config.json, using defaults: %s", exc)
    cfg = AppConfig()
    save_config(cfg)
    return cfg, True


def load_config() -> AppConfig:
    """Load config.json or initialize defaults."""
    cfg, _ = load_config_with_meta()
    return cfg


def save_config(cfg: AppConfig) -> None:
    """Persist AppConfig to config.json."""
    CONFIG_PATH.write_text(
        json.dumps(cfg.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_slot_overrides() -> dict[int, SlotOverride]:
    """Load local per-slot overrides."""
    if not SLOT_OVERRIDES_PATH.exists():
        return {}
    try:
        raw = json.loads(SLOT_OVERRIDES_PATH.read_text(encoding="utf-8"))
        return {int(k): SlotOverride.model_validate(v) for k, v in raw.items()}
    except Exception as exc:
        logger.warning("Failed to parse slot_overrides.json: %s", exc)
        return {}


def save_slot_overrides(overrides: dict[int, SlotOverride]) -> None:
    """Persist local per-slot overrides."""
    payload = {str(k): v.model_dump(exclude_none=True) for k, v in overrides.items()}
    SLOT_OVERRIDES_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
