"""Main engine controller coordinating AudioEngine, RVCPipeline, worker thread, and telemetry."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from app.audio.audio_engine import NativeAudioEngine
from app.config import PRESETS, AppConfig, load_config_with_meta, save_config
from app.hotkeys import HotkeysManager
from app.manager.slot_manager import SlotManager, VoiceSlot
from app.ml.pipeline import PipelineRuntimeParams, RVCPipeline
from app.sys_opt import (
    disable_timer_resolution,
    enable_realtime_process_optimizations,
    get_hardware_telemetry,
    get_optimization_status,
    register_pro_audio_thread,
    unregister_pro_audio_thread,
)

logger = logging.getLogger(__name__)


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


class EngineController:
    """Thread-safe facade controlling RVC inference, audio I/O, and live telemetry."""

    def __init__(self) -> None:
        self.config, created_new = load_config_with_meta()
        enable_realtime_process_optimizations(self.config.process_priority)

        self.slots = SlotManager()
        self.pipeline = self._create_pipeline()

        # On a brand-new install (no existing config.json), auto-tune defaults to detected hardware tier
        if created_new:
            rec_key = self.pipeline.hw_profile.recommended_preset
            if rec_key in PRESETS:
                preset = PRESETS[rec_key]
                for k, v in preset.items():
                    if k not in ("label", "description") and hasattr(self.config, k):
                        setattr(self.config, k, v)
                save_config(self.config)
                self.pipeline.configure_buffers(
                    self.config.block_time,
                    self.config.extra_time,
                    self.config.crossfade_time,
                    self.config.sola_search_time,
                )
        self.audio = NativeAudioEngine(sample_rate=self.config.sample_rate)
        self.hotkeys = HotkeysManager()

        self._ctrl_lock = threading.RLock()
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._auto_drops = 0
        self._flush_gen = 0

        # Streaming high-pass filter state
        self._hp_sos: np.ndarray | None = None
        self._hp_zi: np.ndarray | None = None
        self._rebuild_filters()

        # Rolling performance history
        self._history: deque[float] = deque(maxlen=80)
        self._last_timings: dict[str, Any] = {
            "hubert_ms": 0.0,
            "pitch_ms": 0.0,
            "index_ms": 0.0,
            "rvc_ms": 0.0,
            "sola_ms": 0.0,
            "total_ms": 0.0,
            "skipped_gate": True,
        }
        self._last_hw_poll = 0.0
        self._hw_cache: dict[str, Any] = get_hardware_telemetry(
            self.config.gpu_device_id,
            active_device=self.pipeline.hw_profile.device_type,
            cpu_threads=self.pipeline.hw_profile.cpu_threads,
            gpu_name_hint=self.pipeline.hw_profile.gpu_name,
            vram_total_mb_hint=self.pipeline.hw_profile.vram_total_mb,
        )
        self._switching_model = False

        self._apply_audio_settings()
        self._load_initial_slot()
        self.pipeline.prewarm_pitch_estimator(self.config.pitch_estimator)
        self._start_hotkeys()

        if self.config.auto_start_audio:
            try:
                self.start_audio()
            except Exception as exc:
                logger.warning("Auto-start audio failed: %s", exc)

    def _create_pipeline(self) -> RVCPipeline:
        return RVCPipeline(
            gpu_device_id=self.config.gpu_device_id,
            use_fp16=self.config.use_fp16,
            use_gpu_index=self.config.use_gpu_index,
            io_sample_rate=self.config.sample_rate,
            block_time=self.config.block_time,
            extra_time=self.config.extra_time,
            crossfade_time=self.config.crossfade_time,
            sola_search_time=self.config.sola_search_time,
            compute_mode=self.config.compute_mode,
            cpu_threads=self.config.cpu_threads,
            cpu_skip_index=self.config.cpu_skip_index,
        )

    def _rebuild_filters(self) -> None:
        cutoff = max(20.0, min(500.0, float(self.config.high_pass_hz)))
        self._hp_sos = butter(2, cutoff, btype="highpass", fs=self.config.sample_rate, output="sos")
        self._hp_zi = sosfilt_zi(self._hp_sos) * 0.0

    def _apply_audio_settings(self) -> None:
        self.audio.input_gain = _db_to_lin(self.config.input_gain_db)
        self.audio.monitor_gain = _db_to_lin(self.config.monitor_gain_db)
        self.audio.set_limits(
            self.pipeline.block_samples_io,
            self.config.max_queue_blocks,
            self.config.max_output_blocks,
        )

    def _load_initial_slot(self) -> None:
        slot = self.slots.get_slot(self.config.current_slot_index)
        if slot is None and self.slots.slots:
            slot = next(iter(self.slots.slots.values()))
        if slot is not None:
            try:
                self.select_slot(slot.slot_index)
            except Exception as exc:
                logger.error("Failed loading initial slot %s: %s", slot.slot_index, exc)

    def _start_hotkeys(self) -> None:
        self.hotkeys.start(
            self.config.hotkeys,
            on_passthrough=lambda: self.set_passthrough(not self.audio.passthrough),
            on_mute=lambda: self.set_mute(not self.audio.muted),
            on_flush=self.flush_buffers,
            on_quick_slot=self._safe_quick_slot,
        )

    def _safe_quick_slot(self, slot_id: int) -> None:
        try:
            self.select_slot(slot_id)
        except Exception as exc:
            logger.warning("Quick slot switch %s failed: %s", slot_id, exc)

    def get_active_slot(self) -> VoiceSlot | None:
        return self.slots.get_slot(self.config.current_slot_index)

    def select_slot(self, slot_index: int) -> dict[str, Any]:
        slot = self.slots.get_slot(slot_index)
        if slot is None:
            raise KeyError(f"Slot {slot_index} no existe")

        with self._ctrl_lock:
            self._switching_model = True
            try:
                embed_dim = 256 if "l9" in slot.embedder else 768
                res = self.pipeline.load_slot(
                    slot_index=slot.slot_index,
                    model_path=slot.model_path,
                    index_path=slot.index_path,
                    is_onnx=slot.is_onnx,
                    sample_rate=slot.sample_rate,
                    is_f0=slot.is_f0,
                    embed_dim=embed_dim,
                )
                self.config.current_slot_index = slot.slot_index
                save_config(self.config)
                self.flush_buffers()
                self.audio.last_error = None
                return res
            finally:
                self._switching_model = False

    def start_audio(self) -> None:
        with self._ctrl_lock:
            if self.audio.running:
                return
            if self.pipeline.rvc_model is None and not self.audio.passthrough:
                raise RuntimeError(
                    "No hay ningún modelo de voz cargado. Importa un archivo .pth con '+ Importar .pth' primero."
                )
            self._apply_audio_settings()
            # 10ms PortAudio callback granularity (480 frames @ 48 kHz)
            cb_frames = max(256, self.config.sample_rate // 100)
            self.audio.start(
                input_device_name=self.config.input_device_name,
                output_device_name=self.config.output_device_name,
                monitor_device_name=self.config.monitor_device_name,
                host_api_preference=self.config.host_api_preference,
                callback_frames=cb_frames,
            )
            self._stop_event.clear()
            self.audio.last_error = None
            self._worker_thread = threading.Thread(
                target=self._inference_loop,
                name="HyperVoice-Inference",
                daemon=True,
            )
            self._worker_thread.start()

    def stop_audio(self) -> None:
        with self._ctrl_lock:
            self._stop_event.set()
            self.audio.stop()
            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=1.5)
            self._worker_thread = None
            self.audio.last_error = None

    def flush_buffers(self) -> dict[str, Any]:
        """Atomically clear audio rings, GPU rolling context, HP filter, and drop counters."""
        self._flush_gen += 1
        self.audio.flush_buffers()
        self.pipeline.reset_state()
        if self._hp_sos is not None:
            self._hp_zi = sosfilt_zi(self._hp_sos) * 0.0
        self._auto_drops = 0
        self.audio.input_ring.reset_stats()
        self.audio.output_ring.reset_stats()
        self.audio.monitor_ring.reset_stats()
        # Clear once more after reset_state() so no chunk completing during the lock wait lingers
        self.audio.flush_buffers()
        self._last_timings = {
            "hubert_ms": 0.0,
            "pitch_ms": 0.0,
            "index_ms": 0.0,
            "rvc_ms": 0.0,
            "sola_ms": 0.0,
            "total_ms": 0.0,
            "skipped_gate": True,
        }
        return {"flushed": True, "flush_gen": self._flush_gen}

    def set_passthrough(self, enabled: bool) -> bool:
        self.audio.passthrough = bool(enabled)
        self.flush_buffers()
        return self.audio.passthrough

    def set_mute(self, muted: bool) -> bool:
        self.audio.muted = bool(muted)
        if muted:
            self.flush_buffers()
        return self.audio.muted

    def apply_preset(self, preset_key: str) -> AppConfig:
        if preset_key not in PRESETS:
            raise KeyError(f"Preset desconocido: {preset_key}")
        preset = PRESETS[preset_key]
        updates = {k: v for k, v in preset.items() if k not in ("label", "description")}
        return self.update_config(updates)

    def update_config(self, updates: dict[str, Any]) -> AppConfig:
        with self._ctrl_lock:
            data = self.config.model_dump()
            for k, v in updates.items():
                if k in data and v is not None:
                    data[k] = v
            new_cfg = AppConfig.model_validate(data)

            need_pipeline_rebuild = (
                new_cfg.compute_mode != self.config.compute_mode
                or new_cfg.cpu_threads != self.config.cpu_threads
            )
            need_cpu_idx_reload = (
                new_cfg.cpu_skip_index != self.config.cpu_skip_index
                and not self.pipeline.use_cuda
            )
            need_audio_restart = (
                new_cfg.input_device_name != self.config.input_device_name
                or new_cfg.output_device_name != self.config.output_device_name
                or new_cfg.monitor_device_name != self.config.monitor_device_name
                or new_cfg.host_api_preference != self.config.host_api_preference
                or new_cfg.sample_rate != self.config.sample_rate
                or need_pipeline_rebuild
            )
            need_buf_reconf = (
                abs(new_cfg.block_time - self.config.block_time) > 1e-4
                or abs(new_cfg.extra_time - self.config.extra_time) > 1e-4
                or abs(new_cfg.crossfade_time - self.config.crossfade_time) > 1e-4
                or abs(new_cfg.sola_search_time - self.config.sola_search_time) > 1e-4
            )
            need_prio = new_cfg.process_priority != self.config.process_priority
            need_hp = (
                abs(new_cfg.high_pass_hz - self.config.high_pass_hz) > 1e-3
                or new_cfg.sample_rate != self.config.sample_rate
            )

            was_running = self.audio.running
            if need_audio_restart and was_running:
                self.stop_audio()

            self.config = new_cfg
            save_config(self.config)

            if need_prio:
                enable_realtime_process_optimizations(self.config.process_priority)
            if need_hp:
                self._rebuild_filters()
            if need_pipeline_rebuild:
                self._switching_model = True
                try:
                    import torch

                    old_pipe = self.pipeline
                    old_pipe.close()
                    del old_pipe
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.pipeline = self._create_pipeline()
                    self._last_hw_poll = 0.0
                    self._hw_cache = get_hardware_telemetry(
                        self.config.gpu_device_id,
                        active_device=self.pipeline.hw_profile.device_type,
                        cpu_threads=self.pipeline.hw_profile.cpu_threads,
                        gpu_name_hint=self.pipeline.hw_profile.gpu_name,
                        vram_total_mb_hint=self.pipeline.hw_profile.vram_total_mb,
                    )
                    self._load_initial_slot()
                    self.flush_buffers()
                finally:
                    self._switching_model = False
            elif need_buf_reconf:
                self._switching_model = True
                try:
                    self.pipeline.configure_buffers(
                        self.config.block_time,
                        self.config.extra_time,
                        self.config.crossfade_time,
                        self.config.sola_search_time,
                    )
                    self.flush_buffers()
                finally:
                    self._switching_model = False
            elif need_cpu_idx_reload:
                self._switching_model = True
                try:
                    self.pipeline.cpu_skip_index = bool(self.config.cpu_skip_index)
                    self._load_initial_slot()
                finally:
                    self._switching_model = False

            if self.config.pitch_estimator == "fcpe":
                self.pipeline.prewarm_pitch_estimator("fcpe")

            self._apply_audio_settings()
            if need_audio_restart and was_running:
                self.start_audio()
            return self.config

    def _build_runtime_params(self) -> PipelineRuntimeParams:
        slot = self.get_active_slot()
        return PipelineRuntimeParams(
            pitch_shift=slot.pitch_shift if slot else 0,
            index_ratio=slot.index_ratio if slot else 0.0,
            protect_ratio=slot.protect_ratio if slot else 0.33,
            rms_mix_rate=slot.rms_mix_rate if slot else self.config.rms_mix_rate,
            formant_shift=slot.formant_shift if slot else self.config.formant_shift,
            pitch_estimator=self.config.pitch_estimator,
            noise_gate_db=self.config.noise_gate_db,
            gate_hangover_sec=self.config.gate_hangover_sec,
        )

    def _inference_loop(self) -> None:
        mmcss_handle = register_pro_audio_thread()
        try:
            while not self._stop_event.is_set() and self.audio.running:
                self.audio.input_ready_event.wait(timeout=0.04)
                self.audio.input_ready_event.clear()
                if self._stop_event.is_set() or not self.audio.running:
                    break

                if self.audio.passthrough or self.audio.muted or self._switching_model:
                    continue

                block_samples = self.pipeline.block_samples_io
                max_queue_samples = max(
                    block_samples + 480,
                    int(round(block_samples * self.config.max_queue_blocks)),
                )

                while self.audio.input_ring.available >= block_samples:
                    if self._stop_event.is_set() or self.audio.passthrough or self._switching_model:
                        break

                    # Hard latency ceiling: discard stale backlog if GPU/system stalled momentarily
                    if self.audio.input_ring.available > max_queue_samples:
                        dropped = self.audio.input_ring.fast_forward_to_latest(block_samples)
                        if dropped > 0:
                            self._auto_drops += 1
                            logger.debug("Auto-dropped %d stale input samples to cap latency.", dropped)

                    gen = self._flush_gen
                    chunk = self.audio.input_ring.read(block_samples, fade_on_underrun=False)

                    if self.config.enable_high_pass and self._hp_sos is not None and self._hp_zi is not None:
                        chunk, self._hp_zi = sosfilt(self._hp_sos, chunk, zi=self._hp_zi)
                        chunk = chunk.astype(np.float32, copy=False)

                    params = self._build_runtime_params()
                    converted, timings = self.pipeline.infer(chunk, params)

                    # Discard stale chunk if user pressed "Limpiar Buffer" mid-inference
                    if self._flush_gen != gen:
                        continue

                    out_gain = _db_to_lin(self.config.output_gain_db)
                    if abs(out_gain - 1.0) > 1e-4:
                        converted = converted * out_gain
                    if self.config.enable_limiter:
                        # Transparent soft-knee peak limiter: untouched below 0.90, smooth ceiling up to 0.985
                        abs_x = np.abs(converted)
                        over = abs_x > 0.90
                        if np.any(over):
                            sign = np.sign(converted[over])
                            excess = abs_x[over] - 0.90
                            converted = converted.copy()
                            converted[over] = sign * (0.90 + 0.085 * np.tanh(excess / 0.085))
                        converted = np.clip(converted, -0.99, 0.99).astype(np.float32, copy=False)

                    max_out = max(
                        int(round(block_samples * 2.2)),
                        int(round(block_samples * self.config.max_output_blocks)),
                    )
                    trim_out = int(round(block_samples * 1.25))
                    self.audio.output_ring.write(
                        converted,
                        max_fill=max_out,
                        trim_to=trim_out,
                    )
                    if self.audio._mon_stream is not None:
                        mon = converted * self.audio.monitor_gain
                        self.audio.monitor_ring.write(
                            mon.astype(np.float32, copy=False),
                            max_fill=max_out,
                            trim_to=trim_out,
                        )

                    self._last_timings = timings
                    if not timings.get("skipped_gate", False):
                        self._history.append(float(timings.get("total_ms", 0.0)))
        except Exception as exc:
            logger.exception("Inference loop crashed: %s", exc)
            err_msg = str(exc)
            try:
                self.audio.stop()
            except Exception:
                pass
            self.audio.last_error = err_msg
        finally:
            unregister_pro_audio_thread(mmcss_handle)

    def get_telemetry(self) -> dict[str, Any]:
        now = time.perf_counter()
        if now - self._last_hw_poll >= 1.0:
            self._hw_cache = get_hardware_telemetry(
                self.config.gpu_device_id,
                active_device=self.pipeline.hw_profile.device_type,
                cpu_threads=self.pipeline.hw_profile.cpu_threads,
                gpu_name_hint=self.pipeline.hw_profile.gpu_name,
                vram_total_mb_hint=self.pipeline.hw_profile.vram_total_mb,
            )
            self._last_hw_poll = now

        sr = float(self.config.sample_rate)
        in_buf_ms = round(self.audio.input_ring.available / sr * 1000.0, 1)
        out_buf_ms = round(self.audio.output_ring.available / sr * 1000.0, 1)
        block_ms = round(self.pipeline.block_samples_io / sr * 1000.0, 1)
        infer_ms = float(self._last_timings.get("total_ms", 0.0))
        # Algorithmic block latency + inference + current buffer fill
        est_latency_ms = round(
            (15.0 if self.audio.passthrough else block_ms + infer_ms + in_buf_ms + out_buf_ms),
            1,
        )

        return {
            "running": self.audio.running,
            "passthrough": self.audio.passthrough,
            "muted": self.audio.muted,
            "switching_model": self._switching_model,
            "last_error": self.audio.last_error,
            "input_db": round(self.audio.input_db, 1),
            "output_db": round(self.audio.output_db, 1),
            "block_ms": block_ms,
            "budget_pct": round((infer_ms / max(block_ms, 1.0)) * 100.0, 1),
            "timings": self._last_timings,
            "history_ms": list(self._history),
            "in_buf_ms": in_buf_ms,
            "out_buf_ms": out_buf_ms,
            "est_latency_ms": est_latency_ms,
            "auto_drops": self._auto_drops,
            "in_overruns": self.audio.input_ring.overrun_drops,
            "out_overruns": self.audio.output_ring.overrun_drops,
            "out_underruns": self.audio.output_ring.underruns,
            "hw": self._hw_cache,
            "hardware": self.pipeline.hw_profile.to_dict(),
            "os_opt": get_optimization_status(),
            "active_slot_index": self.config.current_slot_index,
        }

    def shutdown(self) -> None:
        self.hotkeys.stop()
        self.stop_audio()
        self.pipeline.close()
        disable_timer_resolution()
