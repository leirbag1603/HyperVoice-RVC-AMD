"""Unified RVC inference pipeline supporting AMD DirectML hybrid, NVIDIA CUDA FP16, and CPU Lite."""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.transforms as tat

from app.config import LEGACY_MODULES_DIR
from app.hardware import HardwareProfile, detect_hardware_profile
from app.ml.dml_onnx import DirectMLHubertModel, DirectMLRVCModel
from app.ml.fcpe import FCPEPitchExtractor
from app.ml.gpu_index import GPUIndexSearcher
from app.ml.hubert import HubertModel
from app.ml.onnx_rvc import OnnxRVCModel
from app.ml.rmvpe import RMVPEPitchExtractor
from app.ml.rvc_models import SynthesizerRVC, load_rvc_pytorch_model
from app.ml.sola import GPUSolaProcessor, apply_rms_mix
from app.model_downloader import ensure_base_models, resolve_base_model

logger = logging.getLogger(__name__)


@dataclass
class PipelineRuntimeParams:
    """Mutable runtime parameters safe to update between inference chunks."""

    pitch_shift: int = 0
    index_ratio: float = 0.0
    protect_ratio: float = 0.33
    rms_mix_rate: float = 1.0
    formant_shift: float = 0.0
    pitch_estimator: str = "rmvpe"
    noise_gate_db: float = -40.0
    gate_hangover_sec: float = 0.25


class RVCPipeline:
    """High-priority CUDA stream RVC pipeline with resident models and pre-allocated buffers."""

    def __init__(
        self,
        modules_dir: Path = LEGACY_MODULES_DIR,
        gpu_device_id: int = 0,
        use_fp16: bool = True,
        use_gpu_index: bool = True,
        io_sample_rate: int = 48000,
        block_time: float = 0.16,
        extra_time: float = 0.65,
        crossfade_time: float = 0.04,
        sola_search_time: float = 0.012,
        compute_mode: str = "auto",
        cpu_threads: int = 0,
        cpu_skip_index: bool = True,
    ) -> None:
        self.modules_dir = Path(modules_dir)
        self.hw_profile: HardwareProfile = detect_hardware_profile(
            requested_mode=compute_mode,
            gpu_device_id=gpu_device_id,
            cpu_threads=cpu_threads,
        )
        self.use_cuda = self.hw_profile.device_type == "cuda"
        self.use_directml = self.hw_profile.device_type == "directml"
        self.device = torch.device(
            f"cuda:{self.hw_profile.gpu_device_id}" if self.use_cuda else "cpu"
        )
        self.use_fp16 = bool(use_fp16 and self.use_cuda and self.hw_profile.allow_fp16)
        self.use_gpu_index = bool(
            use_gpu_index and self.use_cuda and self.hw_profile.max_gpu_index_mb > 0.0
        )
        self.allow_cuda_graph = bool(self.use_cuda and self.hw_profile.allow_cuda_graph)
        self.cpu_skip_index = bool(cpu_skip_index)
        self.io_sr = int(io_sample_rate)

        self.stream = (
            torch.cuda.Stream(device=self.device, priority=-1) if self.use_cuda else None
        )
        self._lock = threading.RLock()

        if self.use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = bool(self.hw_profile.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(self.hw_profile.allow_tf32)
            torch.backends.cudnn.benchmark = True
        else:
            torch.set_num_threads(self.hw_profile.cpu_threads)

        # Resident shared front-end models (auto-downloaded if missing on fresh GitHub clones)
        hubert_path, rmvpe_path = ensure_base_models(
            modules_dir=self.modules_dir,
            need_rmvpe=self.use_cuda,
            auto_download=True,
        )
        self._rmvpe_path: Path | None = rmvpe_path
        if self.use_directml:
            logger.info(
                "Loading DirectML ONNX HuBERT on adapter %d (%s)...",
                self.hw_profile.gpu_device_id,
                self.hw_profile.gpu_name,
            )
            self.hubert: HubertModel | DirectMLHubertModel = DirectMLHubertModel(
                hubert_path,
                device_id=self.hw_profile.gpu_device_id,
                cpu_threads=self.hw_profile.cpu_threads,
            )
        else:
            logger.info("Loading HuBERT onto %s (fp16=%s)...", self.device, self.use_fp16)
            self.hubert = HubertModel.from_checkpoint(hubert_path, self.device, use_fp16=self.use_fp16)

        self.rmvpe: RMVPEPitchExtractor | None = None
        if self.use_cuda and self._rmvpe_path is not None:
            logger.info("Loading RMVPE onto %s (fp16=%s)...", self.device, self.use_fp16)
            self.rmvpe = RMVPEPitchExtractor(self._rmvpe_path, self.device, use_fp16=self.use_fp16)

        self.fcpe: FCPEPitchExtractor | None = None
        self._fcpe_failed = False
        if not self.use_cuda:
            self._ensure_fcpe()

        # Active slot state
        self.rvc_model: SynthesizerRVC | OnnxRVCModel | DirectMLRVCModel | None = None
        self.rvc_meta: dict[str, Any] = {}
        self.gpu_index: GPUIndexSearcher | None = None
        self.active_slot_index: int | None = None

        # Resamplers cached by (orig_freq, new_freq)
        self._resamplers: dict[tuple[int, int], tat.Resample] = {}
        self._resampler_in = self._get_resampler(self.io_sr, 16000)

        # Rolling GPU buffers & SOLA geometry
        self.block_frames = 16
        self.extra_frames = 65
        self.sola_pad_frames = 6
        self.total_frames = 87
        self.block_samples_io = 7680
        self.block_samples_16k = 2560
        self.input_wav_16k = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.f0_cache = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._prev_tail_io = torch.zeros(96, device=self.device, dtype=torch.float32)
        self.sola = GPUSolaProcessor(1920, 576, self.device)
        self._silent_tail_sec = 10.0
        self._was_gated = True

        # CUDA Graph cache for fixed-shape SynthesizerRVC inference
        self._rvc_graph: torch.cuda.CUDAGraph | None = None
        self._g_feats: torch.Tensor | None = None
        self._g_plen: torch.Tensor | None = None
        self._g_pc: torch.Tensor | None = None
        self._g_pf: torch.Tensor | None = None
        self._g_sid: torch.Tensor | None = None
        self._g_out: torch.Tensor | None = None

        self.configure_buffers(block_time, extra_time, crossfade_time, sola_search_time)

    def _get_resampler(self, src_sr: int, dst_sr: int) -> tat.Resample:
        src_sr = int(src_sr)
        dst_sr = int(dst_sr)
        g = math.gcd(src_sr, dst_sr)
        if (dst_sr // g) > 64 or (src_sr // g) > 64:
            raise ValueError(f"Unsafe high-ratio resampler {src_sr}->{dst_sr} (gcd={g}); use interpolate instead.")
        key = (src_sr, dst_sr)
        if key not in self._resamplers:
            self._resamplers[key] = tat.Resample(
                orig_freq=src_sr,
                new_freq=dst_sr,
                resampling_method="sinc_interp_hann",
            ).to(self.device)
        return self._resamplers[key]

    def _ensure_rmvpe(self) -> RMVPEPitchExtractor:
        if self.rmvpe is not None:
            return self.rmvpe
        if self._rmvpe_path is None or not self._rmvpe_path.exists():
            self._rmvpe_path = resolve_base_model(
                "rmvpe", modules_dir=self.modules_dir, auto_download=True
            )
        logger.info("Lazy-loading RMVPE onto %s (fp16=%s)...", self.device, self.use_fp16)
        self.rmvpe = RMVPEPitchExtractor(self._rmvpe_path, self.device, use_fp16=self.use_fp16)
        return self.rmvpe

    def _ensure_fcpe(self) -> FCPEPitchExtractor | None:
        if self.fcpe is not None:
            return self.fcpe
        if self._fcpe_failed:
            return None
        try:
            logger.info("Loading FCPE onto %s (fp16=%s)...", self.device, self.use_fp16)
            self.fcpe = FCPEPitchExtractor(self.device, use_fp16=self.use_fp16)
            return self.fcpe
        except Exception as exc:
            logger.warning("FCPE unavailable (%s); falling back to RMVPE.", exc)
            self._fcpe_failed = True
            return None

    def prewarm_pitch_estimator(self, estimator: str) -> None:
        """Eagerly load and warm up FCPE so switching presets never stalls on the first spoken word."""
        if estimator != "fcpe":
            return
        with self._lock:
            fcpe_mod = self._ensure_fcpe()
            if fcpe_mod is None:
                return
            ctx = torch.cuda.stream(self.stream) if self.stream is not None else _NullContext()
            with ctx, torch.inference_mode():
                update_frames = min(self.total_frames, self.block_frames + self.sola_pad_frames)
                min_needed = min(self.total_frames, update_frames + 9)
                aligned_win = ((min_needed + 1 + 31) // 32) * 32 - 1
                win_frames = min(self.total_frames, max(min_needed, aligned_win))
                dummy_16k = torch.zeros(win_frames * 160, device=self.device, dtype=torch.float32)
                for _ in range(2):
                    _ = fcpe_mod.infer(dummy_16k, target_len=win_frames)
                self._sync_if_cuda()

    def configure_buffers(
        self,
        block_time: float,
        extra_time: float,
        crossfade_time: float,
        sola_search_time: float,
    ) -> dict[str, int]:
        """Recompute frame-aligned GPU ring buffers, SOLA windows, and CUDA Graphs."""
        with self._lock:
            self.block_frames = max(4, round(float(block_time) * 100))
            self.extra_frames = max(10, round(float(extra_time) * 100))
            zc_io = self.io_sr // 100

            self.block_samples_io = self.block_frames * zc_io
            self.block_samples_16k = self.block_frames * 160

            # Clamp crossfade <= half of block_samples_io so SOLA output always equals block_samples_io
            crossfade_io = min(
                max(240, round(float(crossfade_time) * self.io_sr)),
                max(240, self.block_samples_io // 2),
            )
            search_io = max(96, round(float(sola_search_time) * self.io_sr))
            self.sola_pad_frames = max(2, math.ceil((crossfade_io + search_io) / zc_io))
            self.total_frames = self.extra_frames + self.sola_pad_frames + self.block_frames

            self.input_wav_16k = torch.zeros(
                self.total_frames * 160,
                device=self.device,
                dtype=torch.float32,
            )
            self.f0_cache = torch.zeros(
                self.total_frames,
                device=self.device,
                dtype=torch.float32,
            )
            self._prev_tail_io.zero_()
            self.sola = GPUSolaProcessor(crossfade_io, search_io, self.device)
            self._silent_tail_sec = 10.0
            self._was_gated = True
            self._invalidate_rvc_graph()

            if self.rvc_model is not None:
                self._warmup_locked()

            return {
                "block_samples_io": self.block_samples_io,
                "crossfade_io": crossfade_io,
                "search_io": search_io,
                "total_frames": self.total_frames,
            }

    def _invalidate_rvc_graph(self) -> None:
        self._rvc_graph = None
        self._g_feats = None
        self._g_plen = None
        self._g_pc = None
        self._g_pf = None
        self._g_sid = None
        self._g_out = None

    def reset_state(self) -> None:
        """Clear rolling context and SOLA overlap buffers cleanly."""
        with self._lock:
            self.input_wav_16k.zero_()
            self.f0_cache.zero_()
            self._prev_tail_io.zero_()
            self.sola.reset()
            self._silent_tail_sec = 10.0
            self._was_gated = True

    def load_slot(
        self,
        slot_index: int,
        model_path: str | Path,
        index_path: str | Path | None = None,
        is_onnx: bool = False,
        sample_rate: int = 40000,
        is_f0: bool = True,
        embed_dim: int = 768,
    ) -> dict[str, Any]:
        """Load an RVC .pth or .onnx model + optional .index into GPU VRAM and warm up."""
        model_path = Path(model_path)
        t0 = time.perf_counter()

        # Release previous DirectML sessions early so 4 GB RX 570 VRAM never overlaps two models
        if self.use_directml:
            with self._lock:
                old_model = self.rvc_model
                self.rvc_model = None
                if isinstance(old_model, DirectMLRVCModel):
                    old_model.close()
                del old_model
                gc.collect()

        if is_onnx or model_path.suffix.lower() == ".onnx":
            new_model: SynthesizerRVC | OnnxRVCModel | DirectMLRVCModel = OnnxRVCModel(
                model_path,
                sample_rate=sample_rate,
                is_f0=is_f0,
                embed_dim=embed_dim,
                gpu_device_id=(
                    self.hw_profile.gpu_device_id
                    if self.use_directml
                    else ((self.device.index or 0) if self.use_cuda else -1)
                ),
                use_directml=self.use_directml,
            )
            new_meta = new_model.meta
        elif self.use_directml:
            new_model = DirectMLRVCModel(
                model_path,
                device_id=self.hw_profile.gpu_device_id,
                cpu_threads=self.hw_profile.cpu_threads,
            )
            new_meta = new_model.meta
        else:
            new_model, new_meta = load_rvc_pytorch_model(
                model_path, self.device, use_fp16=self.use_fp16
            )

        new_index: GPUIndexSearcher | None = None
        skip_cpu_idx = (not self.use_cuda) and self.cpu_skip_index
        if index_path is not None and Path(index_path).exists() and not skip_cpu_idx:
            try:
                idx_mb = Path(index_path).stat().st_size / (1024**2)
                idx_use_gpu = (
                    self.use_gpu_index and idx_mb <= self.hw_profile.max_gpu_index_mb
                )
                if self.use_cuda and not idx_use_gpu:
                    logger.info(
                        "Index %s (%.1f MB) exceeds GPU budget (%.0f MB); using CPU FAISS.",
                        Path(index_path).name,
                        idx_mb,
                        self.hw_profile.max_gpu_index_mb,
                    )
                new_index = GPUIndexSearcher(
                    index_path,
                    device=self.device,
                    use_gpu=idx_use_gpu,
                )
            except Exception as exc:
                logger.warning("Failed to load index %s: %s", index_path, exc)

        with self._lock:
            self._invalidate_rvc_graph()
            if self.use_cuda and self.hw_profile.clear_cache_on_switch:
                self.rvc_model = None
                self.gpu_index = None
                torch.cuda.empty_cache()
            self.rvc_model = new_model
            self.rvc_meta = new_meta
            self.gpu_index = new_index
            self.active_slot_index = slot_index
            self.reset_state()
            self._get_resampler(new_meta["sample_rate"], self.io_sr)
            self._warmup_locked()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        logger.info(
            "Loaded slot %d (%s, sr=%d, v=%s, index=%s) in %.1f ms",
            slot_index,
            model_path.name,
            new_meta["sample_rate"],
            new_meta["version"],
            new_index.mode if new_index else "none",
            elapsed_ms,
        )
        return {
            "slot_index": slot_index,
            "load_ms": elapsed_ms,
            "meta": new_meta,
            "index_mode": new_index.mode if new_index else "none",
        }

    def _warmup_locked(self) -> None:
        if self.rvc_model is None:
            return
        update_frames = min(self.total_frames, self.block_frames + self.sola_pad_frames)
        min_needed = min(self.total_frames, update_frames + 9)
        aligned_win = ((min_needed + 1 + 31) // 32) * 32 - 1
        pitch_win_frames = min(self.total_frames, max(min_needed, aligned_win))
        padded_mel_frames = ((pitch_win_frames + 1 + 31) // 32) * 32
        if self.allow_cuda_graph and self.rmvpe is not None:
            self.rmvpe.prepare_graph(padded_mel_frames, stream=self.stream)
            self._capture_rvc_graph_locked()
        dummy = np.zeros(self.block_samples_io, dtype=np.float32)
        warmup_est = "rmvpe" if self.use_cuda else "fcpe"
        warmup_idx = 0.5 if (self.use_cuda or not self.cpu_skip_index) else 0.0
        params = PipelineRuntimeParams(
            noise_gate_db=-120.0,
            index_ratio=warmup_idx,
            pitch_estimator=warmup_est,
        )
        warmup_runs = 2 if self.use_cuda else 1
        for _ in range(warmup_runs):
            self._infer_locked(dummy, params, bypass_gate=True)
        self.reset_state()

    def _capture_rvc_graph_locked(self) -> None:
        self._invalidate_rvc_graph()
        if (
            not self.allow_cuda_graph
            or not self.use_cuda
            or self.stream is None
            or not isinstance(self.rvc_model, SynthesizerRVC)
        ):
            return
        try:
            torch.cuda.synchronize(self.device)

            model_dtype = next(self.rvc_model.parameters()).dtype
            embed_dim = int(self.rvc_meta["embed_dim"])
            is_f0 = bool(self.rvc_meta["is_f0"])
            return_frames = self.sola_pad_frames + self.block_frames
            skip_head = self.extra_frames

            self._g_feats = torch.zeros(1, self.total_frames, embed_dim, device=self.device, dtype=model_dtype)
            self._g_plen = torch.tensor([self.total_frames], device=self.device, dtype=torch.long)
            self._g_sid = torch.tensor([0], device=self.device, dtype=torch.long)
            if is_f0:
                self._g_pc = torch.zeros(1, self.total_frames, device=self.device, dtype=torch.long)
                self._g_pf = torch.zeros(1, self.total_frames, device=self.device, dtype=torch.float32)
            else:
                self._g_pc = None
                self._g_pf = None

            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream), torch.inference_mode():
                for _ in range(3):
                    _ = self.rvc_model.infer(
                        self._g_feats,
                        self._g_plen,
                        self._g_pc,
                        self._g_pf,
                        self._g_sid,
                        skip_head=skip_head,
                        return_length=return_frames,
                    )
            self.stream.synchronize()

            prev_bench = torch.backends.cudnn.benchmark
            torch.backends.cudnn.benchmark = False
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=self.stream), torch.inference_mode():
                    self._g_out = self.rvc_model.infer(
                        self._g_feats,
                        self._g_plen,
                        self._g_pc,
                        self._g_pf,
                        self._g_sid,
                        skip_head=skip_head,
                        return_length=return_frames,
                    )
            finally:
                torch.backends.cudnn.benchmark = prev_bench

            self.stream.synchronize()
            self._rvc_graph = g
        except Exception as exc:
            logger.warning("RVC CUDA Graph capture failed, using eager mode: %s", exc)
            self._invalidate_rvc_graph()

    def infer(
        self,
        audio_block_io: np.ndarray,
        params: PipelineRuntimeParams,
        bypass_gate: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Process one mono float32 block at io_sr and return (converted_block_io, timings)."""
        with self._lock:
            return self._infer_locked(audio_block_io, params, bypass_gate=bypass_gate)

    def _sync_if_cuda(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()

    def _infer_locked(
        self,
        audio_block_io: np.ndarray,
        params: PipelineRuntimeParams,
        bypass_gate: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        t_start = time.perf_counter()
        if self.rvc_model is None:
            return np.zeros(self.block_samples_io, dtype=np.float32), {
                "total_ms": 0.0,
                "skipped_gate": True,
            }

        block_np = np.asarray(audio_block_io, dtype=np.float32).reshape(-1)
        if block_np.shape[0] != self.block_samples_io:
            if block_np.shape[0] < self.block_samples_io:
                block_np = np.pad(block_np, (0, self.block_samples_io - block_np.shape[0]))
            else:
                block_np = block_np[-self.block_samples_io :]

        rms = float(np.sqrt(np.mean(block_np * block_np) + 1e-12))
        rms_db = 20.0 * math.log10(max(rms, 1e-7))
        block_dur = self.block_samples_io / float(self.io_sr)

        if not bypass_gate and rms_db < params.noise_gate_db:
            self._silent_tail_sec += block_dur
            if self._silent_tail_sec >= params.gate_hangover_sec:
                # Shift rolling buffer with zeros; smoothly fade out residual SOLA tail once so closing never clicks
                shift = self.block_samples_16k
                self.input_wav_16k[:-shift] = self.input_wav_16k[shift:].clone()
                self.input_wav_16k[-shift:].zero_()
                self.f0_cache.zero_()
                self._prev_tail_io.zero_()
                if not self._was_gated:
                    out_tail = self.sola.fade_out_tail(self.block_samples_io).detach().cpu().numpy().astype(
                        np.float32, copy=False
                    )
                    self._was_gated = True
                else:
                    out_tail = np.zeros(self.block_samples_io, dtype=np.float32)
                return out_tail, {
                    "hubert_ms": 0.0,
                    "pitch_ms": 0.0,
                    "index_ms": 0.0,
                    "rvc_ms": 0.0,
                    "sola_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "skipped_gate": True,
                }
        else:
            self._silent_tail_sec = 0.0
            self._was_gated = False

        ctx = torch.cuda.stream(self.stream) if self.stream is not None else _NullContext()
        with ctx, torch.inference_mode():
            block_gpu = torch.from_numpy(block_np).to(self.device, non_blocking=False)
            if self.io_sr != 16000:
                # Prepend 96-sample overlap tail from previous block to eliminate sinc resampler edge ringing
                padded_io = torch.cat((self._prev_tail_io, block_gpu), dim=0)
                self._prev_tail_io.copy_(block_gpu[-96:])
                block_16k = self._resampler_in(padded_io.unsqueeze(0)).squeeze(0)[-self.block_samples_16k :]
            else:
                block_16k = block_gpu

            if block_16k.shape[0] != self.block_samples_16k:
                if block_16k.shape[0] < self.block_samples_16k:
                    block_16k = F.pad(block_16k, (0, self.block_samples_16k - block_16k.shape[0]))
                else:
                    block_16k = block_16k[-self.block_samples_16k :]

            # Roll GPU input window without allocation
            shift = self.block_samples_16k
            self.input_wav_16k[:-shift] = self.input_wav_16k[shift:].clone()
            self.input_wav_16k[-shift:] = block_16k

            # 1. HuBERT / ContentVec (50 Hz features)
            t0 = time.perf_counter()
            feats_50 = self.hubert.extract_features(
                self.input_wav_16k.unsqueeze(0),
                output_layer=self.rvc_meta["output_layer"],
                use_final_proj=self.rvc_meta["use_final_proj"],
            )
            t_hubert = (time.perf_counter() - t0) * 1000.0

            # 2. Index Retrieval at 50 Hz (before 2x upsample = 2x fewer queries!)
            t0 = time.perf_counter()
            feats_orig_50 = feats_50
            use_index = (
                self.gpu_index is not None
                and self.gpu_index.enabled
                and params.index_ratio > 0.0
                and feats_50.shape[-1] == self.rvc_meta["embed_dim"]
                and (self.use_cuda or not self.cpu_skip_index)
            )
            if use_index and self.gpu_index is not None:
                feats_50 = self.gpu_index.search_and_blend(feats_50, params.index_ratio)
            t_index = (time.perf_counter() - t0) * 1000.0

            # Upsample 50 Hz -> 100 Hz to align with pitch frames (replicate tail frame, never zero-pad!)
            feats = F.interpolate(feats_50.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(
                0, 2, 1
            )
            if feats.shape[1] < self.total_frames:
                pad_n = self.total_frames - feats.shape[1]
                feats = torch.cat((feats, feats[:, -1:, :].expand(-1, pad_n, -1)), dim=1)
            elif feats.shape[1] > self.total_frames:
                feats = feats[:, : self.total_frames, :]

            # 3. Sliding-Window Pitch estimation (RMVPE or FCPE) with F0 cache
            t0 = time.perf_counter()
            pitch_coarse: torch.Tensor | None = None
            pitch_f0: torch.Tensor | None = None
            if self.rvc_meta["is_f0"]:
                shift_f0 = self.block_frames
                self.f0_cache[:-shift_f0] = self.f0_cache[shift_f0:].clone()

                update_frames = min(self.total_frames, self.block_frames + self.sola_pad_frames)
                # Align pitch window to (32*k - 1) samples*160 so center=True STFT yields exact 32*k frames (half compute!)
                min_needed = min(self.total_frames, update_frames + 9)
                aligned_win = ((min_needed + 1 + 31) // 32) * 32 - 1
                pitch_win_frames = min(self.total_frames, max(min_needed, aligned_win))
                pitch_wav = self.input_wav_16k[-pitch_win_frames * 160 :]

                if params.pitch_estimator == "fcpe":
                    fcpe_mod = self._ensure_fcpe()
                    if fcpe_mod is not None:
                        f0_win = fcpe_mod.infer(pitch_wav, target_len=pitch_win_frames)
                    else:
                        f0_win = self._ensure_rmvpe().infer(pitch_wav)
                else:
                    f0_win = self._ensure_rmvpe().infer(pitch_wav)

                f0_1d = f0_win.squeeze(0)
                if f0_1d.shape[0] < pitch_win_frames:
                    f0_1d = F.pad(f0_1d, (0, pitch_win_frames - f0_1d.shape[0]))
                elif f0_1d.shape[0] > pitch_win_frames:
                    f0_1d = f0_1d[:pitch_win_frames]
                self.f0_cache[-update_frames:].copy_(f0_1d[-update_frames:])

                # Pitch shift in semitones
                shift_factor = 2.0 ** (float(params.pitch_shift) / 12.0)
                f0 = self.f0_cache.unsqueeze(0) * shift_factor

                # Quantize F0 to mel bins [1..255] matching RVC training
                f0_mel = 1127.0 * torch.log(1.0 + f0 / 700.0)
                f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
                f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
                f0_mel = torch.where(
                    f0_mel > 0.0,
                    (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0,
                    torch.zeros_like(f0_mel),
                )
                f0_mel = torch.clamp(f0_mel, min=1.0, max=255.0)
                f0_mel = torch.where(f0 > 0.0, f0_mel, torch.zeros_like(f0_mel))
                pitch_coarse = torch.round(f0_mel).long()
                pitch_f0 = f0
            t_pitch = (time.perf_counter() - t0) * 1000.0

            # Apply consonant protection right after pitch is ready
            if (
                use_index
                and params.protect_ratio < 0.5
                and pitch_f0 is not None
                and self.rvc_meta["is_f0"]
            ):
                feats_orig = F.interpolate(
                    feats_orig_50.permute(0, 2, 1), scale_factor=2, mode="nearest"
                ).permute(0, 2, 1)
                if feats_orig.shape[1] < self.total_frames:
                    pad_n = self.total_frames - feats_orig.shape[1]
                    feats_orig = torch.cat((feats_orig, feats_orig[:, -1:, :].expand(-1, pad_n, -1)), dim=1)
                elif feats_orig.shape[1] > self.total_frames:
                    feats_orig = feats_orig[:, : self.total_frames, :]
                protect = float(max(0.0, min(0.5, params.protect_ratio)))
                pitchff = torch.where(pitch_f0 < 1.0, protect * 2.0, 1.0).unsqueeze(-1).to(feats.dtype)
                feats = feats * pitchff + feats_orig * (1.0 - pitchff)

            # 4. RVC Synthesis (only decode return_length tail frames!)
            t0 = time.perf_counter()
            return_frames = self.sola_pad_frames + self.block_frames
            skip_head = self.extra_frames

            # Optional formant shift via time-rate compensation
            formant_rate = 1.0
            if abs(params.formant_shift) > 0.05 and pitch_f0 is not None:
                formant_rate = 2.0 ** (float(params.formant_shift) / 12.0)
                pitch_f0 = pitch_f0 / formant_rate
                f0_mel = 1127.0 * torch.log(1.0 + pitch_f0 / 700.0)
                f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
                f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
                f0_mel = torch.where(
                    pitch_f0 > 0.0,
                    torch.clamp((f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0, 1.0, 255.0),
                    torch.zeros_like(pitch_f0),
                )
                pitch_coarse = torch.round(f0_mel).long()

            phone_len = torch.tensor([feats.shape[1]], device=self.device, dtype=torch.long)
            sid = torch.tensor([0], device=self.device, dtype=torch.long)

            if isinstance(self.rvc_model, (SynthesizerRVC, DirectMLRVCModel)):
                if isinstance(self.rvc_model, SynthesizerRVC):
                    model_dtype = next(self.rvc_model.parameters()).dtype
                    feats_in = feats.to(model_dtype)
                else:
                    feats_in = feats.float()
                if (
                    isinstance(self.rvc_model, SynthesizerRVC)
                    and abs(formant_rate - 1.0) <= 1e-3
                    and self._rvc_graph is not None
                    and self._g_feats is not None
                    and self._g_out is not None
                ):
                    self._g_feats.copy_(feats_in)
                    if self._g_pc is not None and pitch_coarse is not None:
                        self._g_pc.copy_(pitch_coarse)
                    if self._g_pf is not None and pitch_f0 is not None:
                        self._g_pf.copy_(pitch_f0)
                    self._rvc_graph.replay()
                    synth = self._g_out.squeeze(0).squeeze(0).float()
                elif abs(formant_rate - 1.0) > 1e-3:
                    # Stretch/compress decoder conditioning so resampling back by formant_rate preserves exact duration
                    new_len = max(4, round(return_frames * formant_rate))
                    feats_tail = F.interpolate(
                        feats_in[:, skip_head:, :].transpose(1, 2), size=new_len, mode="linear", align_corners=False
                    ).transpose(1, 2)
                    feats_in = torch.cat((feats_in[:, :skip_head, :], feats_tail), dim=1)
                    if pitch_coarse is not None and pitch_f0 is not None:
                        pc_tail = F.interpolate(
                            pitch_coarse[:, skip_head:].float().unsqueeze(1), size=new_len, mode="nearest"
                        ).squeeze(1).long()
                        pf_tail = F.interpolate(
                            pitch_f0[:, skip_head:].unsqueeze(1), size=new_len, mode="linear", align_corners=False
                        ).squeeze(1)
                        pitch_coarse = torch.cat((pitch_coarse[:, :skip_head], pc_tail), dim=1)
                        pitch_f0 = torch.cat((pitch_f0[:, :skip_head], pf_tail), dim=1)
                    phone_len = torch.tensor([feats_in.shape[1]], device=self.device, dtype=torch.long)
                    synth = self.rvc_model.infer(
                        feats_in,
                        phone_len,
                        pitch_coarse,
                        pitch_f0,
                        sid,
                        skip_head=skip_head,
                        return_length=new_len,
                    )
                else:
                    synth = self.rvc_model.infer(
                        feats_in,
                        phone_len,
                        pitch_coarse,
                        pitch_f0,
                        sid,
                        skip_head=skip_head,
                        return_length=return_frames,
                    )
                synth = synth.squeeze(0).squeeze(0).float()
            else:
                synth = self.rvc_model.infer(feats, phone_len, pitch_coarse, pitch_f0, sid)
                synth = synth.view(-1).float()
                hop_m = self.rvc_meta["hop_size"]
                synth = synth[skip_head * hop_m : (skip_head + return_frames) * hop_m]

            # Clean exact-ratio resample model_sr -> io_sr (never creates gcd=1 VRAM bombs!)
            model_sr = int(self.rvc_meta["sample_rate"])
            if model_sr != self.io_sr:
                resampler_out = self._get_resampler(model_sr, self.io_sr)
                synth_io = resampler_out(synth.unsqueeze(0)).squeeze(0)
            else:
                synth_io = synth

            # Apply formant time-scale resample cleanly in-place with zero cached kernels
            if abs(formant_rate - 1.0) > 1e-3:
                target_io_len = return_frames * (self.io_sr // 100)
                synth_io = F.interpolate(
                    synth_io.view(1, 1, -1),
                    size=target_io_len,
                    mode="linear",
                    align_corners=False,
                ).view(-1)
            t_rvc = (time.perf_counter() - t0) * 1000.0

            # 5. RMS Mix + GPU SOLA Crossfade
            t0 = time.perf_counter()
            if params.rms_mix_rate < 0.999:
                src_tail_16k = self.input_wav_16k[skip_head * 160 :]
                src_tail_io = self._get_resampler(16000, self.io_sr)(src_tail_16k.unsqueeze(0)).squeeze(0)
                if src_tail_io.shape[0] != synth_io.shape[0]:
                    src_tail_io = F.interpolate(
                        src_tail_io.view(1, 1, -1), size=synth_io.shape[0], mode="linear", align_corners=False
                    ).view(-1)
                synth_io = apply_rms_mix(src_tail_io, synth_io, params.rms_mix_rate)

            out_block_gpu = self.sola.process(synth_io, self.block_samples_io)
            if not torch.isfinite(out_block_gpu).all():
                logger.warning("Non-finite audio detected in pipeline output; sanitizing to prevent noise spikes.")
                out_block_gpu = torch.nan_to_num(out_block_gpu, nan=0.0, posinf=0.0, neginf=0.0)
            out_np = out_block_gpu.detach().cpu().numpy().astype(np.float32, copy=False)
            self._sync_if_cuda()
            t_sola = (time.perf_counter() - t0) * 1000.0

        t_total = (time.perf_counter() - t_start) * 1000.0
        return out_np, {
            "hubert_ms": round(t_hubert, 2),
            "pitch_ms": round(t_pitch, 2),
            "index_ms": round(t_index, 2),
            "rvc_ms": round(t_rvc, 2),
            "sola_ms": round(t_sola, 2),
            "total_ms": round(t_total, 2),
            "skipped_gate": False,
        }


    def close(self) -> None:
        """Release DirectML/ORT sessions cleanly before hot-reloading or shutdown."""
        with self._lock:
            if isinstance(self.rvc_model, DirectMLRVCModel):
                self.rvc_model.close()
            self.rvc_model = None
            if isinstance(self.hubert, DirectMLHubertModel):
                self.hubert.close()
            self.gpu_index = None
            gc.collect()


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None
