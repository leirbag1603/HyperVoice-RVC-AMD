"""ONNXRuntime wrapper for legacy .onnx RVC models (slots 0-4)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


class OnnxRVCModel:
    """Runs .onnx RVC checkpoints via ONNXRuntime DirectML / CUDA with CPU fallback."""

    def __init__(
        self,
        onnx_path: str | Path,
        sample_rate: int = 40000,
        is_f0: bool = True,
        embed_dim: int = 768,
        gpu_device_id: int = 0,
        use_directml: bool = False,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.sr = int(sample_rate)
        self.is_f0 = bool(is_f0)
        self.embed_dim = int(embed_dim)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 4

        avail = ort.get_available_providers()
        providers: list[Any] = []
        if use_directml and gpu_device_id >= 0 and "DmlExecutionProvider" in avail:
            sess_opts.enable_mem_pattern = False
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_opts.inter_op_num_threads = 1
            providers.append(("DmlExecutionProvider", {"device_id": int(gpu_device_id)}))
        elif gpu_device_id >= 0 and "CUDAExecutionProvider" in avail and self._cuda_ort_ready():
            providers.append(("CUDAExecutionProvider", {"device_id": gpu_device_id}))
        providers.append("CPUExecutionProvider")

        try:
            self.session = ort.InferenceSession(
                str(self.onnx_path), sess_options=sess_opts, providers=providers
            )
        except Exception as exc:
            logger.warning("GPU ORT failed for %s (%s), falling back to CPU", self.onnx_path.name, exc)
            self.session = ort.InferenceSession(
                str(self.onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.meta = {
            "version": "onnx",
            "embed_dim": self.embed_dim,
            "output_layer": 12 if self.embed_dim == 768 else 9,
            "use_final_proj": self.embed_dim == 256,
            "is_f0": self.is_f0,
            "sample_rate": self.sr,
            "hop_size": self.sr // 100,
        }

    @staticmethod
    def _cuda_ort_ready() -> bool:
        import ctypes
        import sys

        if sys.platform != "win32":
            return True
        try:
            ctypes.WinDLL("cublasLt64_13.dll")
            return True
        except OSError:
            return False

    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor | None,
        nsff0: torch.Tensor | None,
        sid: torch.Tensor,
    ) -> torch.Tensor:
        feed: dict[str, np.ndarray] = {}
        for inp in self.session.get_inputs():
            name = inp.name
            want_fp16 = "float16" in (inp.type or "")
            fp_dtype = np.float16 if want_fp16 else np.float32
            if name in ("phone", "feats"):
                feed[name] = phone.detach().cpu().numpy().astype(fp_dtype)
            elif name in ("phone_lengths", "p_len"):
                feed[name] = phone_lengths.detach().long().cpu().numpy()
            elif name == "pitch" and pitch is not None:
                feed[name] = pitch.detach().long().cpu().numpy()
            elif name in ("pitchf", "nsff0", "f0") and nsff0 is not None:
                feed[name] = nsff0.detach().cpu().numpy().astype(fp_dtype)
            elif name in ("sid", "ds"):
                feed[name] = sid.detach().long().cpu().numpy()
            elif name == "rnd":
                b, t, _ = phone.shape
                feed[name] = np.random.randn(b, 192, t).astype(fp_dtype)

        out = self.session.run(self.output_names, feed)[0]
        return torch.from_numpy(out).to(phone.device, dtype=torch.float32)
