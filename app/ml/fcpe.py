"""Ultra-fast FP16 FCPE pitch extractor wrapper with graceful fallback."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class FCPEPitchExtractor:
    """Wraps torchfcpe bundled model for ultra-low-latency GPU FP16 pitch estimation."""

    def __init__(self, device: torch.device, use_fp16: bool = True) -> None:
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "cuda")
        import torchfcpe

        self.model = torchfcpe.spawn_bundled_infer_model(device=str(device))
        self.model.eval()
        if self.use_fp16:
            self.model.half()

    @torch.inference_mode()
    def infer(self, audio_16k: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        """Estimate F0 in Hz (1, T_frames) from 16 kHz audio tensor."""
        if audio_16k.dim() == 1:
            audio = audio_16k.unsqueeze(0).unsqueeze(-1)
        elif audio_16k.dim() == 2:
            audio = audio_16k.unsqueeze(-1)
        else:
            audio = audio_16k

        if self.use_fp16:
            audio = audio.half()
        else:
            audio = audio.float()

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_fp16,
        ):
            f0 = self.model.infer(
                audio,
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=50.0,
                f0_max=1100.0,
                interp_uv=False,
                output_interp_target_length=target_len,
            )
        # f0 shape from torchfcpe is (B, T, 1) -> (B, T)
        if f0.dim() == 3:
            f0 = f0.squeeze(-1)
        return f0.float()
