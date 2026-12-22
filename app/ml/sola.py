"""GPU SOLA phase-aligned crossfade and RMS volume envelope matching."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class GPUSolaProcessor:
    """Performs phase-aligned SOLA crossfading entirely on GPU."""

    def __init__(
        self,
        crossfade_samples: int,
        search_samples: int,
        device: torch.device,
    ) -> None:
        self.crossfade_samples = int(crossfade_samples)
        self.search_samples = int(search_samples)
        self.device = device

        t = torch.linspace(0.0, 1.0, self.crossfade_samples, device=device, dtype=torch.float32)
        self.fade_in = torch.sin(0.5 * math.pi * t) ** 2
        self.fade_out = 1.0 - self.fade_in
        self.sola_buffer = torch.zeros(self.crossfade_samples, device=device, dtype=torch.float32)
        self._ones_kernel = torch.ones((1, 1, self.crossfade_samples), device=device, dtype=torch.float32)

    def reset(self) -> None:
        self.sola_buffer.zero_()

    @torch.inference_mode()
    def fade_out_tail(self, block_samples: int) -> torch.Tensor:
        """Smoothly fade out residual sola_buffer into silence when the noise gate closes."""
        out = torch.zeros(block_samples, device=self.device, dtype=torch.float32)
        n = min(block_samples, self.crossfade_samples)
        if n > 0:
            out[:n] = self.sola_buffer[:n] * self.fade_out[:n]
        self.sola_buffer.zero_()
        return out

    @torch.inference_mode()
    def process(self, infer_wav: torch.Tensor, block_samples: int) -> torch.Tensor:
        """Align infer_wav against sola_buffer, crossfade, update sola_buffer, return block_samples."""
        wav = infer_wav.float().view(-1)
        need = self.crossfade_samples + self.search_samples + block_samples
        if wav.shape[0] < need:
            wav = F.pad(wav, (0, need - wav.shape[0]))

        # Find best phase-aligned offset in [0, search_samples] using normalized cross-correlation
        search_region = wav[: self.crossfade_samples + self.search_samples].view(1, 1, -1)
        kernel = self.sola_buffer.view(1, 1, -1)

        cor_nom = F.conv1d(search_region, kernel).view(-1)
        energy = F.conv1d(
            search_region * search_region,
            self._ones_kernel,
        ).view(-1)
        cor_den = torch.sqrt(torch.clamp(energy, min=1e-8))
        best_offset = int(torch.argmax(cor_nom / cor_den).item())

        aligned = wav[best_offset:]
        # Crossfade overlap region
        head = aligned[: self.crossfade_samples] * self.fade_in + self.sola_buffer * self.fade_out
        if block_samples <= self.crossfade_samples:
            out_block = head[:block_samples]
        else:
            body = aligned[self.crossfade_samples : block_samples]
            out_block = torch.cat((head, body), dim=0)

        # Save tail for next chunk's overlap
        tail_start = block_samples
        tail_end = block_samples + self.crossfade_samples
        if aligned.shape[0] >= tail_end:
            self.sola_buffer.copy_(aligned[tail_start:tail_end])
        else:
            self.sola_buffer.zero_()
            avail = max(0, aligned.shape[0] - tail_start)
            if avail > 0:
                self.sola_buffer[:avail].copy_(aligned[tail_start : tail_start + avail])

        return out_block


@torch.inference_mode()
def apply_rms_mix(
    source_wav: torch.Tensor,
    synth_wav: torch.Tensor,
    rms_mix_rate: float,
) -> torch.Tensor:
    """Blend original vocal RMS envelope into synthesized output for natural dynamics."""
    if rms_mix_rate >= 0.999:
        return synth_wav
    src = source_wav.float().view(1, 1, -1)
    syn = synth_wav.float().view(1, 1, -1)

    win = 1024
    hop = 256
    rms_src = torch.sqrt(
        torch.clamp(
            F.avg_pool1d(F.pad(src * src, (win // 2, win // 2)), kernel_size=win, stride=hop),
            min=1e-9,
        )
    )
    rms_syn = torch.sqrt(
        torch.clamp(
            F.avg_pool1d(F.pad(syn * syn, (win // 2, win // 2)), kernel_size=win, stride=hop),
            min=1e-9,
        )
    )
    rms_src = F.interpolate(rms_src, size=syn.shape[-1], mode="linear", align_corners=False).view(-1)
    rms_syn = F.interpolate(rms_syn, size=syn.shape[-1], mode="linear", align_corners=False).view(-1)

    ratio = torch.pow(torch.clamp(rms_src, min=1e-3) / torch.clamp(rms_syn, min=1e-3), 1.0 - rms_mix_rate)
    ratio = torch.clamp(ratio, 0.2, 4.0)
    return synth_wav.view(-1) * ratio
