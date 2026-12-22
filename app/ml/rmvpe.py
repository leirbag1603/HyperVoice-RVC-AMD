"""Pure PyTorch FP16 RMVPE pitch estimator (no librosa/fairseq dependencies)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

N_MELS = 128
N_CLASS = 360


def _htk_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 1024,
    n_mels: int = 128,
    fmin: float = 30.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Compute HTK-scale Mel filterbank matching librosa.filters.mel(..., htk=True)."""
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz = mel_to_hz(mels)
    fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    fdiff = np.diff(hz)
    ramps = hz[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization (librosa default norm='slaney')
    enorm = 2.0 / (hz[2 : n_mels + 2] - hz[:n_mels])
    weights *= enorm[:, None]
    return weights


class _ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        else:
            out = out + x
        return out


class _ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 4,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        blocks = [_ConvBlockRes(in_channels, out_channels, momentum=momentum)]
        for _ in range(n_blocks - 1):
            blocks.append(_ConvBlockRes(out_channels, out_channels, momentum=momentum))
        self.conv = nn.Sequential(*blocks)
        self.pool = nn.AvgPool2d(kernel_size=kernel_size) if kernel_size is not None else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        x = self.conv(x)
        if self.pool is not None:
            return x, self.pool(x)
        return x


class _Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int = 4,
        out_channels: int = 16,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(n_encoders):
            self.layers.append(
                _ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum)
            )
            in_channels = out_channels
            out_channels *= 2
        self.out_channel = in_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skips: list[torch.Tensor] = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            skips.append(t)
        return x, skips


class _Intermediate(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_inters: int,
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(_ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(n_inters - 1):
            self.layers.append(_ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 4,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        out_pad = (0 if stride[0] == 1 else 1, 0 if stride[1] == 1 else 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_pad,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        blocks = [_ConvBlockRes(out_channels * 2, out_channels, momentum=momentum)]
        for _ in range(n_blocks - 1):
            blocks.append(_ConvBlockRes(out_channels, out_channels, momentum=momentum))
        self.conv2 = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, skip), dim=1)
        return self.conv2(x)


class _Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int = 4,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(
                _ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum)
            )
            in_channels = out_channels

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, skips[-1 - i])
        return x


class _DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int] = (2, 2),
        n_blocks: int = 4,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = _Encoder(
            in_channels,
            N_MELS,
            en_de_layers,
            kernel_size,
            n_blocks,
            en_out_channels,
        )
        self.intermediate = _Intermediate(
            self.encoder.out_channel,
            self.encoder.out_channel * 2,
            inter_layers,
            n_blocks,
        )
        self.decoder = _Decoder(
            self.encoder.out_channel * 2,
            en_de_layers,
            kernel_size,
            n_blocks,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skips = self.encoder(x)
        x = self.intermediate(x)
        return self.decoder(x, skips)


class _BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_features,
            hidden_features,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class _E2E(nn.Module):
    def __init__(
        self,
        n_blocks: int = 4,
        n_gru: int = 1,
        kernel_size: tuple[int, int] = (2, 2),
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.unet = _DeepUnet(
            kernel_size,
            n_blocks,
            en_de_layers,
            inter_layers,
            in_channels,
            en_out_channels,
        )
        self.cnn = nn.Conv2d(en_out_channels, 3, kernel_size=(3, 3), padding=(1, 1))
        self.fc = nn.Sequential(
            _BiGRU(3 * N_MELS, 256, n_gru),
            nn.Linear(512, N_CLASS),
            nn.Dropout(0.25),
            nn.Sigmoid(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (B, N_MELS, T) -> (B, 1, T, N_MELS)
        mel = mel.transpose(-1, -2).unsqueeze(1)
        if mel.is_cuda:
            mel = mel.contiguous(memory_format=torch.channels_last)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        return self.fc(x)


def _fuse_conv_bn_modules(mod: nn.Module) -> None:
    """Recursively fuse Conv2d + BatchNorm2d pairs inside Sequential blocks."""
    for name, child in mod.named_children():
        if isinstance(child, nn.Sequential):
            layers = list(child)
            new_layers: list[nn.Module] = []
            i = 0
            while i < len(layers):
                if (
                    i + 1 < len(layers)
                    and isinstance(layers[i], nn.Conv2d)
                    and isinstance(layers[i + 1], nn.BatchNorm2d)
                ):
                    new_layers.append(nn.utils.fuse_conv_bn_eval(layers[i], layers[i + 1]))
                    i += 2
                else:
                    new_layers.append(layers[i])
                    i += 1
            setattr(mod, name, nn.Sequential(*new_layers))
        else:
            _fuse_conv_bn_modules(child)


class RMVPEPitchExtractor:
    """Fast GPU FP16 RMVPE pitch extractor."""

    def __init__(
        self,
        model_path: str | Path,
        device: torch.device,
        use_fp16: bool = True,
    ) -> None:
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "cuda")

        net = _E2E(4, 1, (2, 2))
        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
        net.load_state_dict(ckpt, strict=True)
        net.eval()
        _fuse_conv_bn_modules(net)
        net.to(device)
        if self.use_fp16:
            net.half()
        if device.type == "cuda":
            net.unet.to(memory_format=torch.channels_last)
        self.model = net

        mel_basis = _htk_mel_filterbank(sr=16000, n_fft=1024, n_mels=N_MELS, fmin=30.0, fmax=8000.0)
        self.mel_basis = torch.from_numpy(mel_basis).to(device=device, dtype=torch.float32)
        self.hann_window = torch.hann_window(1024, device=device, dtype=torch.float32)
        cents_mapping = 20.0 * torch.arange(N_CLASS, device=device, dtype=torch.float32) + 1997.3794084376191
        self.cents_mapping = cents_mapping.view(1, 1, -1)  # (1, 1, 360)
        self._graphs: dict[tuple[int, ...], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}

    def clear_graphs(self) -> None:
        self._graphs.clear()

    def prepare_graph(
        self,
        padded_frames: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Warm up cuDNN on current thread and capture a fixed-shape CUDA Graph safely."""
        if self.device.type != "cuda":
            return
        key = (1, N_MELS, int(padded_frames))
        if key in self._graphs:
            return

        capture_stream = stream or torch.cuda.Stream(device=self.device)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        static_in = torch.zeros(key, device=self.device, dtype=dtype)
        try:
            torch.cuda.synchronize(self.device)

            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream), torch.inference_mode():
                for _ in range(3):
                    _ = self.model(static_in)
            capture_stream.synchronize()

            prev_bench = torch.backends.cudnn.benchmark
            torch.backends.cudnn.benchmark = False
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=capture_stream), torch.inference_mode():
                    static_out = self.model(static_in)
            finally:
                torch.backends.cudnn.benchmark = prev_bench

            capture_stream.synchronize()
            self._graphs[key] = (g, static_in, static_out)
        except Exception as exc:
            logger.warning("RMVPE CUDA Graph capture failed for %s (%s); using eager mode.", key, exc)

    def _run_model(self, log_mel: torch.Tensor) -> torch.Tensor:
        if not log_mel.is_cuda:
            return self.model(log_mel)
        key = tuple(log_mel.shape)
        if key in self._graphs:
            g, static_in, static_out = self._graphs[key]
            static_in.copy_(log_mel)
            g.replay()
            return static_out
        return self.model(log_mel)

    @torch.inference_mode()
    def infer(self, audio_16k: torch.Tensor, threshold: float = 0.03) -> torch.Tensor:
        """Estimate F0 in Hz (1, T_frames) from 16 kHz audio tensor (T,) or (1, T)."""
        if audio_16k.dim() == 1:
            audio = audio_16k.unsqueeze(0)
        else:
            audio = audio_16k
        audio = audio.to(dtype=torch.float32)

        # Pad to multiple of 32 frames (32 * 160 = 5120 samples) for 5x 2x2 UNet pooling
        n_frames = audio.shape[-1] // 160 + 1
        pad_frames = (32 - (n_frames % 32)) % 32

        stft = torch.stft(
            audio,
            n_fft=1024,
            hop_length=160,
            win_length=1024,
            window=self.hann_window,
            center=True,
            return_complex=True,
        )
        mag = torch.abs(stft)  # (B, 513, T_mel)
        mel = torch.matmul(self.mel_basis, mag)
        log_mel = torch.log(torch.clamp(mel, min=1e-5))

        cur_frames = log_mel.shape[-1]
        rem = (32 - (cur_frames % 32)) % 32
        if rem > 0 or pad_frames > 0:
            need = rem if rem > 0 else 0
            if need > 0:
                log_mel = F.pad(log_mel, (0, need), mode="reflect" if cur_frames > need else "constant")

        if self.use_fp16:
            log_mel = log_mel.half()

        hidden = self._run_model(log_mel)[:, :cur_frames, :]  # (B, cur_frames, 360)
        hidden = hidden.float()

        # Decode 360-bin salience to Hz using weighted local average around peak (exact RMVPE decoding)
        centers = torch.argmax(hidden, dim=-1, keepdim=True)  # (B, T, 1)
        offsets = torch.arange(-4, 5, device=hidden.device).view(1, 1, -1)
        idx = torch.clamp(centers + offsets, 0, N_CLASS - 1)
        local_salience = torch.gather(hidden, -1, idx)
        local_cents = torch.gather(self.cents_mapping.expand(hidden.shape[0], hidden.shape[1], -1), -1, idx)

        salience_sum = torch.sum(local_salience, dim=-1)
        cents = torch.sum(local_salience * local_cents, dim=-1) / torch.clamp(salience_sum, min=1e-9)
        f0 = 10.0 * (2.0 ** (cents / 1200.0))

        max_salience = torch.max(hidden, dim=-1).values
        f0 = torch.where(max_salience > threshold, f0, torch.zeros_like(f0))
        return f0
