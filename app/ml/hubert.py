"""Fairseq-free pure PyTorch HuBERT / ContentVec feature extractor with PyTorch 2.x SDPA."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class _DummyFairseqDictionary:
    """Stub for unpickling fairseq.data.dictionary.Dictionary without fairseq installed."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


def _install_fairseq_unpickle_stubs() -> None:
    if "fairseq.data.dictionary" in sys.modules:
        return
    for name in ("fairseq", "fairseq.data", "fairseq.data.dictionary"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "fairseq.data.dictionary":
                mod.Dictionary = _DummyFairseqDictionary  # type: ignore[attr-defined]
            sys.modules[name] = mod


class _ConvBlock(nn.Module):
    """Single 1D conv block matching fairseq ConvFeatureExtractionModel state_dict indices."""

    def __init__(self, in_c: int, out_c: int, kernel: int, stride: int, use_group_norm: bool):
        super().__init__()
        # Keys: conv_layers.{i}.0.weight and (for i==0) conv_layers.0.2.{weight,bias}
        modules: list[nn.Module] = [nn.Conv1d(in_c, out_c, kernel, stride=stride, bias=False)]
        if use_group_norm:
            modules.append(nn.Identity())  # index 1 (dropout placeholder)
            modules.append(nn.GroupNorm(out_c, out_c, affine=True))  # index 2
        self.layers = nn.Sequential(*modules)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.layers(x))


class ConvFeatureExtractionModel(nn.Module):
    """7-layer CNN feature extractor (stride total = 320 -> 50 Hz at 16 kHz)."""

    def __init__(self) -> None:
        super().__init__()
        spec = [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2
        self.conv_layers = nn.ModuleList()
        in_c = 1
        for idx, (out_c, k, s) in enumerate(spec):
            if idx == 0:
                seq = nn.Sequential(
                    nn.Conv1d(in_c, out_c, k, stride=s, bias=False),
                    nn.Identity(),
                    nn.GroupNorm(out_c, out_c, affine=True),
                    nn.GELU(),
                )
            else:
                seq = nn.Sequential(
                    nn.Conv1d(in_c, out_c, k, stride=s, bias=False),
                    nn.GELU(),
                )
            self.conv_layers.append(seq)
            in_c = out_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)  # (B, 1, T)
        for conv in self.conv_layers:
            x = conv(x)
        return x


class SamePad(nn.Module):
    """Trims extra padded timestep for even kernel conv."""

    def __init__(self, num_remove: int = 1) -> None:
        super().__init__()
        self.num_remove = num_remove

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_remove > 0:
            return x[:, :, : -self.num_remove]
        return x


class MultiheadAttentionSDPA(nn.Module):
    """Fairseq-compatible MultiheadAttention accelerated with PyTorch 2.x SDPA."""

    def __init__(self, embed_dim: int = 768, num_heads: int = 12) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
        return self.out_proj(attn)


class TransformerSentenceEncoderLayer(nn.Module):
    """Fairseq post-LN Transformer encoder layer."""

    def __init__(self, embed_dim: int = 768, ffn_dim: int = 3072, num_heads: int = 12) -> None:
        super().__init__()
        self.self_attn = MultiheadAttentionSDPA(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.self_attn(x)
        x = self.self_attn_layer_norm(residual + x)

        residual = x
        x = self.fc2(F.gelu(self.fc1(x)))
        x = self.final_layer_norm(residual + x)
        return x


class TransformerEncoder(nn.Module):
    """Fairseq-compatible TransformerEncoder with convolutional positional embedding."""

    def __init__(
        self,
        num_layers: int = 12,
        embed_dim: int = 768,
        ffn_dim: int = 3072,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        pos_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=128, padding=64, groups=16)
        # Keep legacy weight_norm so weight_g / weight_v keys load cleanly, then fuse on finalize.
        pos_conv = nn.utils.weight_norm(pos_conv, name="weight", dim=2)
        self.pos_conv = nn.Sequential(pos_conv, SamePad(1), nn.GELU())
        self.layers = nn.ModuleList(
            [TransformerSentenceEncoderLayer(embed_dim, ffn_dim, num_heads) for _ in range(num_layers)]
        )
        self.layer_norm = nn.LayerNorm(embed_dim)

    def remove_weight_norm(self) -> None:
        try:
            nn.utils.remove_weight_norm(self.pos_conv[0])
        except ValueError:
            pass

    def forward(self, x: torch.Tensor, output_layer: int = 12) -> torch.Tensor:
        x_conv = self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        x = x + x_conv
        x = self.layer_norm(x)
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx + 1 >= output_layer:
                break
        return x


class HubertModel(nn.Module):
    """Pure PyTorch HuBERT / ContentVec model compatible with hubert_base.pt."""

    def __init__(self, normalize_input: bool = False, use_fp16: bool = True) -> None:
        super().__init__()
        self.normalize_input = normalize_input
        self.use_fp16 = use_fp16
        self.feature_extractor = ConvFeatureExtractionModel()
        self.layer_norm = nn.LayerNorm(512)
        self.post_extract_proj = nn.Linear(512, 768)
        self.encoder = TransformerEncoder(num_layers=12, embed_dim=768, ffn_dim=3072, num_heads=12)
        self.final_proj = nn.Linear(768, 256)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: torch.device,
        use_fp16: bool = True,
    ) -> "HubertModel":
        _install_fairseq_unpickle_stubs()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        normalize = False
        if isinstance(ckpt, dict) and "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
            normalize = bool(ckpt["cfg"].get("task", {}).get("normalize", False))
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

        use_amp = bool(use_fp16 and device.type == "cuda")
        model = cls(normalize_input=normalize, use_fp16=use_amp)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"Missing keys loading HuBERT checkpoint: {missing}")
        allowed_unexpected = {"mask_emb", "label_embs_concat"}
        extra = set(unexpected) - allowed_unexpected
        if extra:
            logger.warning("Unexpected HuBERT checkpoint keys: %s", sorted(extra))

        model.encoder.remove_weight_norm()
        model.eval()
        model.to(device)
        if use_amp:
            # Keep feature_extractor & layer_norm in FP32 for precision; run heavy Transformer in native FP16
            model.post_extract_proj.half()
            model.encoder.half()
            model.final_proj.half()
        return model

    @torch.inference_mode()
    def extract_features(
        self,
        source: torch.Tensor,
        output_layer: int = 12,
        use_final_proj: bool = False,
    ) -> torch.Tensor:
        """Extract ContentVec/HuBERT features from 16 kHz audio tensor (B, T)."""
        source = source.float()
        if self.normalize_input:
            source = F.layer_norm(source, source.shape[1:])

        # Run 7-layer CNN + initial LayerNorm in FP32 so low-amplitude audio keeps full precision
        feats = self.feature_extractor(source)
        feats = self.layer_norm(feats.transpose(1, 2))
        if self.use_fp16:
            feats = feats.half()

        feats = self.post_extract_proj(feats)
        x = self.encoder(feats, output_layer=output_layer)
        if use_final_proj:
            x = self.final_proj(x)
        return x
