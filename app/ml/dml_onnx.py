"""Auto-cached ONNX Runtime DirectML hybrid inference backend (AMD RX 570 4GB+ & CPU)."""

from __future__ import annotations

import gc
import inspect
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.ml.hubert import HubertModel
from app.ml.rvc_models import LRELU_SLOPE, SynthesizerRVC, _SourceModuleHnNSF, load_rvc_pytorch_model

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = "v1"


def _onnx_export(
    module: nn.Module,
    args: tuple[Any, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset_version: int = 17,
) -> None:
    """Export PyTorch module to FP32 ONNX opset 17 atomically using legacy tracer when available."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".onnx.tmp")
    kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False

    try:
        with torch.inference_mode():
            torch.onnx.export(module, args, str(tmp_path), **kwargs)
        if not tmp_path.exists() or tmp_path.stat().st_size < 1024:
            raise RuntimeError(f"ONNX export produced empty file: {tmp_path}")
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def create_dml_session(
    onnx_path: Path,
    device_id: int = 0,
    cpu_threads: int = 4,
) -> tuple[Any, str]:
    """Create an ONNX Runtime session configured for DirectML safety (RX 570 Polaris friendly)."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    # DirectML mandates sequential execution and disabled memory pattern optimization
    sess_opts.enable_mem_pattern = False
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = max(1, int(cpu_threads))
    sess_opts.inter_op_num_threads = 1

    avail = ort.get_available_providers()
    providers: list[Any] = []
    if device_id >= 0 and "DmlExecutionProvider" in avail:
        providers.append(("DmlExecutionProvider", {"device_id": int(device_id)}))
    providers.append("CPUExecutionProvider")

    try:
        session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        active = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
        return session, str(active)
    except Exception as exc:
        logger.warning("DirectML session init failed for %s (%s); falling back to CPU ORT.", onnx_path.name, exc)
        session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        return session, "CPUExecutionProvider"


def _file_sig(path: Path) -> dict[str, int]:
    st = path.stat()
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


# ---------------------------------------------------------------------------
# HuBERT / ContentVec -> ONNX DirectML (explicit matmul+softmax attention)
# ---------------------------------------------------------------------------


class _OnnxAttentionWrapper(nn.Module):
    """Replaces F.scaled_dot_product_attention with explicit opset-17 MatMul+Softmax for DirectML."""

    def __init__(self, orig_attn: nn.Module) -> None:
        super().__init__()
        self.embed_dim = int(orig_attn.embed_dim)
        self.num_heads = int(orig_attn.num_heads)
        self.head_dim = int(orig_attn.head_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = orig_attn.q_proj
        self.k_proj = orig_attn.k_proj
        self.v_proj = orig_attn.v_proj
        self.out_proj = orig_attn.out_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
        return self.out_proj(out)


class _HubertExportWrapper(nn.Module):
    """Exportable FP32 HuBERT wrapper fixed to one (output_layer, use_final_proj) variant."""

    def __init__(self, base: HubertModel, output_layer: int, use_final_proj: bool) -> None:
        super().__init__()
        self.normalize_input = bool(base.normalize_input)
        self.output_layer = int(output_layer)
        self.use_final_proj = bool(use_final_proj)
        self.feature_extractor = base.feature_extractor
        self.layer_norm = base.layer_norm
        self.post_extract_proj = base.post_extract_proj
        self.pos_conv = base.encoder.pos_conv
        self.enc_layer_norm = base.encoder.layer_norm
        self.layers = nn.ModuleList(list(base.encoder.layers[: self.output_layer]))
        for layer in self.layers:
            layer.self_attn = _OnnxAttentionWrapper(layer.self_attn)
        self.final_proj = base.final_proj if self.use_final_proj else nn.Identity()

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        if self.normalize_input:
            mean = source.mean(dim=-1, keepdim=True)
            var = ((source - mean) ** 2).mean(dim=-1, keepdim=True)
            source = (source - mean) / torch.sqrt(var + 1e-5)
        feats = self.feature_extractor(source)
        feats = self.layer_norm(feats.transpose(1, 2))
        x = self.post_extract_proj(feats)
        x_conv = self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.enc_layer_norm(x + x_conv)
        for layer in self.layers:
            x = layer(x)
        if self.use_final_proj:
            x = self.final_proj(x)
        return x


class DirectMLHubertModel:
    """Lazy-cached ONNX DirectML HuBERT extractor matching HubertModel.extract_features API."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device_id: int = 0,
        cpu_threads: int = 4,
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.device_id = int(device_id)
        self.cpu_threads = int(cpu_threads)
        self.cache_dir = self.ckpt_path.parent / "onnx_cache"
        self._sessions: dict[tuple[int, bool], tuple[Any, str]] = {}
        self._src_sig = _file_sig(self.ckpt_path)
        # Pre-export & load the default RVC v2 variant (layer 12, 768-dim) eagerly
        self._ensure_variant(12, False)

    def _variant_paths(self, output_layer: int, use_final_proj: bool) -> tuple[Path, Path]:
        tag = f"hubert_l{output_layer}{'_proj' if use_final_proj else ''}_{CACHE_SCHEMA_VERSION}"
        return self.cache_dir / f"{tag}.onnx", self.cache_dir / f"{tag}.meta.json"

    def _ensure_variant(self, output_layer: int, use_final_proj: bool) -> tuple[Any, str]:
        key = (int(output_layer), bool(use_final_proj))
        if key in self._sessions:
            return self._sessions[key]

        onnx_path, meta_path = self._variant_paths(*key)
        valid_cache = False
        if onnx_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                valid_cache = meta.get("src_sig") == self._src_sig and meta.get("schema") == CACHE_SCHEMA_VERSION
            except Exception:
                valid_cache = False

        if not valid_cache:
            logger.info(
                "Exportando HuBERT (layer=%d, proj=%s) a ONNX FP32 para DirectML (solo primera vez)...",
                key[0],
                key[1],
            )
            base = HubertModel.from_checkpoint(self.ckpt_path, torch.device("cpu"), use_fp16=False)
            wrapper = _HubertExportWrapper(base, key[0], key[1]).eval()
            dummy = torch.zeros(1, 16000, dtype=torch.float32)
            _onnx_export(
                wrapper,
                (dummy,),
                onnx_path,
                input_names=["source"],
                output_names=["feats"],
                dynamic_axes={"source": {1: "samples"}, "feats": {1: "frames"}},
            )
            meta_path.write_text(
                json.dumps(
                    {"schema": CACHE_SCHEMA_VERSION, "src_sig": self._src_sig, "layer": key[0], "proj": key[1]},
                    indent=2,
                ),
                encoding="utf-8",
            )
            del wrapper, base
            gc.collect()

        sess, provider = create_dml_session(onnx_path, device_id=self.device_id, cpu_threads=self.cpu_threads)
        logger.info("HuBERT ONNX (layer=%d, proj=%s) listo en %s", key[0], key[1], provider)
        self._sessions[key] = (sess, provider)
        return sess, provider

    def extract_features(
        self,
        source: torch.Tensor,
        output_layer: int = 12,
        use_final_proj: bool = False,
    ) -> torch.Tensor:
        sess, _ = self._ensure_variant(output_layer, use_final_proj)
        src_np = np.ascontiguousarray(source.detach().cpu().numpy().astype(np.float32, copy=False))
        out_np = sess.run(["feats"], {"source": src_np})[0]
        return torch.from_numpy(out_np).to(dtype=torch.float32)

    def close(self) -> None:
        self._sessions.clear()
        gc.collect()


# ---------------------------------------------------------------------------
# RVC Synthesizer -> Split Hybrid ONNX DirectML (enc_flow + tail-only dec)
# ---------------------------------------------------------------------------


class _EncFlowExportWrapper(nn.Module):
    """Exportable FP32 RVC encoder + normalizing flow (unpadded batch=1 streaming)."""

    def __init__(self, rvc: SynthesizerRVC) -> None:
        super().__init__()
        self.enc_p = rvc.enc_p
        self.flow = rvc.flow
        self.emb_g = rvc.emb_g
        self.is_f0 = bool(rvc.is_f0)

    def forward(
        self,
        phone: torch.Tensor,
        pitch: torch.Tensor,
        sid: torch.Tensor,
        rnd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.emb_g(sid).unsqueeze(-1)
        x = self.enc_p.emb_phone(phone)
        if self.enc_p.emb_pitch is not None:
            x = x + self.enc_p.emb_pitch(pitch)
        x = x * math.sqrt(self.enc_p.hidden_channels)
        x = self.enc_p.lrelu(x)
        x = x.transpose(1, -1)  # (1, C, T)
        x_mask = torch.ones((x.shape[0], 1, x.shape[2]), dtype=x.dtype, device=x.device)
        x = self.enc_p.encoder(x * x_mask, x_mask)
        stats = self.enc_p.proj(x) * x_mask
        m_p, logs_p = torch.split(stats, self.enc_p.out_channels, dim=1)
        z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        return z, g


class _DecNSFExportWrapper(nn.Module):
    """Exportable FP32 HiFi-GAN NSF decoder taking precomputed CPU har_source."""

    def __init__(self, dec: nn.Module) -> None:
        super().__init__()
        self.num_kernels = int(dec.num_kernels)
        self.num_upsamples = int(dec.num_upsamples)
        self.conv_pre = dec.conv_pre
        self.cond = dec.cond
        self.ups = dec.ups
        self.noise_convs = dec.noise_convs
        self.resblocks = dec.resblocks
        self.conv_post = dec.conv_post

    def forward(self, z: torch.Tensor, har_source: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(z)
        if self.cond is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            x = x + x_source
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else xs + rb
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)


class _DecPlainExportWrapper(nn.Module):
    """Exportable FP32 non-f0 HiFi-GAN decoder."""

    def __init__(self, dec: nn.Module) -> None:
        super().__init__()
        self.num_kernels = int(dec.num_kernels)
        self.num_upsamples = int(dec.num_upsamples)
        self.conv_pre = dec.conv_pre
        self.cond = dec.cond
        self.ups = dec.ups
        self.resblocks = dec.resblocks
        self.conv_post = dec.conv_post

    def forward(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(z)
        if self.cond is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else xs + rb
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)


class DirectMLRVCModel:
    """Split hybrid RVC model: enc_flow + tail-only HiFi-GAN on DirectML, SineGen on CPU."""

    def __init__(
        self,
        pth_path: str | Path,
        device_id: int = 0,
        cpu_threads: int = 4,
    ) -> None:
        self.pth_path = Path(pth_path)
        self.device_id = int(device_id)
        self.cpu_threads = int(cpu_threads)
        self.cache_dir = self.pth_path.parent / ".dml_cache"
        stem = self.pth_path.stem
        self.enc_path = self.cache_dir / f"{stem}_{CACHE_SCHEMA_VERSION}_enc.onnx"
        self.dec_path = self.cache_dir / f"{stem}_{CACHE_SCHEMA_VERSION}_dec.onnx"
        self.meta_path = self.cache_dir / f"{stem}_{CACHE_SCHEMA_VERSION}_meta.json"

        self._ensure_exported()
        saved = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.meta: dict[str, Any] = dict(saved["model_meta"])
        self.inter_channels: int = int(saved["inter_channels"])
        self.gin_channels: int = int(saved["gin_channels"])
        self.upp: int = int(saved["upp"])
        self.is_f0: bool = bool(self.meta["is_f0"])
        self.sr: int = int(self.meta["sample_rate"])

        self.m_source: _SourceModuleHnNSF | None = None
        if self.is_f0:
            src_mod = _SourceModuleHnNSF(sampling_rate=self.sr, harmonic_num=0)
            with torch.no_grad():
                w = torch.tensor(saved["source_linear_weight"], dtype=torch.float32)
                b = torch.tensor(saved["source_linear_bias"], dtype=torch.float32)
                src_mod.l_linear.weight.copy_(w)
                src_mod.l_linear.bias.copy_(b)
            src_mod.eval()
            self.m_source = src_mod

        self.enc_sess, self.enc_provider = create_dml_session(
            self.enc_path, device_id=self.device_id, cpu_threads=self.cpu_threads
        )
        self.dec_sess, self.dec_provider = create_dml_session(
            self.dec_path, device_id=self.device_id, cpu_threads=self.cpu_threads
        )
        self.meta["provider"] = self.dec_provider
        self.meta["dml_cached"] = self._was_cached
        logger.info(
            "RVC DirectML listo (%s, cached=%s, enc=%s, dec=%s)",
            self.pth_path.name,
            self._was_cached,
            self.enc_provider,
            self.dec_provider,
        )

    def _ensure_exported(self) -> None:
        sig = _file_sig(self.pth_path)
        if self.enc_path.exists() and self.dec_path.exists() and self.meta_path.exists():
            try:
                saved = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if saved.get("schema") == CACHE_SCHEMA_VERSION and saved.get("src_sig") == sig:
                    self._was_cached = True
                    return
            except Exception:
                pass

        self._was_cached = False
        logger.info("Convirtiendo %s a ONNX híbrido FP32 para DirectML (solo primera vez)...", self.pth_path.name)
        model, meta = load_rvc_pytorch_model(self.pth_path, torch.device("cpu"), use_fp16=False)
        model.eval()
        embed_dim = int(meta["embed_dim"])
        is_f0 = bool(meta["is_f0"])
        inter_ch = int(model.enc_p.out_channels)
        gin_ch = int(model.emb_g.embedding_dim)
        upp = int(model.dec.upp) if hasattr(model.dec, "upp") else int(meta["hop_size"])

        # 1. Export enc_flow.onnx
        enc_wrap = _EncFlowExportWrapper(model).eval()
        dummy_phone = torch.zeros(1, 32, embed_dim, dtype=torch.float32)
        dummy_pitch = torch.zeros(1, 32, dtype=torch.long)
        dummy_sid = torch.zeros(1, dtype=torch.long)
        dummy_rnd = torch.zeros(1, inter_ch, 32, dtype=torch.float32)
        if is_f0:
            _onnx_export(
                enc_wrap,
                (dummy_phone, dummy_pitch, dummy_sid, dummy_rnd),
                self.enc_path,
                input_names=["phone", "pitch", "sid", "rnd"],
                output_names=["z", "g"],
                dynamic_axes={
                    "phone": {1: "frames"},
                    "pitch": {1: "frames"},
                    "rnd": {2: "frames"},
                    "z": {2: "frames"},
                },
            )
        else:
            # Keep pitch input present (unused) for unified signature
            _onnx_export(
                enc_wrap,
                (dummy_phone, dummy_pitch, dummy_sid, dummy_rnd),
                self.enc_path,
                input_names=["phone", "pitch", "sid", "rnd"],
                output_names=["z", "g"],
                dynamic_axes={
                    "phone": {1: "frames"},
                    "pitch": {1: "frames"},
                    "rnd": {2: "frames"},
                    "z": {2: "frames"},
                },
            )

        # 2. Export dec.onnx (tail-only HiFi-GAN)
        dummy_z = torch.zeros(1, inter_ch, 16, dtype=torch.float32)
        dummy_g = torch.zeros(1, gin_ch, 1, dtype=torch.float32)
        if is_f0:
            dec_wrap: nn.Module = _DecNSFExportWrapper(model.dec).eval()
            dummy_har = torch.zeros(1, 1, 16 * upp, dtype=torch.float32)
            _onnx_export(
                dec_wrap,
                (dummy_z, dummy_har, dummy_g),
                self.dec_path,
                input_names=["z", "har_source", "g"],
                output_names=["audio"],
                dynamic_axes={
                    "z": {2: "frames"},
                    "har_source": {2: "samples"},
                    "audio": {2: "samples"},
                },
            )
            src_w = model.dec.m_source.l_linear.weight.detach().cpu().numpy().tolist()
            src_b = model.dec.m_source.l_linear.bias.detach().cpu().numpy().tolist()
        else:
            dec_wrap = _DecPlainExportWrapper(model.dec).eval()
            _onnx_export(
                dec_wrap,
                (dummy_z, dummy_g),
                self.dec_path,
                input_names=["z", "g"],
                output_names=["audio"],
                dynamic_axes={
                    "z": {2: "frames"},
                    "audio": {2: "samples"},
                },
            )
            src_w = None
            src_b = None

        self.meta_path.write_text(
            json.dumps(
                {
                    "schema": CACHE_SCHEMA_VERSION,
                    "src_sig": sig,
                    "model_meta": meta,
                    "inter_channels": inter_ch,
                    "gin_channels": gin_ch,
                    "upp": upp,
                    "source_linear_weight": src_w,
                    "source_linear_bias": src_b,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        del dec_wrap, enc_wrap, model
        gc.collect()

    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,  # noqa: ARG002 (batch=1 unpadded)
        pitch: torch.Tensor | None,
        nsff0: torch.Tensor | None,
        sid: torch.Tensor,
        skip_head: int | None = None,
        return_length: int | None = None,
    ) -> torch.Tensor:
        phone_np = np.ascontiguousarray(phone.detach().cpu().numpy().astype(np.float32, copy=False))
        bsz, t_frames, _ = phone_np.shape
        if pitch is not None:
            pitch_np = np.ascontiguousarray(pitch.detach().long().cpu().numpy().astype(np.int64, copy=False))
        else:
            pitch_np = np.zeros((bsz, t_frames), dtype=np.int64)
        sid_np = np.ascontiguousarray(sid.detach().long().cpu().numpy().astype(np.int64, copy=False))
        rnd_np = np.random.randn(bsz, self.inter_channels, t_frames).astype(np.float32)

        enc_feed: dict[str, np.ndarray] = {
            "phone": phone_np,
            "sid": sid_np,
            "rnd": rnd_np,
        }
        # Include pitch only if ONNX graph kept it as an active input
        enc_input_names = {inp.name for inp in self.enc_sess.get_inputs()}
        if "pitch" in enc_input_names:
            enc_feed["pitch"] = pitch_np

        z_np, g_np = self.enc_sess.run(["z", "g"], enc_feed)

        dec_pad = 0
        if skip_head is not None and return_length is not None:
            dec_pad = min(4, int(skip_head))
            start = max(0, int(skip_head) - dec_pad)
            end = min(int(z_np.shape[2]), int(skip_head) + int(return_length))
            z_tail = np.ascontiguousarray(z_np[:, :, start:end])
            f0_tail = nsff0[:, start:end] if nsff0 is not None else None
        else:
            z_tail = np.ascontiguousarray(z_np)
            f0_tail = nsff0

        if self.is_f0 and self.m_source is not None:
            if f0_tail is None:
                f0_tail = torch.zeros((bsz, z_tail.shape[2]), dtype=torch.float32)
            with torch.inference_mode():
                har, _ = self.m_source(f0_tail.detach().cpu().float(), self.upp)
                har_np = np.ascontiguousarray(har.transpose(1, 2).numpy().astype(np.float32, copy=False))
            audio_np = self.dec_sess.run(["audio"], {"z": z_tail, "har_source": har_np, "g": g_np})[0]
        else:
            audio_np = self.dec_sess.run(["audio"], {"z": z_tail, "g": g_np})[0]

        if dec_pad > 0:
            audio_np = audio_np[:, :, dec_pad * self.upp :]
        return torch.from_numpy(audio_np).to(phone.device, dtype=torch.float32)

    def close(self) -> None:
        self.enc_sess = None  # type: ignore[assignment]
        self.dec_sess = None  # type: ignore[assignment]
        gc.collect()
