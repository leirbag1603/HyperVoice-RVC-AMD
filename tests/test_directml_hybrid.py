"""End-to-end verification for HyperVoice RVC AMD DirectML (RX 570 4GB+ & CPU) hybrid backend."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import PRESETS
from app.hardware import (
    VENDOR_AMD,
    classify_hardware,
    detect_hardware_profile,
    enumerate_dxgi_adapters,
    is_directml_provider_available,
    select_preferred_dml_adapter,
)
from app.ml.dml_onnx import DirectMLHubertModel, DirectMLRVCModel
from app.ml.hubert import HubertModel
from app.ml.pipeline import PipelineRuntimeParams, RVCPipeline
from app.ml.rvc_models import load_rvc_pytorch_model
from app.model_downloader import resolve_base_model

LEGACY_MODELS = Path(r"C:\Users\Windows 11\Downloads\Compressed\dist\main\model_dir")
VOICE_V2_40K = LEGACY_MODELS / "5" / "Latina_egirl.pth"
INDEX_V2_40K = LEGACY_MODELS / "5" / "added_IVF123_Flat_nprobe_1_Latina_egirl.index"
VOICE_V1_40K = LEGACY_MODELS / "16" / "Girl_DM1_e210_s3780.pth"
VOICE_V2_48K = LEGACY_MODELS / "17" / "e-girl_e350_s42700.pth"


def main() -> None:
    print("=== [1] DXGI Enumeration & RX 570 Classification ===")
    adapters = enumerate_dxgi_adapters()
    print(f"Found {len(adapters)} DXGI adapters:")
    for a in adapters:
        print(" ", a)
    assert len(adapters) >= 1, "Expected at least 1 DXGI adapter"

    rx570_mock = [
        {"device_id": 0, "name": "Microsoft Basic Render Driver", "vendor_id": 0x1414, "dedicated_vram_mb": 0, "is_software": True},
        {"device_id": 1, "name": "Radeon RX 570 Series", "vendor_id": VENDOR_AMD, "dedicated_vram_mb": 4096, "is_software": False},
    ]
    picked = select_preferred_dml_adapter(rx570_mock)
    assert picked is not None and picked["device_id"] == 1
    p_rx = classify_hardware(
        requested_mode="auto",
        cuda_available=False,
        directml_available=True,
        dml_adapter=picked,
        cpu_count=8,
    )
    print("Mock RX 570 profile:", p_rx.to_dict())
    assert p_rx.tier == "amd_directml_hybrid"
    assert p_rx.device_type == "directml"
    assert p_rx.tier_label == "AMD DirectML"
    assert p_rx.allow_fp16 is False
    assert p_rx.max_gpu_index_mb == 0.0
    assert p_rx.recommended_preset == "amd_rx570_gaming"
    assert p_rx.recommended_preset in PRESETS

    dml_ok = is_directml_provider_available()
    print(f"DirectML provider available: {dml_ok}")
    assert dml_ok, "onnxruntime-directml DmlExecutionProvider is missing!"

    local_prof = detect_hardware_profile(requested_mode="directml")
    print("Local DirectML profile:", local_prof.to_dict())

    print("\n=== [2] DirectMLHubertModel (v2 L12 768d + v1 L9 256d) ===")
    hubert_path = resolve_base_model("hubert", auto_download=False)
    ref_hubert = HubertModel.from_checkpoint(hubert_path, torch.device("cpu"), use_fp16=False)
    dml_hubert = DirectMLHubertModel(
        hubert_path, device_id=local_prof.gpu_device_id, cpu_threads=local_prof.cpu_threads
    )
    torch.manual_seed(42)
    wav = torch.randn(1, 10400, dtype=torch.float32) * 0.1  # 65 frames @ 16 kHz

    for layer, proj in [(12, False), (9, True)]:
        with torch.inference_mode():
            ref_out = ref_hubert.extract_features(wav, output_layer=layer, use_final_proj=proj)
        t0 = time.perf_counter()
        _ = dml_hubert.extract_features(wav, output_layer=layer, use_final_proj=proj)
        t1 = time.perf_counter()
        dml_out = dml_hubert.extract_features(wav, output_layer=layer, use_final_proj=proj)
        t_ms = (time.perf_counter() - t1) * 1000.0
        assert dml_out.shape == ref_out.shape, f"Shape mismatch {dml_out.shape} vs {ref_out.shape}"
        assert torch.isfinite(dml_out).all(), "Non-finite HuBERT DML output!"
        max_diff = float((dml_out - ref_out).abs().max().item())
        mean_diff = float((dml_out - ref_out).abs().mean().item())
        print(
            f"  HuBERT L{layer} proj={proj}: shape={tuple(dml_out.shape)} "
            f"max_diff={max_diff:.5f} mean_diff={mean_diff:.6f} "
            f"first={((t1 - t0)*1000):.1f}ms steady={t_ms:.1f}ms"
        )
        assert max_diff < 5e-3, f"HuBERT diff too high: {max_diff}"

    dml_hubert.close()
    del ref_hubert

    print("\n=== [3] DirectMLRVCModel (v2 40k, v1 40k, v2 48k + cache hit) ===")
    for label, pth in [
        ("v2_40k_#5", VOICE_V2_40K),
        ("v1_40k_#16", VOICE_V1_40K),
        ("v2_48k_#17", VOICE_V2_48K),
    ]:
        assert pth.exists(), f"Missing test model: {pth}"
        t_load0 = time.perf_counter()
        rvc_dml = DirectMLRVCModel(pth, device_id=local_prof.gpu_device_id, cpu_threads=local_prof.cpu_threads)
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        emb_dim = int(rvc_dml.meta["embed_dim"])
        t_total = 70
        skip_head = 45
        ret_len = 25
        phone = torch.randn(1, t_total, emb_dim, dtype=torch.float32) * 0.2
        plen = torch.tensor([t_total], dtype=torch.long)
        pitch = torch.full((1, t_total), 120, dtype=torch.long)
        nsff0 = torch.full((1, t_total), 220.0, dtype=torch.float32)
        sid = torch.tensor([0], dtype=torch.long)

        _ = rvc_dml.infer(phone, plen, pitch, nsff0, sid, skip_head=skip_head, return_length=ret_len)
        t0 = time.perf_counter()
        out = rvc_dml.infer(phone, plen, pitch, nsff0, sid, skip_head=skip_head, return_length=ret_len)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        rms = float(torch.sqrt((out ** 2).mean()).item())
        assert torch.isfinite(out).all(), f"Non-finite audio for {label}!"
        assert rms > 1e-4, f"Silent audio for {label}: rms={rms}"
        print(
            f"  {label}: sr={rvc_dml.sr} emb={emb_dim} provider={rvc_dml.dec_provider} "
            f"load={load_ms:.0f}ms infer={infer_ms:.1f}ms out_shape={tuple(out.shape)} rms={rms:.4f}"
        )
        rvc_dml.close()

        # Verify cache hit on second load
        t_c0 = time.perf_counter()
        rvc_dml2 = DirectMLRVCModel(pth, device_id=local_prof.gpu_device_id, cpu_threads=local_prof.cpu_threads)
        c_ms = (time.perf_counter() - t_c0) * 1000.0
        assert rvc_dml2.meta.get("dml_cached") is True, f"Expected cache hit on second load for {label}"
        print(f"    -> Cache hit reload: {c_ms:.0f}ms")
        rvc_dml2.close()

    print("\n=== [4] Full RVCPipeline (DirectML + CPU FCPE + CPU FAISS + Formant Shift) ===")
    pipe = RVCPipeline(
        compute_mode="directml",
        block_time=0.20,
        extra_time=0.45,
        crossfade_time=0.035,
        sola_search_time=0.010,
        cpu_skip_index=False,
    )
    info = pipe.load_slot(
        slot_index=5,
        model_path=VOICE_V2_40K,
        index_path=INDEX_V2_40K if INDEX_V2_40K.exists() else None,
        is_onnx=False,
        sample_rate=40000,
        is_f0=True,
        embed_dim=768,
    )
    print("  Loaded slot 5 in pipeline:", info)
    t_arr = np.arange(pipe.block_samples_io, dtype=np.float32) / float(pipe.io_sr)
    tone = (0.2 * np.sin(2.0 * np.pi * 180.0 * t_arr)).astype(np.float32)
    params = PipelineRuntimeParams(
        pitch_shift=11,
        index_ratio=0.5,
        protect_ratio=0.33,
        rms_mix_rate=1.0,
        formant_shift=0.0,
        pitch_estimator="fcpe",
        noise_gate_db=-120.0,
    )
    totals = []
    for i in range(5):
        p = PipelineRuntimeParams(**{**params.__dict__, "formant_shift": -1.6 if i == 3 else (1.0 if i == 4 else 0.0)})
        out_blk, tm = pipe.infer(tone, p, bypass_gate=True)
        assert out_blk.shape == (pipe.block_samples_io,)
        assert np.all(np.isfinite(out_blk))
        totals.append(tm["total_ms"])
        print(f"    Block {i+1} (formant={p.formant_shift:+.1f}): {tm} rms={float(np.sqrt(np.mean(out_blk**2))):.4f}")
    print(f"  Avg total infer: {np.mean(totals):.1f} ms (block budget: {pipe.block_samples_io/pipe.io_sr*1000:.0f} ms)")
    pipe.close()

    print("\n=== [5] Hot-switch DirectML -> CPU -> DirectML ===")
    pipe_cpu = RVCPipeline(compute_mode="cpu", block_time=0.28, extra_time=0.25, crossfade_time=0.03)
    assert pipe_cpu.hw_profile.device_type == "cpu"
    pipe_cpu.close()

    pipe_dml = RVCPipeline(compute_mode="directml", block_time=0.20, extra_time=0.45, crossfade_time=0.035)
    assert pipe_dml.hw_profile.device_type == "directml"
    pipe_dml.close()

    print("\n=== [6] FastAPI App Smoke Test ===")
    from fastapi.testclient import TestClient
    from app.web.api import create_app

    class _FakeSlot:
        slot_index = 5
        def to_dict(self):
            return {"slot_index": 5, "name": "Latina_egirl"}

    class _FakeSlots:
        def list_slots(self):
            return [{"slot_index": 5, "name": "Latina_egirl"}]

    class _FakePipe:
        hw_profile = p_rx

    class _FakeCtrl:
        from app.config import AppConfig
        config = AppConfig()
        pipeline = _FakePipe()
        slots = _FakeSlots()
        def get_active_slot(self):
            return _FakeSlot()
        def get_telemetry(self):
            return {"running": False, "hardware": p_rx.to_dict()}
        def apply_preset(self, name):
            assert name in PRESETS
            return self.config

    client = TestClient(create_app(controller=_FakeCtrl()))
    r1 = client.get("/api/state")
    assert r1.status_code == 200
    assert r1.json()["hardware"]["tier"] == "amd_directml_hybrid"
    r2 = client.post("/api/presets/amd_rx570_gaming")
    assert r2.status_code == 200
    print("  FastAPI /api/state & /api/presets/amd_rx570_gaming: OK")

    print("\nALL DIRECTML HYBRID TESTS PASSED!")


if __name__ == "__main__":
    main()
