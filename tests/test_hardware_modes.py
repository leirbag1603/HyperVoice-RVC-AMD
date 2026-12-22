"""Verification tests for multi-GPU classification, CPU Lite mode, hot-switch, and atomic flush."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import CONFIG_PATH, LOCAL_MODELS_DIR
from app.hardware import classify_hardware
from app.manager.engine_controller import EngineController
from app.ml.pipeline import PipelineRuntimeParams, RVCPipeline


def test_classify_all_tiers() -> None:
    print("[1/4] Testing hardware tier classifier (all 5 tiers)...")

    # Tier S: RTX 4060 Ti 16GB (SM 8.9)
    p = classify_hardware("auto", True, "NVIDIA GeForce RTX 4060 Ti", 16380, (8, 9), cpu_count=28)
    assert p.tier == "rtx_high"
    assert p.allow_fp16 and p.allow_tf32 and p.allow_cuda_graph
    assert math.isinf(p.max_gpu_index_mb)
    assert p.to_dict()["max_gpu_index_mb"] is None
    assert p.recommended_preset == "gaming_balanced"

    # Tier S (Turing High VRAM): RTX 2080 Ti 11GB (SM 7.5) -> uncapped GPU index, NO TF32
    p = classify_hardware("auto", True, "NVIDIA GeForce RTX 2080 Ti", 11264, (7, 5), cpu_count=16)
    assert p.tier == "rtx_high"
    assert p.allow_fp16 is True and p.allow_tf32 is False and p.allow_cuda_graph is True
    assert math.isinf(p.max_gpu_index_mb)

    # Tier A: RTX 3060 6GB Laptop (SM 8.6)
    p = classify_hardware("auto", True, "NVIDIA GeForce RTX 3060 Laptop GPU", 6144, (8, 6), cpu_count=16)
    assert p.tier == "rtx_mid"
    assert p.allow_fp16 and p.allow_tf32 and p.allow_cuda_graph
    assert p.max_gpu_index_mb == 80.0
    assert p.clear_cache_on_switch is True

    # Tier B: GTX 1650 4GB (SM 7.5) with failing FP16 probe -> FP32 safe fallback
    p_nan = classify_hardware(
        "auto", True, "NVIDIA GeForce GTX 1650", 4096, (7, 5), cpu_count=12, fp16_probe_fn=lambda: False
    )
    assert p_nan.tier == "gtx_turing_low_vram"
    assert p_nan.allow_fp16 is False
    assert p_nan.allow_cuda_graph is False
    assert p_nan.max_gpu_index_mb == 0.0
    assert p_nan.tier_label == "GTX FP32"

    # Tier B: GTX 1660 Super 6GB (SM 7.5) with passing FP16 probe
    p_ok = classify_hardware(
        "auto", True, "NVIDIA GeForce GTX 1660 SUPER", 6144, (7, 5), cpu_count=12, fp16_probe_fn=lambda: True
    )
    assert p_ok.tier == "gtx_turing_low_vram"
    assert p_ok.allow_fp16 is True
    assert p_ok.allow_cuda_graph is True
    assert p_ok.max_gpu_index_mb == 64.0

    # Tier C: GTX 1060 6GB Pascal (SM 6.1)
    p = classify_hardware("auto", True, "NVIDIA GeForce GTX 1060 6GB", 6144, (6, 1), cpu_count=8)
    assert p.tier == "gtx_pascal_legacy"
    assert p.allow_fp16 is False and p.allow_tf32 is False and p.allow_cuda_graph is False
    assert p.tier_label == "GTX FP32"

    # CPU-only machine
    p = classify_hardware("auto", False, "CPU", 0, None, cpu_count=8)
    assert p.tier == "cpu_lite" and p.device_type == "cpu" and p.cpu_threads == 4
    assert p.recommended_preset == "cpu_lite"

    # Forced CPU mode even when CUDA exists
    p = classify_hardware("cpu", True, "NVIDIA GeForce RTX 4060 Ti", 16380, (8, 9), cpu_count=28)
    assert p.tier == "cpu_lite" and p.device_type == "cpu" and p.cuda_available is True
    print("  [PASS] All 5 hardware tiers classified accurately.")


def test_cpu_lite_inference() -> None:
    print("[2/4] Testing live CPU Lite inference (280ms block, 250ms extra, FCPE FP32)...")
    model_pth = next((LOCAL_MODELS_DIR / "32").glob("*.pth"))
    pipe = RVCPipeline(
        compute_mode="cpu",
        cpu_skip_index=True,
        block_time=0.28,
        extra_time=0.25,
        crossfade_time=0.03,
        sola_search_time=0.008,
    )
    assert pipe.hw_profile.device_type == "cpu"
    assert pipe.rmvpe is None, "RMVPE should be lazy-loaded on CPU Lite!"
    info = pipe.load_slot(
        slot_index=32,
        model_path=model_pth,
        index_path=None,
        sample_rate=40000,
        is_f0=True,
        embed_dim=768,
    )
    assert info["index_mode"] == "none"

    t = np.arange(pipe.block_samples_io, dtype=np.float32) / 48000.0
    wave = (0.25 * np.sin(2 * np.pi * 180.0 * t) + 0.1 * np.sin(2 * np.pi * 360.0 * t)).astype(np.float32)
    params = PipelineRuntimeParams(pitch_shift=11, pitch_estimator="fcpe")
    times = []
    out = None
    for _ in range(3):
        out, st = pipe.infer(wave, params, bypass_gate=True)
        times.append(st["total_ms"])
    avg_ms = sum(times) / len(times)
    peak = float(np.max(np.abs(out)))
    assert out is not None and np.all(np.isfinite(out)) and peak > 1e-3
    assert avg_ms < 280.0, f"CPU Lite too slow: {avg_ms:.1f}ms >= 280ms"
    print(f"  [PASS] CPU Lite 3-chunk avg={avg_ms:.1f}ms (<280ms) | peak={peak:.3f} | lazy RMVPE OK")


def test_cpu_faiss_and_cuda_fp32_safety() -> None:
    print("[2.5/4] Testing CPU-FAISS overflow/NaN safety & simulated GTX FP32 mode...")
    import warnings
    import torch
    from app.ml.gpu_index import GPUIndexSearcher

    # Mock a CPU index returning ix == -1 and score == FLT_MAX (would overflow float32 ** 2 before fix)
    fake_searcher = object.__new__(GPUIndexSearcher)
    fake_searcher.k = 8
    fake_searcher.device = torch.device("cpu")

    class _FakeIndex:
        def search(self, q, k):
            n = q.shape[0]
            ix = np.full((n, k), -1, dtype=np.int64)
            score = np.full((n, k), np.float32(3.4e38), dtype=np.float32)
            # First row has 1 valid match + 7 missing
            ix[0, 0] = 0
            score[0, 0] = 0.25
            return score, ix

        def reconstruct(self, idx):
            return np.full(768, 0.5, dtype=np.float32)

    fake_searcher.cpu_index = _FakeIndex()
    q = torch.full((4, 768), 0.1, dtype=torch.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fake_searcher._search_cpu(q)
    assert not caught, f"Unexpected warnings in _search_cpu: {[str(w.message) for w in caught]}"
    assert torch.isfinite(res).all(), "NaN/Inf in _search_cpu!"
    assert torch.allclose(res[0], torch.full((768,), 0.5)), "Single valid match failed!"
    assert torch.allclose(res[1], q[1]), "All-missing row should fall back to query!"

    # Simulated GTX 1060 / 1650: CUDA FP32, no CUDA graph, CPU FAISS
    model_pth = next((LOCAL_MODELS_DIR / "32").glob("*.pth"))
    p_fp32 = RVCPipeline(compute_mode="cuda", use_fp16=False, use_gpu_index=False, block_time=0.16, extra_time=0.65)
    p_fp32.allow_cuda_graph = False
    p_fp32._invalidate_rvc_graph()
    if p_fp32.rmvpe:
        p_fp32.rmvpe.clear_graphs()
    p_fp32.load_slot(32, model_pth, None, sample_rate=40000, is_f0=True, embed_dim=768)
    t = np.arange(p_fp32.block_samples_io, dtype=np.float32) / 48000.0
    wav = (0.25 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    out, st = p_fp32.infer(wav, PipelineRuntimeParams(pitch_shift=11, pitch_estimator="rmvpe"), bypass_gate=True)
    assert np.all(np.isfinite(out)) and float(np.max(np.abs(out))) > 1e-3
    print(f"  [PASS] CPU-FAISS NaN guard + CUDA FP32 eager ok ({st['total_ms']:.1f} ms)")


def test_flush_and_hot_switch() -> None:
    print("[3/4] Testing EngineController atomic flush_buffers() + hot-switch CUDA->CPU->CUDA...")
    cfg_backup = CONFIG_PATH.read_bytes() if CONFIG_PATH.exists() else None
    ctrl = EngineController()
    try:
        assert len(ctrl.slots.slots) == 80, f"Expected 80 slots, got {len(ctrl.slots.slots)}"
        slot17 = ctrl.slots.get_slot(17)
        assert slot17 is not None and slot17.favorite is True, "Slot #17 favorite missing!"
        assert ctrl.pipeline.hw_profile.tier == "rtx_high"

        # Fill audio rings + simulate auto_drops, then flush
        dummy = np.ones(4800, dtype=np.float32) * 0.2
        ctrl.audio.input_ring.write(dummy)
        ctrl.audio.output_ring.write(dummy)
        ctrl._auto_drops = 7
        gen_before = ctrl._flush_gen
        res = ctrl.flush_buffers()
        assert res["flushed"] is True and res["flush_gen"] == gen_before + 1
        assert ctrl.audio.input_ring.available == 0
        assert ctrl.audio.output_ring.available == 0
        assert ctrl._auto_drops == 0

        # Hot-switch to CPU Lite
        ctrl.apply_preset("cpu_lite")
        assert ctrl.pipeline.hw_profile.device_type == "cpu"
        assert ctrl.pipeline.hw_profile.tier == "cpu_lite"

        # Hot-switch back to RTX Balanced
        ctrl.apply_preset("gaming_balanced")
        assert ctrl.pipeline.hw_profile.device_type == "cuda"
        assert ctrl.pipeline.hw_profile.tier == "rtx_high"
        print("  [PASS] Atomic flush + hot-switch CUDA->CPU->CUDA + 80 slots & fav #17 intact!")
    finally:
        ctrl.shutdown()
        if cfg_backup is not None:
            CONFIG_PATH.write_bytes(cfg_backup)
    print("[4/4] Config restored cleanly.")


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_classify_all_tiers()
    test_cpu_lite_inference()
    test_cpu_faiss_and_cuda_fp32_safety()
    test_flush_and_hot_switch()
    print(f"\nALL HARDWARE/CPU/FLUSH TESTS PASSED in {time.perf_counter() - t0:.1f}s!")
