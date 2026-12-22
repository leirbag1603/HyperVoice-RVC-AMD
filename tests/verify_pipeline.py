"""End-to-end verification and GPU latency benchmark for HyperVoice RVC."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio.ring_buffer import BoundedAudioRingBuffer
from app.config import LEGACY_MODEL_DIR, LEGACY_MODULES_DIR
from app.manager.slot_manager import SlotManager
from app.ml.fcpe import FCPEPitchExtractor
from app.ml.gpu_index import GPUIndexSearcher
from app.ml.hubert import HubertModel
from app.ml.pipeline import PipelineRuntimeParams, RVCPipeline
from app.ml.rmvpe import RMVPEPitchExtractor
from app.web.api import create_app


def _make_voiced_signal(sr: int, duration_sec: float, f0_hz: float = 440.0) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = (
        0.50 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t)
        + 0.15 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t)
        + 0.08 * np.sin(2.0 * math.pi * 4.0 * f0_hz * t)
    )
    return (sig * 0.35).astype(np.float32)


def test_hubert_accuracy(device: torch.device) -> None:
    print("\n[1/7] Verifying HuBERT PyTorch FP32/FP16 vs contentvec-f.onnx...")
    pt_path = LEGACY_MODULES_DIR / "contentvec" / "hubert_base.pt"
    onnx_path = LEGACY_MODULES_DIR / "contentvec" / "contentvec-f.onnx"

    wav = _make_voiced_signal(16000, 1.0, 220.0)
    hubert_fp32 = HubertModel.from_checkpoint(pt_path, device, use_fp16=False)
    hubert_fp16 = HubertModel.from_checkpoint(pt_path, device, use_fp16=True)

    inp_t = torch.from_numpy(wav).unsqueeze(0).to(device)
    out_fp32 = hubert_fp32.extract_features(inp_t, output_layer=12, use_final_proj=False)
    out_fp16 = hubert_fp16.extract_features(inp_t, output_layer=12, use_final_proj=False)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    print("  ONNX input:", in_name, sess.get_inputs()[0].shape, "output:", [o.shape for o in sess.get_outputs()])
    onnx_outs = sess.run(None, {in_name: wav[None, None, :] if len(sess.get_inputs()[0].shape) == 3 else wav[None, :]})
    # Pick matching 768-dim output (last or index 0)
    onnx_feat = None
    for arr in onnx_outs:
        if arr.ndim == 3 and arr.shape[-1] == 768:
            onnx_feat = torch.from_numpy(arr).to(device)
            break
    if onnx_feat is None:
        onnx_feat = torch.from_numpy(onnx_outs[0]).to(device)

    min_t = min(out_fp32.shape[1], onnx_feat.shape[1])
    cos_fp32 = F.cosine_similarity(
        out_fp32[:, :min_t, :].float().reshape(-1, 768),
        onnx_feat[:, :min_t, :].float().reshape(-1, 768),
        dim=-1,
    ).mean().item()
    cos_fp16 = F.cosine_similarity(
        out_fp16[:, :min_t, :].float().reshape(-1, 768),
        onnx_feat[:, :min_t, :].float().reshape(-1, 768),
        dim=-1,
    ).mean().item()
    print(f"  HuBERT cosine vs ONNX -> FP32={cos_fp32:.5f}, FP16={cos_fp16:.5f}")
    assert torch.isfinite(out_fp16).all(), "HuBERT FP16 produced non-finite values"
    assert cos_fp32 > 0.995, f"HuBERT FP32 cosine too low: {cos_fp32}"
    assert cos_fp16 > 0.995, f"HuBERT FP16 cosine too low: {cos_fp16}"


def test_pitch_extractors(device: torch.device) -> None:
    print("\n[2/7] Verifying RMVPE & FCPE on 440 Hz harmonic signal...")
    wav = _make_voiced_signal(16000, 1.0, 440.0)
    wav_t = torch.from_numpy(wav).to(device)

    rmvpe = RMVPEPitchExtractor(LEGACY_MODULES_DIR / "rmvpe" / "rmvpe_20231006.pt", device, use_fp16=True)
    f0_rmvpe = rmvpe.infer(wav_t).squeeze(0).cpu().numpy()
    voiced_r = f0_rmvpe[f0_rmvpe > 0]
    med_r = float(np.median(voiced_r)) if voiced_r.size else 0.0
    print(f"  RMVPE median F0 = {med_r:.2f} Hz (voiced frames: {len(voiced_r)}/{len(f0_rmvpe)})")
    assert abs(med_r - 440.0) <= 5.0, f"RMVPE F0 out of range: {med_r}"

    fcpe = FCPEPitchExtractor(device, use_fp16=True)
    f0_fcpe = fcpe.infer(wav_t, target_len=len(f0_rmvpe)).squeeze(0).cpu().numpy()
    voiced_f = f0_fcpe[f0_fcpe > 0]
    med_f = float(np.median(voiced_f)) if voiced_f.size else 0.0
    print(f"  FCPE  median F0 = {med_f:.2f} Hz (voiced frames: {len(voiced_f)}/{len(f0_fcpe)})")
    assert abs(med_f - 440.0) <= 5.0, f"FCPE F0 out of range: {med_f}"


def test_rvc_multi_variants(pipeline: RVCPipeline, slots: SlotManager) -> None:
    print("\n[3/7] Testing RVC multi-variant model loading & GPU FP16 inference (Slots 17, 16, 6, 0)...")
    block_48k = _make_voiced_signal(48000, 0.16, 220.0)
    for sid in (17, 16, 6, 0):
        slot = slots.get_slot(sid)
        assert slot is not None, f"Missing slot {sid}"
        embed_dim = 256 if "l9" in slot.embedder else 768
        info = pipeline.load_slot(
            slot_index=slot.slot_index,
            model_path=slot.model_path,
            index_path=slot.index_path,
            is_onnx=slot.is_onnx,
            sample_rate=slot.sample_rate,
            is_f0=slot.is_f0,
            embed_dim=embed_dim,
        )
        params = PipelineRuntimeParams(
            pitch_shift=slot.pitch_shift,
            index_ratio=slot.index_ratio,
            protect_ratio=slot.protect_ratio,
            noise_gate_db=-90.0,
        )
        # Feed 4 blocks to fill context and settle SOLA
        out = None
        for _ in range(4):
            out, timings = pipeline.infer(block_48k, params, bypass_gate=True)
        assert out is not None
        rms = float(np.sqrt(np.mean(out * out)))
        print(
            f"  Slot {sid:2d} ({slot.name}): load={info['load_ms']}ms, "
            f"infer={timings['total_ms']}ms, len={len(out)}, rms={rms:.4f}, idx={info['index_mode']}"
        )
        assert len(out) == pipeline.block_samples_io
        assert np.isfinite(out).all(), f"Non-finite audio in slot {sid}"
        assert rms > 0.01, f"Silent audio in slot {sid} (rms={rms})"


def test_gpu_index_accuracy_and_speed(device: torch.device) -> None:
    print("\n[4/7] Benchmarking GPUIndex vs faiss-cpu on Slot 17 (198 MB index)...")
    idx_path = LEGACY_MODEL_DIR / "17" / "added_IVF1611_Flat_nprobe_1_e-girl_v2.index"
    gpu_idx = GPUIndexSearcher(idx_path, device=device, use_gpu=True)
    assert gpu_idx.mode == "gpu_ivf_flat", f"Expected gpu_ivf_flat, got {gpu_idx.mode}"

    raw = np.fromfile(str(idx_path), dtype=np.uint8)
    cpu_faiss = faiss.deserialize_index(raw)
    cpu_faiss.nprobe = 1
    cpu_faiss.make_direct_map()

    rng = np.random.default_rng(42)
    q_np = rng.normal(0.0, 0.5, size=(43, 768)).astype(np.float32)
    q_gpu = torch.from_numpy(q_np).unsqueeze(0).to(device=device, dtype=torch.float16)

    # Warmup
    for _ in range(5):
        _ = gpu_idx.search_and_blend(q_gpu, 1.0)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(20):
        res_gpu = gpu_idx.search_and_blend(q_gpu, 1.0)
    torch.cuda.synchronize()
    gpu_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0

    # CPU reference
    score, ix = cpu_faiss.search(q_np, 8)
    rec = np.zeros((43, 8, 768), dtype=np.float32)
    for i in range(43):
        for j in range(8):
            rec[i, j] = cpu_faiss.reconstruct(int(ix[i, j]))
    w = 1.0 / (np.maximum(score, 1e-6) ** 2)
    w /= np.sum(w, axis=1, keepdims=True)
    res_cpu = np.sum(rec * w[:, :, None], axis=1)

    cos = F.cosine_similarity(
        res_gpu.squeeze(0).float(),
        torch.from_numpy(res_cpu).to(device),
        dim=-1,
    ).mean().item()
    print(f"  GPUIndex vs faiss-cpu cosine={cos:.5f}, GPU latency={gpu_ms:.2f} ms")
    assert cos > 0.99, f"GPUIndex mismatch: cosine={cos}"
    assert gpu_ms < 3.0, f"GPUIndex too slow: {gpu_ms:.2f} ms"


def test_realtime_latency_benchmark(pipeline: RVCPipeline, slots: SlotManager) -> None:
    print("\n[5/7] Benchmarking 30 consecutive chunks on Slot 17 (160ms block, 650ms extra, index=0.8)...")
    slot = slots.get_slot(17)
    assert slot is not None
    pipeline.configure_buffers(block_time=0.16, extra_time=0.65, crossfade_time=0.04, sola_search_time=0.012)
    pipeline.load_slot(17, slot.model_path, slot.index_path, is_onnx=False, sample_rate=48000, is_f0=True, embed_dim=768)

    block = _make_voiced_signal(48000, 0.16, 220.0)
    pipeline.prewarm_pitch_estimator("fcpe")
    for engine in ("rmvpe", "fcpe"):
        params = PipelineRuntimeParams(
            pitch_shift=11,
            index_ratio=0.8,
            protect_ratio=0.5,
            pitch_estimator=engine,
            noise_gate_db=-42.0,
        )
        # Verify very first chunk after prewarm has NO multi-second stall
        _, t_first = pipeline.infer(block, params, bypass_gate=True)
        print(f"  [{engine.upper()}] first chunk after prewarm = {t_first['total_ms']:.2f} ms")
        assert t_first["total_ms"] < 80.0, f"{engine} first chunk stalled: {t_first['total_ms']} ms"

        times = []
        for _ in range(30):
            _, t = pipeline.infer(block, params, bypass_gate=True)
            times.append(t["total_ms"])
        avg_ms = float(np.mean(times))
        p95_ms = float(np.percentile(times, 95))
        print(f"  [{engine.upper()}] avg={avg_ms:.2f} ms | p95={p95_ms:.2f} ms | budget=160.0 ms ({avg_ms/160.0*100:.1f}%)")
        assert avg_ms < 45.0, f"{engine} avg latency too high: {avg_ms:.2f} ms"

    # Silent chunk bypass test (first gated chunk fades tail smoothly, second is pure zero bypass)
    silent = np.zeros(pipeline.block_samples_io, dtype=np.float32)
    params_gate = PipelineRuntimeParams(noise_gate_db=-42.0, gate_hangover_sec=0.0)
    _, _ = pipeline.infer(silent, params_gate, bypass_gate=False)
    _, t_gate = pipeline.infer(silent, params_gate, bypass_gate=False)
    print(f"  [SILENCE GATE BYPASS] total={t_gate['total_ms']:.2f} ms, skipped={t_gate['skipped_gate']}")
    assert t_gate["skipped_gate"] is True
    assert t_gate["total_ms"] < 0.5


def test_ring_buffer_zero_drift() -> None:
    print("\n[6/7] Stress testing BoundedAudioRingBuffer zero-drift ceiling...")
    sr = 48000
    block = 7680
    max_fill = int(block * 1.5)
    rb = BoundedAudioRingBuffer(sr * 2)

    chunk = np.ones(480, dtype=np.float32)
    for _ in range(500):  # 5 seconds of stalled consumer (500 * 10ms)
        rb.write(chunk, max_fill=max_fill, trim_to=block)
        assert rb.available <= max_fill, f"Buffer exceeded ceiling: {rb.available} > {max_fill}"

    print(f"  After 5s stalled consumer: buffered={rb.available} (<= {max_fill}), dropped={rb.overrun_drops}")
    assert rb.overrun_drops > 200000
    out = rb.read(rb.available)
    assert len(out) <= max_fill


def test_http_api() -> None:
    print("\n[7/7] Smoke testing FastAPI endpoints & static UI...")
    app = create_app()
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200 and "HyperVoice RVC" in r_root.text

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        st = r_state.json()
        assert st["telemetry"]["os_opt"]["eco_qos_disabled"] is True

        r_slots = client.get("/api/slots")
        assert r_slots.status_code == 200
        slots_list = r_slots.json()["slots"]
        print(f"  API /api/slots returned {len(slots_list)} slots")
        assert len(slots_list) >= 32

        r_devs = client.get("/api/devices")
        assert r_devs.status_code == 200 and len(r_devs.json()["inputs"]) > 0

        r_icon = client.get("/api/slots/17/icon")
        assert r_icon.status_code == 200


def test_multithread_slot_switching(pipeline: RVCPipeline, slots: SlotManager) -> None:
    import threading

    print("\n[8/8] Stress testing multi-thread slot switches & CUDA Graph replay...")
    t_all = np.linspace(0.0, 2.4, int(48000 * 2.4), endpoint=False, dtype=np.float32)
    f0_t = 180.0 + 40.0 * np.sin(2.0 * math.pi * 2.5 * t_all)
    phase = np.cumsum(2.0 * math.pi * f0_t / 48000.0)
    env = 0.5 + 0.45 * np.sin(2.0 * math.pi * 4.0 * t_all)
    speech_sig = (0.3 * env * (0.5 * np.sin(phase) + 0.3 * np.sin(2.0 * phase) + 0.2 * np.sin(3.0 * phase))).astype(
        np.float32
    )
    bs = pipeline.block_samples_io
    errors: list[BaseException] = []

    def run_in_thread(fn):
        def wrapper():
            try:
                fn()
            except BaseException as exc:
                errors.append(exc)
        t = threading.Thread(target=wrapper)
        t.start()
        t.join()
        if errors:
            raise errors[0]

    def load_sid(sid: int):
        s = slots.get_slot(sid)
        assert s is not None
        edim = 256 if "l9" in s.embedder else 768
        pipeline.load_slot(s.slot_index, s.model_path, s.index_path, s.is_onnx, s.sample_rate, s.is_f0, edim)

    def infer_n(n: int, pitch_shift: int, index_ratio: float) -> float:
        p = PipelineRuntimeParams(
            pitch_shift=pitch_shift,
            index_ratio=index_ratio,
            protect_ratio=0.5,
            pitch_estimator="rmvpe",
            noise_gate_db=-90.0,
        )
        times = []
        for idx in range(n):
            blk = speech_sig[idx * bs : (idx + 1) * bs]
            out, t = pipeline.infer(blk, p, bypass_gate=True)
            assert np.isfinite(out).all()
            times.append(t["total_ms"])
        rms = float(np.sqrt(np.mean(out * out)))
        assert rms > 0.01, f"Silent output after thread switch: rms={rms}"
        return float(np.mean(times))

    # Main thread -> Thread B -> Thread C -> Infer Thread D -> Load Thread E -> Infer Thread F
    load_sid(17)
    run_in_thread(lambda: load_sid(16))
    run_in_thread(lambda: load_sid(17))
    avg1 = []
    run_in_thread(lambda: avg1.append(infer_n(15, 11, 0.8)))
    run_in_thread(lambda: load_sid(6))
    avg2 = []
    run_in_thread(lambda: avg2.append(infer_n(10, 0, 0.0)))
    print(f"  Multi-thread switch + replay OK: slot17 avg={avg1[0]:.2f} ms, slot6 avg={avg2[0]:.2f} ms")
    assert avg1[0] < 45.0 and avg2[0] < 45.0


def test_live_wasapi_and_presets_via_api() -> None:
    print("\n[9/9] Testing REAL Windows WASAPI start/stop, hot preset switches & slot switches via FastAPI...")
    app = create_app()
    with TestClient(app) as client:
        # Ensure clean WASAPI Voicemeeter -> CABLE Input config
        r_cfg = client.put(
            "/api/config",
            json={
                "host_api_preference": "Windows WASAPI",
                "input_device_name": "Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)",
                "output_device_name": "CABLE Input (VB-Audio Virtual Cable)",
                "monitor_device_name": "",
            },
        )
        assert r_cfg.status_code == 200, r_cfg.text

        # Start REAL WASAPI audio streams from FastAPI worker thread!
        r_start = client.post("/api/engine/start")
        assert r_start.status_code == 200, f"WASAPI start failed: {r_start.text}"
        time.sleep(0.5)

        st = client.get("/api/state").json()
        assert st["telemetry"]["running"] is True
        assert st["telemetry"]["last_error"] is None, st["telemetry"]["last_error"]

        # Toggle passthrough, mute, flush
        assert client.post("/api/engine/passthrough", json={"enabled": True}).status_code == 200
        time.sleep(0.15)
        assert client.post("/api/engine/passthrough", json={"enabled": False}).status_code == 200
        assert client.post("/api/engine/mute", json={"enabled": True}).status_code == 200
        assert client.post("/api/engine/mute", json={"enabled": False}).status_code == 200
        assert client.post("/api/engine/flush").status_code == 200

        # Hot-switch presets while audio is live!
        r_p1 = client.post("/api/presets/gaming_ultra")
        assert r_p1.status_code == 200 and r_p1.json()["config"]["pitch_estimator"] == "fcpe"
        time.sleep(0.35)
        st1 = client.get("/api/state").json()
        assert st1["telemetry"]["running"] is True and st1["telemetry"]["last_error"] is None

        r_p2 = client.post("/api/presets/gaming_balanced")
        assert r_p2.status_code == 200 and r_p2.json()["config"]["pitch_estimator"] == "rmvpe"
        time.sleep(0.35)

        # Hot-switch slots while audio is live!
        assert client.post("/api/slots/16/select").status_code == 200
        time.sleep(0.25)
        assert client.post("/api/slots/17/select").status_code == 200
        time.sleep(0.25)

        st2 = client.get("/api/state").json()
        assert st2["telemetry"]["running"] is True
        assert st2["telemetry"]["last_error"] is None, st2["telemetry"]["last_error"]

        r_stop = client.post("/api/engine/stop")
        assert r_stop.status_code == 200 and r_stop.json()["running"] is False
        print("  Live WASAPI + Presets + Hot Slot Switch + Stop: ALL OK!")


def test_formant_shift_sweep_no_vram_leak(pipeline: RVCPipeline, slots: SlotManager) -> None:
    print("\n[10/10] Stress testing formant_shift sweep (-2.0..+2.0) for zero VRAM leak & zero CUDA crash...")
    s17 = slots.get_slot(17)
    assert s17 is not None
    pipeline.configure_buffers(0.16, 0.65, 0.04, 0.012)
    pipeline.load_slot(17, s17.model_path, s17.index_path, False, 48000, True, 768)
    block = _make_voiced_signal(48000, 0.16, 220.0)

    torch.cuda.synchronize()
    vram_before = torch.cuda.memory_allocated() / (1024**2)
    for fs in (-2.0, -0.8, -0.2, 0.2, 0.4, 0.6, 1.2, 2.0, 0.0):
        p = PipelineRuntimeParams(
            pitch_shift=11,
            index_ratio=0.75,
            protect_ratio=0.33,
            rms_mix_rate=1.0,
            formant_shift=fs,
            pitch_estimator="rmvpe",
            noise_gate_db=-90.0,
        )
        out, tm = pipeline.infer(block, p, bypass_gate=True)
        assert len(out) == pipeline.block_samples_io
        assert np.isfinite(out).all(), f"Non-finite audio at formant_shift={fs}"
    torch.cuda.synchronize()
    vram_after = torch.cuda.memory_allocated() / (1024**2)
    delta_mb = vram_after - vram_before
    print(f"  Formant sweep OK: VRAM before={vram_before:.1f} MB, after={vram_after:.1f} MB (delta={delta_mb:+.1f} MB)")
    assert delta_mb < 100.0, f"VRAM leak during formant sweep: {delta_mb:.1f} MB"


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0))

    test_hubert_accuracy(device)
    test_pitch_extractors(device)

    slots = SlotManager()
    pipeline = RVCPipeline(gpu_device_id=0, use_fp16=True, use_gpu_index=True)
    test_rvc_multi_variants(pipeline, slots)
    test_gpu_index_accuracy_and_speed(device)
    test_realtime_latency_benchmark(pipeline, slots)
    test_ring_buffer_zero_drift()
    test_http_api()
    test_multithread_slot_switching(pipeline, slots)
    test_formant_shift_sweep_no_vram_leak(pipeline, slots)
    test_live_wasapi_and_presets_via_api()

    print("\nALL 10 VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
