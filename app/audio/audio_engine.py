"""Native WASAPI/PortAudio sounddevice engine with dedicated COM thread and bounded ring buffers."""

from __future__ import annotations

import concurrent.futures
import ctypes
import logging
import math
import queue
import sys
import threading
from typing import Any, Callable, TypeVar

import numpy as np
import sounddevice as sd

from app.audio.ring_buffer import BoundedAudioRingBuffer

logger = logging.getLogger(__name__)

T = TypeVar("T")
COINIT_MULTITHREADED = 0x0


class _ComAudioExecutor:
    """Single dedicated COM-initialized thread for all PortAudio/WASAPI stream operations."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Callable[[], Any], concurrent.futures.Future[Any]] | None] = queue.Queue()
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._loop,
            name="HyperVoice-AudioCOM",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=3.0)

    def _loop(self) -> None:
        self._thread_id = threading.get_ident()
        co_inited = False
        if sys.platform == "win32":
            try:
                hr = ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED)
                # S_OK (0) or S_FALSE (1) means we must pair with CoUninitialize on exit
                co_inited = hr in (0, 1)
            except Exception as exc:
                logger.warning("CoInitializeEx on AudioCOM thread failed: %s", exc)
        self._ready.set()

        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                fn, fut = item
                try:
                    fut.set_result(fn())
                except BaseException as exc:
                    fut.set_exception(exc)
        finally:
            if co_inited and sys.platform == "win32":
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass

    def run(self, fn: Callable[[], T]) -> T:
        if threading.get_ident() == self._thread_id:
            return fn()
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()
        self._q.put((fn, fut))
        return fut.result()


_audio_com = _ComAudioExecutor()


def _list_audio_devices_impl() -> dict[str, Any]:
    apis = sd.query_hostapis()
    devs = sd.query_devices()

    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    for d in devs:
        api_name = apis[d["hostapi"]]["name"]
        entry = {
            "index": int(d["index"]),
            "name": str(d["name"]),
            "host_api": str(api_name),
            "max_input_channels": int(d["max_input_channels"]),
            "max_output_channels": int(d["max_output_channels"]),
            "default_samplerate": int(d["default_samplerate"]),
        }
        if entry["max_input_channels"] > 0:
            inputs.append(entry)
        if entry["max_output_channels"] > 0:
            outputs.append(entry)

    return {
        "host_apis": [str(a["name"]) for a in apis],
        "inputs": inputs,
        "outputs": outputs,
    }


def list_audio_devices() -> dict[str, Any]:
    """Enumerate all PortAudio input/output devices safely on the COM audio thread."""
    return _audio_com.run(_list_audio_devices_impl)


def _resolve_device_index_impl(
    name: str,
    kind: str,
    host_api_preference: str = "Windows WASAPI",
) -> int | None:
    apis = sd.query_hostapis()
    devs = sd.query_devices()
    ch_key = "max_input_channels" if kind == "input" else "max_output_channels"
    candidates = [d for d in devs if d[ch_key] > 0]
    pref_cands = [d for d in candidates if apis[d["hostapi"]]["name"] == host_api_preference]

    if not name:
        # Fresh install fallback: use system default input/output device, or first available
        try:
            def_pair = sd.default.device
            def_idx = int(def_pair[0] if kind == "input" else def_pair[1])
            if def_idx >= 0 and def_idx < len(devs) and devs[def_idx][ch_key] > 0:
                return def_idx
        except Exception:
            pass
        if pref_cands:
            return int(pref_cands[0]["index"])
        return int(candidates[0]["index"]) if candidates else None

    name_low = name.strip().lower()
    prefix_low = name_low[:24]

    for pool in (pref_cands, candidates):
        exact = [d for d in pool if d["name"].strip().lower() == name_low]
        if exact:
            return int(exact[0]["index"])
        partial = [
            d
            for d in pool
            if name_low in d["name"].strip().lower()
            or d["name"].strip().lower() in name_low
            or (len(prefix_low) >= 8 and d["name"].strip().lower().startswith(prefix_low))
        ]
        if partial:
            return int(partial[0]["index"])

    return None


def resolve_device_index(
    name: str,
    kind: str,
    host_api_preference: str = "Windows WASAPI",
) -> int | None:
    """Find best matching sounddevice index by name and preferred host API."""
    return _audio_com.run(lambda: _resolve_device_index_impl(name, kind, host_api_preference))


def _rms_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    return max(-90.0, min(0.0, 20.0 * math.log10(max(rms, 1e-6))))


class NativeAudioEngine:
    """Low-latency independent input/output/monitor PortAudio streams."""

    def __init__(self, sample_rate: int = 48000, buffer_seconds: float = 4.0) -> None:
        self.sample_rate = int(sample_rate)
        cap = int(self.sample_rate * buffer_seconds)
        self.input_ring = BoundedAudioRingBuffer(cap)
        self.output_ring = BoundedAudioRingBuffer(cap)
        self.monitor_ring = BoundedAudioRingBuffer(cap)

        self.input_ready_event = threading.Event()
        self._lock = threading.RLock()

        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None
        self._mon_stream: sd.OutputStream | None = None

        self.running = False
        self.passthrough = False
        self.muted = False

        self.max_input_fill = int(self.sample_rate * 0.25)
        self.max_output_fill = int(self.sample_rate * 0.40)
        self.monitor_gain = 1.0
        self.input_gain = 1.0

        self.input_db = -90.0
        self.output_db = -90.0
        self.last_error: str | None = None

    def set_limits(self, block_samples: int, max_queue_blocks: float, max_output_blocks: float) -> None:
        self.max_input_fill = max(
            int(round(block_samples * 1.25)),
            int(round(block_samples * max_queue_blocks)) + 960,
        )
        self.max_output_fill = max(
            int(round(block_samples * 2.2)),
            int(round(block_samples * max_output_blocks)),
        )

    def flush_buffers(self) -> None:
        self.input_ring.clear()
        self.output_ring.clear()
        self.monitor_ring.clear()

    def _open_input_stream(self, dev_idx: int, host_api: str, blocksize: int) -> sd.InputStream:
        dev_info = sd.query_devices(dev_idx)
        max_ch = int(dev_info["max_input_channels"])
        in_ch = min(2, max_ch)
        extra = sd.WasapiSettings(exclusive=False) if host_api == "Windows WASAPI" else None

        def callback(indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
            if indata.ndim == 2 and indata.shape[1] >= 2:
                # Average stereo pair (handles mono-on-L, mono-on-R, and stereo without diluting 8ch zeros)
                mono = np.mean(indata[:, :2], axis=1, dtype=np.float32)
            else:
                mono = indata.reshape(-1).astype(np.float32, copy=True)

            if self.muted:
                mono.fill(0.0)
            elif abs(self.input_gain - 1.0) > 1e-4:
                mono *= self.input_gain

            self.input_db = _rms_db(mono)

            if self.passthrough:
                self.output_ring.write(mono, max_fill=self.max_output_fill, trim_to=max(frames * 2, 960))
                self.output_db = self.input_db
                if self._mon_stream is not None:
                    self.monitor_ring.write(
                        mono * self.monitor_gain,
                        max_fill=self.max_output_fill,
                        trim_to=max(frames * 2, 960),
                    )
            else:
                self.input_ring.write(
                    mono,
                    max_fill=self.max_input_fill,
                    trim_to=self.max_input_fill,
                )
                self.input_ready_event.set()

        attempts = [
            (in_ch, blocksize, "low"),
            (in_ch, 0, "low"),
            (max_ch, 0, "low"),
        ]
        last_exc: Exception | None = None
        for ch, blk, lat in attempts:
            try:
                return sd.InputStream(
                    samplerate=self.sample_rate,
                    blocksize=blk,
                    device=dev_idx,
                    channels=ch,
                    dtype="float32",
                    latency=lat,
                    extra_settings=extra,
                    callback=callback,
                )
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def _open_output_stream(
        self,
        dev_idx: int,
        host_api: str,
        blocksize: int,
        ring: BoundedAudioRingBuffer,
        is_monitor: bool = False,
    ) -> sd.OutputStream:
        dev_info = sd.query_devices(dev_idx)
        max_ch = int(dev_info["max_output_channels"])
        out_ch = min(2, max_ch)
        extra = sd.WasapiSettings(exclusive=False) if host_api == "Windows WASAPI" else None

        def callback(outdata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
            if self.muted:
                outdata.fill(0.0)
                if not is_monitor:
                    self.output_db = -90.0
                return

            mono = ring.read(frames, fade_on_underrun=True)
            if not is_monitor:
                self.output_db = _rms_db(mono)

            if outdata.shape[1] == 1:
                outdata[:, 0] = mono
            elif outdata.shape[1] >= 2:
                outdata[:, 0] = mono
                outdata[:, 1] = mono
                if outdata.shape[1] > 2:
                    outdata[:, 2:].fill(0.0)

        attempts = [
            (out_ch, blocksize, "low"),
            (out_ch, 0, "low"),
            (max_ch, 0, "low"),
        ]
        last_exc: Exception | None = None
        for ch, blk, lat in attempts:
            try:
                return sd.OutputStream(
                    samplerate=self.sample_rate,
                    blocksize=blk,
                    device=dev_idx,
                    channels=ch,
                    dtype="float32",
                    latency=lat,
                    extra_settings=extra,
                    callback=callback,
                )
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def start(
        self,
        input_device_name: str,
        output_device_name: str,
        monitor_device_name: str = "",
        host_api_preference: str = "Windows WASAPI",
        callback_frames: int = 480,
    ) -> None:
        """Start audio streams on the COM-initialized audio control thread."""
        _audio_com.run(
            lambda: self._start_on_com(
                input_device_name,
                output_device_name,
                monitor_device_name,
                host_api_preference,
                callback_frames,
            )
        )

    def _start_on_com(
        self,
        input_device_name: str,
        output_device_name: str,
        monitor_device_name: str,
        host_api_preference: str,
        callback_frames: int,
    ) -> None:
        with self._lock:
            self._stop_on_com()
            self.flush_buffers()
            self.input_ring.reset_stats()
            self.output_ring.reset_stats()
            self.monitor_ring.reset_stats()
            self.last_error = None

            in_idx = _resolve_device_index_impl(input_device_name, "input", host_api_preference)
            out_idx = _resolve_device_index_impl(output_device_name, "output", host_api_preference)
            if in_idx is None:
                raise RuntimeError(f"Dispositivo de entrada no encontrado: {input_device_name}")
            if out_idx is None:
                raise RuntimeError(f"Dispositivo de salida no encontrado: {output_device_name}")

            apis = sd.query_hostapis()
            in_api = apis[sd.query_devices(in_idx)["hostapi"]]["name"]
            out_api = apis[sd.query_devices(out_idx)["hostapi"]]["name"]

            try:
                self._in_stream = self._open_input_stream(in_idx, in_api, callback_frames)
                self._out_stream = self._open_output_stream(
                    out_idx, out_api, callback_frames, self.output_ring, is_monitor=False
                )
                if monitor_device_name:
                    mon_idx = _resolve_device_index_impl(monitor_device_name, "output", host_api_preference)
                    if mon_idx is not None and mon_idx != out_idx:
                        mon_api = apis[sd.query_devices(mon_idx)["hostapi"]]["name"]
                        self._mon_stream = self._open_output_stream(
                            mon_idx, mon_api, callback_frames, self.monitor_ring, is_monitor=True
                        )

                self._out_stream.start()
                if self._mon_stream is not None:
                    self._mon_stream.start()
                self._in_stream.start()
                self.running = True
                logger.info(
                    "AudioEngine started @ %d Hz | IN=[%d:%s] (%s) | OUT=[%d:%s] (%s)",
                    self.sample_rate,
                    in_idx,
                    sd.query_devices(in_idx)["name"],
                    in_api,
                    out_idx,
                    sd.query_devices(out_idx)["name"],
                    out_api,
                )
            except Exception as exc:
                self.last_error = str(exc)
                self._stop_on_com()
                raise

    def stop(self) -> None:
        _audio_com.run(self._stop_on_com)

    def _stop_on_com(self) -> None:
        with self._lock:
            self.running = False
            for stream in (self._in_stream, self._out_stream, self._mon_stream):
                if stream is not None:
                    try:
                        stream.stop()
                        stream.close()
                    except Exception:
                        pass
            self._in_stream = None
            self._out_stream = None
            self._mon_stream = None
            self.input_db = -90.0
            self.output_db = -90.0
            self.input_ready_event.set()
