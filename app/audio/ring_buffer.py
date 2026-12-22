"""Pre-allocated thread-safe ring buffer with hard latency ceiling and auto-drop."""

from __future__ import annotations

import threading

import numpy as np


class BoundedAudioRingBuffer:
    """Circular float32 mono audio buffer that prevents unbounded queue growth."""

    def __init__(self, capacity_samples: int) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self._capacity = int(capacity_samples)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._size = 0
        self._lock = threading.Lock()
        self.overrun_drops = 0
        self.underruns = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def available(self) -> int:
        with self._lock:
            return self._size

    def clear(self) -> None:
        with self._lock:
            self._read_pos = 0
            self._write_pos = 0
            self._size = 0

    def reset_stats(self) -> None:
        with self._lock:
            self.overrun_drops = 0
            self.underruns = 0

    def write(self, data: np.ndarray, max_fill: int | None = None, trim_to: int | None = None) -> int:
        """Append mono float32 samples; if max_fill is exceeded, drop oldest stale audio."""
        samples = np.asarray(data, dtype=np.float32).reshape(-1)
        n = samples.shape[0]
        if n == 0:
            return 0

        with self._lock:
            if n >= self._capacity:
                samples = samples[-self._capacity :]
                n = self._capacity
                self._read_pos = 0
                self._write_pos = 0
                self.overrun_drops += self._size
                self._size = 0

            # Make room if physical capacity would be exceeded
            overflow = (self._size + n) - self._capacity
            if overflow > 0:
                self._read_pos = (self._read_pos + overflow) % self._capacity
                self._size -= overflow
                self.overrun_drops += overflow

            first = min(n, self._capacity - self._write_pos)
            self._buf[self._write_pos : self._write_pos + first] = samples[:first]
            rem = n - first
            if rem > 0:
                self._buf[0:rem] = samples[first:]
            self._write_pos = (self._write_pos + n) % self._capacity
            self._size += n

            # Hard latency ceiling: discard oldest samples when queue exceeds max_fill
            if max_fill is not None and self._size > max_fill:
                target = max_fill if trim_to is None else min(max_fill, max(0, trim_to))
                drop = self._size - target
                if drop > 0:
                    self._read_pos = (self._read_pos + drop) % self._capacity
                    self._size -= drop
                    self.overrun_drops += drop
                    # Apply a brief 1.3ms fade-in ramp at the new read boundary to prevent trim clicks
                    ramp_len = min(64, self._size)
                    if ramp_len > 4:
                        ramp = np.linspace(0.0, 1.0, ramp_len, dtype=np.float32)
                        first_r = min(ramp_len, self._capacity - self._read_pos)
                        self._buf[self._read_pos : self._read_pos + first_r] *= ramp[:first_r]
                        rem_r = ramp_len - first_r
                        if rem_r > 0:
                            self._buf[0:rem_r] *= ramp[first_r:]
            return n

    def read(self, n_samples: int, fade_on_underrun: bool = True) -> np.ndarray:
        """Read n_samples; on underrun zero-pads remainder with a short fade-out."""
        out = np.zeros(n_samples, dtype=np.float32)
        if n_samples <= 0:
            return out

        with self._lock:
            take = min(n_samples, self._size)
            if take > 0:
                first = min(take, self._capacity - self._read_pos)
                out[:first] = self._buf[self._read_pos : self._read_pos + first]
                rem = take - first
                if rem > 0:
                    out[first:take] = self._buf[0:rem]
                self._read_pos = (self._read_pos + take) % self._capacity
                self._size -= take

            if take < n_samples:
                self.underruns += 1
                if fade_on_underrun and take > 8:
                    fade_len = min(take, 128)
                    out[take - fade_len : take] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        return out

    def fast_forward_to_latest(self, keep_samples: int) -> int:
        """Discard stale queued audio, keeping only the newest keep_samples."""
        with self._lock:
            if self._size <= keep_samples:
                return 0
            drop = self._size - max(0, keep_samples)
            self._read_pos = (self._read_pos + drop) % self._capacity
            self._size -= drop
            self.overrun_drops += drop
            return drop
