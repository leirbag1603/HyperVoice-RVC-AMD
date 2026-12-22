"""Global Windows hotkeys listener using pynput (fails soft if hooks are blocked)."""

from __future__ import annotations

import logging
from typing import Callable

from app.config import HotkeysConfig

logger = logging.getLogger(__name__)


class HotkeysManager:
    """Registers non-blocking global hotkeys for in-game control."""

    def __init__(self) -> None:
        self._listener = None

    def start(
        self,
        cfg: HotkeysConfig,
        on_passthrough: Callable[[], None],
        on_mute: Callable[[], None],
        on_flush: Callable[[], None],
        on_quick_slot: Callable[[int], None],
    ) -> None:
        self.stop()
        try:
            from pynput import keyboard

            mapping: dict[str, Callable[[], None]] = {}
            if cfg.toggle_passthrough:
                mapping[cfg.toggle_passthrough] = on_passthrough
            if cfg.toggle_mute:
                mapping[cfg.toggle_mute] = on_mute
            if cfg.flush_buffers:
                mapping[cfg.flush_buffers] = on_flush

            quick_keys = [cfg.quick_slot_1, cfg.quick_slot_2, cfg.quick_slot_3, cfg.quick_slot_4]
            for idx, hk in enumerate(quick_keys):
                if hk and idx < len(cfg.quick_slots):
                    slot_id = int(cfg.quick_slots[idx])
                    mapping[hk] = lambda sid=slot_id: on_quick_slot(sid)

            if not mapping:
                return

            self._listener = keyboard.GlobalHotKeys(mapping)
            self._listener.daemon = True
            self._listener.start()
            logger.info("Global hotkeys registered: %s", list(mapping.keys()))
        except Exception as exc:
            logger.warning("Global hotkeys unavailable (%s).", exc)
            self._listener = None

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
