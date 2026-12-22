"""Voice slot discovery (legacy model_dir + local models/) and parameter persistence."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import (
    LEGACY_MODEL_DIR,
    LOCAL_MODELS_DIR,
    SlotOverride,
    load_slot_overrides,
    save_slot_overrides,
)

logger = logging.getLogger(__name__)


@dataclass
class VoiceSlot:
    """Resolved RVC voice slot metadata."""

    slot_index: int
    name: str
    source: str  # "legacy" | "local"
    directory: Path
    model_path: Path
    index_path: Path | None
    icon_path: Path | None
    is_onnx: bool
    inferencer_type: str
    sample_rate: int
    is_f0: bool
    embedder: str
    pitch_shift: int
    index_ratio: float
    protect_ratio: float
    rms_mix_rate: float = 1.0
    formant_shift: float = 0.0
    favorite: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "name": self.name,
            "source": self.source,
            "model_file": self.model_path.name,
            "has_index": self.index_path is not None and self.index_path.exists(),
            "index_file": self.index_path.name if self.index_path else None,
            "index_size_mb": (
                round(self.index_path.stat().st_size / (1024**2), 1)
                if self.index_path and self.index_path.exists()
                else 0.0
            ),
            "has_icon": self.icon_path is not None and self.icon_path.exists(),
            "is_onnx": self.is_onnx,
            "inferencer_type": self.inferencer_type,
            "sample_rate": self.sample_rate,
            "is_f0": self.is_f0,
            "embedder": self.embedder,
            "pitch_shift": self.pitch_shift,
            "index_ratio": self.index_ratio,
            "protect_ratio": self.protect_ratio,
            "rms_mix_rate": self.rms_mix_rate,
            "formant_shift": self.formant_shift,
            "favorite": self.favorite,
        }


class SlotManager:
    """Loads read-only legacy vcclient slots and local user slots with local overrides."""

    def __init__(
        self,
        legacy_dir: Path = LEGACY_MODEL_DIR,
        local_dir: Path = LOCAL_MODELS_DIR,
    ) -> None:
        self.legacy_dir = Path(legacy_dir)
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.overrides: dict[int, SlotOverride] = load_slot_overrides()
        self.slots: dict[int, VoiceSlot] = {}
        self.reload()

    def reload(self) -> None:
        found: dict[int, VoiceSlot] = {}
        for root, source in ((self.legacy_dir, "legacy"), (self.local_dir, "local")):
            if not root.exists():
                continue
            for params_file in sorted(root.glob("*/params.json")):
                slot = self._parse_slot(params_file, source)
                if slot is not None:
                    found[slot.slot_index] = slot
        self.slots = dict(sorted(found.items(), key=lambda kv: kv[0]))
        logger.info("Discovered %d voice slots.", len(self.slots))

    def _parse_slot(self, params_file: Path, source: str) -> VoiceSlot | None:
        try:
            data = json.loads(params_file.read_text(encoding="utf-8", errors="replace"))
        except Exception as exc:
            logger.warning("Skipping invalid slot params %s: %s", params_file, exc)
            return None

        slot_dir = params_file.parent
        slot_index = int(data.get("slot_index", slot_dir.name))
        model_file = data.get("model_file")
        if not model_file:
            return None
        model_path = slot_dir / model_file
        if not model_path.exists():
            return None

        index_file = data.get("index_file")
        index_path = (slot_dir / index_file) if index_file else None
        if index_path is not None and not index_path.exists():
            index_path = None

        icon_file = data.get("icon_file")
        icon_path = (slot_dir / icon_file) if icon_file else None
        if icon_path is not None and not icon_path.exists():
            icon_path = None

        is_onnx = bool(data.get("is_onnx", False)) or model_path.suffix.lower() == ".onnx"
        ov = self.overrides.get(slot_index)

        return VoiceSlot(
            slot_index=slot_index,
            name=str(data.get("name", model_path.stem)),
            source=source,
            directory=slot_dir,
            model_path=model_path,
            index_path=index_path,
            icon_path=icon_path,
            is_onnx=is_onnx,
            inferencer_type=str(data.get("inferencer_type", "pyTorchRVCv2")),
            sample_rate=int(data.get("sample_rate", 40000)),
            is_f0=bool(data.get("is_f0", True)),
            embedder=str(data.get("embedder", "hubert_base_l12")),
            pitch_shift=ov.pitch_shift if ov and ov.pitch_shift is not None else int(data.get("pitch_shift", 0)),
            index_ratio=ov.index_ratio if ov and ov.index_ratio is not None else float(data.get("index_ratio", 0.0)),
            protect_ratio=ov.protect_ratio if ov and ov.protect_ratio is not None else float(data.get("protect_ratio", 0.33)),
            rms_mix_rate=ov.rms_mix_rate if ov and ov.rms_mix_rate is not None else float(data.get("rms_mix_rate", 1.0)),
            formant_shift=ov.formant_shift if ov and ov.formant_shift is not None else float(data.get("formant_shift", 0.0)),
            favorite=bool(ov.favorite) if ov and ov.favorite is not None else bool(data.get("favorite", False)),
        )

    def list_slots(self) -> list[dict[str, Any]]:
        return [slot.to_dict() for slot in self.slots.values()]

    def get_slot(self, slot_index: int) -> VoiceSlot | None:
        return self.slots.get(int(slot_index))

    def update_slot_params(self, slot_index: int, updates: dict[str, Any]) -> VoiceSlot:
        slot = self.slots.get(int(slot_index))
        if slot is None:
            raise KeyError(f"Slot {slot_index} no encontrado")

        ov = self.overrides.get(slot_index, SlotOverride())
        if "pitch_shift" in updates and updates["pitch_shift"] is not None:
            val = int(max(-24, min(24, int(updates["pitch_shift"]))))
            slot.pitch_shift = val
            ov.pitch_shift = val
        if "index_ratio" in updates and updates["index_ratio"] is not None:
            val_f = float(max(0.0, min(1.0, float(updates["index_ratio"]))))
            slot.index_ratio = val_f
            ov.index_ratio = val_f
        if "protect_ratio" in updates and updates["protect_ratio"] is not None:
            val_f = float(max(0.0, min(0.5, float(updates["protect_ratio"]))))
            slot.protect_ratio = val_f
            ov.protect_ratio = val_f
        if "rms_mix_rate" in updates and updates["rms_mix_rate"] is not None:
            val_f = float(max(0.0, min(1.0, float(updates["rms_mix_rate"]))))
            slot.rms_mix_rate = val_f
            ov.rms_mix_rate = val_f
        if "formant_shift" in updates and updates["formant_shift"] is not None:
            val_f = float(max(-6.0, min(6.0, float(updates["formant_shift"]))))
            slot.formant_shift = val_f
            ov.formant_shift = val_f
        if "favorite" in updates and updates["favorite"] is not None:
            val_b = bool(updates["favorite"])
            slot.favorite = val_b
            ov.favorite = val_b

        self.overrides[slot_index] = ov
        save_slot_overrides(self.overrides)
        return slot

    def toggle_favorite(self, slot_index: int, favorite: bool | None = None) -> VoiceSlot:
        slot = self.slots.get(int(slot_index))
        if slot is None:
            raise KeyError(f"Slot {slot_index} no encontrado")
        target = (not slot.favorite) if favorite is None else bool(favorite)
        return self.update_slot_params(slot_index, {"favorite": target})

    def create_local_slot(
        self,
        name: str,
        model_filename: str,
        model_bytes: bytes,
        index_filename: str | None = None,
        index_bytes: bytes | None = None,
        icon_filename: str | None = None,
        icon_bytes: bytes | None = None,
        pitch_shift: int = 0,
        index_ratio: float = 0.5,
    ) -> VoiceSlot:
        """Save a new user-uploaded RVC model into local models/ directory."""
        next_idx = max([99, *self.slots.keys()]) + 1
        slot_dir = self.local_dir / str(next_idx)
        slot_dir.mkdir(parents=True, exist_ok=True)

        model_path = slot_dir / Path(model_filename).name
        model_path.write_bytes(model_bytes)

        saved_index: str | None = None
        if index_filename and index_bytes:
            idx_path = slot_dir / Path(index_filename).name
            idx_path.write_bytes(index_bytes)
            saved_index = idx_path.name

        saved_icon: str | None = None
        if icon_filename and icon_bytes:
            ic_path = slot_dir / Path(icon_filename).name
            ic_path.write_bytes(icon_bytes)
            saved_icon = ic_path.name

        is_onnx = model_path.suffix.lower() == ".onnx"
        sample_rate = 48000
        embedder = "hubert_base_l12"
        infer_type = "onnxRVC" if is_onnx else "pyTorchRVCv2"

        if not is_onnx:
            try:
                import torch

                ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
                cfg = ckpt.get("config", [])
                if len(cfg) >= 18:
                    sample_rate = int(cfg[17])
                dim = int(ckpt["weight"]["enc_p.emb_phone.weight"].shape[1])
                if dim == 256:
                    embedder = "hubert_base_l9fp"
                    infer_type = "pyTorchRVC"
            except Exception as exc:
                logger.warning("Could not inspect uploaded model %s: %s", model_path.name, exc)

        params = {
            "slot_index": next_idx,
            "voice_changer_type": "RVC",
            "name": name.strip() or model_path.stem,
            "model_file": model_path.name,
            "index_file": saved_index,
            "icon_file": saved_icon,
            "is_onnx": is_onnx,
            "inferencer_type": infer_type,
            "sample_rate": sample_rate,
            "is_f0": True,
            "embedder": embedder,
            "pitch_shift": int(pitch_shift),
            "index_ratio": float(index_ratio),
            "protect_ratio": 0.33,
        }
        (slot_dir / "params.json").write_text(
            json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.reload()
        slot = self.get_slot(next_idx)
        assert slot is not None
        return slot

    def delete_local_slot(self, slot_index: int) -> None:
        slot = self.get_slot(slot_index)
        if slot is None or slot.source != "local":
            raise ValueError("Solo se pueden eliminar modelos locales importados.")
        shutil.rmtree(slot.directory, ignore_errors=True)
        self.overrides.pop(slot_index, None)
        save_slot_overrides(self.overrides)
        self.reload()
