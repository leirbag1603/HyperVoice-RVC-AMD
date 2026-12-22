"""FastAPI REST & WebSocket API for HyperVoice RVC."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.audio.audio_engine import list_audio_devices
from app.config import PRESETS
from app.manager.engine_controller import EngineController

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SlotParamsUpdate(BaseModel):
    pitch_shift: int | None = None
    index_ratio: float | None = None
    protect_ratio: float | None = None
    rms_mix_rate: float | None = None
    formant_shift: float | None = None
    favorite: bool | None = None


class FavoriteBody(BaseModel):
    favorite: bool | None = None


class ToggleBody(BaseModel):
    enabled: bool


def create_app(controller: EngineController | None = None) -> FastAPI:
    """Create FastAPI app wired to an EngineController."""
    owns_controller = controller is None
    state: dict[str, EngineController] = {}
    if controller is not None:
        state["ctrl"] = controller

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if owns_controller and "ctrl" not in state:
            state["ctrl"] = EngineController()
        try:
            yield
        finally:
            if owns_controller and "ctrl" in state:
                state["ctrl"].shutdown()

    app = FastAPI(title="HyperVoice RVC — AMD DirectML + CPU Edition", lifespan=lifespan)

    def ctrl() -> EngineController:
        return state["ctrl"]

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        c = ctrl()
        slot = c.get_active_slot()
        return {
            "config": c.config.model_dump(),
            "active_slot": slot.to_dict() if slot else None,
            "presets": PRESETS,
            "hardware": c.pipeline.hw_profile.to_dict(),
            "telemetry": c.get_telemetry(),
        }

    @app.get("/api/devices")
    async def get_devices() -> dict[str, Any]:
        return list_audio_devices()

    @app.get("/api/slots")
    async def get_slots() -> dict[str, Any]:
        c = ctrl()
        return {
            "active_slot_index": c.config.current_slot_index,
            "slots": c.slots.list_slots(),
        }

    @app.get("/api/slots/{slot_index}/icon")
    async def get_slot_icon(slot_index: int) -> FileResponse:
        slot = ctrl().slots.get_slot(slot_index)
        if slot is None or slot.icon_path is None or not slot.icon_path.exists():
            raise HTTPException(status_code=404, detail="Icono no encontrado")
        return FileResponse(slot.icon_path)

    @app.post("/api/slots/{slot_index}/select")
    async def select_slot(slot_index: int) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(ctrl().select_slot, slot_index)
            slot = ctrl().slots.get_slot(slot_index)
            return {"status": "ok", "load": res, "slot": slot.to_dict() if slot else None}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.put("/api/slots/{slot_index}/params")
    async def update_slot_params(slot_index: int, body: SlotParamsUpdate) -> dict[str, Any]:
        try:
            slot = ctrl().slots.update_slot_params(slot_index, body.model_dump(exclude_none=True))
            return {"status": "ok", "slot": slot.to_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/slots/{slot_index}/favorite")
    async def toggle_slot_favorite(slot_index: int, body: FavoriteBody | None = None) -> dict[str, Any]:
        try:
            target = body.favorite if body is not None else None
            slot = ctrl().slots.toggle_favorite(slot_index, target)
            return {"status": "ok", "slot": slot.to_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/slots/upload")
    async def upload_slot(
        name: str = Form(...),
        pitch_shift: int = Form(0),
        index_ratio: float = Form(0.5),
        model_file: UploadFile = File(...),
        index_file: UploadFile | None = File(None),
        icon_file: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        model_bytes = await model_file.read()
        index_bytes = await index_file.read() if index_file is not None else None
        icon_bytes = await icon_file.read() if icon_file is not None else None
        slot = await asyncio.to_thread(
            ctrl().slots.create_local_slot,
            name=name,
            model_filename=model_file.filename or "model.pth",
            model_bytes=model_bytes,
            index_filename=index_file.filename if index_file else None,
            index_bytes=index_bytes,
            icon_filename=icon_file.filename if icon_file else None,
            icon_bytes=icon_bytes,
            pitch_shift=pitch_shift,
            index_ratio=index_ratio,
        )
        return {"status": "ok", "slot": slot.to_dict()}

    @app.delete("/api/slots/{slot_index}")
    async def delete_slot(slot_index: int) -> dict[str, Any]:
        try:
            ctrl().slots.delete_local_slot(slot_index)
            return {"status": "ok"}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/engine/start")
    async def engine_start() -> JSONResponse:
        try:
            await asyncio.to_thread(ctrl().start_audio)
            return JSONResponse({"status": "ok", "running": True})
        except Exception as exc:
            return JSONResponse({"status": "error", "detail": str(exc)}, status_code=400)

    @app.post("/api/engine/stop")
    async def engine_stop() -> dict[str, Any]:
        await asyncio.to_thread(ctrl().stop_audio)
        return {"status": "ok", "running": False}

    @app.post("/api/engine/flush")
    async def engine_flush() -> dict[str, Any]:
        res = await asyncio.to_thread(ctrl().flush_buffers)
        return {"status": "ok", **res}

    @app.post("/api/engine/passthrough")
    async def engine_passthrough(body: ToggleBody) -> dict[str, Any]:
        val = ctrl().set_passthrough(body.enabled)
        return {"status": "ok", "passthrough": val}

    @app.post("/api/engine/mute")
    async def engine_mute(body: ToggleBody) -> dict[str, Any]:
        val = ctrl().set_mute(body.enabled)
        return {"status": "ok", "muted": val}

    @app.put("/api/config")
    async def update_config(updates: dict[str, Any]) -> dict[str, Any]:
        try:
            cfg = await asyncio.to_thread(ctrl().update_config, updates)
            return {
                "status": "ok",
                "config": cfg.model_dump(),
                "hardware": ctrl().pipeline.hw_profile.to_dict(),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/presets/{preset_name}")
    async def apply_preset(preset_name: str) -> dict[str, Any]:
        try:
            cfg = await asyncio.to_thread(ctrl().apply_preset, preset_name)
            return {
                "status": "ok",
                "config": cfg.model_dump(),
                "hardware": ctrl().pipeline.hw_profile.to_dict(),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(ctrl().get_telemetry())
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app
