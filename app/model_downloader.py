"""Portable base model resolver and automatic downloader (HuBERT + RMVPE)."""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_ASSETS_MODULES_DIR = PROJECT_ROOT / "assets" / "modules"
MIN_MODEL_BYTES = 50 * 1024 * 1024  # 50 MB sanity floor

HUBERT_CANDIDATES = (
    "contentvec/hubert_base.pt",
    "hubert_base.pt",
)
RMVPE_CANDIDATES = (
    "rmvpe/rmvpe_20231006.pt",
    "rmvpe/rmvpe.pt",
    "rmvpe.pt",
)

DOWNLOAD_MIRRORS: dict[str, tuple[str, tuple[str, ...]]] = {
    "hubert": (
        "contentvec/hubert_base.pt",
        (
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
            "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/hubert_base.pt",
        ),
    ),
    "rmvpe": (
        "rmvpe/rmvpe.pt",
        (
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
            "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/rmvpe.pt",
        ),
    ),
}


def _candidate_roots(extra_modules_dir: Path | None = None) -> list[Path]:
    roots: list[Path] = []
    env_dir = os.environ.get("HYPERVOICE_MODULES_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir))
    roots.append(LOCAL_ASSETS_MODULES_DIR)
    if extra_modules_dir is not None:
        roots.append(Path(extra_modules_dir))
    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[Path] = []
    for r in roots:
        key = str(r).lower()
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def _find_existing(roots: list[Path], rel_candidates: tuple[str, ...]) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        for rel in rel_candidates:
            p = root / rel
            if p.is_file() and p.stat().st_size >= MIN_MODEL_BYTES:
                return p
    return None


def _download_with_fallback(key: str, dest_root: Path) -> Path:
    rel_dest, urls = DOWNLOAD_MIRRORS[key]
    dest = dest_root / rel_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    last_exc: Exception | None = None
    for url in urls:
        try:
            logger.info("Descargando modelo base '%s' desde %s ...", key, url)
            print(f"[HyperVoice] Descargando {key} desde {url} ...", flush=True)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "HyperVoice-RVC/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                last_pct = -10
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 10 or pct == 100:
                            last_pct = pct
                            print(
                                f"  -> {pct}% ({downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB)",
                                flush=True,
                            )
            size = part.stat().st_size
            if size < MIN_MODEL_BYTES:
                raise RuntimeError(f"Descarga incompleta ({size} bytes) para {key}")
            part.replace(dest)
            logger.info("Modelo '%s' listo en %s (%.1f MB)", key, dest, size / (1024**2))
            return dest
        except Exception as exc:
            last_exc = exc
            logger.warning("Fallo descargando %s desde %s: %s", key, url, exc)
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass

    raise RuntimeError(f"No se pudo descargar el modelo base '{key}': {last_exc}")


def resolve_base_model(
    key: str,
    modules_dir: Path | None = None,
    auto_download: bool = True,
) -> Path:
    """Locate HuBERT or RMVPE checkpoint, downloading automatically if absent."""
    candidates = HUBERT_CANDIDATES if key == "hubert" else RMVPE_CANDIDATES
    roots = _candidate_roots(modules_dir)
    found = _find_existing(roots, candidates)
    if found is not None:
        return found
    if not auto_download:
        raise FileNotFoundError(
            f"Modelo base '{key}' no encontrado en {[str(r) for r in roots]}"
        )
    return _download_with_fallback(key, LOCAL_ASSETS_MODULES_DIR)


def ensure_base_models(
    modules_dir: Path | None = None,
    need_rmvpe: bool = True,
    auto_download: bool = True,
) -> tuple[Path, Path | None]:
    """Ensure HuBERT (and optionally RMVPE) checkpoints are available locally."""
    hubert_path = resolve_base_model("hubert", modules_dir=modules_dir, auto_download=auto_download)
    rmvpe_path: Path | None = None
    if need_rmvpe:
        rmvpe_path = resolve_base_model("rmvpe", modules_dir=modules_dir, auto_download=auto_download)
    else:
        # Locate without downloading when running in CPU Lite (FCPE default)
        rmvpe_path = _find_existing(_candidate_roots(modules_dir), RMVPE_CANDIDATES)
    return hubert_path, rmvpe_path


def main() -> None:
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from app.config import LEGACY_MODULES_DIR

    need_rmvpe = "--no-rmvpe" not in sys.argv
    label = "HuBERT + RMVPE" if need_rmvpe else "HuBERT (DirectML/CPU)"
    print(f"[HyperVoice] Verificando modelos base ({label})...", flush=True)
    hubert_path, rmvpe_path = ensure_base_models(
        modules_dir=LEGACY_MODULES_DIR,
        need_rmvpe=need_rmvpe,
        auto_download=True,
    )
    print(f"[OK] HuBERT: {hubert_path}")
    print(f"[OK] RMVPE : {rmvpe_path if rmvpe_path else '(omitido - se usa FCPE)'}")


if __name__ == "__main__":
    main()
