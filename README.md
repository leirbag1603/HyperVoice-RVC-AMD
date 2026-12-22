# HyperVoice RVC — AMD DirectML Edition (RX 570 4GB+ & CPU)

Modulador de voz RVC en tiempo real optimizado para **gráficas AMD Radeon (prioridad RX 570 4 GB+ / Polaris / RDNA)** en modo **híbrido GPU + CPU** mediante **ONNX Runtime DirectML**.

Sin CUDA, sin ROCm, sin `torch-directml` inestable y sin instalar Python manualmente.

## Cómo funciona el modo híbrido
- **En tu gráfica AMD (DirectML FP32 seguro para Polaris):**
  - `HuBERT / ContentVec` (atención exportada explícitamente a opset 17 para evitar fallbacks al CPU).
  - `Encoder + Flow` y **solo la cola** del decodificador `HiFi-GAN` (menos VRAM y ~3× más rápido).
- **En tu CPU:**
  - `FCPE` (extractor de tono ultraligero en tiempo real).
  - `SineGen` (fase armónica FP32 exacta sin bugs de DirectML).
  - `FAISS .index` (0 MB de VRAM ocupados para que tu juego conserve los 4 GB).
  - `SOLA` + `Noise Gate` + `Auto-Drop` (cero deriva de latencia mientras juegas).

Los archivos `.pth` que importes se **convierten y cachean automáticamente** a ONNX en `.dml_cache/` la primera vez que seleccionas cada voz (~10–25 s una sola vez); después cargan casi al instante.

---

## Instalación en 3 pasos (Windows 10/11)

1. Descarga el `.zip` de la sección **Releases** (o clona este repositorio privado) y descomprímelo donde quieras (ej. `C:\HyperVoice-RVC-AMD`).
2. Haz doble clic en **`install.bat`**.
   - Prepara un Python 3.11 portable dentro de la carpeta `.tools/` (no toca tu Windows).
   - Instala la pila ligera (`torch` CPU + `onnxruntime-directml`, mucho más liviana que CUDA).
   - Descarga el modelo base `HuBERT`.
   - Te ofrece instalar el **VB-Audio Virtual Cable** oficial si aún no lo tienes.
   - Crea el acceso directo **`HyperVoice RVC AMD`** en tu Escritorio.
3. *(Opcional)* Si te compartieron **`Voces_Favoritas_Amigo.zip`**, descomprímelo **dentro de la carpeta principal** del programa (donde está `launch.bat`), dejando `models\` y `slot_overrides.json` en la raíz.

---

## Configurar audio en Discord / Juegos

- **En HyperVoice RVC AMD:**
  - Micrófono (Entrada): tu micrófono real
  - Cable Virtual / Salida: **`CABLE Input (VB-Audio Virtual Cable)`**
  - Monitor (opcional): tus auriculares si quieres escucharte
- **En Discord / tu juego:**
  - Dispositivo de entrada (Micrófono): **`CABLE Output (VB-Audio Virtual Cable)`**

## Perfiles incluidos
- **AMD RX 570 / 4GB Gaming (Recomendado):** bloque `200 ms`, contexto `450 ms`, `FCPE`.
- **AMD Ultra-Bajo Delay:** bloque `150 ms`, contexto `350 ms`, `FCPE` (si tu CPU es rápido).
- **AMD Alta Calidad:** bloque `250 ms`, contexto `750 ms`, `FCPE`.
- **Solo CPU (Modo Ligero):** respaldo por si no quieres usar la gráfica.

> **Tip RX 570 4 GB:** si notas tirones en juegos muy pesados en VRAM, activa la casilla **"Ahorro CPU (omitir .index)"** o cambia al perfil **Solo CPU**.

---

## Atajos globales
- `Ctrl+Alt+V` — Voz original (Bypass)
- `Ctrl+Alt+M` — Silenciar (Mute)
- `Ctrl+Alt+R` — Limpiar buffer al instante
- `Ctrl+Alt+1..4` — Cambio rápido de voces

---

## Créditos
Inspirado en el proyecto original **w-okada/voice-changer** (`huggingface.co/wok000/vcclient000`), así como **RVC-Project**, **ContentVec/HuBERT**, **FCPE** y **Applio**.
