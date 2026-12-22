param(
    [switch]$NoPrompt,
    [switch]$SkipLaunch
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

$ToolsDir = Join-Path $Root ".tools"
$UvExe = Join-Path $ToolsDir "uv.exe"
$VenvDir = Join-Path $Root ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

$env:UV_PYTHON_INSTALL_DIR = Join-Path $ToolsDir "python"
$env:UV_CACHE_DIR = Join-Path $ToolsDir "cache"
$env:UV_LINK_MODE = "copy"

function Write-Header($text) {
    Write-Host ""
    Write-Host "========================================================" -ForegroundColor Red
    Write-Host "  $text" -ForegroundColor White
    Write-Host "========================================================" -ForegroundColor Red
}

function Ask-YesNo($question, [bool]$defaultYes = $true) {
    if ($NoPrompt) { return $defaultYes }
    $hint = if ($defaultYes) { "[S/n]" } else { "[s/N]" }
    $ans = Read-Host "$question $hint"
    if ([string]::IsNullOrWhiteSpace($ans)) { return $defaultYes }
    return $ans.Trim().ToLower().StartsWith("s") -or $ans.Trim().ToLower().StartsWith("y")
}

function Ensure-Uv {
    if (Test-Path $UvExe) {
        return $UvExe
    }
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }

    Write-Host "  -> Descargando gestor portable uv (no modifica tu Windows)..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
    $uvZip = Join-Path $ToolsDir "uv.zip"
    $uvExtract = Join-Path $ToolsDir "uv_tmp"
    $uvUrl = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"

    Invoke-WebRequest -Uri $uvUrl -OutFile $uvZip -UseBasicParsing
    if (Test-Path $uvExtract) { Remove-Item -Recurse -Force $uvExtract }
    Expand-Archive -Path $uvZip -DestinationPath $uvExtract -Force
    $found = Get-ChildItem -Path $uvExtract -Filter "uv.exe" -Recurse | Select-Object -First 1
    if (-not $found) {
        throw "No se encontro uv.exe dentro del paquete descargado."
    }
    Move-Item -Path $found.FullName -Destination $UvExe -Force
    Remove-Item -Recurse -Force $uvExtract -ErrorAction SilentlyContinue
    Remove-Item -Force $uvZip -ErrorAction SilentlyContinue
    return $UvExe
}

function Test-VbCableInstalled {
    try {
        $wmi = Get-CimInstance Win32_SoundDevice -ErrorAction SilentlyContinue | Where-Object {
            $_.Name -match "VB-Audio Virtual Cable"
        }
        if ($wmi) { return $true }
    } catch {}

    if (Test-Path $VenvPy) {
        try {
            $out = & $VenvPy -c "import sounddevice as sd; print(any('cable input' in d['name'].lower() for d in sd.query_devices()))" 2>$null
            if ($out -and $out.Trim() -eq "True") { return $true }
        } catch {}
    }
    return $false
}

function Get-VbCableDownloadUrl {
    $primary = "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip"
    try {
        $req = [System.Net.HttpWebRequest]::Create($primary)
        $req.Method = "HEAD"
        $req.UserAgent = "HyperVoice-RVC-AMD/1.0"
        $req.Timeout = 10000
        $resp = $req.GetResponse()
        $resp.Close()
        return $primary
    } catch {}

    try {
        $html = (Invoke-WebRequest -Uri "https://vb-audio.com/Cable/" -UseBasicParsing -TimeoutSec 15).Content
        $m = [regex]::Matches($html, "https?://[^\s`"'>]*VBCABLE_Driver_Pack\d+\.zip")
        if ($m.Count -gt 0) {
            $sorted = $m | ForEach-Object { $_.Value } | Sort-Object -Unique -Descending
            return $sorted[0]
        }
    } catch {}
    return $primary
}

function Install-VbCable {
    $tmp = Join-Path $env:TEMP "hypervoice_vbcable"
    $zip = Join-Path $tmp "vbcable.zip"
    $ext = Join-Path $tmp "extracted"

    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    New-Item -ItemType Directory -Force -Path $ext | Out-Null

    $url = Get-VbCableDownloadUrl
    Write-Host "  -> Descargando VB-Audio Virtual Cable oficial desde $url ..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    Expand-Archive -Path $zip -DestinationPath $ext -Force

    $setupExe = Get-ChildItem -Path $ext -Filter "VBCABLE_Setup_x64.exe" -Recurse | Select-Object -First 1
    if (-not $setupExe) {
        $setupExe = Get-ChildItem -Path $ext -Filter "VBCABLE_Setup.exe" -Recurse | Select-Object -First 1
    }
    if (-not $setupExe) {
        Write-Host "[AVISO] No se encontro VBCABLE_Setup_x64.exe. Abre https://vb-audio.com/Cable/ para instalarlo." -ForegroundColor Red
        return
    }

    Write-Host "  -> Abriendo el instalador oficial de VB-Audio como Administrador." -ForegroundColor Green
    Write-Host "     Solo haz clic en 'Install Driver' y espera a que termine." -ForegroundColor Green
    Start-Process -FilePath $setupExe.FullName -Verb RunAs -Wait
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    Write-Host "  -> Si 'CABLE Output' no aparece al instante en Discord, reinicia Windows." -ForegroundColor Yellow
}

function Create-DesktopShortcut {
    $desktop = [Environment]::GetFolderPath("Desktop")
    $lnkPath = Join-Path $desktop "HyperVoice RVC AMD.lnk"
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut($lnkPath)
    $sc.TargetPath = Join-Path $Root "launch.bat"
    $sc.WorkingDirectory = $Root
    $sc.Description = "HyperVoice RVC AMD - Modulador de Voz DirectML + CPU"
    if (Test-Path "C:\Windows\System32\SndVol.exe") {
        $sc.IconLocation = "C:\Windows\System32\SndVol.exe,0"
    }
    $sc.Save()
    return $lnkPath
}

try {
    Write-Header "HyperVoice RVC AMD (RX 570 4GB+ & CPU) - Instalador 1-Clic"

    # [1/6] Portable Python 3.11 via uv
    Write-Host ""
    Write-Host "[1/6] Preparando Python 3.11 portable (no necesitas instalar Python)..." -ForegroundColor White
    $uv = Ensure-Uv
    if (-not (Test-Path $VenvPy)) {
        & $uv venv $VenvDir --python 3.11 --seed
        if ($LASTEXITCODE -ne 0) { throw "No se pudo crear el entorno Python 3.11 portable." }
    } else {
        Write-Host "  -> Entorno .venv existente detectado." -ForegroundColor Green
    }

    # [2/6] Detect GPUs via WMI and install lightweight DirectML hybrid stack
    Write-Host ""
    Write-Host "[2/6] Detectando grafica AMD / DirectX 12..." -ForegroundColor White
    try {
        $gpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name
        foreach ($g in $gpus) {
            if ($g) { Write-Host "  -> Adaptador detectado: $g" -ForegroundColor Cyan }
        }
    } catch {}

    Write-Host "  -> Instalando PyTorch CPU (ligero) + ONNX Runtime DirectML (GPU AMD/DX12)..." -ForegroundColor Green
    & $uv pip install --python $VenvPy torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "Fallo la instalacion de PyTorch CPU." }
    & $uv pip install --python $VenvPy onnxruntime-directml
    if ($LASTEXITCODE -ne 0) { throw "Fallo la instalacion de onnxruntime-directml." }

    # [3/6] Core Dependencies
    Write-Host ""
    Write-Host "[3/6] Instalando dependencias de HyperVoice RVC AMD..." -ForegroundColor White
    & $uv pip install --python $VenvPy -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Fallo la instalacion de requirements.txt." }

    # [4/6] Base AI Model (HuBERT only; FCPE comes bundled & RMVPE is skipped to save bandwidth)
    Write-Host ""
    Write-Host "[4/6] Verificando / descargando modelo base HuBERT..." -ForegroundColor White
    & $VenvPy -m app.model_downloader --no-rmvpe
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[AVISO] No se pudo descargar HuBERT ahora. Se reintentara al abrir launch.bat." -ForegroundColor Yellow
    }

    # [5/6] Automatic VB-Audio Virtual Cable check & official setup
    Write-Host ""
    Write-Host "[5/6] Comprobando VB-Audio Virtual Cable..." -ForegroundColor White
    if (Test-VbCableInstalled) {
        Write-Host "  -> [OK] VB-Audio Virtual Cable ya esta instalado." -ForegroundColor Green
    } else {
        Write-Host "  -> No se detecto VB-Audio Virtual Cable (necesario para enviar tu voz a Discord/juegos)." -ForegroundColor Yellow
        if (Ask-YesNo "  ¿Deseas descargar y abrir el instalador oficial de VB-Audio Virtual Cable ahora?" $true) {
            Install-VbCable
        } else {
            Write-Host "  -> Omitido. Puedes instalarlo luego desde https://vb-audio.com/Cable/" -ForegroundColor Yellow
        }
    }

    # [6/6] Desktop Shortcut
    Write-Host ""
    Write-Host "[6/6] Creando acceso directo en el Escritorio..." -ForegroundColor White
    $lnk = Create-DesktopShortcut
    Write-Host "  -> [OK] Acceso directo creado: $lnk" -ForegroundColor Green

    Write-Header "Instalacion completada con exito!"
    Write-Host "  1. Si te pasaron 'Voces_Favoritas_Amigo.zip', descomprimelo DENTRO de:" -ForegroundColor White
    Write-Host "     $Root" -ForegroundColor Yellow
    Write-Host "  2. Abre el acceso directo 'HyperVoice RVC AMD' en tu Escritorio." -ForegroundColor White
    Write-Host "  3. La primera vez que elijas cada voz (.pth), la convertira a ONNX para" -ForegroundColor Gray
    Write-Host "     tu grafica AMD y la guardara en cache (.dml_cache). Luego cargara al instante!" -ForegroundColor Gray
    Write-Host ""

    if (-not $SkipLaunch -and (Ask-YesNo "¿Quieres abrir HyperVoice RVC AMD ahora mismo?" $true)) {
        Start-Process -FilePath (Join-Path $Root "launch.bat") -WorkingDirectory $Root
    }
} catch {
    Write-Host ""
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
