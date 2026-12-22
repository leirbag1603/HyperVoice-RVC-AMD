@echo off
cd /d "%~dp0"
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No se encontro .venv\Scripts\python.exe
    echo Ejecuta primero install.bat para instalar HyperVoice RVC.
    pause
    exit /b 1
)
echo Iniciando HyperVoice RVC Engine...
".venv\Scripts\python.exe" -m app.main %*
pause
