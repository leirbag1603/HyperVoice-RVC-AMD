@echo off
cd /d "%~dp0"
echo Iniciando instalador automatico 1-clic de HyperVoice RVC...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %*
if errorlevel 1 (
    echo.
    echo [ERROR] La instalacion no se pudo completar. Revisa el mensaje anterior.
    pause
    exit /b 1
)
pause
