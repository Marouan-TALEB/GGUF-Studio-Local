@echo off
cd /d "%~dp0"
echo Starting GGUF Studio...
python run.py %*
if errorlevel 1 (
    echo.
    echo GGUF Studio exited with an error.
    pause
)
