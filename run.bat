@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo       OPTILAB - ML OPTIMIZATION STUDIO
echo ============================================

if not exist "backend\venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    py -m venv backend\venv
    if errorlevel 1 (
        echo Could not create the virtual environment. Check that Python is installed.
        pause
        exit /b 1
    )
)

echo Installing or checking required Python libraries...
backend\venv\Scripts\python.exe -m pip install --upgrade pip
backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)

echo Starting FastAPI backend...
start "OptiLab API" cmd /k "cd /d ""%~dp0"" && backend\venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000"

echo Waiting for the backend to start...
timeout /t 3 /nobreak >nul

echo Opening OptiLab frontend...
start "" "%~dp0frontend\index.html"

echo.
echo API documentation: http://127.0.0.1:8000/docs
echo Keep the backend terminal open while using the application.
pause
