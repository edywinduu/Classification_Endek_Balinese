@echo off
TITLE Development Servers Runner
color 0A

echo ========================================================
echo   Menjalankan AI Engine (FastAPI) & Web Platform (Laravel)
echo ========================================================

:: 1. Menjalankan FastAPI (Python) di port 8001 dalam jendela baru
echo [1/2] Menghidupkan FastAPI Server (Port 8001)...
cd ml-engine
start cmd /k "call .venv\Scripts\activate && uvicorn api_inference:app --reload --port 8001"
cd ..

:: Jeda sejenak agar FastAPI siap
timeout /t 3 /nobreak > nul

:: 2. Menjalankan Laravel di port 8000 dalam jendela baru
echo [2/2] Menghidupkan Laravel Server (Port 8000)...
cd web-platform
start cmd /k "php artisan serve"
cd ..

echo.
echo ========================================================
echo   Semua server berhasil dijalankan di jendela terpisah!
echo   - FastAPI API : http://127.0.0.1:8001/docs
echo   - Laravel Web : http://127.0.0.1:8000
echo ========================================================
pause