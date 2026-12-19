@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements-study.txt || goto fail
if not defined RESEARCH_URL (
    where ollama >nul 2>&1 || goto ollama_missing
    ollama list >nul 2>&1 || goto ollama_missing
    if not defined RESEARCH_MODEL set "RESEARCH_MODEL=llama3.1"
)
if not defined RESEARCH_URL (
    ollama show "%RESEARCH_MODEL%" >nul 2>&1 || ollama pull "%RESEARCH_MODEL%" || goto fail
)
if /i "%~1"=="study" goto study
echo Open http://127.0.0.1:8765 in your browser. Press Ctrl+C to stop.
"%PY%" -m investigation.studio
if errorlevel 1 goto fail
exit /b 0

:study
"%PY%" -m investigation.setup_models || goto fail
"%PY%" -m investigation.strict .cache\study .cache\models\screen\model_quantized.onnx .cache\models\embed .cache\models\rank --count 1001 --depth 4 --fulltexts 1 || goto fail
echo Study saved in .cache\study\review.zip. Start Prisma.cmd to view your library.
pause
exit /b 0

:ollama_missing
echo Install Ollama from https://ollama.com/download/windows and open the Ollama app.
:fail
echo Prisma stopped. Check the first error above. Python 3.12 and the Python launcher are required.
pause
exit /b 1
