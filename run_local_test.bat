@echo off
REM Run the BioHealth voice agent and the Streamlit test UI in two separate windows.
REM Double-click this file, or run it from Command Prompt.

set VENV_PYTHON=.venv\Scripts\python.exe
if not exist "%VENV_PYTHON%" set VENV_PYTHON=python

echo Starting BioHealth voice agent...
start "BioHealth Agent" cmd /k "%VENV_PYTHON% agent.py dev"

echo Starting Streamlit test UI...
start "BioHealth Local Test UI" cmd /k "%VENV_PYTHON% -m streamlit run local_test.py"

echo.
echo Both windows are now open.
echo   - Agent window:  "BioHealth Agent"
echo   - UI window:     "BioHealth Local Test UI"
echo.
echo Open http://localhost:8501 in your browser, click "Start Call", and talk.
echo Close both windows when you are done.
