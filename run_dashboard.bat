@echo off
REM Streamlit Dashboard Launcher for Windows
REM This script launches the interactive dashboard

echo.
echo ============================================================================
echo                    ML Stock Prediction Dashboard
echo ============================================================================
echo.

REM Change to the script directory
cd /d "%~dp0"

REM Check if streamlit is installed
python -m pip show streamlit >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo WARNING: Streamlit is not installed!
    echo Installing Streamlit...
    python -m pip install streamlit
)

REM Launch the dashboard
echo.
echo Starting Streamlit dashboard...
echo The dashboard will open in your default browser in a few seconds.
echo.

python -m streamlit run streamlit_dashboard.py --logger.level=warning

pause
