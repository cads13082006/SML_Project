@echo off
title Delhi STAML-AQI Intelligence Dashboard
cd /d "%~dp0"
echo =====================================================================
echo    Launching Delhi Air Quality Pattern Classifier & Forecaster
echo =====================================================================
echo.
echo Starting Streamlit server on http://localhost:8501 ...
echo Press Ctrl+C in this terminal window to stop the server when done.
echo.
python -m streamlit run app/streamlit_app.py
pause
