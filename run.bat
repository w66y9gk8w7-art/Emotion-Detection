@echo off
cd /d "%~dp0"
if not exist app.py goto wrongfolder
if not exist model\emotion_model.keras goto nomodel
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python -c "import streamlit, tensorflow, cv2" 2>nul || .venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
pause
exit /b
:wrongfolder
echo Put run.bat in the same folder as app.py
pause
exit /b
:nomodel
echo model\emotion_model.keras is missing
pause
