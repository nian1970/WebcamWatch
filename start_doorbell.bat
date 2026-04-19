@echo off
color 0A
cd /d F:\CodeProjects\WebcamWatch
call venv\Scripts\activate.bat
python doorbell_gui.py
pause