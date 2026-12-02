@echo off
setlocal
chcp 65001 >nul
title Kiem Dinh Khuyet Tat Gom Su (AI DINOv2 + CD-MLP)

set "PYTHON_EXE=C:\Users\Admin\Documents\Module4-main\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

set "SCRIPT_FILE=%~dp0tools\inspect_folder.py"
if not exist "%SCRIPT_FILE%" (
    set "SCRIPT_FILE=C:\Users\Admin\Documents\Module4_AIReturn\tools\inspect_folder.py"
)

"%PYTHON_EXE%" "%SCRIPT_FILE%" %*

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Chuong trinh ket thuc voi ma loi: %ERRORLEVEL%
)

echo.
pause
