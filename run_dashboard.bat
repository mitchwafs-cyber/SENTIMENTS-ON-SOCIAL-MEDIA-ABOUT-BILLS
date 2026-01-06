@echo off
echo ========================================
echo Creating Interactive Dashboard
echo ========================================
echo.

cd /d "%~dp0"

echo Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo Python is not installed or not in PATH!
    echo.
    echo Please install Python from:
    echo - Microsoft Store: Search for "Python 3.12"
    echo - Or from: https://www.python.org/downloads/
    echo.
    echo Make sure to check "Add Python to PATH" during installation!
    pause
    exit /b 1
)

echo Python found!
echo.

echo Installing required packages...
pip install pandas plotly -q

echo.
echo Generating dashboard...
python create_dashboard.py

if exist sentiment_dashboard.html (
    echo.
    echo ========================================
    echo Dashboard created successfully!
    echo ========================================
    echo.
    echo Opening dashboard in your browser...
    start sentiment_dashboard.html
) else (
    echo.
    echo Error: Dashboard file not created!
    pause
)
