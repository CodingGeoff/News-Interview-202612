@echo off
chcp 65001 >nul
cd /d "D:\10_Workspace\News-Interview-202612"

echo ============================================
echo   Push version 15 to GitHub (retry-safe)
echo ============================================
echo.

git config http.postBuffer 524288000
git config http.lowSpeedLimit 1000
git config http.lowSpeedTime 120

echo Current status:
git status -sb
echo.

:retry
echo Attempting push...
git push origin main
if %ERRORLEVEL%==0 (
    echo.
    echo === SUCCESS: pushed to origin/main ===
    git status -sb
    goto :end
)

echo.
echo Push failed (usually network interruption or auth).
set /p answer=Retry? (Y/N): 
if /I "%answer%"=="Y" goto :retry

echo.
echo No changes were lost. The commit is safe locally.
echo You can re-run this script anytime: push_15.bat

:end
echo.
pause
