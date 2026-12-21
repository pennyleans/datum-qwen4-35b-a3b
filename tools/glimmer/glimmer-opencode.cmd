@echo off
setlocal
curl.exe -fsS --max-time 4 http://127.0.0.1:11436/v1/models >nul
if errorlevel 1 (
  echo Start glimmer-serve.cmd and wait for Ready first.
  pause
  exit /b 1
)
set "OPENCODE_CONFIG=%~dp0daily\glimmer.json"
call opencode.cmd --standalone %*
