@echo off
wsl.exe --exec /bin/bash -c "exec ~/datum-gt/gt-glimmer/tools/glimmer/hyde.sh serve"
if errorlevel 1 pause
