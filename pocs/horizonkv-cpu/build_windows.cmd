@echo off
setlocal
cd /d "%~dp0"
where cl.exe >nul 2>nul
if not errorlevel 1 (
  cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 /MT /W4 bench.cpp /Fe:bench-windows-x64.exe
  if errorlevel 1 exit /b 1
  echo Built bench-windows-x64.exe
  exit /b 0
)
where g++.exe >nul 2>nul
if not errorlevel 1 (
  g++ -std=c++17 -O3 -mavx2 -mfma -Wall -Wextra -static bench.cpp -o bench-windows-x64.exe
  if errorlevel 1 exit /b 1
  echo Built bench-windows-x64.exe
  exit /b 0
)
echo MSVC or MinGW-w64 not found. Use the WSL option, or an existing x64 Developer Command Prompt.
exit /b 2
