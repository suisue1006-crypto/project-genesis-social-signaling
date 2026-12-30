@echo off
cd /d "%~dp0"
python -m social.gui --lang zh --load runs\phase5_evolved_social_duo_demo.json.gz %*
if errorlevel 1 (
  echo.
  echo Social Godzilla demo exited with an error. See README.md.
  pause
)
