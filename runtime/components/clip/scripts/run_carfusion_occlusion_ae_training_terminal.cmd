@echo off
cd /d C:\workspace\clip
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\workspace\clip\scripts\run_carfusion_occlusion_ae_training_terminal.ps1"
echo.
echo Finished or stopped. Press any key to close.
pause >nul
