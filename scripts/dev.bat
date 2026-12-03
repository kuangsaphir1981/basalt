@echo off
REM 开发模式启动 Basalt Desktop
cd /d "%~dp0.."
call npm run tauri dev
