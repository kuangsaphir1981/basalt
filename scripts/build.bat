@echo off
REM 构建 Basalt Desktop 安装包 (MSI + NSIS)
cd /d "%~dp0.."
call npm run tauri build
