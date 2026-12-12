# Production Windows LAN Launcher for HINCOL AI Smart PPE Monitor
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python. Run setup first."
}

if (-not $env:HOST) { $env:HOST = "0.0.0.0" }
if (-not $env:PORT) { $env:PORT = "8000" }

Write-Host "Starting HINCOL AI PPE Monitor (Production) on http://$($env:HOST):$($env:PORT) ..."
& $python serve.py
