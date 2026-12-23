# ClipDev One-Line Installer (Windows PowerShell)
# Usage: irm https://raw.githubusercontent.com/SurenDotCode/ClipDev/main/install.ps1 | iex

$ErrorActionPreference = "Stop"
$RepoUrl = "https://github.com/SurenDotCode/ClipDev.git"
$InstallDir = Join-Path $env:LOCALAPPDATA "ClipDevApp"

Write-Host "=== ClipDev Installer (Windows) ===" -ForegroundColor Cyan

# Ensure user-level uv bin is on PATH
$LocalBin = Join-Path $env:USERPROFILE ".local\bin"
if (Test-Path $LocalBin) {
    $env:PATH = "$LocalBin;$env:PATH"
}

# Check git
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[ClipDev] ERROR: 'git' was not found." -ForegroundColor Red
    Write-Host "  Install with: winget install Git.Git"
    return
}

# Check uv (offer safe user-level install if missing)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[ClipDev] 'uv' was not found. Installing user-level uv..." -ForegroundColor Yellow
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if (Test-Path $LocalBin) {
        $env:PATH = "$LocalBin;$env:PATH"
    }
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "[ClipDev] ERROR: Could not install uv. See https://docs.astral.sh/uv/" -ForegroundColor Red
        return
    }
}

# Clone or update repository (never touches user data/clips under CLIPDEV_HOME / D:\ClipDevData)
if (Test-Path (Join-Path $InstallDir ".git")) {
    Write-Host "[ClipDev] Updating existing installation in $InstallDir..."
    git -C $InstallDir pull --ff-only
} else {
    Write-Host "[ClipDev] Cloning ClipDev into $InstallDir..."
    git clone $RepoUrl $InstallDir
}

# Launch via start.bat
Write-Host "[ClipDev] Launching ClipDev..." -ForegroundColor Green
& (Join-Path $InstallDir "start.bat")
