#!/usr/bin/env bash
# ClipDev One-Line Installer (macOS / Linux)
# Usage: curl -fsSL https://raw.githubusercontent.com/SurenDotCode/ClipDev/main/install.sh | bash
set -euo pipefail

REPO_URL="https://github.com/SurenDotCode/ClipDev.git"
INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/ClipDevApp"

echo "=== ClipDev Installer ==="

if [[ -f "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v git >/dev/null 2>&1; then
    echo "[ClipDev] ERROR: 'git' was not found. Install git and re-run."
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[ClipDev] 'uv' was not found. Installing user-level uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

if [[ -d "$INSTALL_DIR/.git" ]]; then
    echo "[ClipDev] Updating existing installation in $INSTALL_DIR..."
    git -C "$INSTALL_DIR" pull --ff-only
else
    echo "[ClipDev] Cloning ClipDev into $INSTALL_DIR..."
    mkdir -p "$(dirname "$INSTALL_DIR")"
    git clone "$REPO_URL" "$INSTALL_DIR"
fi

chmod +x "$INSTALL_DIR/start.sh"
echo "[ClipDev] Launching ClipDev..."
exec "$INSTALL_DIR/start.sh"
