#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== ClipDev Launcher ==="

if [[ -f "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[ClipDev] ERROR: 'uv' was not found."
    echo "[ClipDev] Install (no sudo required): curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

exec uv run --no-project python "$SCRIPT_DIR/bootstrap.py" "$@"
