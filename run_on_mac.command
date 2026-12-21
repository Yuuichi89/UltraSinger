#!/bin/bash
# Activate virtual environment and run UltraSinger on macOS

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Check if .venv exists
if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    echo "Error: Virtual environment not found at .venv"
    echo "Please run the installation script first:"
    echo "  - install/CPU/macos_cpu.sh"
    exit 1
fi

# Activate virtual environment
source "$SCRIPT_DIR/.venv/bin/activate"

# Start UltraSinger from the current directory so relative paths work
echo "Starting UltraSinger..."
python "$SCRIPT_DIR/src/UltraSinger.py" "$@"
