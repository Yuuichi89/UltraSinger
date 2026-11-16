#!/bin/bash
# Activate virtual environment and run UltraSinger

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Check if .venv exists
if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    echo "Error: Virtual environment not found at .venv"
    echo "Please run one of the installation scripts first:"
    echo "  - install/CPU/linux_cpu.sh (for CPU)"
    echo "  - install/CUDA/linux_cuda_gpu.sh (for GPU with CUDA)"
    exit 1
fi

# Activate virtual environment
source "$SCRIPT_DIR/.venv/bin/activate"

# Start UltraSinger from the current directory so relative paths work
echo "Starting UltraSinger..."
python "$SCRIPT_DIR/src/UltraSinger.py" "$@"
