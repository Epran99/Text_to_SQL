#!/bin/bash
# ============================================================
#  setup_env.sh — Set up the Python environment on the cluster
#  Run this ONCE before submitting any jobs.
#
#  Usage:  bash jobs/setup_env.sh
# ============================================================

set -e

echo "============================================"
echo "  Setting up Text-to-SQL SLM environment"
echo "============================================"

# Load modules (adjust to your cluster's module names)
module purge
module load python/3.11     # or python/3.10
module load cuda/12.1       # match your cluster's CUDA version
module load cudnn/8.9       # if available as separate module

echo "Loaded modules:"
module list

# Create virtual environment
VENV_DIR="$HOME/text_sql/.venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR ..."
    python3 -m venv "$VENV_DIR"
else
    echo "Virtual environment already exists at $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# Upgrade pip
pip install --upgrade pip

# Install PyTorch (adjust CUDA version to match your cluster)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
pip install -r "$HOME/text_sql/requirements.txt"

# Verify GPU access
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count:       {torch.cuda.device_count()}')
    print(f'GPU name:        {torch.cuda.get_device_name(0)}')
    print(f'GPU memory:      {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"

echo ""
echo "============================================"
echo "  Environment setup complete!"
echo "  Activate with: source $VENV_DIR/bin/activate"
echo "============================================"
