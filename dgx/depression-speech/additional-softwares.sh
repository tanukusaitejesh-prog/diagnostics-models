set -e

# Packages that are hard to install from environment.yaml, installed into the activated environment.

# Do not remove flask and gunicorn: api.py runs on them.
echo "Installing Flask..."
pip install --no-cache-dir flask==3.1.2

echo "Installing gunicorn..."
pip install --no-cache-dir gunicorn==23.0.0

# PyTorch with CUDA, for the DGX GPUs. The wheels bring their own CUDA runtime; the host needs an NVIDIA driver
# that supports CUDA 12.4 (R525 or newer) and the NVIDIA Container Toolkit (docker run --gpus all).
# For a CPU-only image: docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu ...
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
echo "Installing PyTorch from $TORCH_INDEX..."
pip install --no-cache-dir torch==2.6.0 torchaudio==2.6.0 --index-url "$TORCH_INDEX"
