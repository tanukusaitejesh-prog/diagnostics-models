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
pip install --no-cache-dir torch==2.6.0 --index-url "$TORCH_INDEX"

# MediaPipe: pose extraction from video. PACE and the skeletal model's video path call mp.solutions.pose, which MediaPipe removed in 0.10.30;
# 0.10.21 is among the last versions with it and declares numpy<2, but runs on numpy 2 (environment.yaml pins the
# tested 2.5.2), so it is installed without its dependency check, the same as on the MINDS laptops. Its own
# dependencies are listed here instead; jax, jaxlib and sounddevice are left out (the pose solution does not use them).
echo "Installing MediaPipe..."
pip install --no-cache-dir --no-deps mediapipe==0.10.21
pip install --no-cache-dir absl-py==2.5.1 attrs==26.1.0 flatbuffers==26.12.11 protobuf==4.25.9 sentencepiece==0.2.3
