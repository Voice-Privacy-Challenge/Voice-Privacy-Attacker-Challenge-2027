#!/bin/bash
# Own environment for this repository. Same stack as Voice-Privacy-Challenge-2026/00_install.sh:
# micromamba, Python 3.11, CUDA 12.8, PyTorch 2.8 (cu128), then requirements.txt.
# Fresh install: rm -rf venv .micromamba .done-* env.sh

set -e
cd "$(dirname "$0")"

venv_dir=$PWD/venv
export MAMBA_ROOT_PREFIX="$PWD/.micromamba"
mamba_bin="$MAMBA_ROOT_PREFIX/micromamba"

MAMBA_VERSION=1.5.1-0
CUDA_VERSION=12.8
TORCH_VERSION=2.8.0
MAMBA_PACKAGES="sox libflac tar wget curl make cmake ninja python=3.11 git pkg-config"

rm -f env.sh
touch env.sh

mark=.done-venv
if [ ! -f $mark ]; then
  echo " == Making virtual environment =="
  if [ ! -f "$mamba_bin" ]; then
    mkdir -p "$MAMBA_ROOT_PREFIX"
    curl -sS -L "https://github.com/mamba-org/micromamba-releases/releases/download/$MAMBA_VERSION/micromamba-linux-64" > "$mamba_bin"
    chmod +x "$mamba_bin"
  fi
  [ -d "$venv_dir" ] && rm -rf "$venv_dir"
  "$mamba_bin" --version
  "$mamba_bin" create -y --prefix "$venv_dir"
  "$mamba_bin" config --prefix "$venv_dir" remove channels conda-forge/label/archive 2>/dev/null || true
  "$mamba_bin" install -y --prefix "$venv_dir" -c conda-forge --override-channels $MAMBA_PACKAGES
  "$venv_dir/bin/python" --version
  touch $mark
fi

cat > env.sh << EOF
#!/bin/bash
eval "\$($mamba_bin shell hook --shell=bash)"
micromamba activate $venv_dir
export LD_LIBRARY_PATH=$venv_dir/lib:\${LD_LIBRARY_PATH:-}
export PIP_REQUIRE_VIRTUALENV=false
export CUDAROOT=$venv_dir
EOF
# shellcheck disable=SC1091
source ./env.sh

mark=.done-cuda
if [ ! -f $mark ]; then
  echo " == Installing cuda $CUDA_VERSION =="
  micromamba install -y --prefix "$venv_dir" -c nvidia -c conda-forge cuda-toolkit==${CUDA_VERSION}
  "$venv_dir/bin/nvcc" --version
  touch $mark
fi

mark=.done-pytorch
if [ ! -f $mark ]; then
  echo " == Installing pytorch $TORCH_VERSION for cuda $CUDA_VERSION =="
  pip3 install \
    torch==${TORCH_VERSION}+cu128 \
    torchvision==0.23.0+cu128 \
    torchaudio==${TORCH_VERSION}+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
  python3 -c "import torch; print('Torch version:', torch.__version__)"
  printf 'torch==%s+cu128\ntorchvision==0.23.0+cu128\ntorchaudio==%s+cu128\n' "$TORCH_VERSION" "$TORCH_VERSION" > .pip_constraints.txt
  touch $mark
fi

mark=.done-python-requirements
if [ ! -f $mark ]; then
  echo " == Installing python libraries =="
  pip3 install -r requirements.txt -c .pip_constraints.txt
  pip3 install Cython
  touch $mark
fi

echo " == Everything got installed successfully =="
echo "Next: source env.sh && ./01_download.sh"
