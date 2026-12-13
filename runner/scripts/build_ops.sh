#!/usr/bin/env bash
#SBATCH --job-name=flows_build
#SBATCH --output=flows_build_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
# Compile the CUDA operators in flows/mtr_ops. Run it on a machine with a GPU and nvcc.
#   TORCH_CUDA_ARCH_LIST="8.0;8.9" bash runner/scripts/build_ops.sh    # 8.0 = A100, 8.9 = RTX 4090
set -eo pipefail
START_DIR="$PWD"
# sbatch runs a copy of this script, so locate the repository from the submission folder instead
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/runner/scripts"
source "$HERE/env.sh"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.9}"
cd "$REPO_ROOT"
python setup/setup_flows.py build_ext --inplace
python -c "import torch; from flows.mtr_ops.attention import attention_cuda; from flows.mtr_ops.knn import knn_cuda; print('CUDA operators OK')"
