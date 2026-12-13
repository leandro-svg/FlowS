# Shared setup, sourced by every script in this folder.
#   REPO_ROOT   repository root. Default: found from the script path, or the folder sbatch was called from.
#   FLOWS_VENV  python virtual environment to activate. Default: $REPO_ROOT/.venv if it exists.
if [ -z "${REPO_ROOT:-}" ]; then
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
export REPO_ROOT
[ -f "$REPO_ROOT/runner/test.py" ] || { echo "REPO_ROOT is not the FlowS repository: $REPO_ROOT" >&2; exit 1; }

# Clusters that use environment modules
if [ -f /etc/profile.d/lmod.sh ]; then
  source /etc/profile.d/lmod.sh
  module purge
  module load ${FLOWS_MODULES:-Python/3.11.3-GCCcore-12.3.0 CUDA/12.1.1 PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 TensorFlow/2.13.0-foss-2023a}
fi
FLOWS_VENV="${FLOWS_VENV:-$REPO_ROOT/.venv}"
if [ -f "$FLOWS_VENV/bin/activate" ]; then source "$FLOWS_VENV/bin/activate"; fi

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$REPO_ROOT/runner"

# launch <num_gpus> <train.py|test.py> [args...]
launch() {
  local ngpus=$1; shift
  python -m torch.distributed.run --nproc_per_node="$ngpus" \
    --rdzv_endpoint="localhost:$(( RANDOM % 40000 + 10000 ))" "$@"
}

# find_run <run_dir>: sets RUN, CFG and CKPT from a training output folder
find_run() {
  RUN="$(cd "$START_DIR" && cd "$1" && pwd)"
  CFG="${CFG:-$(ls "$RUN"/*_updated.yaml | head -1)}"
  CKPT="${CKPT:-$RUN/ckpt/best_model.pth}"
  [ -f "$CKPT" ] || { echo "No checkpoint at $CKPT" >&2; exit 1; }
}
