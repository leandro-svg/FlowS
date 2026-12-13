#!/usr/bin/env bash
#SBATCH --job-name=flows_train
#SBATCH --output=flows_train_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=300G
# Train FlowS. The defaults are the paper's main model (K=64, 4 GPUs, batch size 80, 50 epochs).
#
#   bash runner/scripts/train.sh                                           # main model
#   CONFIG=flows_K32 bash runner/scripts/train.sh                          # another config from runner/cfgs/waymo
#   CONFIG=flows_K16 NGPUS=3 BATCH_SIZE=60 bash runner/scripts/train.sh    # K=16 as in the paper
#   RESUME=<run_dir>/ckpt/latest_model.pth bash runner/scripts/train.sh    # resume
#
# Extra arguments are passed on to train.py. Results go to output/waymo/<CONFIG>/.
set -eo pipefail
START_DIR="$PWD"
# sbatch runs a copy of this script, so locate the repository from the submission folder instead
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/runner/scripts"
source "$HERE/env.sh"

CONFIG="${CONFIG:-flows}"
NGPUS="${NGPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-80}"     # total over all GPUs; the paper uses 20 per GPU
EPOCHS="${EPOCHS:-50}"
TAG="${TAG:-$CONFIG}"

# Self-consistency loss of the displacement field, on prior anchors. Off for the two ablations without it.
case "$CONFIG" in
  *no_displacement*) USE_CONSISTENCY=0 ;;
  *)                 USE_CONSISTENCY=1 ;;
esac
case "$CONFIG" in
  *no_prior*) USE_PRIOR=0 ;;
  *)          USE_PRIOR=1 ;;
esac
export ENABLE_CONSISTENCY_LOSS="${ENABLE_CONSISTENCY_LOSS:-$USE_CONSISTENCY}"
export CONSISTENCY_USE_PRIOR="${CONSISTENCY_USE_PRIOR:-$USE_PRIOR}"
export CONSISTENCY_LOSS_PROB="${CONSISTENCY_LOSS_PROB:-0.5}"
export CONSISTENCY_LOSS_WEIGHT="${CONSISTENCY_LOSS_WEIGHT:-0.25}"
unset ANCHOR_EVAL_TOPK

ARGS=(--cfg_file "cfgs/waymo/$CONFIG.yaml" --epochs "$EPOCHS" --batch_size "$BATCH_SIZE"
      --extra_tag "$TAG" --max_ckpt_save_num 1 --ckpt_save_interval 1)
[ -n "${RESUME:-}" ] && ARGS+=(--ckpt "$RESUME")
launch "$NGPUS" train.py --launcher pytorch "${ARGS[@]}" "$@"
