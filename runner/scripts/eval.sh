#!/usr/bin/env bash
#SBATCH --job-name=flows_eval
#SBATCH --output=flows_eval_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
# Evaluate one trained model on the full WOMD validation set.
#
#   bash runner/scripts/eval.sh <run_dir>                 # one step, the paper's setting
#   STEPS=4 bash runner/scripts/eval.sh <run_dir>         # more steps
#   bash runner/scripts/eval.sh <run_dir> --interactive   # interactive split, joint metrics
#   bash runner/scripts/eval.sh <run_dir> --output_selection coverage   # choose the outputs by covered probability
#
# <run_dir> holds *_updated.yaml and ckpt/best_model.pth. Extra arguments are passed on to test.py.
# Keep --nms_radius, --prior_tau and --score_temperature unset to match the paper.
set -eo pipefail
START_DIR="$PWD"
# sbatch runs a copy of this script, so locate the repository from the submission folder instead
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/runner/scripts"
source "$HERE/env.sh"

find_run "${1:?usage: eval.sh <run_dir> [test.py args]}"; shift
STEPS="${STEPS:-1}"
MODE=requested; [ "$STEPS" = 1 ] && MODE=baseline1
launch 1 test.py --launcher pytorch --cfg_file "$CFG" --ckpt "$CKPT" --extra_tag "${TAG:-steps$STEPS}" \
  --val --full_eval --num_steps "$STEPS" --eval_steps "$MODE" \
  --batch_size "${BATCH_SIZE:-32}" --workers "${WORKERS:-4}" "$@"
