#!/usr/bin/env bash
#SBATCH --job-name=flows_ensemble
#SBATCH --output=flows_ensemble_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
# Evaluate an ensemble with weighted trajectory fusion, or build a WOMD leaderboard submission.
#
#   bash runner/scripts/ensemble.sh val  <run_dir> <run_dir> [...]
#   EMAIL=<waymo account> METHOD=FlowS bash runner/scripts/ensemble.sh test <run_dir> <run_dir> [...]
#
# Set SELECTION=coverage to choose the outputs by covered probability instead of weighted fusion.
# A member can also be a .pth file. Each one is built from the *_updated.yaml in its own run folder.
set -eo pipefail
START_DIR="$PWD"
# sbatch runs a copy of this script, so locate the repository from the submission folder instead
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/runner/scripts"
source "$HERE/env.sh"

SPLIT="${1:?usage: ensemble.sh <val|test> <run_dir> <run_dir> [...]}"; shift
CKPTS=()
for R in "$@"; do
  R="$(cd "$START_DIR" && realpath "$R")"
  [ -d "$R" ] && R="$R/ckpt/best_model.pth"
  CKPTS+=("$R")
done
ARGS=(--val)
if [ "$SPLIT" = test ]; then
  ARGS=(--test --submit --email "${EMAIL:?set EMAIL to your Waymo account}" --method_nm "${METHOD:-FlowS}")
fi
launch 1 test.py --launcher pytorch "${ARGS[@]}" --full_eval --extra_tag "${TAG:-ensemble}" \
  --ensemble --ensemble_cfg_per_ckpt --ckpt "${CKPTS[@]}" \
  --num_steps 1 --eval_steps baseline1 --prior_tau 0.1 --score_temperature 0.7 \
  --ensemble_fusion wtf --ensemble_score_norm none --output_selection "${SELECTION:-nms}" \
  --batch_size "${BATCH_SIZE:-16}" --workers "${WORKERS:-4}"
