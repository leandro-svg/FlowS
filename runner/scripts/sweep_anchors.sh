#!/usr/bin/env bash
#SBATCH --job-name=flows_anchors
#SBATCH --output=flows_anchors_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
# Accuracy and cost versus the number of anchors K' used at inference, on a model trained with K=64.
#   bash runner/scripts/sweep_anchors.sh <run_dir>      # TOPK_LIST="3 6 16 32 48 64" by default
# K'=64 is the full model. Timing and peak memory are printed in each log.
set -eo pipefail
START_DIR="$PWD"
# sbatch runs a copy of this script, so locate the repository from the submission folder instead
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/runner/scripts"
source "$HERE/env.sh"

RUN_ARG="$(cd "$START_DIR" && cd "${1:?usage: sweep_anchors.sh <run_dir>}" && pwd)"; shift
for K in ${TOPK_LIST:-3 6 16 32 48 64}; do
  ANCHOR_EVAL_TOPK="$K" TAG="anchors$K" bash "$HERE/eval.sh" "$RUN_ARG" "$@" 2>&1 | tee "$RUN_ARG/sweep_anchors_$K.log"
done
echo "anchors: minADE & minFDE & MissRate & mAP"
for K in ${TOPK_LIST:-3 6 16 32 48 64}; do
  echo "$K: $(grep -a 'latex-friendly format' "$RUN_ARG/sweep_anchors_$K.log" | tail -1 | sed 's/.*format: //')"
done | tee "$RUN_ARG/sweep_anchors.txt"
