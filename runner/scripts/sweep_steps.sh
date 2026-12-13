#!/usr/bin/env bash
#SBATCH --job-name=flows_steps
#SBATCH --output=flows_steps_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
# Accuracy versus number of inference steps.
#   bash runner/scripts/sweep_steps.sh <run_dir>        # STEPS_LIST="1 2 4 8 16" by default
set -eo pipefail
START_DIR="$PWD"
# sbatch runs a copy of this script, so locate the repository from the submission folder instead
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/runner/scripts"
source "$HERE/env.sh"

RUN_ARG="$(cd "$START_DIR" && cd "${1:?usage: sweep_steps.sh <run_dir>}" && pwd)"; shift
for N in ${STEPS_LIST:-1 2 4 8 16}; do
  STEPS="$N" TAG="steps$N" bash "$HERE/eval.sh" "$RUN_ARG" "$@" 2>&1 | tee "$RUN_ARG/sweep_steps_$N.log"
done
echo "steps: minADE & minFDE & MissRate & mAP"
for N in ${STEPS_LIST:-1 2 4 8 16}; do
  echo "$N: $(grep -a 'latex-friendly format' "$RUN_ARG/sweep_steps_$N.log" | tail -1 | sed 's/.*format: //')"
done | tee "$RUN_ARG/sweep_steps.txt"
