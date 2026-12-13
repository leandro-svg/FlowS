#!/usr/bin/env bash
#SBATCH --job-name=flows_preprocess
#SBATCH --output=flows_preprocess_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
# Convert the raw WOMD scenarios in data/waymo/scenario into the files the data loader reads.
#   bash runner/scripts/preprocess.sh [raw_dir] [output_dir]
set -eo pipefail
START_DIR="$PWD"
# sbatch runs a copy of this script, so locate the repository from the submission folder instead
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/runner/scripts"
source "$HERE/env.sh"

python "$REPO_ROOT/flows/datasets/waymo/data_preprocess.py" \
  "${1:-$REPO_ROOT/data/waymo/scenario}" "${2:-$REPO_ROOT/data/waymo}"
