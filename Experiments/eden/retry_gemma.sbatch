#!/bin/bash
#SBATCH --account=19-stud-2627-z
#SBATCH --partition=student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=11:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --job-name=charxiv-gemma-retry
#SBATCH --output=eden-gemma-retry-%j.out
set -euo pipefail
cd "$HOME/charxiv"
# exec lets the Python checkpoint handler receive Slurm's batch-shell signal.
exec .venv-eden/bin/python -u Experiments/eden/eden_retry_gemma.py \
  --max-new-tokens 4096 --time-budget-hours 10.5 --resume
