#!/bin/bash
#SBATCH --account=19-stud-2627-z
#SBATCH --partition=student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=11:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --job-name=charxiv-qwen-retry
#SBATCH --output=eden-qwen-retry-%j.out
set -euo pipefail
cd "$HOME/charxiv"
exec .venv-eden/bin/python -u Experiments/eden/eden_retry_qwen.py \
  --max-new-tokens 4096 --time-budget-hours 10.5 --resume
