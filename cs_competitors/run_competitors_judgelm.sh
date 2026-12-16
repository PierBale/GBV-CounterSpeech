#!/bin/bash
#SBATCH -o competitors_judgelm.out
#SBATCH -e competitors_judgelm.out
#SBATCH --gres=gpu:1
#SBATCH -p gracehopper

# JudgeLM-7B pairwise evaluation of the competitors' counterspeech against Ours (competitors_judgelm.py):
# 2,634 comparisons (439 competitor counterspeech x 3 generators x 2 orders).
# Submit from the cs_competitors folder (or from the project root):
#   sbatch run_competitors_judgelm.sh
#   CRITERIA=facts sbatch run_competitors_judgelm.sh      # the "facts" criteria (judgelm-7b_facts/)
#   BATCH_SIZE=32 sbatch run_competitors_judgelm.sh
# Resumes: the comparisons already in judgelm-7b_<criteria>/judgments.jsonl are skipped.
# Then the tables, on any machine: competitors_judgelm.ipynb.

source ~/mambaforge/etc/profile.d/conda.sh
conda activate llm_new_env
export HPCX_HOME=/opt/hpcx
export PYTHONPATH=/opt/pytorch/lib/python3.12/site-packages

set -euo pipefail

# Under sbatch, BASH_SOURCE points to the spool directory: use the submit directory.
if [[ -f "${SLURM_SUBMIT_DIR:-}/competitors_judgelm.py" ]]; then
  COMPETITORS_DIR="$SLURM_SUBMIT_DIR"
elif [[ -f "${SLURM_SUBMIT_DIR:-}/cs_competitors/competitors_judgelm.py" ]]; then
  COMPETITORS_DIR="$SLURM_SUBMIT_DIR/cs_competitors"
else
  COMPETITORS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
CRITERIA="${CRITERIA:-social_media}"
BATCH_SIZE="${BATCH_SIZE:-16}"

python -c "import torch; print('Torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
echo "Criteria: $CRITERIA | batch size: $BATCH_SIZE"

echo "===== judge ($(date)) ====="
python "$COMPETITORS_DIR/competitors_judgelm.py" judge --criteria "$CRITERIA" --device cuda --batch-size "$BATCH_SIZE"
python "$COMPETITORS_DIR/competitors_judgelm.py" count --criteria "$CRITERIA"

echo "Done ($(date)). Judgments: $COMPETITORS_DIR/judgelm-7b_$CRITERIA/judgments.jsonl"
