#!/bin/bash
#SBATCH -o counterspeech_ablation.out
#SBATCH -e counterspeech_ablation.out
#SBATCH --gres=gpu:1
#SBATCH -p gracehopper

# Counter-speech ablation (counterspeech_ablation.py; docs/ablation_counterspeech.md): k 0-5 x
# paragraph / argument x EDOS in retrieval x EDOS in generation, 42 systems x every message (EDOS
# test 970, Multi-Target CONAN WOMEN dev + test 560; MESSAGES=N for the first N per dataset), generated with the enabled generators of unito_amazon/counterspeech_experiment/ablation.py
# (Qwen3.5-9B; Qwen3-235B-A22B-Instruct-2507 is disabled there, and needs more GPUs: --gres).
# Submit from the src folder:
#   sbatch run_counterspeech_ablation.sh                         # retrieve, plan, generate
#   STAGES="generate" sbatch run_counterspeech_ablation.sh
#   STAGES="generate" EXTRA="--limit 42" sbatch run_counterspeech_ablation.sh   # quick test
#   STAGES="quality" sbatch run_counterspeech_ablation.sh        # toxicity, FSC own, reference-free
#     and reference-based (Multi-Target CONAN) metrics
# Every stage resumes, except retrieve, which rewrites the rankings (skipped if they exist).

source ~/mambaforge/etc/profile.d/conda.sh
conda activate llm_new_env
export HPCX_HOME=/opt/hpcx
export PYTHONPATH=/opt/pytorch/lib/python3.12/site-packages

set -euo pipefail

if [[ -f "${SLURM_SUBMIT_DIR:-}/counterspeech_ablation.py" ]]; then
  SRC_DIR="$SLURM_SUBMIT_DIR"
elif [[ -f "${SLURM_SUBMIT_DIR:-}/src/counterspeech_ablation.py" ]]; then
  SRC_DIR="$SLURM_SUBMIT_DIR/src"
else
  SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
PROJECT_DIR="$(cd "$SRC_DIR/.." && pwd)"
RANKINGS_DIR="${RANKINGS_DIR:-$PROJECT_DIR/data/context_relevance_ablation}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/data/counterspeech_ablation}"
MESSAGES="${MESSAGES:-all}"
GENERATOR="${GENERATOR:-qwen3-235b-a22b-2507}"
STAGES="${STAGES:-retrieve plan generate}"
EXTRA="${EXTRA:-}"

python -c "import torch; print('Torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
echo "Rankings: $RANKINGS_DIR"
echo "Output:   $OUTPUT_DIR"
echo "Stages:   $STAGES"

for stage in $STAGES; do
  echo "===== $stage ($(date)) ====="
  case "$stage" in
    retrieve)
      if [[ -f "$RANKINGS_DIR/rankings.jsonl" ]]; then
        echo "Rankings already present in $RANKINGS_DIR: skipped (delete them to recompute)."
      else
        (cd "$SRC_DIR" && python context_relevance.py retrieve --output-dir "$RANKINGS_DIR" \
          --splits dev test --messages-per-split all)
        # The context-relevance judgments of the first messages are reused (same messages, passages, prompts).
        shopt -s nullglob
        for judge in "$PROJECT_DIR"/data/context_relevance/judges/*/; do
          name="$(basename "$judge")"
          mkdir -p "$RANKINGS_DIR/judges/$name"
          cp -n "$judge"judgments_*.jsonl "$RANKINGS_DIR/judges/$name/" 2>/dev/null || true
        done
      fi
      ;;
    plan)
      (cd "$SRC_DIR" && python counterspeech_ablation.py plan --rankings-dir "$RANKINGS_DIR" \
        --output-dir "$OUTPUT_DIR" --messages-per-dataset "$MESSAGES")
      ;;
    generate)
      (cd "$SRC_DIR" && python counterspeech_ablation.py generate --rankings-dir "$RANKINGS_DIR" \
        --output-dir "$OUTPUT_DIR" --messages-per-dataset "$MESSAGES" --generators "$GENERATOR" $EXTRA)
      ;;
    quality)
      # FSC only against the evidence given to each system (own); zero-shot has none.
      (cd "$SRC_DIR" && python counterspeech_experiment.py quality --fsc own \
        --generations "$OUTPUT_DIR/$GENERATOR/generations.csv")
      ;;
    *)
      echo "Unknown stage: $stage" >&2
      exit 2
      ;;
  esac
done

echo "Done ($(date)). Generations: $OUTPUT_DIR/$GENERATOR/generations.csv"
