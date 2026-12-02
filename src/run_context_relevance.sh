#!/bin/bash
#SBATCH -o context_relevance.out
#SBATCH -e context_relevance.out
#SBATCH --gres=gpu:1
#SBATCH -p gracehopper

# Context relevance (GPU part): M7-FE labels of the EDOS dev split, then the rankings of the six
# settings with Qwen3-Embedding-8B and BGE-M3 (one after the other; the BGE-M3 indexes are built
# on the first run, see context_relevance.py). The judge and the metrics run afterwards, locally (OpenRouter).
# Submit from the src folder:
#   sbatch run_context_relevance.sh
#   STAGES="retrieve" sbatch run_context_relevance.sh
#   MESSAGES_PER_SPLIT=all sbatch run_context_relevance.sh   # default 100 per dataset and split

source ~/mambaforge/etc/profile.d/conda.sh
conda activate llm_new_env
export HPCX_HOME=/opt/hpcx
export PYTHONPATH=/opt/pytorch/lib/python3.12/site-packages

set -euo pipefail

if [[ -f "${SLURM_SUBMIT_DIR:-}/context_relevance.py" ]]; then
  SRC_DIR="$SLURM_SUBMIT_DIR"
elif [[ -f "${SLURM_SUBMIT_DIR:-}/src/context_relevance.py" ]]; then
  SRC_DIR="$SLURM_SUBMIT_DIR/src"
else
  SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
PROJECT_DIR="$(cd "$SRC_DIR/.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/data/context_relevance}"
CLASSIFIER_OUTPUT="${CLASSIFIER_OUTPUT:-$PROJECT_DIR/data/counterspeech_v2/edos_classifier}"
MESSAGES_PER_SPLIT="${MESSAGES_PER_SPLIT:-100}"
STAGES="${STAGES:-classifier retrieve}"

python -c "import torch; print('Torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
echo "Output: $OUTPUT_DIR | stages: $STAGES | messages per split: $MESSAGES_PER_SPLIT"

for stage in $STAGES; do
  echo "===== $stage ($(date)) ====="
  case "$stage" in
    classifier)
      # M7-FE on the 486 sexist EDOS dev messages (EDOS test and Multi-Target CONAN already exist).
      EDOS_CLASSIFIER_ROOT="$PROJECT_DIR/EDOS Classifier" OUTPUT_ROOT="$CLASSIFIER_OUTPUT" \
        EDOS_SPLIT=dev DATASETS=edos bash "$PROJECT_DIR/EDOS Classifier/run_official_task_c.sh"
      ;;
    retrieve)
      (cd "$SRC_DIR" && python context_relevance.py retrieve --output-dir "$OUTPUT_DIR" \
        --messages-per-split "$MESSAGES_PER_SPLIT")
      ;;
    *)
      echo "Unknown stage: $stage" >&2
      exit 2
      ;;
  esac
done

echo "Done ($(date)). Rankings: $OUTPUT_DIR/rankings.jsonl"
