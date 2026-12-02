#!/bin/bash
#SBATCH -o Snakefile-ces-ukr2.out
#SBATCH -e Snakefile-ces-ukr2.out
#SBATCH --gres=gpu:1
#SBATCH -p gracehopper


# mettere SBATCH -p epito se si vuole usare epito oppure gracehopper se si vuole usare gracehopper

# mettere sbatch --reservation mike quando prenoto

source ~/mambaforge/etc/profile.d/conda.sh

# Attiva l'ambiente
# conda activate llm
conda activate llm_new_env

# Esporta il PYTHONPATH di PyTorch
export HPCX_HOME=/opt/hpcx
export PYTHONPATH=/opt/pytorch/lib/python3.12/site-packages

set -euo pipefail

# Under sbatch, BASH_SOURCE points to /var/spool/slurmd rather than this repo.
# Resolve the project from an explicit override or from SLURM_SUBMIT_DIR.
if [[ -n "${EDOS_CLASSIFIER_ROOT:-}" ]]; then
  PROJECT_DIR="$EDOS_CLASSIFIER_ROOT"
elif [[ -f "${SLURM_SUBMIT_DIR:-}/scripts/12_infer_official_task_c.py" ]]; then
  PROJECT_DIR="$SLURM_SUBMIT_DIR"
elif [[ -f "${SLURM_SUBMIT_DIR:-}/EDOS Classifier/scripts/12_infer_official_task_c.py" ]]; then
  PROJECT_DIR="$SLURM_SUBMIT_DIR/EDOS Classifier"
else
  echo "Cannot locate EDOS Classifier." >&2
  echo "Submit from its directory or export EDOS_CLASSIFIER_ROOT=/absolute/path/to/EDOS Classifier." >&2
  exit 2
fi
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
EDOS_CSV="${EDOS_CSV:-data/edos/raw/edos_labelled_aggregated.csv}"
CONAN_JSON="${CONAN_JSON:-data/conan/WOMAN-Multitarget-CONAN.json}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$HOME/edos_task_c_checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/edos_task_c_outputs}"
ANNOTATED_JSON="${ANNOTATED_JSON:-$OUTPUT_ROOT/conan/WOMAN-Multitarget-CONAN_EDOS_TASK_C_M7FE.json}"
DEVICE="${DEVICE:-cuda:0}"
# EDOS split (test: the official 970 sexist test messages, in $OUTPUT_ROOT/edos; dev: the 486
# sexist dev messages, in $OUTPUT_ROOT/edos_dev) and datasets to run. A dataset whose m7fe.csv
# already exists is skipped. EDOS dev only:
#   EDOS_SPLIT=dev DATASETS=edos bash run_official_task_c.sh
EDOS_SPLIT="${EDOS_SPLIT:-test}"
DATASETS="${DATASETS:-edos conan}"
if [[ "$EDOS_SPLIT" == "test" ]]; then EDOS_DIR="$OUTPUT_ROOT/edos"; else EDOS_DIR="$OUTPUT_ROOT/edos_$EDOS_SPLIT"; fi
RUN_EDOS=0
RUN_CONAN=0
if [[ " $DATASETS " == *" edos "* && ! -f "$EDOS_DIR/m7fe.csv" ]]; then RUN_EDOS=1; fi
if [[ " $DATASETS " == *" conan "* && ! -f "$OUTPUT_ROOT/conan/m7fe.csv" ]]; then RUN_CONAN=1; fi
if (( RUN_EDOS == 0 && RUN_CONAN == 0 )); then
  echo "M7-FE outputs already present for: $DATASETS (EDOS split $EDOS_SPLIT). Nothing to do."
  exit 0
fi
MAX_LENGTH="${MAX_LENGTH:-150}"
BASE_BATCH_SIZE="${BASE_BATCH_SIZE:-8}"
MISTRAL_BATCH_SIZE="${MISTRAL_BATCH_SIZE:-2}"
DOWNLOAD_MODELS="${DOWNLOAD_MODELS:-auto}"
ALLOW_UNSAFE_CHECKPOINT_LOAD="${ALLOW_UNSAFE_CHECKPOINT_LOAD:-0}"

model_keys=(deberta9 dtfn3 dtfn7 dtfn8 mistral)
model_repos=(
  edos-deberta-9-c-model
  edos-roberta-deberta-3-c-model
  edos-roberta-deberta-7-c-model
  edos-roberta-deberta-8-c-model
  edos-mistral-c-model
)
model_files=(
  edos-deberta-9-c-model.pth
  edos-roberta-deberta-3-c-model.pth
  edos-roberta-deberta-7-c-model.pth
  edos-roberta-deberta-8-c-model.pth
  edos-mistral-c-model.pth
)
missing_models=()
for index in "${!model_keys[@]}"; do
  nested="$CHECKPOINT_ROOT/${model_repos[$index]}/${model_files[$index]}"
  flat="$CHECKPOINT_ROOT/${model_files[$index]}"
  if [[ ! -f "$nested" && ! -f "$flat" ]]; then
    missing_models+=("${model_keys[$index]}")
  fi
done

if (( ${#missing_models[@]} > 0 )); then
  if [[ "$DOWNLOAD_MODELS" == "auto" || "$DOWNLOAD_MODELS" == "1" ]]; then
    echo "Downloading missing checkpoints: ${missing_models[*]}"
    "$PYTHON_BIN" scripts/11_download_official_task_c.py \
      --output-dir "$CHECKPOINT_ROOT" \
      --models "${missing_models[@]}"
  else
    echo "Missing checkpoints: ${missing_models[*]}" >&2
    echo "Set DOWNLOAD_MODELS=auto or DOWNLOAD_MODELS=1." >&2
    exit 2
  fi
fi

checkpoint_load_args=()
if [[ "$ALLOW_UNSAFE_CHECKPOINT_LOAD" == "1" ]]; then
  checkpoint_load_args+=(--allow-unsafe-checkpoint-load)
fi

mkdir -p "$EDOS_DIR" "$OUTPUT_ROOT/conan"

for model_key in deberta9 dtfn3 dtfn7 dtfn8 mistral; do
  batch_size="$BASE_BATCH_SIZE"
  if [[ "$model_key" == "mistral" ]]; then
    batch_size="$MISTRAL_BATCH_SIZE"
  fi

  if (( RUN_EDOS )); then
  "$PYTHON_BIN" scripts/12_infer_official_task_c.py \
    --model "$model_key" \
    --dataset "edos-$EDOS_SPLIT" \
    --input "$EDOS_CSV" \
    --checkpoint-root "$CHECKPOINT_ROOT" \
    --output-csv "$EDOS_DIR/${model_key}.csv" \
    --metrics-json "$EDOS_DIR/${model_key}_metrics.json" \
    --batch-size "$batch_size" \
    --max-length "$MAX_LENGTH" \
    --device "$DEVICE" \
    "${checkpoint_load_args[@]}"
  fi

  if (( RUN_CONAN )); then
  "$PYTHON_BIN" scripts/12_infer_official_task_c.py \
    --model "$model_key" \
    --dataset conan \
    --input "$CONAN_JSON" \
    --checkpoint-root "$CHECKPOINT_ROOT" \
    --output-csv "$OUTPUT_ROOT/conan/${model_key}.csv" \
    --batch-size "$batch_size" \
    --max-length "$MAX_LENGTH" \
    --device "$DEVICE" \
    "${checkpoint_load_args[@]}"
  fi
done

if (( RUN_EDOS )); then
"$PYTHON_BIN" scripts/13_ensemble_official_task_c.py \
  --deberta9 "$EDOS_DIR/deberta9.csv" \
  --dtfn3 "$EDOS_DIR/dtfn3.csv" \
  --dtfn7 "$EDOS_DIR/dtfn7.csv" \
  --dtfn8 "$EDOS_DIR/dtfn8.csv" \
  --mistral "$EDOS_DIR/mistral.csv" \
  --output-csv "$EDOS_DIR/m7fe.csv" \
  --metrics-json "$EDOS_DIR/m7fe_metrics.json"
echo "EDOS metrics: $EDOS_DIR/m7fe_metrics.json"
fi

if (( RUN_CONAN )); then
"$PYTHON_BIN" scripts/13_ensemble_official_task_c.py \
  --deberta9 "$OUTPUT_ROOT/conan/deberta9.csv" \
  --dtfn3 "$OUTPUT_ROOT/conan/dtfn3.csv" \
  --dtfn7 "$OUTPUT_ROOT/conan/dtfn7.csv" \
  --dtfn8 "$OUTPUT_ROOT/conan/dtfn8.csv" \
  --mistral "$OUTPUT_ROOT/conan/mistral.csv" \
  --output-csv "$OUTPUT_ROOT/conan/m7fe.csv" \
  --conan-json "$CONAN_JSON" \
  --annotated-json "$ANNOTATED_JSON"
echo "Annotated CONAN: $ANNOTATED_JSON"
fi
