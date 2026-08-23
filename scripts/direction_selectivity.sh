#!/bin/bash
# Selectividad por direccion: cuanta clase y cuanto atributo espurio lleva cada
# componente principal de las features congeladas del ERM.
#
# Separa las dos explicaciones posibles del colapso del barrido --drop_spurious_dirs
# (ver la cabecera de analysis/direction_selectivity.py). No entrena nada.
#
# Submit with:
#   sbatch --array=0-2 scripts/direction_selectivity.sh CUB
#
#SBATCH --job-name=dir_select
#SBATCH -t 1-00:00
#SBATCH -o /workspace1/asoto/araymond/svdrop/exp_logs/%x_%A_%a.out
#SBATCH -e /workspace1/asoto/araymond/svdrop/exp_logs/%x_%A_%a.err
#SBATCH --chdir=/workspace1/asoto/araymond/svdrop
#SBATCH --partition=ialab-low
#SBATCH --qos=regular
#SBATCH --account=default-account
#SBATCH --nodelist=ventress
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
source scripts/dataset_config.sh

DATASET="${1:?falta el dataset}"
configure "$DATASET"

SEEDS=(111 222 333)
SEED="${SEEDS[$((${SLURM_ARRAY_TASK_ID:-0} % 3))]}"

LOGDIR="results/${RESULTS}/selectivity/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

"$PYTHON" analysis/direction_selectivity.py \
  -s confounder \
  -d "$DATASET_ARG" \
  -t "$TARGET" \
  -c "$CONF" \
  --root_dir ../datasets \
  --metadata_csv_name "$METADATA" \
  --batch_size "$BS" \
  --model "$MODEL" \
  --use_bert_params 1 \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --finetune \
  --num_workers 6 \
  --pca_dirs 200 \
  --pretrained_path "${PRETRAIN/SEED/$SEED}"

echo "Finished selectivity ${DATASET} seed=${SEED}"
