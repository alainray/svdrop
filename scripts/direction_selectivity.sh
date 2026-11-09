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
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): analisis de representacion: cuanta senal de clase y cuanta del atributo espurio lleva cada direccion principal, sobre submuestreos balanceados por grupo."
# Limite ajustado al tiempo real. El backfill de SLURM solo adelanta un
# trabajo si cabe entero antes del siguiente planificado, asi que pedir 24 h
# por costumbre lo excluye de cualquier hueco. Maximo observado: 37 s
# en 24 corridas.
#SBATCH -t 01:00:00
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
#SBATCH --mem=20G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
source scripts/dataset_config.sh

DATASET="${1:?falta el dataset}"
configure "$DATASET"

SEEDS=(111 222 333)
SEED="${SEEDS[$((${SLURM_ARRAY_TASK_ID:-0} % 3))]}"

# PRETRAIN_PATTERN permite apuntar a otro backbone (con la palabra literal SEED
# donde va la semilla) y TAG separa sus resultados de los del backbone por
# defecto. Se usa para los backbones de SIGReg.
PRETRAIN="${PRETRAIN_PATTERN:-$PRETRAIN}"
LOGDIR="results/${RESULTS}/selectivity${TAG:-}/model_outputs_${SEED}"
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
