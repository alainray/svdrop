#!/bin/bash
# GDRO end-to-end con weight decay 0, sobre las filas de la Tabla 1.
#
# Por que: Sagawa et al. (ICLR 2020, seccion 3.2) sostienen que group DRO solo
# funciona con L2 fuerte o early stopping. Elegir la epoca por worst-group de
# validacion ya ES early stopping, asi que la pregunta se contesta comparando
# cuatro celdas por fila: {wd=0, wd de la Tabla 1} x {epoca elegida, ultima
# epoca}. En Waterbirds c=0.9 ya se ve que el orden se invierte: con wd=1.0 la
# ultima epoca da 59.06 y sin penalizacion 72.95.
#
# Todo es identico a la corrida GDRO de la Tabla 1 de esa misma fila salvo el
# weight decay. Las recetas salen de scripts/dataset_config.sh, que a su vez se
# leyo de run_configs/runs_index.csv.
#
# OJO con el learning rate: GDRO usa lr=1e-05 en Waterbirds, CelebA y
# CivilComments, pero lr=0.001 en MNIST-CIFAR. scripts/e2e_base.sh fija 1e-05
# para gdro en los dos datasets que maneja, lo que seria incorrecto para
# MNIST-CIFAR. Aca se toma de dataset_config.sh, que tiene el valor por dataset.
#
# A diferencia de e2e_base.sh y e2e_corr.sh, este script NO copia el checkpoint a
# pretrained_models/: esas copias son las que consumen los finetuning de la
# Tabla 1 y una corrida con otro weight decay no debe pisarlas.
#
# Una semilla por tarea del array, una GPU por tarea, asignada por SLURM. Nunca
# fijar CUDA_VISIBLE_DEVICES aca: sobreescribe la asignacion y puede poner el
# trabajo en una GPU que el scheduler le dio a otro.
#
# Niveles por dataset:
#   CUB           50 625 75 875 95     (van en el target waterbird_complete<N>)
#   MNISTCIFAR    0.0 0.25 0.5 0.75 0.9 (van en el confounder)
#   CelebA        0.0 0.25 0.5 0.75 0.9 (van en el metadata c-<nivel>)
#   civilcomments 0.0 0.25 0.5 0.75 0.9 (van en el metadata all_data_..._c-<nivel>.csv)
#
# El limite de tiempo conviene ajustarlo al dataset al enviar, porque el backfill
# solo adelanta un trabajo si cabe entero antes del siguiente planificado:
#
#   sbatch -t 08:00:00              --array=0-2 scripts/gdro_wd0.sh CUB 50
#   sbatch -t 10:00:00              --array=0-2 scripts/gdro_wd0.sh MNISTCIFAR 0.0
#   sbatch -t 14:00:00              --array=0-2 scripts/gdro_wd0.sh CelebA 0.0
#   sbatch -t 16:00:00 --mem=64G    --array=0-2 scripts/gdro_wd0.sh civilcomments 0.0
#
#SBATCH --job-name=gdro_wd0
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): GDRO end-to-end con weight decay 0 en todos los niveles de correlacion de la Tabla 1, para separar el efecto de la L2 del efecto del early stopping."
#SBATCH -t 16:00:00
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
# 3 CPUs y no 6: el tope de 16 de ialab-low se agota en cores y es de toda la
# particion, no por usuario. Con 6 solo entraban dos tareas; con 3 entran cuatro
# y se alcanza el tope de 4 en ejecucion de la QoS.
#SBATCH --cpus-per-task=3
# Entrena la red completa: pico medido en Waterbirds 37.6G (job 20453). Para
# CivilComments conviene --mem=64G al enviar.
#SBATCH --mem=48G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
source scripts/dataset_config.sh

DATASET="${1:?falta el dataset}"
LEVEL="${2:?falta el nivel de correlacion}"
configure "$DATASET"

case "$DATASET" in
  CUB)           TARGET="waterbird_complete${LEVEL}" ;;
  MNISTCIFAR)    CONF="$LEVEL" ;;
  CelebA)        METADATA="c-${LEVEL}" ;;
  civilcomments) METADATA="all_data_with_identities_c-${LEVEL}.csv" ;;
  *) echo "sin barrido de correlacion para $DATASET" >&2; exit 1 ;;
esac

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SEED="${SEEDS[$((TASK % 3))]}"

WD=0

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

EXP="e2e.gdro__c-${LEVEL}__bal-rw__frac-1.0__wd-${WD}__lr-${LR}__ep-${EPOCHS_E2E}"
LOGDIR="results/${RESULTS}/${EXP}/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

echo "GDRO wd=0 ${DATASET} c=${LEVEL} seed=${SEED} lr=${LR} bs=${BS} ep=${EPOCHS_E2E}"
echo "  target=${TARGET} conf=${CONF} metadata=${METADATA}"
echo "  logdir=${LOGDIR}"

"$PYTHON" run_expt.py \
  -s confounder \
  -d "$DATASET_ARG" \
  -t "$TARGET" \
  -c "$CONF" \
  --root_dir ../datasets \
  --metadata_csv_name "$METADATA" \
  --lr "$LR" \
  --batch_size "$BS" \
  --weight_decay "$WD" \
  --model "$MODEL" \
  --use_bert_params 1 \
  --n_epochs "$EPOCHS_E2E" \
  --loss_type group_dro \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --save_best \
  --save_last \
  --reweight_groups \
  --num_workers 3

echo "Finished GDRO wd=0 ${DATASET} c=${LEVEL} seed=${SEED}"
