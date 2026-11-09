#!/bin/bash
# Baselines end-to-end (ERM, RW, GDRO) en Waterbirds y MNIST-CIFAR, con las
# recetas del paper, sobre el dataset que hay hoy en disco.
#
# Por que existe: los checkpoints rw_* y gdro_* de pretrained_models/ son
# heredados del proyecto original, y de ERM ya se reentrenaron los cinco niveles
# (erm_<c>_clean). Esa mezcla se notaba: en Waterbirds c=95 el ERM heredado da
# 71.96 de worst-group y el reentrenado 69.42, 2.5 puntos menos, mientras que en
# 50, 625, 75 y 875 los dos coinciden dentro de 0.42. Como el finetuning de la
# tabla corre sobre los backbones reentrenados, comparar su columna contra los
# e2e heredados no es limpio justo en el nivel mas interesante.
#
# Recetas, leidas de los log.txt de las corridas originales en el archivo:
#
#   metodo  perdida     sampler  lr      wd      nombre en el archivo
#   ERM     erm         no       1e-3    1e-4    erm_<c>
#   RW      erm         si       1e-3    1e-4    rw_erm_<c>
#   GDRO    group_dro   si       1e-05   1.0     gdro_<c>
#
# El checkpoint se copia como <metodo>_<nivel>_clean_<semilla>.pth, con el sufijo
# clean a proposito: sobreescribir rw_<c>_<semilla>.pth borraria el heredado, que
# es el que reproduce los numeros publicados.
#
# Submit with:
#   sbatch --array=0-5%4 scripts/e2e_base.sh CUB 95          # RW y GDRO
#   sbatch --array=0-2   scripts/e2e_base.sh CUB 95 erm      # solo un metodo
#   sbatch --array=0-5%4 scripts/e2e_base.sh MNISTCIFAR 0.9
#
# Sin tercer argumento son 6 tareas: 0-2 RW y 3-5 GDRO, una semilla cada una.
# Con un metodo explicito son 3 tareas, una por semilla.
#
#SBATCH --job-name=e2e_base
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): baselines end-to-end ERM/RW/GDRO reentrenados sobre la copia actual del dataset, para que la comparacion contra los metodos de ultima capa use el mismo backbone."
# Entrena la red completa. Maximo observado en gdro_e2e.sh: 13 h 29 en 9
# corridas, de ahi las 18 h. El backfill solo adelanta un trabajo si cabe entero
# antes del siguiente planificado, asi que no conviene pedir 24 h por costumbre.
#SBATCH -t 18:00:00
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
# 3 CPUs y no 6: el tope de 16 de ialab-low se agota en cores, no en hilos, y
# medido en 390 corridas bajar de 6 a 3 no costo tiempo.
#SBATCH --cpus-per-task=3
# Entrena la red completa: pico medido en Waterbirds 37.6G (job 20453).
#SBATCH --mem=48G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
source scripts/dataset_config.sh

DATASET="${1:?falta el dataset}"
LEVEL="${2:?falta el nivel de correlacion}"
SOLO="${3:-}"
configure "$DATASET"

case "$DATASET" in
  CUB)        TARGET="waterbird_complete${LEVEL}" ;;
  MNISTCIFAR) CONF="$LEVEL" ;;
  *) echo "$DATASET no tiene barrido propio aqui; usa scripts/e2e_corr.sh" >&2; exit 1 ;;
esac

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SEED="${SEEDS[$((TASK % 3))]}"

if [ -n "$SOLO" ]; then
  METHOD="$SOLO"
else
  METHOD=$([ "$((TASK / 3))" -eq 0 ] && echo rw || echo gdro)
fi

case "$METHOD" in
  erm)  LOSS=erm;       RW_FLAG="";                  LR=1e-3;  WD=1e-4; BAL=none ;;
  rw)   LOSS=erm;       RW_FLAG="--reweight_groups"; LR=1e-3;  WD=1e-4; BAL=rw   ;;
  gdro) LOSS=group_dro; RW_FLAG="--reweight_groups"; LR=1e-05; WD=1.0;  BAL=rw   ;;
  *) echo "metodo desconocido: $METHOD (erm, rw, gdro)" >&2; exit 1 ;;
esac

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

EXP="e2e.${METHOD}__c-${LEVEL}__bal-${BAL}__frac-1.0__wd-${WD}__lr-${LR}__ep-${EPOCHS_E2E}"
LOGDIR="results/${RESULTS}/${EXP}/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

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
  --loss_type "$LOSS" \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --save_best \
  --save_last \
  --num_workers 3 \
  $RW_FLAG

cp "${LOGDIR}/best_model.pth" \
   "pretrained_models/${RESULTS}/${METHOD}_${LEVEL}_clean_${SEED}.pth"
echo "Finished e2e ${METHOD} ${DATASET} c=${LEVEL} seed=${SEED} lr=${LR} wd=${WD}"
