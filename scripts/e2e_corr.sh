#!/bin/bash
# Baselines end-to-end (ERM, RW, GDRO) sobre las variantes de correlacion de
# CelebA y CivilComments generadas por analysis/make_{celeba,civil}_corr.py.
#
# La Tabla 1 del paper barre la correlacion solo en MNIST-CIFAR y Waterbirds; los
# otros tres datasets aparecen con un unico nivel. Esto la completa en dos de
# ellos, y es un aporte por si mismo, aparte de servir de insumo al analisis de
# representacion.
#
# Las variantes mantienen fijos N, el prior de clase, y los splits de validacion y
# test. Lo unico que cambia entre niveles es la composicion por grupo del train.
#
# AVISO: en CivilComments el nivel etiquetado 0.9 tiene correlacion real 0.88. El
# techo manteniendo los dos grupos desalineados sobre 2000 ejemplos es 0.879; la
# etiqueta existe para que las curvas de los tres datasets sean superponibles.
#
# Submit with:
#   sbatch --array=0-8%4 scripts/e2e_corr.sh CelebA 0.5
#   sbatch --mem=64G -t 14:00:00 --array=0-8%4 scripts/e2e_corr.sh civilcomments 0.9
#
# CivilComments necesita su propio -t: son 5 epocas de BERT y no 51 de ResNet, y
# el #SBATCH de abajo esta calibrado sobre CelebA. Medido en la corrida 25663_0,
# c=0.0 semilla 111 con poca competencia en el nodo: 7 h 16 de entrenamiento mas
# la carga. Con las 14 h queda margen para el peor caso de concurrencia, que en
# CelebA llego a degradar una corrida 1.8x.
#
# 9 tareas = 3 metodos x 3 semillas. tarea/3 elige el metodo, tarea%3 la semilla.
#
# CPUs: 3 y no 6. ialab-low tiene MaxCPUsPerNode=16 para toda la particion, no
# por usuario, asi que el nodo se llena mucho antes de quedarse sin GPUs. Con 6
# solo entraban dos tareas nuestras; con 3 entran cuatro y se alcanza el throttle
# del array. --num_workers va igualado al numero de CPUs para no sobresuscribir.
#
#SBATCH --job-name=e2e_corr
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): baselines ERM/RW/GDRO end-to-end sobre las variantes de correlacion de CelebA y CivilComments, generadas a N fijo, para extender el barrido de correlacion a esos dos datasets."
# Limite ajustado al tiempo real. El backfill de SLURM solo adelanta un
# trabajo si cabe entero antes del siguiente planificado, asi que pedir 24 h
# por costumbre lo excluye de cualquier hueco. Tipico: 7 h 02.
#
# 12 h y no 9 porque el tiempo por tarea depende de cuantas corren a la vez. Con
# cuatro en ventress una corrida se fue a 15 min/epoca contra los 8 de una tarea
# sola, y 24743_4 murio por limite en la epoca 36 de 51; en su .err aparece
# `could not unlink the shared memory file`, o sea presion de /dev/shm entre los
# workers de los cuatro trabajos. 12 h cubre el peor caso observado.
#SBATCH -t 12:00:00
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
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
source scripts/dataset_config.sh

DATASET="${1:?falta el dataset}"
LEVEL="${2:?falta el nivel de correlacion}"
configure "$DATASET"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SEED="${SEEDS[$((TASK % 3))]}"

# Recetas del paper, leidas de run_configs/. RW es la perdida ERM con sampler
# ponderado; GDRO es group_dro, tambien con sampler.
case "$DATASET" in
  CelebA)
    META="c-${LEVEL}"
    case "$((TASK / 3))" in
      0) METHOD=erm;  LOSS=erm;       RW_FLAG="";                 LR=1e-4;   WD=1e-4 ;;
      1) METHOD=rw;   LOSS=erm;       RW_FLAG="--reweight_groups"; LR=1e-05; WD=0.1  ;;
      2) METHOD=gdro; LOSS=group_dro; RW_FLAG="--reweight_groups"; LR=1e-05; WD=0.1  ;;
      *) echo "tarea fuera de rango: $TASK" >&2; exit 1 ;;
    esac ;;
  civilcomments)
    META="all_data_with_identities_c-${LEVEL}.csv"
    # Aqui las tres recetas comparten lr y wd; solo cambian perdida y sampler.
    case "$((TASK / 3))" in
      0) METHOD=erm;  LOSS=erm;       RW_FLAG="";                 LR=1e-05; WD=0.01 ;;
      1) METHOD=rw;   LOSS=erm;       RW_FLAG="--reweight_groups"; LR=1e-05; WD=0.01 ;;
      2) METHOD=gdro; LOSS=group_dro; RW_FLAG="--reweight_groups"; LR=1e-05; WD=0.01 ;;
      *) echo "tarea fuera de rango: $TASK" >&2; exit 1 ;;
    esac ;;
  *) echo "sin variantes de correlacion para $DATASET" >&2; exit 1 ;;
esac

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

BAL=$([ -n "$RW_FLAG" ] && echo rw || echo none)
EXP="e2e.${METHOD}__c-${LEVEL}__bal-${BAL}__frac-1.0__wd-${WD}__lr-${LR}__ep-${EPOCHS_E2E}"
LOGDIR="results/${RESULTS}/${EXP}/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

"$PYTHON" run_expt.py \
  -s confounder \
  -d "$DATASET_ARG" \
  -t "$TARGET" \
  -c "$CONF" \
  --root_dir ../datasets \
  --metadata_csv_name "$META" \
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

# El checkpoint se deja con el nombre que consumen los analisis de representacion
# y los barridos de finetuning.
cp "${LOGDIR}/best_model.pth" "pretrained_models/${RESULTS}/${METHOD}_c-${LEVEL}_${SEED}.pth"
echo "Finished ${METHOD} ${DATASET} c=${LEVEL} seed=${SEED} lr=${LR} wd=${WD}"
