#!/bin/bash
# SUBG-FT y GDRO+ sobre features congeladas del ERM, con el conjunto que reajusta
# la cabeza como palanca explicita.
#
# Cuatro metodos por dataset, que son el producto de dos ejes:
#
#              | cabeza ERM   | cabeza GDRO
#   -----------+--------------+-------------
#   train      | SUBG-FT(tr)  | GDRO+(tr)
#   val        | SUBG-FT(val) | GDRO+(val)
#
# En ambos casos el split que entrena la cabeza se submuestrea al tamano del
# grupo menor. Con `val` se parte la validacion por la mitad: una mitad,
# balanceada, entrena; la otra selecciona el modelo. Ver head_split.py para el
# detalle, incluida la fase 2 de DFR que esto deliberadamente no reproduce.
#
# Los hiperparametros son los de las corridas DFR del paper, leidos de
# run_configs/<dataset>/erm_dfr* y erm_dfr_gdro*. Lo unico que cambia respecto
# de aquellas es bn-eval (el cuerpo congelado corre en eval) y que --normalize
# ahora estandariza cada dimension, como el StandardScaler de DFR, en vez de
# normalizar cada ejemplo entre dimensiones.
#
# --reweight_groups se deja fuera a proposito: tras el submuestreo los grupos ya
# tienen el mismo tamano, asi que el sampler ponderado no haria nada y solo
# anadiria una fuente de ruido.
#
# Submit with:
#   sbatch --array=0-11%4 scripts/subg_ft.sh CUB
#   sbatch --array=0-11%4 scripts/subg_ft.sh CUB 875           # otra correlacion
#   sbatch --array=0-11%4 scripts/subg_ft.sh MNISTCIFAR 0.5
#
# 12 tareas = 4 metodos x 3 semillas. tarea/3 elige el metodo, tarea%3 la semilla.
#
# El segundo argumento, opcional, es el nivel de correlacion: 95, 875, 75, 625 o 50
# en Waterbirds; 0.9, 0.75, 0.5, 0.25 o 0.0 en MNIST-CIFAR. Cambia el dataset que se
# carga y el backbone del que salen las features. CelebA, MultiNLI y civilcomments
# tienen un solo nivel, asi que ahi no aplica.
#
# En Waterbirds solo existe backbone limpio para 95; los demas niveles necesitan
# antes scripts/erm_clean.sh, porque los erm_50..erm_875 heredados se entrenaron
# sobre otra generacion del dataset.
#
# Memoria: 20G por defecto, que cubre Waterbirds (pico medido 6.7G) y MNIST-CIFAR
# (2.3G). Los otros tres datasets no caben y hay que pasar --mem en la linea de
# sbatch, porque un #SBATCH no puede depender del argumento:
#
#   civilcomments  pico 21.9G  ->  sbatch --mem=32G ...
#   CelebA         pico 25.4G  ->  sbatch --mem=36G ...
#   MultiNLI       pico 49.2G  ->  sbatch --mem=64G ...
#
# El pico esta dominado por el dataset en memoria, no por las features cacheadas.
#
#SBATCH --job-name=subg_ft
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): SUBG-FT y GDRO+ sobre features congeladas de ERM, con el conjunto que reajusta la cabeza (train o validacion) como palanca explicita."
# Limite ajustado al tiempo real. El backfill de SLURM solo adelanta un
# trabajo si cabe entero antes del siguiente planificado, asi que pedir 24 h
# por costumbre lo excluye de cualquier hueco. Maximo observado: 1 h 00
# en 162 corridas.
#SBATCH -t 03:00:00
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
CORR="${2:-}"
configure "$DATASET"

# Nivel de correlacion: cambia el split que se carga y el backbone que lo produjo.
case "$DATASET" in
  CUB)
    CORR="${CORR:-95}"
    TARGET="waterbird_complete${CORR}"
    PRETRAIN="pretrained_models/CUB/erm_${CORR}_clean_SEED.pth" ;;
  MNISTCIFAR)
    CORR="${CORR:-0.9}"
    CONF="$CORR"
    PRETRAIN="pretrained_models/MNISTCIFAR/erm_${CORR}_SEED.pth" ;;
  *)
    if [ -n "$CORR" ]; then
      echo "$DATASET tiene un solo nivel de correlacion; no pases el segundo argumento" >&2
      exit 1
    fi
    CORR=std ;;
esac

# Receta DFR por dataset: lr y wd de la cabeza ERM y de la cabeza GDRO.
case "$DATASET" in
  CUB)           LR_ERM=1e-4;  WD_ERM=1e-4;  LR_GDRO=1e-05; WD_GDRO=1.0  ;;
  CelebA)        LR_ERM=1e-4;  WD_ERM=1e-4;  LR_GDRO=1e-05; WD_GDRO=0.1  ;;
  MNISTCIFAR)    LR_ERM=1e-3;  WD_ERM=1e-4;  LR_GDRO=1e-3;  WD_GDRO=1e-4 ;;
  MultiNLI)      LR_ERM=2e-5;  WD_ERM=0.0;   LR_GDRO=2e-5;  WD_GDRO=0.0  ;;
  civilcomments) LR_ERM=1e-05; WD_ERM=0.01;  LR_GDRO=1e-05; WD_GDRO=0.01 ;;
  *) echo "sin receta DFR para $DATASET" >&2; exit 1 ;;
esac

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SEED="${SEEDS[$((TASK % 3))]}"

case "$((TASK / 3))" in
  0) HEAD=erm;  LOSS=erm;       SPLIT=train; LR=$LR_ERM;  WD=$WD_ERM  ;;
  1) HEAD=erm;  LOSS=erm;       SPLIT=val;   LR=$LR_ERM;  WD=$WD_ERM  ;;
  2) HEAD=gdro; LOSS=group_dro; SPLIT=train; LR=$LR_GDRO; WD=$WD_GDRO ;;
  3) HEAD=gdro; LOSS=group_dro; SPLIT=val;   LR=$LR_GDRO; WD=$WD_GDRO ;;
  *) echo "tarea fuera de rango: $TASK" >&2; exit 1 ;;
esac

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

EXP="ft.erm.${HEAD}__c-${CORR}__src-${SPLIT}__bal-sub__frac-1.0__wd-${WD}__lr-${LR}__ep-${EPOCHS_FT}__bn-eval"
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
  --n_epochs "$EPOCHS_FT" \
  --loss_type "$LOSS" \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --save_best \
  --finetune \
  --normalize \
  --cache_features \
  --head_split "$SPLIT" \
  --balance_groups \
  --num_workers 6 \
  --pretrained_path "${PRETRAIN/SEED/$SEED}"

echo "Finished ${HEAD}-head SUBG-FT ${DATASET} src=${SPLIT} seed=${SEED} lr=${LR} wd=${WD} c=${CORR}"
