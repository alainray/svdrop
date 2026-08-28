#!/bin/bash
# rho = corr(s_hat, c_hat) sobre distribuciones balanceadas, para ERM, RW y GDRO.
#
# rho mide cuan distinguibles son, como funciones sobre estos datos, "predecir la
# clase" y "predecir el atributo espurio". Es la pieza que falta entre completeness
# (medida) y worst-group (el objetivo): si la clase se lee de pocas direcciones y
# lo espurio tambien, esas direcciones se solapan, rho sube, y separar ambas
# componentes exige una norma que escala como 1/(1-rho^2). Bajar completeness es
# lo que abre espacio para que rho baje.
#
# Se mide sobre submuestreos balanceados de train y de val. Sobre la distribucion
# de entrenamiento, y y a coinciden una fraccion c_A de las veces por construccion
# del dataset, asi que rho medido ahi refleja el dataset y no la representacion.
#
# Predicciones falsables:
#   1. rho crece con c_A dentro de cada dataset.
#   2. rho(GDRO) < rho(ERM) en los datasets donde completeness(GDRO) < completeness(ERM).
#
# Submit with:
#   sbatch --array=0-8%4 scripts/rho_sweep.sh MNISTCIFAR 0.9
#   sbatch --array=0-8%4 scripts/rho_sweep.sh CelebA
#
# 9 tareas = 3 metodos x 3 semillas. tarea/3 elige el metodo, tarea%3 la semilla.
#
# Waterbirds queda fuera a proposito: solo el ERM tiene backbone reentrenado sobre
# la generacion forest2water3 que hay en disco (erm_<c>_clean). Los gdro_* y rw_*
# heredados salen de forest2water2, otra generacion del dataset, y compararlos
# contra el ERM limpio mezclaria el efecto del metodo con el de la regeneracion.
#
#SBATCH --job-name=rho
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
#SBATCH --mem=20G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
source scripts/dataset_config.sh

DATASET="${1:?falta el dataset}"
CORR="${2:-}"
configure "$DATASET"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SEED="${SEEDS[$((TASK % 3))]}"

# El nombre del checkpoint de reweighting no es el mismo en todos los datasets.
case "$((TASK / 3))" in
  0) METHOD=erm ;;
  1) METHOD=$([ "$DATASET" = "MNISTCIFAR" ] && echo reweight || echo rw) ;;
  2) METHOD=gdro ;;
  *) echo "tarea fuera de rango: $TASK" >&2; exit 1 ;;
esac

case "$DATASET" in
  MNISTCIFAR)
    CORR="${CORR:-0.9}"; CONF="$CORR"
    CKPT="pretrained_models/MNISTCIFAR/${METHOD}_${CORR}_SEED.pth" ;;
  CelebA)
    CORR=std
    CKPT="pretrained_models/CelebA/${METHOD}_SEED.pth" ;;
  MultiNLI|civilcomments)
    CORR=std
    CKPT="pretrained_models/${DATASET}/${METHOD}_0.9_SEED.pth" ;;
  *) echo "sin backbones de RW/GDRO para $DATASET" >&2; exit 1 ;;
esac

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

LOGDIR="results/${RESULTS}/rho/${METHOD}_c-${CORR}/model_outputs_${SEED}"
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
  --pretrained_path "${CKPT/SEED/$SEED}"

echo "Finished rho ${DATASET} c=${CORR} method=${METHOD} seed=${SEED}"
