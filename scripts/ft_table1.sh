#!/bin/bash
# Columnas de finetuning de la Tabla 1 con el protocolo B, para un dataset y un
# nivel de correlacion.
#
# Protocolo B: el cuerpo congelado corre en eval (bn-eval) y el conjunto que
# entrena la cabeza es una palanca explicita, igual en todos los datasets. En el
# paper esa eleccion cambiaba segun el dataset --submuestreo aleatorio con frac en
# Waterbirds y MNIST-CIFAR, balanceado sobre train en CelebA, la validacion en
# MultiNLI y CivilComments-- y el cuerpo corria en train(), con BatchNorm
# re-estimandose y dropout activo.
#
# Cuatro metodos, cada uno con la cabeza entrenada desde train y desde val:
#
#   metodo    datos de la cabeza                      perdida   receta
#   SUBG-FT   submuestreo balanceado                  ERM       DFR (erm_dfr)
#   GDRO+     submuestreo balanceado                  GDRO      DFR (erm_dfr_gdro)
#   RW-FT     conjunto completo, sampler ponderado    ERM       erm_rw
#   GDRO-FT   conjunto completo, sampler ponderado    GDRO      erm_gdro
#
# Con `val` la validacion se parte por la mitad: una mitad entrena la cabeza
# (balanceada o ponderada segun el metodo) y la otra elige el modelo. Ver
# head_split.py. El sampler ponderado se construye sobre la mitad ya reescrita
# (feature_cache.py), asi que pondera los grupos de esa mitad.
#
# RW+ no esta: sobre un submuestreo ya balanceado el sampler ponderado no cambia
# nada, asi que en este protocolo RW+ es SUBG-FT.
#
# Los nombres de SUBG-FT y GDRO+ son exactamente los de scripts/subg_ft.sh, para
# reutilizar lo ya corrido con ese script.
#
# Submit with:
#   sbatch --array=0-23%4 scripts/ft_table1.sh CUB 875
#   sbatch --mem=36G --array=0-23%4 scripts/ft_table1.sh CelebA 0.5
#   sbatch --mem=36G --array=0-23%4 scripts/ft_table1.sh CelebA          # original
#   scripts/ft_table1.sh MNISTCIFAR 0.9 --list-missing   # tareas sin resultado
#
# 24 tareas = 4 metodos x 2 splits x 3 semillas: tarea/6 elige el metodo,
# (tarea/3)%2 el split y tarea%3 la semilla.
#
# Niveles: CUB 50 625 75 875 95; MNISTCIFAR 0.0 0.25 0.5 0.75 0.9; CelebA y
# civilcomments `std` (el original) o 0.0 0.25 0.5 0.75 0.9; MultiNLI solo `std`.
#
# Memoria: 20G cubre CUB y MNIST-CIFAR. Pasar --mem: civilcomments 32G, CelebA
# 36G, MultiNLI 64G (picos medidos 21.9, 25.4 y 49.2G).
#
#SBATCH --job-name=ft_t1
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): columnas de finetuning de la Tabla 1 del paper: SUBG-FT, GDRO+, RW-FT y GDRO-FT sobre features congeladas de ERM, cada uno con la cabeza reajustada desde train y desde validacion."
#SBATCH -t 04:00:00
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
#SBATCH --mem=20G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
source scripts/dataset_config.sh

DATASET="${1:?falta el dataset}"
LEVEL="${2:-std}"
MODE="${3:-run}"
# Cuarto argumento opcional: fuerza el weight decay de TODAS las variantes, en vez
# de tomarlo de la receta. Sirve para el brazo lambda=0 de finetuning a lo largo
# de la correlacion. Vacio = receta, que es el comportamiento de siempre.
#
# OJO con la grafia del lr: este script arma el nombre con $LR tal como lo define
# dataset_config.sh, o sea "1e-05" en CUB. El barrido de L2 de Waterbirds uso
# "1e-5", asi que la celda c-95 wd=0 que ya existe vive en
#   ft.erm.gdro__c-95__...__wd-0__lr-1e-5__ep-301__bn-eval
# y lanzarla desde aca crearia un directorio distinto con el MISMO lr. Por eso
# c-95 se excluye del brazo lambda=0.
WD_OVERRIDE="${4:-}"
configure "$DATASET"
# task_config pisa LR; el de finetuning de RW-FT y GDRO-FT se guarda aparte.
LR_FT="$LR"

# Nivel de correlacion: cambia los datos que se cargan y el backbone ERM.
case "$DATASET" in
  CUB)
    [ "$LEVEL" = std ] && LEVEL=95
    TARGET="waterbird_complete${LEVEL}"
    # Backbone reentrenado sobre la generacion del dataset que hay en disco.
    PRETRAIN="pretrained_models/CUB/erm_${LEVEL}_clean_SEED.pth" ;;
  MNISTCIFAR)
    [ "$LEVEL" = std ] && LEVEL=0.9
    CONF="$LEVEL"
    PRETRAIN="pretrained_models/MNISTCIFAR/erm_${LEVEL}_SEED.pth" ;;
  CelebA)
    if [ "$LEVEL" != std ]; then
      METADATA="c-${LEVEL}"
      PRETRAIN="pretrained_models/CelebA/erm_c-${LEVEL}_SEED.pth"
    fi ;;
  civilcomments)
    if [ "$LEVEL" != std ]; then
      METADATA="all_data_with_identities_c-${LEVEL}.csv"
      PRETRAIN="pretrained_models/civilcomments/erm_c-${LEVEL}_SEED.pth"
    fi ;;
  MultiNLI)
    if [ "$LEVEL" != std ]; then
      echo "MultiNLI solo tiene el nivel original" >&2; exit 1
    fi ;;
esac

# Receta DFR (SUBG-FT y GDRO+), la misma de scripts/subg_ft.sh. Las cadenas se
# escriben igual que alli porque forman el nombre del experimento.
case "$DATASET" in
  CUB)           LR_SUB=1e-4;  WD_SUB=1e-4;  LR_SUBG=1e-05; WD_SUBG=1.0  ;;
  CelebA)        LR_SUB=1e-4;  WD_SUB=1e-4;  LR_SUBG=1e-05; WD_SUBG=0.1  ;;
  MNISTCIFAR)    LR_SUB=1e-3;  WD_SUB=1e-4;  LR_SUBG=1e-3;  WD_SUBG=1e-4 ;;
  MultiNLI)      LR_SUB=2e-5;  WD_SUB=0.0;   LR_SUBG=2e-5;  WD_SUBG=0.0  ;;
  civilcomments) LR_SUB=1e-05; WD_SUB=0.01;  LR_SUBG=1e-05; WD_SUBG=0.01 ;;
esac

SEEDS=(111 222 333)
SPLITS=(train val)

# Nombre del experimento y flags de una tarea. Deja EXP, SEED, SRC, LOSS, LR, WD y
# FLAGS listos.
task_config() {
  local task=$1
  SEED="${SEEDS[$((task % 3))]}"
  SRC="${SPLITS[$(((task / 3) % 2))]}"
  case "$((task / 6))" in
    0) HEAD=erm;  LOSS=erm;       BAL=sub; LR=$LR_SUB;  WD=$WD_SUB ;;
    1) HEAD=gdro; LOSS=group_dro; BAL=sub; LR=$LR_SUBG; WD=$WD_SUBG ;;
    # RW-FT y GDRO-FT: el lr y el wd de finetuning de dataset_config.sh, que son
    # los de erm_rw y erm_gdro en run_configs/.
    2) HEAD=erm;  LOSS=erm;       BAL=rw;  LR=$LR_FT; WD=$WD_FT ;;
    3) HEAD=gdro; LOSS=group_dro; BAL=rw;  LR=$LR_FT; WD=$WD_FT ;;
    *) echo "tarea fuera de rango: $task" >&2; exit 1 ;;
  esac
  [ -n "$WD_OVERRIDE" ] && WD="$WD_OVERRIDE"
  if [ "$BAL" = sub ]; then
    FLAGS=(--normalize --balance_groups)
  else
    FLAGS=(--reweight_groups)
  fi
  EXP="ft.erm.${HEAD}__c-${LEVEL}__src-${SRC}__bal-${BAL}__frac-1.0__wd-${WD}__lr-${LR}__ep-${EPOCHS_FT}__bn-eval"
}

if [ "$MODE" = "--list-missing" ]; then
  missing=()
  for t in $(seq 0 23); do
    task_config "$t"
    f="results/${RESULTS}/${EXP}/model_outputs_${SEED}/test.csv"
    rows=$([ -f "$f" ] && echo $(( $(wc -l < "$f") - 1 )) || echo 0)
    [ "$rows" -ge "$EPOCHS_FT" ] || missing+=("$t")
  done
  (IFS=,; echo "${missing[*]}")
  exit 0
fi

task_config "${SLURM_ARRAY_TASK_ID:-0}"

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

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
  --cache_features \
  --head_split "$SRC" \
  --num_workers 3 \
  --pretrained_path "${PRETRAIN/SEED/$SEED}" \
  "${FLAGS[@]}"

echo "Finished ${EXP} seed=${SEED}"
