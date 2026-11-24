#!/bin/bash
# ERM-FT: la cabeza reajustada con perdida ERM, sin balanceo ni sampler.
#
# Falta en el protocolo B, que tiene SUBG-FT, GDRO+, RW-FT y GDRO-FT pero ningun
# metodo con el conjunto de train completo y sin reponderar. El Reviewer 3 la pide
# como control de alineamiento: es la unica cabeza que comparte con GDRO-FT el lr,
# el weight decay, las epocas y el conjunto de datos, asi que la diferencia de
# proyeccion entre las dos no mezcla el efecto del metodo con el de la norma.
#
# Mismo lr, wd y epocas que GDRO-FT en cada dataset (dataset_config.sh), cuerpo en
# eval (bn-eval) y seleccion val_worst. Las dos variantes de head_split: la cabeza
# sobre train, y sobre la mitad de la validacion con la otra mitad eligiendo.
#
# Deja resultados en el mismo esquema de nombres del protocolo B, con bal-none:
#   ft.erm.erm__c-<nivel>__src-<train|val>__bal-none__frac-1.0__wd-<wd>__lr-<lr>__ep-<N>__bn-eval
#
# Submit with:
#   sbatch --array=0-5%4 scripts/erm_ft.sh CUB 95
#   sbatch --mem=36G --array=0-5%4 scripts/erm_ft.sh CelebA 0.5
#   sbatch --mem=64G --array=0-5%4 scripts/erm_ft.sh MultiNLI
#
# 6 tareas = 2 splits x 3 semillas. tarea/3 elige el split y tarea%3 la semilla.
# Memoria: 20G cubre CUB y MNIST-CIFAR; pasar --mem para civilcomments 32G,
# CelebA 36G, MultiNLI 64G, igual que ft_table1.sh.
#
#SBATCH --job-name=erm_ft
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): cabeza ERM-FT sobre features ERM congeladas, el control de alineamiento que comparte lr, weight decay y datos con GDRO-FT."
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
configure "$DATASET"

case "$DATASET" in
  CUB)
    [ "$LEVEL" = std ] && LEVEL=95
    TARGET="waterbird_complete${LEVEL}"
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
    [ "$LEVEL" = std ] || { echo "MultiNLI solo tiene el nivel original" >&2; exit 1; } ;;
esac

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SPLITS=(train val)
SEED="${SEEDS[$((TASK % 3))]}"
SRC="${SPLITS[$((TASK / 3))]}"

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

EXP="ft.erm.erm__c-${LEVEL}__src-${SRC}__bal-none__frac-1.0__wd-${WD_FT}__lr-${LR}__ep-${EPOCHS_FT}__bn-eval"
LOGDIR="results/${RESULTS}/${EXP}/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

# Sin --reweight_groups y sin --balance_groups: eso es lo que la distingue de
# RW-FT y de SUBG-FT. Todo lo demas identico a GDRO-FT salvo la perdida.
"$PYTHON" run_expt.py \
  -s confounder \
  -d "$DATASET_ARG" \
  -t "$TARGET" \
  -c "$CONF" \
  --root_dir ../datasets \
  --metadata_csv_name "$METADATA" \
  --lr "$LR" \
  --batch_size "$BS" \
  --weight_decay "$WD_FT" \
  --model "$MODEL" \
  --use_bert_params 1 \
  --n_epochs "$EPOCHS_FT" \
  --loss_type erm \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --save_best \
  --finetune \
  --cache_features \
  --head_split "$SRC" \
  --num_workers 3 \
  --pretrained_path "${PRETRAIN/SEED/$SEED}"

echo "Finished ${EXP} seed=${SEED}"
