#!/bin/bash
# Alineamiento de las cabezas con las sondas espuria y de clase (Figura 1).
#
# Una tarea por semilla: extrae las features congeladas del backbone ERM del
# nivel, ajusta las dos sondas sobre la validacion balanceada y proyecta todas las
# cabezas que viven en esas features. Ver el docstring de analysis/alignment.py
# para las convenciones, incluida la regla de signo que reemplaza al SIGN_MAP.
#
# Necesita GPU solo para extraer las features; el resto es algebra lineal. Correr
# DESPUES de scripts/erm_ft.sh, porque la cabeza ERM-FT es uno de los theta.
#
# Submit with:
#   sbatch --array=0-2 scripts/alignment.sh CUB 95
#   sbatch --mem=36G --array=0-2 scripts/alignment.sh CelebA 0.5
#   sbatch --mem=64G --array=0-2 scripts/alignment.sh MultiNLI std
#
#SBATCH --job-name=alignment
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): proyeccion de las cabezas sobre las direcciones espuria y de clase, insumo de la Figura 1."
#SBATCH -t 01:30:00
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

DATASET="${1:?falta el dataset}"
LEVEL="${2:-std}"
[ "$DATASET" = CUB ] && [ "$LEVEL" = std ] && LEVEL=95
[ "$DATASET" = MultiNLI ] && LEVEL=std

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SEED="${SEEDS[$TASK]}"

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"
mkdir -p alignment exp_logs/_scratch

# -s, -d, -t y -c son obligatorios en el parser compartido con run_expt.py pero
# los pisa --align_dataset; de ahi los placeholder.
"$PYTHON" analysis/alignment.py \
  -s confounder -d CUB -t placeholder -c placeholder \
  --root_dir ../datasets \
  --log_dir exp_logs/_scratch \
  --num_workers 3 \
  --align_dataset "$DATASET" \
  --level "$LEVEL" \
  --align_seed "$SEED" \
  --out_root alignment \
  --out_csv results/alignment.csv

echo "Finished alignment ${DATASET} c=${LEVEL} seed=${SEED}"
