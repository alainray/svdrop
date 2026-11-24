#!/bin/bash
# Etapa 2 del DCI: disentanglement, completeness e informativeness.
#
# Consume lo que deja scripts/pca_reps.sh y no toca el backbone, asi que no pide
# GPU: el GradientBoostingClassifier de sklearn es de un solo hilo y corre en CPU.
# Estar separado de la etapa 1 permite recalcular el DCI con otros
# hiperparametros del GBT sin volver a extraer features.
#
# Deja un npz por corrida en dci_pca/ y un CSV de una fila en results/, para que
# dos tareas del mismo array no se pisen escribiendo el mismo archivo. Juntarlos
# despues es un concat.
#
# Submit with:
#   sbatch --array=0-8%4 scripts/dci_pca.sh CelebA 0.5
#   sbatch --array=0-8%4 scripts/dci_pca.sh civilcomments 0.9
#   sbatch --array=0-8%4 scripts/dci_pca.sh CelebA 0.5 200   # truncar a k=200
#   sbatch --export=ALL,GBT_JSON='{"n_estimators":50}' --array=0-8%4 scripts/dci_pca.sh CelebA 0.5
#
# 9 tareas = 3 metodos x 3 semillas. tarea/3 elige el metodo, tarea%3 la semilla.
#
#SBATCH --job-name=dci_pca
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): etapa 2 del analisis DCI, metricas de disentanglement, completeness e informativeness sobre las features de PCA de las variantes de correlacion de CelebA y CivilComments."
# El GBT sobre ~160 mil ejemplos y 50 dimensiones es lo que manda aqui. Medido en
# la calibracion (jobs 38445 y 38446): CelebA 8 min 28 con pico de 419M,
# civilcomments 17 min 42 con pico de 574M. O sea nada de memoria --la matriz de
# importancias es de 50x2-- y bastante menos tiempo del que parecia.
#SBATCH -t 01:30:00
#SBATCH -o /workspace1/asoto/araymond/svdrop/exp_logs/%x_%A_%a.out
#SBATCH -e /workspace1/asoto/araymond/svdrop/exp_logs/%x_%A_%a.err
#SBATCH --chdir=/workspace1/asoto/araymond/svdrop
#SBATCH --partition=ialab-low
#SBATCH --qos=regular
#SBATCH --account=default-account
#SBATCH --nodelist=ventress
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Sin --gres: esto no usa GPU, y pedir una se la quitaria a los entrenamientos.
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"

DATASET="${1:?falta el dataset (CUB, CelebA o civilcomments)}"
LEVEL="${2:?falta el nivel de correlacion}"
# Tercer argumento opcional: usar solo las K primeras direcciones de la
# proyeccion guardada. Sin el, se usan todas las que dejo la etapa 1.
K="${3:-}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
METHODS=(erm rw_erm gdro)
SEED="${SEEDS[$((TASK % 3))]}"
METHOD="${METHODS[$((TASK / 3))]}"

"$PYTHON" analysis/dci_from_pca.py \
  --pca_root pca_reps \
  --out_root dci_pca \
  --dataset "$DATASET" \
  --level "$LEVEL" \
  --method "$METHOD" \
  --seed "$SEED" \
  --out_csv results/dci_corr.csv \
  --gbt_json "${GBT_JSON:-{\}}" \
  ${K:+--k "$K"}

echo "Finished dci_pca ${DATASET} c=${LEVEL} ${METHOD} seed=${SEED}"
