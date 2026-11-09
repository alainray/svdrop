#!/bin/bash
# ERM en Waterbirds-95 con SIGReg (LeJEPA) como tarea auxiliar.
#
# Baseline nuevo: el regularizador empuja las features hacia una gaussiana
# isotropica sin usar etiquetas de ningun tipo, asi que respeta el nicho del
# metodo. Motivacion en sigreg.py; el analisis de direcciones mostro que una sola
# componente principal se lleva el 27.65% de la varianza y casi toda la senal de
# ambas sondas, y la isotropia es lo contrario de eso.
#
# LIMITACION MEDIDA: con el batch de 64 que fija la receta del paper, el
# estadistico de Epps-Pulley solo distingue la anisotropia real del nulo por un
# factor 2.4 (a batch 1024 seria 22). La senal por paso es debil, asi que la
# rejilla de lambda llega hasta 1.0, donde el termino ya domina la perdida.
#
# La metrica de exito NO es el espectro de varianza --una sonda lineal es
# invariante al blanqueo-- sino corr(s_hat, c_hat) de direction_selectivity.py,
# hoy 0.935.
#
# Submit with:
#   sbatch --array=0-14%4 scripts/erm_sigreg.sh
#
# 15 tareas = 5 lambdas x 3 semillas. tarea/3 elige lambda, tarea%3 la semilla.
#
#SBATCH --job-name=erm_sigreg
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): ERM en Waterbirds con SIGReg (LeJEPA) como tarea auxiliar, para ver si regularizar la isotropia de la representacion evita la memorizacion de grupos."
# Limite ajustado al tiempo real. El backfill de SLURM solo adelanta un
# trabajo si cabe entero antes del siguiente planificado, asi que pedir 24 h
# por costumbre lo excluye de cualquier hueco. Maximo observado: 4 h 28
# en 15 corridas.
#SBATCH -t 07:00:00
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
#SBATCH --cpus-per-task=4
# Declarar --mem explicitamente. Sin esta linea el job hereda el DefMemPerGPU de
# ialab-low (20G) como peticion por GPU, y Slurm la rechaza contra el
# MaxMemPerNode de la particion: el job queda PENDING con Reason=MaxMemPerLimit
# indefinidamente, aunque 20G este muy por debajo del tope de 80G y el nodo este
# vacio. Con --mem la peticion pasa a ser por nodo y entra a cola normal.
#
# 36G y no 20G porque esto entrena la red completa, no una cabeza sobre features
# cacheadas: el pico medido de un ERM end-to-end en Waterbirds es 27.1G
# (jobs 20689 y 20690).
#SBATCH --mem=36G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"

SEEDS=(111 222 333)
TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEED="${SEEDS[$((TASK % 3))]}"
LAMBDAS=(0 0.01 0.05 0.2 1.0)
LAM="${LAMBDAS[$((TASK / 3))]}"
CORR=95
WD=1e-04
# El checkpoint por defecto conserva el nombre que ya consumen los otros scripts.
TAG="sigreg${LAM}"

EXP="e2e.erm__c-${CORR}__bal-none__frac-1.0__wd-${WD}__lr-1e-3__ep-301__sigreg-${LAM}"
LOGDIR="results/CUB/${EXP}/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

"$PYTHON" run_expt.py \
  -s confounder \
  -d CUB \
  -t "waterbird_complete${CORR}" \
  -c forest2water2 \
  --root_dir ../datasets \
  --metadata_csv_name "metadata.csv" \
  --lr 1e-03 \
  --batch_size 64 \
  --weight_decay "$WD" \
  --model resnet50 \
  --n_epochs 301 \
  --loss_type erm \
  --sigreg_lambda "$LAM" \
  --sigreg_slices 1024 \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --save_best \
  --save_last \
  --num_workers 4

# Stage the selected checkpoint under the name the finetuning scripts expect.
cp "${LOGDIR}/best_model.pth" "pretrained_models/CUB/erm_${CORR}_${TAG}_${SEED}.pth"
echo "Finished seed ${SEED} sigreg_lambda=${LAM}; staged pretrained_models/CUB/erm_${CORR}_${TAG}_${SEED}.pth"
