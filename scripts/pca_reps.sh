#!/bin/bash
# Etapa 1 del DCI: features congeladas proyectadas a PCA (k=50).
#
# Separada del calculo del DCI a proposito. Esto necesita GPU y es lo caro
# --pasar el dataset entero por el backbone--, mientras que scripts/dci_pca.sh es
# CPU puro y es lo que se va a querer recalcular si cambian los hiperparametros
# del GBT. Rehacer las features cada vez seria tirar horas de GPU.
#
# Deja pca_reps/<dataset>/<metodo>_c-<nivel>/seed_<semilla>/{basis,train,test}.pt
#
# k se elige por dataset, para que las direcciones retenidas expliquen cerca del
# 90% de la varianza: CUB y CelebA 200, MNISTCIFAR, MultiNLI y civilcomments 50.
# Lo resuelve K_POR_DATASET en analysis/make_pca_reps.py; se puede forzar con --k.
# Los *_old del archivo son las versiones a k=50 de CUB y CelebA, que quedan en
# 66% y 60% de varianza: son las superadas, no las publicadas.
#
# Ojo: el k del dataset original NO sirve para sus variantes de correlacion. Las
# de CelebA tienen la mitad de los ejemplos de train (80614 contra 162770, porque
# el generador fija N en el que permite el nivel mas exigente), el espectro queda
# mas plano y hacen falta mas direcciones para la misma varianza. Por eso basis.pt
# guarda el espectro completo de las D direcciones: con eso, elegir k es una
# decision posterior y la etapa 2 lo trunca con su propio --k, sin reextraer nada.
#
# Submit with:
#   sbatch --array=0-8%4 scripts/pca_reps.sh CelebA 0.5
#   sbatch --array=0-8%4 scripts/pca_reps.sh civilcomments 0.9
#   sbatch --array=0-8%4 scripts/pca_reps.sh CelebA 0.5 400   # k explicito
#
# 9 tareas = 3 metodos x 3 semillas. tarea/3 elige el metodo, tarea%3 la semilla.
#
#SBATCH --job-name=pca_reps
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): etapa 1 del analisis DCI, proyeccion a PCA de las features congeladas de ERM/RW/GDRO en las variantes de correlacion de CelebA y CivilComments."
# Medido en la calibracion con k=50 (jobs 38267 y 38268): CelebA 10 min 34, pico
# 3.46G sobre 80614 ejemplos de train; civilcomments 14 min 46, pico 3.05G sobre
# 164332. Lo que manda es pasar el dataset por el backbone, no la PCA, asi que
# k=200 no cambia mucho. La hora y los 12G son ~4x de margen. Pedir mas estorba
# al backfill, que solo adelanta un trabajo si cabe entero antes del siguiente
# planificado.
#SBATCH -t 01:00:00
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
#SBATCH --mem=12G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"

DATASET="${1:?falta el dataset (CUB, CelebA o civilcomments)}"
LEVEL="${2:?falta el nivel de correlacion}"
# Tercer argumento opcional: k de la proyeccion. Sin el, el de K_POR_DATASET.
K="${3:-}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
METHODS=(erm rw gdro)
SEED="${SEEDS[$((TASK % 3))]}"
METHOD="${METHODS[$((TASK / 3))]}"

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

mkdir -p pca_reps exp_logs/_scratch

# -s, -d, -t y -c son obligatorios en el parser compartido con run_expt.py, pero
# los sobreescribe --pca_dataset; de ahi los placeholder.
"$PYTHON" analysis/make_pca_reps.py \
  -s confounder -d CUB -t placeholder -c placeholder \
  --root_dir ../datasets \
  --log_dir exp_logs/_scratch \
  --num_workers 3 \
  --pca_dataset "$DATASET" \
  --level "$LEVEL" \
  --method "$METHOD" \
  --pca_seed "$SEED" \
  --out_root pca_reps \
  ${K:+--k "$K"}

echo "Finished pca_reps ${DATASET} c=${LEVEL} ${METHOD} seed=${SEED}"
