#!/bin/bash
# Accuracy del atributo espurio sobre las direcciones de PCA (criterios A/B/C).
#
# Consume lo que deja scripts/pca_reps.sh y no toca el backbone, asi que no pide
# GPU: son regresiones logisticas de sklearn sobre las features ya proyectadas.
#
# El script es reanudable: va escribiendo cada celda (dataset x metodo x semilla)
# en results/pca_attr/pca_attr_parcial.csv con flush y fsync, y al relanzarse
# salta las celdas que ya estan ahi. Por eso una sola tarea, sin array: el estado
# compartido en un archivo no tolera que dos tareas escriban a la vez.
#
# Al terminar vuelca results/pca_attr/tab_pca_attr_seed<semilla>.csv. Copiarlos a
# results/paper/ es un paso aparte, a mano, para no pisar lo publicado sin mirar.
#
# Submit with:
#   sbatch scripts/pca_attr.sh
#
#SBATCH --job-name=pca_attr
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): accuracy del atributo espurio sobre las direcciones de PCA, criterios A/B/C, en los cinco datasets."
# Lo caro es MultiNLI: 206 mil ejemplos de train y 123 mil de test, 12 ajustes por
# celda (10 direcciones sueltas mas todas-10 y todas-k). Medido suelto, el ajuste
# de 50 dimensiones tarda ~10 s, asi que una celda ronda los 2 min y las 18 que
# faltan entran de sobra en una hora. Las 2 h y 8G son ~3x de margen.
#SBATCH -t 02:00:00
#SBATCH -o /workspace1/asoto/araymond/svdrop/exp_logs/%x_%j.out
#SBATCH -e /workspace1/asoto/araymond/svdrop/exp_logs/%x_%j.err
#SBATCH --chdir=/workspace1/asoto/araymond/svdrop
#SBATCH --partition=ialab-low
#SBATCH --qos=regular
#SBATCH --account=default-account
#SBATCH --nodelist=ventress
# Sin --gres: esto no usa GPU, y pedir una se la quitaria a los entrenamientos.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"

# sklearn con BLAS multihilo se pelea consigo mismo en un solo ajuste; atarlo a
# los 4 nucleos pedidos evita que se desborde al resto del nodo.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

mkdir -p results/pca_attr

"$PYTHON" analysis/pca_attr.py results/pca_attr

echo "Finished pca_attr"
