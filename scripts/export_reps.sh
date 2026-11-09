#!/bin/bash
# Exporta las representaciones de ERM, RW y GDRO para compartirlas con un coautor.
#
# Un solo trabajo que recorre los dos datasets con barrido de correlacion, los
# cinco niveles de cada uno, los tres metodos y las tres semillas, y guarda las
# features de train, val y test junto con las etiquetas de clase y de grupo.
# Deja un zip por dataset en exports/.
#
# Se manda a ialab-low-unlimit porque ialab-low tiene MaxCPUsPerNode=16 para toda
# la particion y suele estar tomado. La QoS long solo deja 1 trabajo corriendo,
# que es justo lo que esto es.
#
# OJO con el limite de tiempo: el backfill solo adelanta un trabajo si cabe entero
# antes del siguiente planificado. Conviene calcular la ventana en el momento de
# enviar en vez de fijar un valor grande:
#
#   squeue -w ventress -t R -o "%e"     # cuando se libera el nodo
#   sbatch -t <ventana menos margen> scripts/export_reps.sh
#
# Submit with:
#   sbatch --partition=ialab-low-unlimit --qos=long -t 04:00:00 scripts/export_reps.sh
#
#SBATCH --job-name=export_reps
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): exportacion de las representaciones de ERM, RW y GDRO para compartirlas con un coautor que hara el analisis de las features."
#SBATCH -t 04:00:00
#SBATCH -o /workspace1/asoto/araymond/svdrop/exp_logs/%x_%j.out
#SBATCH -e /workspace1/asoto/araymond/svdrop/exp_logs/%x_%j.err
#SBATCH --chdir=/workspace1/asoto/araymond/svdrop
#SBATCH --partition=ialab-low-unlimit
#SBATCH --qos=long
#SBATCH --account=default-account
#SBATCH --nodelist=ventress
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"
mkdir -p exports

for DS in CUB MNISTCIFAR; do
  echo "########## $DS ##########"
  "$PYTHON" analysis/export_representations.py \
    -s confounder -d CUB -t placeholder -c placeholder \
    --root_dir ../datasets \
    --model resnet50 \
    --log_dir exports/_scratch \
    --num_workers 6 \
    --export_dataset "$DS" \
    --out_dir exports
done

ls -lh exports/*.zip
echo "Finished export"
