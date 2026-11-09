#!/bin/bash
# Weight-decay ablation for GDRO-FT on Waterbirds-95, second pass.
#
# The first pass swept eight lambdas over 3001 epochs and settled two things:
# the peak sits around epoch 300 and then decays, so the paper's 301-epoch budget
# was not truncated; and nothing below 1e-3 is distinguishable from 0, because
# with lr=1e-5 the L2 term is numerically invisible there. So this pass keeps the
# range that can actually matter and goes back to the paper's budget.
#
# Everything else stays as the paper had it: SGD with momentum 0.9 at a constant
# lr of 1e-5, batch 64, and 301 epochs, which is what the ERM backbone was
# trained for. The weight decay is the only knob being swept, and the BatchNorm
# fix the only other change.
#
# It also runs on the backbone retrained by wb95_erm_clean.sh, so backbone, head,
# validation and test all come from the same generation of the dataset.
#
# One (lambda, seed) pair per array task, one GPU per task, assigned by SLURM.
# Never set CUDA_VISIBLE_DEVICES here, and never run several trainings inside one
# allocation: both put work on GPUs the scheduler did not hand to this job.
#
# The lambda grid can be overridden as the first argument, so an extra range can
# be swept without touching the script:
#
#   sbatch --array=0-14%4 scripts/wb95_lambda2.sh              # rejilla por defecto
#   sbatch --array=0-14%4 scripts/wb95_lambda2.sh "3 4 5 7 10" # otra rejilla
#
# The array must have 3 tasks per lambda (one per seed).
#
#SBATCH --job-name=wb95_lambda2
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): ablacion de weight decay en GDRO-FT sobre Waterbirds, segunda pasada con valores mas altos."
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

set -euo pipefail

ROOT=/workspace1/asoto/araymond/svdrop
PYTHON=~/pyenv/versions/mini/bin/python3
cd "$ROOT"

read -r -a LAMBDAS <<< "${1:-0 0.01 0.1 0.3 1.0}"
SEEDS=(111 222 333)
TASK="${SLURM_ARRAY_TASK_ID:-0}"
WD="${LAMBDAS[$((TASK / 3))]}"
SEED="${SEEDS[$((TASK % 3))]}"
EPOCHS=301

EXP="ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-${WD}__lr-1e-5__ep-${EPOCHS}__bn-eval"
LOGDIR="results/CUB/${EXP}/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

"$PYTHON" run_expt.py \
  -s confounder \
  -d CUB \
  -t waterbird_complete95 \
  -c forest2water2 \
  --root_dir ../datasets \
  --metadata_csv_name "metadata.csv" \
  --lr 1e-05 \
  --batch_size 64 \
  --weight_decay "$WD" \
  --model resnet50 \
  --n_epochs "$EPOCHS" \
  --loss_type group_dro \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --save_best \
  --finetune \
  --reweight_groups \
  --cache_features \
  --num_workers 6 \
  --pretrained_path "pretrained_models/CUB/erm_95_clean_${SEED}.pth"

echo "Finished lambda=${WD} seed=${SEED}"
