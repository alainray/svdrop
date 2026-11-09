#!/bin/bash
#SBATCH --job-name=civil_dfr
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): SUBG-FT/DFR en CivilComments: reajuste de la ultima capa sobre features congeladas de ERM usando la validacion como conjunto de ajuste."
#SBATCH -t 1-00:00
#SBATCH -o /workspace1/araymond/svdrop/exp_logs/%x_%j.out
#SBATCH -e /workspace1/araymond/svdrop/exp_logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=afraymon@uc.cl
#SBATCH --chdir=/workspace1/araymond/svdrop
#SBATCH --partition=ialab-eph
#SBATCH --nodelist=ventress
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4

set -euo pipefail

# 1) Seed por argumento (default=111 si no se pasa)
SEED="${1:-111}"

# 2) Logdir dependiente del seed
LOGDIR="results/civilcomments/erm_dfr/model_outputs_${SEED}"
PRETRAINEDPATH="pretrained_models/civilcomments/erm_0.9_${SEED}.pth"
mkdir -p "$LOGDIR"
export HF_HOME=/workspace1/araymond/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers           # legacy; sigue funcionando
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub

mkdir -p "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"
cd /workspace1/araymond/svdrop

python run_expt.py \
  -s confounder \
  -d jigsaw \
  -t toxicity \
  -c identity_any \
  --root_dir ../datasets \
  --metadata_csv_name "dfr/metadata_val_as_train.csv" \
  --lr 1e-05 \
  --batch_size 16 \
  --weight_decay 0.01 \
  --model bert-base-uncased \
  --use_bert_params 1 \
  --n_epochs 6 \
  --loss_type erm \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --save_best \
  --save_last \
  --finetune \
  --pretrained_path "$PRETRAINEDPATH"
echo "Finished with job $SLURM_JOBID (seed=$SEED)"
