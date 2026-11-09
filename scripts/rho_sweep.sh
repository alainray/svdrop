#!/bin/bash
# rho = corr(s_hat, c_hat) sobre distribuciones balanceadas, para ERM, RW y GDRO.
#
# rho mide cuan distinguibles son, como funciones sobre estos datos, "predecir la
# clase" y "predecir el atributo espurio". Es la pieza que falta entre completeness
# (medida) y worst-group (el objetivo): si la clase se lee de pocas direcciones y
# lo espurio tambien, esas direcciones se solapan, rho sube, y separar ambas
# componentes exige una norma que escala como 1/(1-rho^2). Bajar completeness es
# lo que abre espacio para que rho baje.
#
# Se mide sobre submuestreos balanceados de train y de val. Sobre la distribucion
# de entrenamiento, y y a coinciden una fraccion c_A de las veces por construccion
# del dataset, asi que rho medido ahi refleja el dataset y no la representacion.
#
# Predicciones falsables:
#   1. rho crece con c_A dentro de cada dataset.
#   2. rho(GDRO) < rho(ERM) en los datasets donde completeness(GDRO) < completeness(ERM).
#
# Submit with:
#   sbatch --array=0-8%4 scripts/rho_sweep.sh MNISTCIFAR 0.9
#   sbatch --array=0-8%4 scripts/rho_sweep.sh CUB 95
#   sbatch --array=0-8%4 scripts/rho_sweep.sh CUB 95 27   # techo de PCA fijo
#   sbatch --array=0-8%4 scripts/rho_sweep.sh CelebA        # dataset original
#   sbatch --array=0-8%4 scripts/rho_sweep.sh CelebA 0.5    # variante de correlacion
#
# 9 tareas = 3 metodos x 3 semillas. tarea/3 elige el metodo, tarea%3 la semilla.
#
# En Waterbirds se usan erm_*, rw_* y gdro_* heredados, los tres de la generacion
# forest2water2. La que hay en disco es forest2water3, otro sorteo de fondos a la
# misma correlacion. Como los tres backbones comparten esa condicion, la
# comparacion entre metodos es valida; lo que no vale es contrastar estos numeros
# con los de erm_<c>_clean, que si esta sobre la generacion actual.
#
# PENDIENTE, antes de que el rango efectivo entre en el paper: el techo de
# direcciones NO es el mismo entre niveles de correlacion, asi que la curva no es
# comparable consigo misma. q se topa en n_ajuste/4, y al bajar la correlacion el
# grupo minoritario crece, el submuestreo balanceado deja mas ejemplos y q sube:
#
#   Waterbirds    c=95 -> 27 dirs   875 -> 70   75 -> 135   625 -> 200   50 -> 200
#   MNIST-CIFAR  c=0.9 -> 117 dirs  0.75..0.0 -> 200
#
# La comparacion DENTRO de cada nivel es valida (los tres metodos comparten techo
# y numero de ejemplos); la que va A LO LARGO de la curva no lo es.
#
# Normalizar por q ordena casi todo --MNIST-CIFAR queda monotona, Waterbirds falla
# solo en c=0.50-- pero no es una correccion legitima: el participation ratio
# satura al aumentar q, asi que PR/q baja con q aunque la representacion no cambie.
#
# El arreglo es pasar --pca_dirs fijo en todo el barrido, como tercer argumento.
# Techos medidos (el maximo que permiten los datos en cada nivel):
#
#                  train_bal                       val_bal
#   CUB          200 200 135  70  27          67  59  74  63  71
#   MNISTCIFAR   200 200 200 200 200         200 200 200 200 108
#   CelebA       200 200 200 200 200          91  91  91  91  91
#
# CelebA ya es comparable en los cinco niveles y no necesita rehacerse. A
# MNIST-CIFAR solo se le mueve el val en c=0.9, asi que basta una corrida a 108.
# El unico roto es el train de CUB, y ahi --pca_dirs no puede rescatar c=95: el
# tope de los datos es 27 pase lo que pase. De ahi las dos corridas:
#
#   q=27  los cinco niveles comparables, pero el PR de GDRO en train de CUB llega
#         a 41 en c=50, asi que el techo aplasta justo la señal de interes.
#   q=70  sin techo binding en los cuatro niveles restantes; c=95 queda fuera de
#         esa figura porque ahi el dato solo da 27.
#
#SBATCH --job-name=rho
#SBATCH --comment="Robustez a correlaciones espurias (paper MLST-105164): analisis de representacion: correlacion entre las sondas de clase y de atributo espurio, rango efectivo y supervivencia de la clase, sobre distribuciones balanceadas."
# Limite ajustado al tiempo real. El backfill de SLURM solo adelanta un
# trabajo si cabe entero antes del siguiente planificado, asi que pedir 24 h
# por costumbre lo excluye de cualquier hueco. Maximo observado: 38 min
# en 159 corridas.
#SBATCH -t 02:00:00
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
CORR="${2:-}"
# Tercer argumento: techo de direcciones de PCA. Es solo un tope superior; el
# limite de los datos (n_ajuste/4) sigue mandando, asi que pedir 70 en
# Waterbirds c=95 igual devuelve 27.
PCA_DIRS="${3:-200}"
configure "$DATASET"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(111 222 333)
SEED="${SEEDS[$((TASK % 3))]}"

# El nombre del checkpoint de reweighting no es el mismo en todos los datasets.
case "$((TASK / 3))" in
  0) METHOD=erm ;;
  1) METHOD=$([ "$DATASET" = "MNISTCIFAR" ] && echo reweight || echo rw) ;;
  2) METHOD=gdro ;;
  *) echo "tarea fuera de rango: $TASK" >&2; exit 1 ;;
esac

case "$DATASET" in
  CUB)
    # Los tres metodos salen de la generacion heredada del dataset
    # (forest2water2), no de la que hay en disco (forest2water3). Eso es
    # deliberado: comparten condicion, asi que la comparacion ENTRE metodos es
    # limpia. Lo que no vale es mezclar estos numeros con los de erm_<c>_clean
    # de las tablas de finetuning, que si estan sobre la generacion actual.
    CORR="${CORR:-95}"
    TARGET="waterbird_complete${CORR}"
    CKPT="pretrained_models/CUB/${METHOD}_${CORR}_SEED.pth" ;;
  MNISTCIFAR)
    CORR="${CORR:-0.9}"; CONF="$CORR"
    CKPT="pretrained_models/MNISTCIFAR/${METHOD}_${CORR}_SEED.pth" ;;
  CelebA)
    # Sin argumento se mide el dataset original; con uno, la variante de
    # correlacion de analysis/make_celeba_corr.py, cuyo CSV se llama c-<nivel> y
    # cuyos checkpoints los deja scripts/e2e_corr.sh como <metodo>_c-<nivel>_<semilla>.
    if [ -n "$CORR" ]; then
      METADATA="c-${CORR}"
      CKPT="pretrained_models/CelebA/${METHOD}_c-${CORR}_SEED.pth"
    else
      CORR=std
      CKPT="pretrained_models/CelebA/${METHOD}_SEED.pth"
    fi ;;
  MultiNLI)
    # El analisis asume clase y atributo espurio binarios, y MultiNLI tiene tres
    # clases (entailment/contradiction/neutral) -- por eso su correlacion se mide
    # con V de Cramer y no con phi. Toda la maquinaria de sondas, la direccion de
    # covarianza y la supervivencia estan construidas para el caso binario.
    # Extenderlo requiere sondas one-vs-rest o etiquetas en simplex; queda fuera.
    echo "MultiNLI tiene 3 clases; este analisis solo cubre el caso binario" >&2
    exit 1 ;;
  civilcomments)
    # Sin argumento se mide el dataset original con los checkpoints heredados
    # (<metodo>_0.9_*): de ahi solo existen las tres semillas de erm, y de rw y
    # gdro solo la 111, asi que da n=3 para ERM y n=1 para los otros dos.
    # Con argumento se mide la variante de analysis/make_civil_corr.py, cuyos
    # checkpoints los deja scripts/e2e_corr.sh con las tres semillas.
    if [ -n "$CORR" ]; then
      METADATA="all_data_with_identities_c-${CORR}.csv"
      CKPT="pretrained_models/${DATASET}/${METHOD}_c-${CORR}_SEED.pth"
    else
      CORR=std
      CKPT="pretrained_models/${DATASET}/${METHOD}_0.9_SEED.pth"
    fi ;;
  *) echo "sin backbones de RW/GDRO para $DATASET" >&2; exit 1 ;;
esac

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HUGGINGFACE_HUB_CACHE"

LOGDIR="results/${RESULTS}/rho/${METHOD}_c-${CORR}_q-${PCA_DIRS}/model_outputs_${SEED}"
mkdir -p "$LOGDIR"

"$PYTHON" analysis/direction_selectivity.py \
  -s confounder \
  -d "$DATASET_ARG" \
  -t "$TARGET" \
  -c "$CONF" \
  --root_dir ../datasets \
  --metadata_csv_name "$METADATA" \
  --batch_size "$BS" \
  --model "$MODEL" \
  --use_bert_params 1 \
  --seed "$SEED" \
  --log_dir "$LOGDIR" \
  --finetune \
  --num_workers 3 \
  --pca_dirs "$PCA_DIRS" \
  --pretrained_path "${CKPT/SEED/$SEED}"

echo "Finished rho ${DATASET} c=${CORR} method=${METHOD} seed=${SEED} q=${PCA_DIRS}"
