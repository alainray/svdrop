# Estado de los experimentos — MLST-105164

Fuente de verdad entre la sesion de computo y la de redaccion.
Actualizado 2026-12-08. **Nada de lo marcado "sin lanzar" se lanzo.**

Estados: `hecho` · `en disco incompleto` · `validado sin lanzar` · `no empezado` ·
`descartado`.

## Resumen de costo pendiente

| bloque | tareas | costo | bloqueado por |
|---|---|---|---|
| Margenes e2e | 189 + 21 | ~22 GPU-h + ~20-30 CPU-h | aprobacion de Alain + decision B |
| GDRO wd=0 en CA y CC | 6 | ~43 GPU-h | aprobacion de Alain |
| Codo L2 de R3 (wd 0.1-0.3) | 3 | ~4 GPU-h | aprobacion de Alain |
| Filas de alignment SUBG-FT y GDRO+ | 63 | <1 GPU-h | nada, es barato |
| Traza convexa en CelebA | 45 | ~90 GPU-h | aprobacion de Alain |

## A. Margenes end-to-end (ERM / RW / GDRO)

| campo | valor |
|---|---|
| que es | margen por grupo con la cabeza original, separando la contribucion de la direccion espuria; INLP con k = 0, 1, 5, 20; chequeo con cabeza comun por regresion logistica |
| estado | **validado sin lanzar** |
| validado en | Waterbirds c=0.9, ERM, semilla 111 (jobs 44042 extraccion 2:38, 44045 calculo 2:12) |
| costo pendiente | etapa 1: 189 tareas, ~22 GPU-h, 113 GB · etapa 2: ~20-30 CPU-h |
| codigo | `analysis/margenes_extract.py`, `analysis/margenes_e2e.py`, `analysis/margenes_resumen.py`, `scripts/margenes_{extract,calc,lanzar}.sh` |
| resultado | `results/margenes/`, `results/margenes_e2e.csv`, `results/margenes_plan.md` |
| bloqueado por | aprobacion de Alain; las 63 extracciones de ERM dependen de **B** |

Hallazgos de la validacion que ya cambian lo que se puede afirmar:

- A k=5 la remocion casi no remueve: la accuracy de la sonda espuria en test pasa
  de 0.938 a 0.925. k=5 no distingue "GDRO no usa el atajo" de "la remocion
  fallo". Por eso se agrego k=20 (0.938 -> 0.734).
- El signo del efecto esta invertido respecto de la hipotesis: quitar el atajo
  **sube** el margen mediano y la accuracy de la cabeza original, porque en un test
  balanceado por grupo el atajo ayuda a los grupos alineados y perjudica a los
  contrarios. m_sp es negativo en agregado.
- Pero una cabeza reajustada **empeora** (WGA 88.9 -> 84.7 a k=5 -> 78.7 a k=20):
  el subespacio espurio tambien carga senal de clase. No se puede separar limpio
  atajo de senal, y eso limita lo que el experimento puede afirmar.
- En Waterbirds c=0.9 ERM, el peor grupo tiene margen 0.24·S y cae a 0.03·S al
  quitar 20 direcciones, con su accuracy bajando de 0.63 a 0.52.

## B. Criterio de seleccion del checkpoint de ERM

| campo | valor |
|---|---|
| que es | la Tabla 1 reporta ERM en la epoca de mejor worst-group de validacion, pero el unico checkpoint de ERM en disco es el de mejor accuracy media |
| estado | **decision pendiente**, costo 0 |
| resultado | `results/erm_seleccion.csv` (63 corridas, 21 configs) |
| bloqueado por | Alain |

Verificado: el caption de la Tabla 1 dice val_worst para los tres metodos, y
`analysis/wg_results.py:160` usa `selection="val_worst"` por defecto. La Tabla 1 se
calcula **leyendo los CSV**, no evaluando checkpoints, asi que el numero publicado
es correcto y a la vez **no existe un checkpoint de ERM en esa epoca**. RW y GDRO
no tienen el problema: su criterio de checkpoint ya es val_worst, y coinciden
126/126.

Cuanto cuesta cambiar de criterio, medido:

| | WGA media |
|---|---|
| val_worst (lo publicado) | referencia |
| accuracy media | **-5.38 puntos** (mediana -3.74, min -24.03, max +0.81) |

Misma epoca en solo 8 de 63 corridas; |dWGA| > 1 punto en 43. Por config, lo peor
es CelebA 0.75 (-12.41) y CivilComments 0.25 (-11.37); MNIST-CIFAR es inmune
(los dos criterios coinciden porque el entrenamiento satura). Tabla completa por
config en el mensaje de la sesion y en el CSV.

**Dato que pesa en la decision:** todos los finetuning de la Tabla 1 (RW-FT,
GDRO-FT, SUBG-FT, GDRO+) parten del `best_model.pth` de ERM, o sea del
**criterio de accuracy media** — `scripts/ft_table1.sh:181` carga
`pretrained_models/<ds>/erm_*.pth`, que es una copia de ese `best_model.pth`, y el
encabezado de `scripts/erm_clean.sh` lo dice explicito: "for an ERM run
--save_best keeps the checkpoint with the best average validation accuracy, which
is the head GDRO-FT then inherits". Es decir: la columna de finetuning de la Tabla
1 ya esta construida sobre el ERM de accuracy media.

Opciones:

1. **Declarar accuracy media para la fila ERM.** Costo 0. La fila ERM de la Tabla 1
   baja 5.38 puntos en promedio y queda consistente con el backbone de los FT.
   Contradice el caption actual, que hay que reescribir.
2. **Dejar la Tabla 1 como esta.** Costo 0. La fila ERM queda en una epoca cuyos
   pesos nunca se guardaron, y el analisis de margenes de ERM no puede usar esa
   epoca.
3. **Rehacer las 63 corridas de ERM guardando por val_worst.** Resuelve todo sin
   concesiones. **~370 GPU-h**, estimado con los tiempos medidos por dataset.
4. **Desacoplar:** usar `best_model.pth` para los margenes y declararlo **solo en la
   seccion de margenes**, dejando la Tabla 1 intacta. Costo 0, desbloquea las 189
   extracciones. Hay que decir en el texto que la representacion de ERM se mide en
   una epoca distinta de la de su fila en la Tabla 1, y cuanto es la diferencia.

## C. GDRO end-to-end sin weight decay — **LANZADO**

Decision de Alain (2026-12-08): correrlo para **todas** las correlaciones de la
Tabla 1, y comparar ultima epoca contra early stopping con wd=0 y con wd distinto
de 0. Visto bueno dado por Alain en la sesion de computo.

| campo | valor |
|---|---|
| lanzador | `scripts/gdro_wd0.sh <dataset> <nivel>` (nuevo) |
| resultado | `results/paper/tab_gdro_wd0.csv`, `results/l2_e2e_gdro.md` |
| total | 54 corridas nuevas, **~320 GPU-h**, ~3 a 4 dias de reloj con el tope de 4 |

Inventario por dataset. "ya esta" = en disco, completo, 3 semillas.

| dataset | wd Tabla 1 | niveles con wd=0 ya listos | niveles lanzados | corridas | GPU-h |
|---|---|---|---|---|---|
| Waterbirds | 1.0 | c-95 | 50, 625, 75, 875 | 12 | ~42 |
| MNIST-CIFAR | 1e-4 | c-0.9 | 0.0, 0.25, 0.5, 0.75 | 12 | ~62 |
| CelebA | 0.1 | ninguno | los 5, **sin enviar aun** | 15 | ~107 |
| CivilComments | 0.01 | ninguno | los 5, **sin enviar aun** | 15 | ~109 |
| MultiNLI | **0.0** | *es la corrida de la Tabla 1* | — | 0 | 0 |

Tiempos por corrida, medidos: Waterbirds 3 h 23 (job 20453), MNIST-CIFAR 5 h 10
(job 20454), CelebA 7 h 07 (job 24742_6/7/8), CivilComments 7 h 15 (job
26021_6/7/8, con una que llego a 14 h por competencia en el nodo).

**Primera tanda enviada**: jobs 44096-44099 (Waterbirds) y 44101-44104
(MNIST-CIFAR), 24 tareas. La QoS `regular` permite 4 en ejecucion y 32 encoladas,
asi que las 30 restantes de CelebA y CivilComments entran a medida que se liberen
cupos. Verificado en el job 44096_0 que la configuracion es la correcta:
`target=waterbird_complete50 lr=1e-05 bs=64 ep=301 wd=0`.

Las corridas `c-std` de CelebA y CivilComments quedan **descartadas**: las filas de
la Tabla 1 de esos datasets salen de los directorios `c-*` (verificado contra
85.19, 79.69 y 59.53 publicados), asi que `c-std` es otra distribucion.

### MultiNLI con L2: **DESCARTADO**

El pedido era usar "el valor de L2 fuerte que Sagawa et al. usan para MultiNLI".
**No existe tal valor.** Verificado en el paper (ICLR 2020), seccion 3.2, textual:

> "While these results show that strong l2 penalties have a striking impact on
> ResNet50 models for Waterbirds and CelebA, we found that increasing the l2
> penalty on the BERT model for MultiNLI resulted in similar or worse robust
> accuracies than the default BERT model with no l2 penalty."

Y el comando de MultiNLI del repo oficial (kohpangwei/group_DRO) usa
`--weight_decay 0`. Los valores fuertes que si reportan son lambda=1.0 para
Waterbirds y lambda=0.1 para CelebA, en prosa, no en tabla. El apendice C.2
menciona una rejilla de lambda en {0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0} para ese
barrido, dato que viene de un resumen del apendice y **no esta verificado
textualmente**.

O sea: correr MultiNLI con L2 reproduce un resultado negativo que Sagawa ya
publico. Lo nuevo seria la comparacion ultima epoca contra early stopping. Si se
corre, el valor defendible es **lambda=0.1**, que esta en la rejilla de Sagawa y es
el que este proyecto ya usa para el finetuning de MultiNLI (`WD_FT=0.1` en
`scripts/dataset_config.sh`) — pero es una eleccion nuestra, no una cifra leida de
su paper. 3 corridas, costo por medir (BERT, 6 epocas, bs 32).

Decision de Alain (2026-12-08): **no se corre**. Se cita la Seccion 3.2 de
Sagawa et al. en vez de reproducir su resultado negativo.

## D. Apendice tab:wb_erm_l2

| campo | valor |
|---|---|
| estado | **hecho**, recalculado con las dos epocas |
| resultado | `results/wb_erm_l2.md` |

El train WGA de GDRO wd=0 es **93.67**, no 91.07; el 91.07 no aparece en ninguna
epoca de ninguna corrida GDRO de Waterbirds en disco. wd=0 y wd=1e-4 son corridas
distintas cuyas accuracies coinciden porque lr*wd = 1e-9 no cambia ninguna
prediccion, asi que wd=1e-4 no es un punto experimental nuevo.

## E. Pendientes anteriores

| experimento | estado | costo pendiente | nota |
|---|---|---|---|
| Punto de wd entre 0.1 y 0.3 (codo L2 de R3, GDRO-FT) | no empezado | 3 tareas, ~4 GPU-h | sigue vigente; es de GDRO-FT, no del apendice de D |
| Filas de alignment de SUBG-FT y GDRO+ | no empezado | 63 tareas sub-minuto | sigue vigente y es casi gratis |
| Traza convexa en CelebA | no empezado | 45 tareas, ~90 GPU-h | sigue vigente; lleva la proposicion de 1 a 2 datasets |
| Cambio de base a val_worst (todo) | **descartado** | ~641 GPU-h | no hace falta para la Tabla 1, que ya reporta val_worst desde los CSV. Su version reducida a ERM (~370 GPU-h) es la opcion 3 de **B** |

## F. Higiene del repo, sin tocar

- `analysis/direction_selectivity.py` tiene 76 lineas modificadas sin commitear,
  anteriores a este trabajo.
- `--job-name` cosmeticamente mal en `civil_erm_rw.sh`, `multinli_gdro.sh`,
  `multinli_rw.sh`.
- **Nada se ha commiteado.** Alain no lo pidio.
