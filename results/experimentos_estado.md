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

### MultiNLI con L2: **LANZADO** (revierte el descarte del 2026-12-08)

Decision de Alain del 2026-12-11, en su sesion: se agregan las corridas con
lambda > 0. Revierte el descarte del 2026-12-08, que se habia tomado citando la
Seccion 3.2 de Sagawa et al. ("increasing the l2 penalty on the BERT model for
MultiNLI resulted in similar or worse robust accuracies than the default BERT
model with no l2 penalty"). La cita sigue siendo valida como antecedente, pero
ahora se mide en nuestro protocolo en vez de citarse.

MultiNLI es el unico dataset donde el brazo que falta es el REGULARIZADO: su
recipe de la Tabla 1 ya es wd=0.0, al revos que los otros cuatro.

Lanzado el 2026-12-11: jobs 44734 (lambda=0.01), 44735 (0.1) y 44736 (1.0),
3 semillas cada uno, 9 corridas. Los tres lambda son exactamente los recipes de
los otros tres datasets -0.01 en CivilComments, 0.1 en CelebA, 1.0 en
Waterbirds-, asi que MultiNLI queda comparable celda a celda.

Recipe: lr=2e-05, bs=32, 6 epocas, loss group_dro, reweight_groups, split
original (LEVEL=std). `-t 22:00:00 --mem=64G`. Sin tiempo medido previo: no hay
ninguna corrida e2e de MultiNLI en el repo vivo, solo la congelada de 2025-10, asi
que el limite se estimo desde CivilComments, el otro BERT.

`scripts/gdro_wd0.sh` acepta ahora un tercer argumento opcional con el weight
decay (por defecto 0, de ahi el nombre) y conoce MultiNLI, que solo admite
LEVEL=std para que el directorio no se confunda con un nivel generado.

**Limitacion que hay que declarar.** MultiNLI corre 6 epocas, asi que la ultima
epoca esta a un paso de la seleccionada y no hay entrenamiento tardio donde
pueda aparecer un colapso. En el brazo wd=0 de la Tabla 1 la caida sel -> ult es
de 1.36 puntos (76.13 -> 74.77), contra los 27 puntos de Waterbirds en 300
epocas. Estas corridas responden "la L2 cuesta WGA en la epoca seleccionada en
MultiNLI?", que es la afirmacion de Sagawa, pero NO testean el mecanismo de
colapso tardio. Para eso haria falta subir las epocas, que es un cambio de
protocolo y no esta decidido.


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

## Tanda de lambda=0 (wd=0) en e2e: resultado parcial

Medido el 2026-12-11 con `python3 analysis/tablas_paper.py gdro_wd0`.
Las cifras salen de `results/paper/tab_gdro_wd0.csv` y no se escriben a mano.

Referencia (`lambda T1`) = el wd del recipe de la Tabla 1, verificado en la linea
`Weight decay:` del log de cada corrida. Los dos brazos son GDRO
(`Loss type: group_dro`, `Reweight groups: True`): lo unico que cambia es el wd.
MultiNLI corre con wd=0 en la Tabla 1, asi que no admite contraste; correrlo CON
L2 quedo descartado por decision de Alain, citando la Seccion 3.2 de Sagawa et al.

Solo se promedian las corridas con `cerrada = True`, o sea ep_ult >= 90% de las
epocas PEDIDAS (columna `ep_pedidas`, de la linea "N epochs:" del log).

### Estado de lanzamiento: las 20 celdas estan lanzadas

| dataset | celdas | estado |
|---|---|---|
| Waterbirds | 5 | las 15 corridas cerradas |
| MNIST-CIFAR | 5 | las 15 corridas cerradas |
| CelebA | 5 | 11 cerradas; 1 semilla de c=0.75 y las 3 de c=0.9 corriendo |
| CivilComments | 5 | 15 corridas enviadas (44453-44456, 44707), ninguna iniciada |

| dataset | c_A | n | lambda T1 | T1 sel | wd=0 sel | d sel | T1 ult | wd=0 ult | d ult |
|---|---|---|---|---|---|---|---|---|---|
| Waterbirds | 0.00 | 3 | 1 | 90.50 +- 0.41 | 89.60 +- 1.83 | **-0.90** | 58.59 +- 4.43 | 88.37 +- 0.32 | **+29.78** |
| Waterbirds | 0.25 | 3 | 1 | 89.50 +- 3.08 | 89.80 +- 1.26 | **+0.30** | 50.54 +- 1.86 | 88.27 +- 0.77 | **+37.73** |
| Waterbirds | 0.50 | 3 | 1 | 90.13 +- 0.50 | 89.62 +- 0.45 | **-0.52** | 56.72 +- 12.59 | 87.28 +- 1.64 | **+30.56** |
| Waterbirds | 0.75 | 3 | 1 | 87.59 +- 0.39 | 87.28 +- 0.71 | **-0.31** | 58.00 +- 4.65 | 83.02 +- 1.38 | **+25.02** |
| Waterbirds | 0.90 | 3 | 1 | 86.66 +- 0.52 | 83.90 +- 0.09 | **-2.75** | 59.06 +- 7.85 | 72.95 +- 3.94 | **+13.89** |
| MNIST-CIFAR | 0.00 | 3 | 0.0001 | 88.09 +- 1.23 | 87.71 +- 1.58 | **-0.37** | 87.15 +- 0.80 | 87.32 +- 0.91 | **+0.17** |
| MNIST-CIFAR | 0.25 | 3 | 0.0001 | 86.59 +- 2.03 | 88.54 +- 1.70 | **+1.95** | 87.40 +- 1.08 | 88.14 +- 0.72 | **+0.74** |
| MNIST-CIFAR | 0.50 | 3 | 0.0001 | 88.34 +- 0.58 | 86.32 +- 0.32 | **-2.02** | 88.21 +- 0.88 | 86.04 +- 0.57 | **-2.17** |
| MNIST-CIFAR | 0.75 | 3 | 0.0001 | 83.52 +- 0.93 | 84.18 +- 1.35 | **+0.66** | 83.76 +- 0.74 | 83.72 +- 0.96 | **-0.05** |
| MNIST-CIFAR | 0.90 | 3 | 0.0001 | 82.96 +- 0.73 | 82.37 +- 1.80 | **-0.60** | 77.34 +- 0.82 | 77.32 +- 2.42 | **-0.02** |
| CelebA | 0.00 | 3 | 0.1 | 90.00 +- 0.56 | 89.63 +- 0.85 | **-0.37** | 84.26 +- 0.85 | 85.19 +- 2.10 | **+0.93** |
| CelebA | 0.25 | 3 | 0.1 | 88.52 +- 0.85 | 86.67 +- 0.56 | **-1.85** | 82.96 +- 2.10 | 83.33 +- 2.00 | **+0.37** |
| CelebA | 0.50 | 3 | 0.1 | 88.70 +- 1.40 | 87.59 +- 0.85 | **-1.11** | 76.30 +- 4.24 | 77.78 +- 6.01 | **+1.48** |
| CelebA | 0.75 | 3 | 0.1 | 85.37 +- 0.85 | 85.93 +- 1.95 | **+0.56** | 70.74 +- 2.80 | 70.56 +- 4.55 | **-0.19** |
| CelebA | 0.90 | 3 | 0.1 | 85.19 +- 0.85 | 84.07 +- 1.95 | **-1.11** | 54.81 +- 1.28 | 55.74 +- 1.16 | **+0.93** |
| CivilComments | 0.00 | 3 | 0.01 | 73.06 +- 1.09 | 73.55 +- 0.66 | **+0.50** | 62.88 +- 1.05 | 62.72 +- 1.03 | **-0.16** |
| CivilComments | 0.25 | 3 | 0.01 | 79.69 +- 0.81 | 78.89 +- 2.34 | **-0.80** | 74.27 +- 0.53 | 74.15 +- 0.81 | **-0.12** |
| CivilComments | 0.50 | 3 | 0.01 | 75.19 +- 1.92 | 76.23 +- 2.37 | **+1.04** | 73.40 +- 0.75 | 73.44 +- 0.81 | **+0.04** |
| CivilComments | 0.75 | 0 (+3 en curso) | 0.01 | - | - | - | - | - | - |
| CivilComments | 0.90 | en cola | 0.01 | - | - | - | - | - | - |

### Lectura (actualizada 2026-12-12, 18 de 20 celdas cerradas)

Resumen cuantitativo sobre las 18 celdas cerradas de los cuatro datasets:

- En la **epoca seleccionada**: d va de -2.75 a +1.95, y solo 2 celdas de 18
  pasan de 2 puntos en valor absoluto. Quitar la L2 no cambia el numero que
  reporta el paper en ningun dataset.
- En la **ultima epoca**: solo 6 celdas pasan de 2 puntos, y **cinco de esas seis
  son los cinco niveles de Waterbirds** (+13.89 a +37.73). La sexta es
  MNIST-CIFAR c=0.5, con -2.17.

O sea que el efecto esta concentrado en un unico dataset y en una unica
direccion: en Waterbirds, con lambda=1.0, la L2 destruye el entrenamiento tardio
y quitarla lo arregla. En CelebA (lambda=0.1), CivilComments (lambda=0.01) y
MNIST-CIFAR (lambda=1e-4) los dos brazos son indistinguibles en los dos puntos
de operacion, y donde hay colapso tardio -CelebA c=0.9, de 85 a 55- colapsan los
dos por igual, asi que no lo causa la L2.

Enunciado que se sostiene con estos datos: la L2 no hace el trabajo de robustez
en ningun dataset; lo que sostiene el WGA de GDRO es el early stopping. Enunciado
que NO se sostiene: "la L2 desestabiliza GDRO" como propiedad general, porque es
cierto solo con lambda=1.0 en Waterbirds.

Contraste con finetuning, que es el argumento de mecanismo: en GDRO-FT la L2
vale +8.83 puntos en Waterbirds y la ultima epoca es igual a la seleccionada en
los diez puntos del barrido, incluso con wd=10. La L2 aporta donde el problema es
convexo (reajustar la cabeza sobre features congeladas) y desestabiliza donde no
lo es. Ojo que ese +8.83 esta apoyado en UN dataset: en MNIST-CIFAR,
CivilComments y MultiNLI el lambda del recipe de FT es tan chico que la corrida
es bit a bit identica a wd=0.

### Pendiente de esta tanda

- CivilComments c=0.75: las 3 semillas corriendo. c=0.9: 1 corriendo, 2 en cola.
- MultiNLI con lambda > 0 (44734/44735/44736): en cola, ya sin bloqueo de
  recursos; esperan solo el tope de 4 en ejecucion de la QoS.
- Regenerar esta seccion cuando cierre la tanda.

### Nota operativa (2026-12-12)

Medido con sacct sobre las corridas cerradas, el pedido estaba sobre-asignado 3x
en las dos dimensiones:

| dataset | pico real (MaxRSS) | pedido | duracion real | -t pedido |
|---|---|---|---|---|
| CelebA | 15.1 GB | 48G | 7h45 | 20h |
| CivilComments | 21.3 GB | 64G | 7h15 | 22h |

Eso tiene un costo concreto: con -t 22:00:00 las tareas no pueden entrar por
backfill cuando el nodo esta PLANNED para otro usuario, y quedan con el motivo
`ReqNodeNotAvail` aunque haya GPUs y CPUs libres. Bajar el limite de los trabajos
pendientes con `scontrol update jobid=N TimeLimit=12:00:00` cambio el motivo a
`(None)` en el acto.

Aplicado el 2026-12-12 a los pendientes: 44456 y 44707
(CivilComments) a 12h y 32G; 44734-44736 (MultiNLI) a 16h, dejando la memoria en
64G porque su batch es 32 contra 16 y no hay pico medido. El margen de MultiNLI
es >2x sobre CivilComments, que es el analogo mas cercano (el otro BERT), pero es
una estimacion y no una medicion: si alguna de esas tres cae por TIMEOUT, hay que
relanzarla con mas tiempo.

Para la proxima tanda: pedir ~32G y ~12h en los BERT, y medir con
`sacct --format=JobID,MaxRSS,Elapsed` antes de fijar los limites. La politica de
la particion es MaxMemPerNode=81920 (80G) y MaxTime=UNLIMITED, asi que el tope
real de 1 dia lo pone la QoS, no la particion.


## Brazo lambda=0 de GDRO-FT a lo largo de la correlacion

Decision de Alain del 2026-12-12, en su sesion, con el orden que pidio: primero este
brazo, y el barrido de lambda con features persistidas despues.

### Por que se puede con el pipeline actual

El finetuning de la Tabla 1 YA entrena la cabeza sobre features precomputadas:
`scripts/ft_table1.sh` pasa `--cache_features`, y `feature_cache.py` reemplaza los
datasets de imagenes por las features del backbone congelado. La equivalencia no
es una suposicion: `build_cached_data` se NIEGA a correr con `--augment_data`,
`--train_frozen` o `--unfreeze > 0`, que son las tres cosas que la romperian.
La celda GDRO-FT de Waterbirds c=0.9 con lambda=1 (70.30 +- 1.88) ya corrio asi;
su log dice `Cached train features: (4795, 2048)`.

El cache es en memoria y por corrida: no hay torch.save en feature_cache.py. Cada
corrida paga UN forward por el backbone, no uno por epoca. Por eso un barrido de
lambda recomputa hoy las mismas features una vez por lambda, y por eso la fase 1
conviene hacerla con features persistidas (`analysis/margenes_extract.py` ya
escribe el formato correcto; falta el consumidor que entrene la cabeza).

### Verificacion previa al lanzamiento

El brazo de REFERENCIA (GDRO-FT con el lambda de la receta, sobre el training
split, no la version ajustada en validacion) existe **completo, 3 de 3 semillas,
en las 20 celdas**. Verificado construyendo el nombre desde dataset_config.sh:

| dataset | lambda receta | lr | epocas | referencia |
|---|---|---|---|---|
| Waterbirds | 1.0 | 1e-05 | 301 | 3/3 en los 5 niveles |
| MNIST-CIFAR | 1e-04 | 0.001 | 5001 | 3/3 en los 5 niveles |
| CelebA | 0.1 | 1e-05 | 51 | 3/3 en los 5 niveles |
| CivilComments | 0.01 | 1e-05 | 5 | 3/3 en los 5 niveles |

### Celdas que se lanzan: 18 x 3 semillas = 54 corridas

Waterbirds c in {0, 0.25, 0.5, 0.75}, MNIST-CIFAR c in {0, 0.25, 0.5, 0.75},
CelebA y CivilComments en los cinco niveles.

Se excluyen las que ya existen: MNIST-CIFAR c=0.9 (3/3) y Waterbirds c=0.9.
**Ojo con Waterbirds c=0.9**: su corrida wd=0 existe como
`...wd-0__lr-1e-5__ep-301__bn-eval`, con la grafia `1e-5` del barrido de L2,
mientras que ft_table1.sh arma `1e-05` desde dataset_config.sh. Es el MISMO lr con
dos nombres, asi que lanzarla desde aca crearia un directorio duplicado. Por eso
se deja fuera y se toma del barrido.

### Como se lanza

`scripts/ft_table1.sh` no aceptaba override del weight decay: lo deriva de la
receta. Se le agrego un cuarto argumento opcional `WD_OVERRIDE` (vacio = receta,
el comportamiento de siempre), que es el cambio minimo para no escribir un
lanzador nuevo. Las tareas 18-20 del array son GDRO-FT con `src-train` y
`bal-rw`, una por semilla:

    sbatch --array=18-20 scripts/ft_table1.sh CUB 50 run 0

Lanzado primero `44934` (Waterbirds c=0.0) como celda de control, para verificar
en su log `Weight decay: 0.0`, `Finetune: True`, `Augment data: False` y
`Cached ... features` ANTES de enviar las 17 restantes.

**Verificado (2026-12-13).** El log de `44934_18` confirma los cinco puntos, asi
que el override toco el weight decay y nada mas:

    Finetune: True          Head split: train
    Reweight groups: True   Loss type: group_dro
    Augment data: False     N epochs: 301
    Weight decay: 0.0
    Cached train features: (4795, 2048)
    Cached val features:   (1199, 2048)
    Cached test features:  (5794, 2048)

### Que celdas faltaban, y por que 17

Inventario de `results/*/ft.erm.gdro__c-*__src-train__bal-rw__*bn-eval`: el brazo
wd=0 YA existia en tres sitios, asi que no se relanzan.

| Dataset | Niveles con referencia | wd=0 ya existente | Faltaban |
|---|---|---|---|
| CUB | 50, 625, 75, 875, 95 | c-95 (del barrido, grafia `lr-1e-5`); c-50 = `44934` | 625, 75, 875 |
| MNISTCIFAR | 0.0, 0.25, 0.5, 0.75, 0.9 | c-0.9 | 0.0, 0.25, 0.5, 0.75 |
| CelebA | 0.0, 0.25, 0.5, 0.75, 0.9, std | c-std | los cinco c-* |
| civilcomments | 0.0, 0.25, 0.5, 0.75, 0.9, std | c-std | los cinco c-* |

Total 17 celdas = 51 corridas. Los 51 backbones `pretrained_models/.../erm_*.pth`
se verificaron presentes antes de enviar.

### Envio

Enviadas las 7 rapidas (CUB 625/75/875 = `44989-44991`; MNISTCIFAR
0.0/0.25/0.5/0.75 = `44992-44995`), que con lo que quedaba de e2e llenan el tope
de 32 encoladas exacto. Las 10 de CelebA y civilcomments van por goteo a medida
que se libera cupo; se dejan para el final porque su forward del backbone es el
mas caro.

### Costo

Medido sobre las 391 tareas ft_t1 del historial de SLURM: mediana 24:28, maximo
2:30:47. Las 54 corridas dan **~22 a 40 GPU-h**, probablemente ~30. La cabecera
pide `-t 04:00:00` y `--mem=20G`, que es mucho mas liviana que la tanda e2e
(12-16h, 32-64G), asi que estas tareas entran en huecos donde las otras no.

Comparten los cupos de 4 en ejecucion y 32 encoladas con lo que queda de e2e
(CivilComments c=0.75 y 0.9, y los tres lambda de MultiNLI). Como cada FT dura
~25 minutos contra las ~7h de una e2e, intercalarlas retrasa la tanda e2e en
alrededor de un dia de reloj, no mas.

## Mecanismo de la L2 en finetuning: interpolacion e inercia de GDRO

Hallado el 2026-12-13 al cerrar la celda de control `44934` (CUB c-50). Corrige
la LECTURA del +8.83 que se habia reportado, no el numero.

### El hecho medido

En GDRO-FT sobre features congeladas, la cabeza ERM heredada ya interpola el
training: en c-95, train peor-grupo = 100.00 y `avg_actual_loss` = 0.0000 en la
epoca 0, en los dos brazos. Con lambda=0 la cabeza entonces NO se mueve en 301
epocas: 2 a 4 valores distintos de peor-grupo de test sobre 301, y `model_norm_sq`
1.5975 -> 1.5995. El brazo lambda=0 es, literalmente, la cabeza ERM heredada.

Con lambda=1.0 la norma se derrumba 15x (1.572 -> 0.106), la loss SUBE de 0.0000
a ~0.029, y la cabeza se mueve 40 a 61 veces.

### El control que decide

| CUB c-95, src-train | sel | ult | mov. | norm_sq |
|---|---|---|---|---|
| GDRO-FT lambda=0 | 61.47 +- 1.45 | 61.68 +- 1.65 | 4/2/3 | 1.593 -> 1.595 |
| GDRO-FT lambda=1.0 | 70.30 +- 1.88 | 70.66 +- 1.53 | 40/56/61 | 1.572 -> 0.106 |
| rw sin perdida DRO, lambda=1.0 | 68.43 +- 1.32 | 69.06 +- 1.26 | 34/47/53 | 1.572 -> 0.105 |
| ERM solo, lambda=1.0 | 61.47 +- 1.45 | 54.98 +- 1.49 | 39/36/39 | 1.572 -> 0.093 |

El control de ERM solo encoge IGUAL y se mueve IGUAL, y no gana nada: 61.47 en
sel (la epoca 0, la cabeza heredada) y -6.49 en la ultima epoca. Asi que el
+8.83 no es el encogimiento.

### La lectura

La L2 es necesaria pero no suficiente. Sobre features congeladas el punto de
partida interpola, asi que cualquier objetivo es inerte; la L2 rompe la
interpolacion y restituye gradiente, y a partir de ahi el objetivo decide: GDRO
y rw ganan, ERM a secas se vuelve a pegar a lo espurio y empeora. Esto explica
que c-50 de Delta ~ 0 (+0.26 en sel, -0.26 en ult): ahi la cabeza heredada ya
esta en 87, no hay brecha que recuperar.

**Que es medido y que es inferido.** Medido: las cuatro filas de la tabla, el
100.00 de train, la loss que sube, las normas. Inferido: que el mecanismo sea
"restituir gradiente". Es consistente con las cuatro filas pero no esta probado;
un test directo seria barrer lambda y ver si la ganancia sigue a la loss de
train en vez de a la norma.

### Nota de bookkeeping

Los directorios `lr-1e-5` y `lr-1e-05` de c-95 wd=1.0 son copias bit a bit de la
misma configuracion (40/56/61 valores distintos, mismos rangos), asi que la
colision de grafia no genera ambiguedad en ese punto; solo hay que no contarlo
dos veces.

## Cierre del brazo e2e sobre el eje de correlacion (2026-12-13)

`tab_gdro_wd0.csv` regenerado: **120 filas** (antes 105), con las 20 celdas del
eje de correlacion cerradas 3/3 en los dos brazos. 60/60 corridas con
`ep_ult >= 0.9*(ep_pedidas-1)`.

Las 3 corridas abiertas que quedan en disco son todas `c-std` (CelebA s333 en
44/51, civilcomments s222 en 3/5 y s333 en 0/5), y `c-std` ya estaba descartado
por otra razon: las filas de la Tabla 1 de CelebA y CivilComments usan el eje de
correlacion, no el split original. No hacen falta.

### Resumen final, Delta = lambda - lambda_0 (negativo = la L2 empeora)

| Dataset | lambda | Delta en sel | Delta en ult |
|---|---|---|---|
| Waterbirds | 1.0 | -0.30 a +2.75 | **-13.89 a -37.73** |
| MNIST-CIFAR | 1e-04 | -1.95 a +2.02 | -0.74 a +2.17 |
| CelebA | 0.1 | -0.56 a +1.85 | -1.48 a +0.19 |
| CivilComments | 0.01 | -0.56 a +3.47 | -0.27 a +0.16 |

En la epoca SELECCIONADA quitar la L2 no cambia nada: 4 de 20 celdas pasan de
|2| y la mayor (+3.47, CivilComments c=0.9) tiene desviacion +-5.90. En la ULTIMA
epoca solo 6 celdas pasan de |2| y **cinco son los cinco niveles de Waterbirds**;
la sexta es MNIST-CIFAR c=0.5 con +2.17.

Confirma la retractacion del 2026-12-12: CelebA c=0.9 colapsa en los DOS brazos
(55.74 sin L2 contra 54.81 con L2, Delta = -0.93), asi que ahi la L2 no es la
causa. La afirmacion que se sostiene es "la L2 no hace el trabajo de robustez en
ningun dataset; el early stopping es lo que sostiene a GDRO". La afirmacion "la
L2 desestabiliza a GDRO" vale SOLO en Waterbirds a lambda=1.0.

### Lo unico que falta de e2e

El contraste de MultiNLI con lambda > 0, pedido el 2026-12-12:

| lambda | job | estado al 2026-12-13 |
|---|---|---|
| 0.01 | 44734 | 3/3, semilla 333 cerrando |
| 0.1 | 44735 | 2/3 corriendo, semilla 333 en cola |
| 1.0 | 44736 | sin arrancar, 3 semillas en cola |

## tab_gdro_ft_wd0: el brazo de finetuning, y la tendencia del +8.83

Agregada `gdro_ft_wd0()` a `analysis/tablas_paper.py` (companera de `gdro_wd0()`
para la columna de finetuning). 78 filas, auditoria 0 filas cerradas con NaN.
Waterbirds c-95 queda FUERA a proposito: su brazo wd=0 sale del barrido de L2,
cuyos directorios usan `lr-1e-5` mientras `ft_table1.sh` construye `lr-1e-05`;
es el mismo lr con dos nombres y mezclarlos duplicaria la celda. Ese punto ya
esta en `tab_wb_l2_ft.csv`.

### El +8.83 es el extremo de una tendencia, no una anomalia

Delta en sel (lambda=1.0 menos lambda=0), Waterbirds, GDRO-FT src-train:

| c_A | 0.0 | 0.25 | 0.5 | 0.75 | 0.9 (de tab_wb_l2_ft) |
|---|---|---|---|---|---|
| Delta sel | +0.26 | +0.00 | +0.16 | **+2.02** | **+8.83** |

Es lo que predice el mecanismo de la seccion anterior: la L2 solo rinde donde la
cabeza ERM heredada tiene brecha de peor-grupo que recuperar, y esa brecha crece
con la correlacion. A c<=0.5 la cabeza heredada ya esta en 84-87 y no hay nada
que recuperar.

### MNIST-CIFAR: el underflow otra vez, en tres celdas mas

c=0.0, 0.25 y 0.5 dan Delta = +0.00 **clavado** en sel y en ult: lambda=1e-4 con
lr=1e-3 da lr*wd = 1e-7 y no alcanza a cambiar ninguna prediccion. Mismo patron
del Apendice D.1.

### Dos salvedades que hay que declarar

1. El Delta de MNIST-CIFAR c=0.75 (+0.48) mezcla **n=2 contra n=3**: falta cerrar
   una semilla del brazo wd=0. No es comparable hasta que cierre.
2. En CelebA y CivilComments el brazo de referencia tiene desviaciones entre
   semillas de +-11.71, +-14.95, +-10.70 y +-13.79. Con ese ruido el contraste de
   esas celdas puede salir inconcluso aunque se complete; no conviene prometerlo
   como resultado antes de verlo.

### Estado de la tanda al 2026-12-13 15:10

23/54 corridas cerradas: Waterbirds 12/12, MNIST-CIFAR 11/12 (una en vuelo),
CelebA 0/15 y CivilComments 0/15 -- estas 30 no han arrancado ninguna porque las
tres semillas de MultiNLI lambda=1.0 (job 44736) ocupan 3 de las 4 ranuras con
tope de 16 h.

**15:48: las 18 celdas quedaron enviadas** (las 17 mas la de control `44934`), 54
corridas. Ultima en entrar: civilcomments c-0.9 = `45075`. Cola en 32/32.
Registro de lo enviado, a prueba de reinicios, en
`/home/araymond/.svdrop_goteo_ledger.txt`.

Mediana medida de las 23 tareas `ft_t1` completadas desde noviembre: 7:16, maximo
43:47, pero son todas Waterbirds y MNIST-CIFAR. De CelebA y CivilComments en este
brazo no hay medicion todavia.

## Test por semilla de la hipotesis de interpolacion (2026-12-13, 20:00)

Prueba directa de la inferencia del mecanismo: si la L2 rinde porque saca a la
cabeza del regimen de loss cero, el Delta tiene que seguir al grado en que la
cabeza heredada YA interpola el training al empezar, semilla por semilla.

### Como se midio, y dos correcciones en el camino

Primero se uso `sel_train_wga` (train WGA en la epoca SELECCIONADA). Da una
separacion aparentemente limpia -- ningun par por debajo de 95 pasa de +1.67 --
pero es un **artefacto**: a lambda=0 la cabeza casi no se mueve, asi que esa
columna es casi el punto de partida, pero no exactamente. Rehecho con el train
WGA de la **epoca 0**, el corte en 95 deja fuera a dos de los seis pares grandes
y el maximo del grupo "no interpola" salta de +1.67 a +8.89. La dicotomia limpia
NO sobrevive al corte arbitrario en 95.

Segunda correccion: el test tampoco se puede correr entre datasets.

| Dataset | train WGA ep 0 | \|Delta sel\| max | n pares |
|---|---|---|---|
| CelebA | 76.2 - 97.2 | **10.56** | 15 |
| Waterbirds | 100.0 - 100.0 | 2.34 | 12 |
| MNIST-CIFAR | 53.1 - 89.9 | 0.00 | 12 |
| CivilComments | 80.2 - 95.4 | 0.03 | 10 |

En MNIST-CIFAR y CivilComments el Delta es identicamente cero **por el underflow
de lr*wd**, asi que esos 22 pares no pueden responder a nada y no informan. En
Waterbirds t0 = 100.0 en los 12, sin variacion que correlacionar, y encima su
c-95 (donde esta el +8.83) esta excluido de esta tabla. Queda CelebA.

### Lo que si aguanta

**En los 49 pares, en una sola direccion:** ningun par con train WGA inicial
< 93.6 muestra |Delta sel| > 2 (0 de 31); 6 de los 18 con t0 alto si. Interpolar
es necesario pero no suficiente.

**Dentro de CelebA, nitido:** ordenando los 15 pares por t0, los 4 con t0 >= 93
dan Delta entre +2.22 y +10.56, y los 11 por debajo entre -0.58 y +1.67. Sin
solapamiento. Spearman rho = +0.761, p = 0.0010.

**Advertencia estadistica.** Los pares no son independientes (3 semillas por
celda, celdas agrupadas por dataset), asi que todos los p-valores de arriba estan
inflados. Lo que se puede afirmar es la separacion, no su significancia nominal.

### Estado de la evidencia del mecanismo

Dos lineas, ambas angostas:
1. El control de encogimiento en Waterbirds c-95 (ERM solo con lambda=1.0 encoge
   igual y no gana nada: 61.47 en sel, -6.49 en ult).
2. La relacion por semilla dentro de CelebA.

No es "confirmado entre datasets". Para el paper conviene enunciarlo como
mecanismo plausible con estas dos evidencias y sus limites, no como ley.

## Cierre del brazo de finetuning y barrido de lambda en c-95 (2026-12-14)

Las cinco corridas que faltaban de CivilComments (c=0.75 semillas 222/333, c=0.9 las tres)
cerraron. Cola vacia. `tab_gdro_ft_wd0.csv` regenerado: **108 filas, 108 cerradas, 0 filas
cerradas con NaN**. Con eso el brazo FT queda completo en 18 celdas (+ Waterbirds c-95 desde
`tab_wb_l2_ft.csv`, que va aparte por el asunto `lr-1e-5` vs `lr-1e-05`).

Las dos celdas nuevas de CivilComments **no cambian ninguna conclusion**: ambas caen en el
underflow de lr·lambda como las otras tres (Delta sel −0.01 y +0.00, Delta ult −0.01 y +0.00).
Ahora son 5 de 5 celdas de CivilComments FT con el Delta clavado, no 3 de 5. El test por
semilla con los 54 pares completos da lo mismo que con 49: CelebA rho=+0.761 p=0.0010,
CivilComments rho=+0.266 p=0.3377 (sin señal porque el Delta no puede moverse), MNIST-CIFAR
y Waterbirds no corribles. Corte en t0=93: 0 de 33 pares bajos pasan |2|, 6 de 21 altos si.

**Barrido de lambda en Waterbirds c-95 FT (lambda 0 a 10, ya estaba en disco, solo lectura de CSV).**
La ganancia satura en lambda≈1-3 (+8.98 a +9.45 en ult) y se queda plana hasta lambda=10,
mientras la norma sigue cayendo 4x (0.106 -> 0.025) y la loss de entrenamiento sigue subiendo
5x (0.0305 -> 0.1565). El train WGA se queda en 100.00 en **todos** los lambda, incluso 10.
Conclusion: la ganancia **no sigue a la norma ni a la loss de entrenamiento**, y **no viene de
romper la interpolacion**. Es un umbral: entre lambda=0.1 y lambda=1 la cabeza deja de estar
efectivamente congelada (la loss sale del piso de 1e-4) y en cuanto hay gradiente el objetivo
reorganiza la cabeza dentro del conjunto interpolante. Esto responde la pregunta que estaba
abierta desde hace tres turnos: **no es la norma**.

Todo consolidado en `results/paper/L2_COMPLETO.md` (206 lineas, cuatro tablas + los controles
+ los limites de la evidencia). Es lo que se le pasa a la sesion que escribe el texto.
