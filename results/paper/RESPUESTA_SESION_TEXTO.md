# Respuesta a la sesion que escribe el texto (2026-12-14)

Acompaña a `results/paper/L2_COMPLETO.md`, que es el punto (1) de su pedido: las cuatro
tablas, los controles y los limites de la evidencia. Este archivo cubre los puntos (2) y (3)
y las advertencias que no van en el documento principal.

## Rutas de las fuentes

Repo vivo: `/workspaces/ventress-workspace1/asoto/araymond/svdrop`

| archivo | filas | que es |
|---|---|---|
| `results/paper/tab_gdro_wd0.csv` | 132 / 132 cerradas | brazo e2e |
| `results/paper/tab_gdro_ft_wd0.csv` | 108 / 108 cerradas | brazo de finetuning |
| `results/paper/tab_wb_l2_ft.csv` | 30 / 30 cerradas | barrido de lambda en WB c-95 FT |
| `results/paper/tab_wb_erm_l2.csv` | 33 / 33 cerradas | controles e2e de ERM con L2 |
| `results/paper/tab_wg_summary_e2e.csv` | 252 / 252 cerradas | Tabla 1 |
| `results/paper/alignment_heads.csv` | 147 | alineamiento, 21 celdas x 7 cabezas |
| `results/paper/alignment_heads_por_semilla.csv` | — | lo mismo, sin promediar |

Ninguna fila cerrada con NaN en ninguna de las cuatro tablas de L2.

## Advertencia sobre cifras anteriores al 13/12

`analysis/tablas_paper.py` tenia un bug que afecta a cualquier numero sacado de estas tablas
antes del 13/12. `ult` salia de `val.csv` a solas, asi que una corrida en vuelo con val una
epoca adelantada respecto de test quedaba marcada `cerrada` con `ult_test_* = NaN`, y el
promedio entre semillas se calculaba sobre menos semillas de las que decia la cuenta. Ahora
`sel` y `ult` se restringen a las epocas presentes en **todos** los splits. Todas las cifras
de `L2_COMPLETO.md` son post-arreglo.

---

## (2) Los cinco pendientes

### 1. Fila ERM por accuracy media para la Tabla 1 — HECHA

`tab_wg_summary_e2e.csv` tiene 63 filas ERM con `criterio == "avg_acc"`: las 21 celdas x 3
semillas. Medias por celda (sel WGA / sel acc / ult WGA / ult acc):

| dataset | 0.00 | 0.25 | 0.50 | 0.75 | 0.90 |
|---|---|---|---|---|---|
| Waterbirds | 87.38/96.05/87.80/96.09 | 85.77/95.92/88.11/95.89 | 84.84/95.34/85.62/95.32 | 78.19/93.37/79.65/93.07 | 61.32/89.05/67.76/87.69 |
| MNIST-CIFAR | 88.09/90.80/88.35/90.90 | 82.11/89.63/82.38/89.80 | 78.08/87.70/78.08/87.70 | 54.86/78.63/55.23/78.80 | 30.17/66.33/30.17/66.37 |
| CelebA | 56.67/95.08/65.00/93.84 | 45.19/95.55/48.89/94.61 | 45.56/95.35/48.15/94.49 | 44.63/94.08/49.44/92.99 | 34.07/92.11/39.07/90.65 |
| CivilComments | 48.18/92.67/57.36/91.82 | 62.10/92.22/69.29/90.97 | 60.12/89.15/67.13/88.14 | 52.64/85.60/59.15/85.17 | 47.57/83.70/50.33/82.18 |
| MultiNLI | — | — | — | — | 61.59/82.52/67.92/82.27 |

**Trampa a evitar.** CelebA c_A=0.00 da **56.67 por avg_acc** y **65.93 por val_worst**. El
commit `af4779d` ("Corregir el WGA de ERM en CelebA c-0.0: 65.93, no 56.67") arreglo
exactamente esa confusion. Si la fila ERM de la Tabla 1 es por val_worst, el numero es
65.93; si va la fila nueva por avg_acc al lado, es 56.67. No mezclarlos.

### 2. tab:wb_erm_l2 regenerada — HECHA, pero el 93.67 no cuadra

La tabla tiene los dos criterios (33 filas, 33 cerradas). ERM por `avg_acc`, medias
(sel WGA / sel acc / ult WGA / ult acc):

| lambda | sel WGA | sel acc | ult WGA | ult acc |
|---|---|---|---|---|
| 1e-04 | 61.32 | 89.05 | 67.76 | 87.69 |
| 0.01 | 56.80 | 90.89 | 41.02 | 84.44 |
| 0.1 | 50.36 | 89.22 | 7.94 | 66.14 |
| 1.0 | 0.00 | 77.80 | 0.00 | 77.84 |

Por `val_worst` el sel WGA es 69.42 / 69.06 / 61.63 / 0.00 respectivamente.

Dos cosas. Primero, **`ult` no depende del criterio** (es la ultima epoca, no una seleccion),
asi que "ERM por avg acc, ultima epoca" y "ERM por val_worst, ultima epoca" son el mismo
numero. Segundo, **no aparece 93.67 como cifra de ERM en esta tabla por ningun criterio**.
El unico 93.67 en `results/paper` es el train WGA de Waterbirds GDRO c_A=0.9 lambda=0, en
`TABLAS.md` lineas 50-51, que es otra cosa. Hay que decir de que columna salio antes de
citarlo; por ahora no esta verificado.

### 3. Proyecciones exactas de alineamiento — NO LANZADO

Lo que existe es `alignment_heads.csv` (147 filas, del 8/12) con `proj_sp`/`proj_ns`,
`cos_sp`/`cos_ns`, `norm_theta`, `dot_sp`/`dot_ns` y `probe_acc`, todas con la sonda espuria
del **recipe de la Figura 1**. La sonda exacta es el flag `--sonda_lr` de
`analysis/alignment.py` (logistica L2 convergida en vez del recipe), que ademas reporta
`cos(u_fig1, u_lr)`. **Nunca se lanzo.** El comentario del codigo dice que en Waterbirds las
dos recetas dan `cos = 0.65`, o sea que no son intercambiables y vale la pena correrlo.

### 4. Alineamiento de GDRO-FT a lo largo del barrido L2 de WB — NO LANZADO

Flag `--heads_glob` (agrega directorios de corrida como cabezas). Hoy `alignment_heads.csv`
tiene solo el punto del wd de la figura y deja afuera los otros nueve del barrido. Con
`--heads_glob` sobre los diez directorios de `tab_wb_l2_ft.csv` saldria el alineamiento
contra lambda, que es justo lo que le falta a la seccion 3 de `L2_COMPLETO.md`: el barrido
muestra que la ganancia satura, pero no dice **hacia donde** se mueve la cabeza.

### 5. Chequeo de signo de MC — NO LANZADO

Flag `--signo_grupos`: mediana de `s_i*(u_sp . x_i)` por grupo, en test. Si la orientacion
que asumimos es la correcta, sale positiva en los grupos alineados y negativa en los
contrarios.

**Los tres sin lanzar (3, 4, 5) son las ~65 tareas cortas de alignment.** El codigo esta
commiteado desde hace dias y los 51 backbones estan en disco; estan esperando el visto bueno
de Alain para mandarlas a SLURM.

---

## (3) Commit

Ultimo commit empujado a `kraken-2025-10`: **`dcb46fd`** — "Versionar las tablas del paper y
el lanzador de GDRO con wd=0". HEAD local == `origin/kraken-2025-10` == `dcb46fd`, sin ahead
ni behind.

**Las cifras de `L2_COMPLETO.md` no estan en ese commit.** Siguen sin commitear en el working
tree: el arreglo de `ult`/`sel` por epocas comunes en `analysis/tablas_paper.py`, la funcion
`gdro_ft_wd0()`, MultiNLI dentro de `gdro_wd0()`, `tab_gdro_ft_wd0.csv`, `tab_gdro_wd0.csv`
regenerado, `L2_COMPLETO.md` y este archivo. Hasta que Alain decida commitear, estos numeros
no tienen commit al que apuntar: `dcb46fd` es anterior al arreglo del bug.
