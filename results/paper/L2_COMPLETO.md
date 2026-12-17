# El control de L2 del Reviewer 3: tabla completa

Generado 2026-12-14. Todas las celdas cerradas; `cerrada = ep_ult >= 0.9*(ep_pedidas-1)`.
Fuentes primarias: `tab_gdro_wd0.csv` (132 filas), `tab_gdro_ft_wd0.csv` (108),
`tab_wb_l2_ft.csv` (30), `tab_wb_erm_l2.csv` (33). Ninguna fila cerrada con NaN.

Dos puntos de operacion en todas las tablas:
- **sel** = epoca de mejor WGA de validacion. Es, en si mismo, early stopping.
- **ult** = ultima epoca. Es el unico punto "sin regularizacion".

Delta = (λ del recipe) − (λ=0). Negativo = la L2 empeora. n=3 semillas (111/222/333),
±  = desviacion estandar entre semillas.

---

## 1. Brazo end-to-end (GDRO completo, 20 celdas del eje de correlacion + MultiNLI)

| dataset | c_A | λ | sel λ=0 | sel λ | Δ sel | ult λ=0 | ult λ | Δ ult |
|---|---|---|---|---|---|---|---|---|
| Waterbirds | 0.00 | 1.0 | 89.60±1.83 | 90.50±0.41 | +0.90 | 88.37±0.32 | 58.59±4.43 | **−29.78** |
| Waterbirds | 0.25 | 1.0 | 89.80±1.26 | 89.50±3.08 | −0.30 | 88.27±0.77 | 50.54±1.86 | **−37.73** |
| Waterbirds | 0.50 | 1.0 | 89.62±0.45 | 90.13±0.50 | +0.52 | 87.28±1.64 | 56.72±12.59 | **−30.56** |
| Waterbirds | 0.75 | 1.0 | 87.28±0.71 | 87.59±0.39 | +0.31 | 83.02±1.38 | 58.00±4.65 | **−25.02** |
| Waterbirds | 0.90 | 1.0 | 83.90±0.09 | 86.66±0.52 | **+2.75** | 72.95±3.94 | 59.06±7.85 | **−13.89** |
| MNIST-CIFAR | 0.00 | 1e-04 | 87.71±1.58 | 88.09±1.23 | +0.37 | 87.32±0.91 | 87.15±0.80 | −0.17 |
| MNIST-CIFAR | 0.25 | 1e-04 | 88.54±1.70 | 86.59±2.03 | −1.95 | 88.14±0.72 | 87.40±1.08 | −0.74 |
| MNIST-CIFAR | 0.50 | 1e-04 | 86.32±0.32 | 88.34±0.58 | **+2.02** | 86.04±0.57 | 88.21±0.88 | **+2.17** |
| MNIST-CIFAR | 0.75 | 1e-04 | 84.18±1.35 | 83.52±0.93 | −0.66 | 83.72±0.96 | 83.76±0.74 | +0.05 |
| MNIST-CIFAR | 0.90 | 1e-04 | 82.37±1.80 | 82.96±0.73 | +0.60 | 77.32±2.42 | 77.34±0.82 | +0.02 |
| CelebA | 0.00 | 0.1 | 89.63±0.85 | 90.00±0.56 | +0.37 | 85.19±2.10 | 84.26±0.85 | −0.93 |
| CelebA | 0.25 | 0.1 | 86.67±0.56 | 88.52±0.85 | +1.85 | 83.33±2.00 | 82.96±2.10 | −0.37 |
| CelebA | 0.50 | 0.1 | 87.59±0.85 | 88.70±1.40 | +1.11 | 77.78±6.01 | 76.30±4.24 | −1.48 |
| CelebA | 0.75 | 0.1 | 85.93±1.95 | 85.37±0.85 | −0.56 | 70.56±4.55 | 70.74±2.80 | +0.19 |
| CelebA | 0.90 | 0.1 | 84.07±1.95 | 85.19±0.85 | +1.11 | 55.74±1.16 | 54.81±1.28 | −0.93 |
| CivilComments | 0.00 | 0.01 | 73.55±0.66 | 73.06±1.09 | −0.50 | 62.72±1.03 | 62.88±1.05 | +0.16 |
| CivilComments | 0.25 | 0.01 | 78.89±2.34 | 79.69±0.81 | +0.80 | 74.16±0.81 | 74.27±0.53 | +0.12 |
| CivilComments | 0.50 | 0.01 | 76.23±2.37 | 75.19±1.92 | −1.04 | 73.44±0.81 | 73.40±0.75 | −0.04 |
| CivilComments | 0.75 | 0.01 | 66.60±2.24 | 69.18±5.37 | **+2.57** | 63.16±0.42 | 62.89±0.43 | −0.27 |
| CivilComments | 0.90 | 0.01 | 56.06±4.04 | 59.53±5.90 | **+3.47** | 50.61±1.00 | 50.55±2.08 | −0.05 |
| MultiNLI | 0.90 | 0.01 | 76.13±1.23 | 76.60±2.26 | +0.47 | 74.77±0.22 | 75.75±1.21 | +0.98 |
| MultiNLI | 0.90 | 0.1 | 76.13±1.23 | 77.75±0.59 | +1.62 | 74.77±0.22 | 75.90±1.18 | +1.13 |
| MultiNLI | 0.90 | 1.0 | 76.13±1.23 | 76.32±1.57 | +0.19 | 74.77±0.22 | 75.12±0.35 | +0.35 |

**Lectura.** En **sel**, 4 de 20 celdas del eje de correlacion superan |2| (Waterbirds 0.90,
MNIST-CIFAR 0.50, CivilComments 0.75 y 0.90); las otras 16 estan dentro del ruido entre
semillas. En **ult**, 6 superan |2| y cinco de esas seis son los cinco niveles de
Waterbirds, donde la L2 **destruye** el modelo (−13.89 a −37.73); la sexta es MNIST-CIFAR
0.50 (+2.17).

MultiNLI (λ ∈ {0.01, 0.1, 1.0}, el unico dataset con barrido de λ completo en e2e) no
mueve nada mas alla del ruido en ningun λ: el mayor efecto es +1.62 en sel con λ=0.1,
dentro de la desviacion de ±1.23 del brazo base. Nota: el recipe de Tabla 1 para
MultiNLI **es** wd=0, asi que aqui el contraste corre al reves (el brazo λ=0 es el
publicado y los otros tres son los controles).

---

## 2. Brazo de finetuning (cabeza GDRO sobre features congeladas, 18 celdas)

| dataset | c_A | λ | sel λ=0 | sel λ | Δ sel | ult λ=0 | ult λ | Δ ult |
|---|---|---|---|---|---|---|---|---|
| Waterbirds | 0.00 | 1.0 | 87.38±1.63 | 87.64±1.41 | +0.26 | 87.38±1.63 | 87.12±1.09 | −0.26 |
| Waterbirds | 0.25 | 1.0 | 85.98±0.71 | 85.98±0.71 | +0.00 | 86.86±0.09 | 87.07±0.47 | +0.21 |
| Waterbirds | 0.50 | 1.0 | 84.84±0.50 | 84.99±0.70 | +0.16 | 84.84±0.50 | 85.31±0.55 | +0.47 |
| Waterbirds | 0.75 | 1.0 | 78.19±1.24 | 80.22±1.49 | **+2.02** | 78.25±1.27 | 81.05±1.67 | **+2.80** |
| Waterbirds | 0.90 | 1.0 | 61.47±1.45 | 70.30±1.88 | **+8.83** | 61.68±1.65 | 70.66±1.53 | **+8.98** |
| MNIST-CIFAR | 0.00 | 1e-04 | 88.10±1.77 | 88.10±1.77 | +0.00 | 87.71±2.01 | 87.71±2.01 | +0.00 |
| MNIST-CIFAR | 0.25 | 1e-04 | 88.86±0.95 | 88.86±0.95 | +0.00 | 88.59±0.80 | 88.59±0.80 | +0.00 |
| MNIST-CIFAR | 0.50 | 1e-04 | 87.70±0.42 | 87.70±0.42 | +0.00 | 87.05±1.26 | 87.05±1.26 | +0.00 |
| MNIST-CIFAR | 0.75 | 1e-04 | 85.61±0.89 | 85.61±0.89 | +0.00 | 83.95±0.35 | 83.95±0.35 | +0.00 |
| CelebA | 0.00 | 0.1 | 88.15±2.85 | 88.15±2.85 | +0.00 | 85.74±1.95 | 86.85±1.95 | +1.11 |
| CelebA | 0.25 | 0.1 | 85.74±2.25 | 87.04±0.85 | +1.30 | 84.07±5.56 | 86.11±2.89 | **+2.04** |
| CelebA | 0.50 | 0.1 | 86.48±0.64 | 87.41±0.32 | +0.93 | 81.85±3.53 | 84.81±1.28 | **+2.96** |
| CelebA | 0.75 | 0.1 | 81.48±12.84 | 82.41±11.71 | +0.93 | 80.56±13.23 | 81.37±11.12 | +0.81 |
| CelebA | 0.90 | 0.1 | 63.16±20.61 | 69.44±14.95 | **+6.29** | 62.59±19.22 | 69.63±14.72 | **+7.04** |
| CivilComments | 0.00 | 0.01 | 77.82±0.92 | 77.82±0.91 | +0.00 | 76.27±0.45 | 76.27±0.45 | +0.00 |
| CivilComments | 0.25 | 0.01 | 79.59±2.97 | 79.57±2.98 | −0.02 | 78.25±3.21 | 78.26±3.21 | +0.00 |
| CivilComments | 0.50 | 0.01 | 76.70±4.51 | 76.69±4.51 | −0.01 | 74.80±4.59 | 74.80±4.59 | +0.00 |
| CivilComments | 0.75 | 0.01 | 68.02±10.70 | 68.01±10.70 | −0.01 | 68.02±10.70 | 68.01±10.70 | −0.01 |
| CivilComments | 0.90 | 0.01 | 64.69±13.79 | 64.69±13.79 | +0.00 | 63.36±13.57 | 63.36±13.57 | +0.00 |

Waterbirds c_A=0.90 viene de `tab_wb_l2_ft.csv`, no de `tab_gdro_ft_wd0.csv`: su brazo
λ=0 se escribio con `lr-1e-5` mientras `ft_table1.sh` construye `lr-1e-05`. Mismo lr,
distinto nombre de directorio. MNIST-CIFAR c_A=0.90 no esta en el brazo FT.

### 2.1 Underflow de lr·λ (no es que la L2 "no haga nada": es que no llega a actuar)

Nueve de las 19 celdas de FT tienen el Δ clavado: las cuatro de MNIST-CIFAR (lr·λ = 1e-7)
dan **exactamente** +0.00 en los dos puntos de operacion, y las cinco de CivilComments
(lr·λ = 1e-7 tambien) se quedan en |Δ| ≤ 0.03. Con un paso de encogimiento
tan chico, ninguna prediccion alcanza a cambiar de signo en las epocas disponibles, asi
que λ=0 y λ=recipe dan accuracies **bit a bit identicas** mientras `model_norm_sq`
diverge. Es el mismo fenomeno ya documentado en el Apendice D.1 para Waterbirds e2e.

Consecuencia metodologica importante: **en esas nueve celdas el control del Reviewer 3
es vacuo**, no negativo. No dicen "la L2 no importa"; dicen que a ese lr·λ la L2 no se
ejecuta. Conviene declararlo asi en el texto.

---

## 3. Barrido de λ en Waterbirds c_A=0.90, finetuning (la celda del +8.83)

| λ | sel | ult | Δ ult | norm² final | train WGA final | max loss de grupo final |
|---|---|---|---|---|---|---|
| 0 | 61.47±1.45 | 61.68±1.65 | +0.00 | 1.5953 | 100.00 | 0.0001 |
| 0.01 | 61.47±1.45 | 61.73±1.59 | +0.05 | 1.5248 | 100.00 | 0.0002 |
| 0.1 | 61.47±1.45 | 62.67±1.21 | +0.99 | 1.0187 | 100.00 | 0.0007 |
| 0.3 | 65.78±0.48 | 66.25±1.11 | +4.57 | 0.4314 | 100.00 | 0.0049 |
| 1 | 70.30±1.88 | 70.66±1.53 | **+8.98** | 0.1063 | 100.00 | 0.0305 |
| 3 | 71.03±1.27 | 71.13±1.71 | +9.45 | 0.0562 | 100.00 | 0.0705 |
| 4 | 70.98±1.15 | 70.98±1.45 | +9.29 | 0.0473 | 100.00 | 0.0856 |
| 5 | 70.98±1.19 | 71.03±1.53 | +9.35 | 0.0411 | 100.00 | 0.0996 |
| 7 | 70.87±1.24 | 71.03±1.53 | +9.35 | 0.0327 | 100.00 | 0.1246 |
| 10 | 70.72±1.27 | 71.24±1.51 | +9.55 | 0.0250 | 100.00 | 0.1565 |

**Lectura, que es el resultado mas limpio de toda la tanda.** La ganancia **satura**
en λ≈1–3 y de ahi se queda plana hasta λ=10, mientras que:

- la norma sigue cayendo **4×** (0.106 → 0.025),
- la loss de entrenamiento sigue subiendo **5×** (0.0305 → 0.1565),
- el train WGA se queda clavado en **100.00 en todos los λ**, incluso λ=10.

Es decir: la ganancia **no sigue a la norma** (que se mueve 4× con ganancia plana) **ni
a la loss de entrenamiento** (que se mueve 5× con ganancia plana), y **no viene de
romper la interpolacion** (el train WGA nunca baja de 100). Lo que hay es un **umbral**:
entre λ=0.1 y λ=1 la cabeza deja de estar efectivamente congelada — la loss sale del piso
numerico de 1e-4 y la norma cae un orden de magnitud — y en cuanto hay gradiente, el
objetivo GDRO reorganiza la cabeza dentro del conjunto de soluciones que interpolan.
Mas encogimiento despues de eso no agrega nada.

### 3.1 El control decisivo: encoger no basta, el objetivo decide

Waterbirds c_A=0.90, finetuning, 301 epocas, mismas features congeladas y misma semilla:

| brazo | sel | ult | norm² inicial → final |
|---|---|---|---|
| GDRO-FT λ=0 | 61.47±1.45 | 61.68±1.65 | 1.5933 → 1.5953 |
| **GDRO-FT λ=1** | **70.30±1.88** | **70.66±1.53** | 0.1106 → 0.1063 |
| RW-FT λ=1 (solo reweighting) | 68.43±1.32 | 69.06±1.26 | 0.1127 → 0.1053 |
| **ERM-FT λ=1 (solo encogimiento)** | **61.47±1.45** | **54.98±1.49** | 1.2012 → 0.0927 |

El brazo ERM-FT λ=1 encoge **igual de fuerte** que GDRO-FT λ=1 (norma final 0.093 vs
0.106) y no gana **nada**: en ult incluso pierde 6.70 puntos respecto de λ=0. Entonces
**la L2 es necesaria pero no suficiente**: habilita el movimiento, y despues el objetivo
decide hacia donde (GDRO 70.30 > RW 68.43 >> ERM 61.47 / 54.98).

Detalle de consistencia: el sel de ERM-FT λ=1 coincide hasta el ultimo decimal con el de
GDRO-FT λ=0 (61.47±1.45) porque en 2 de 3 semillas ambos seleccionan la **epoca 0** — la
cabeza heredada de ERM, compartida — y en la tercera (333) la seleccion cae en un punto
con exactamente el mismo WGA de test que esa cabeza (61.059171 en ambos brazos).

---

## 4. El mecanismo, y hasta donde llega la evidencia

Hipotesis: en finetuning sobre features congeladas, la cabeza heredada de ERM **ya
interpola** el train (train WGA 100.00, loss ~1e-4 en la epoca 0). Con λ=0 el gradiente
es nulo y la cabeza queda inerte; la L2 es lo unico que la saca de ahi, y una vez que se
mueve el objetivo GDRO elige otro punto del conjunto interpolante.

La evidencia son **dos lineas angostas**, y conviene enunciarlas con sus limites:

**(a) El control de solo-encogimiento** (seccion 3.1). Es directo y es fuerte: encoger
sin GDRO no gana. Pero es **una celda y un dataset**.

**(b) La relacion por semilla dentro de CelebA.** Sobre los 54 pares (λ=0, λ=recipe) del
brazo FT, ordenados por train WGA en la **epoca 0** (t0 — la cabeza heredada, antes de
tocar nada):

| dataset | n pares | rango de t0 | max abs Δ sel | Spearman ρ (t0 vs Δ sel) |
|---|---|---|---|---|
| CelebA | 15 | 76.16 – 97.20 | 10.56 | **+0.761, p=0.0010** |
| CivilComments | 15 | 80.25 – 98.63 | **0.03** | +0.266, p=0.3377 |
| MNIST-CIFAR | 12 | 53.09 – 89.94 | **0.00** | test no corrible |
| Waterbirds | 12 | **100.00 – 100.00** | 2.34 | test no corrible |
| global | 54 | 53.09 – 100.00 | 10.56 | +0.412, p=0.0020 |

**El test solo se puede correr en CelebA.** En MNIST-CIFAR y CivilComments el Δ esta
clavado en ≈0 por el underflow de lr·λ, asi que no puede responder a nada (en
MNIST-CIFAR hay literalmente **un solo valor distinto** de Δ en los 12 pares). En
Waterbirds el t0 vale 100.00 en las doce semillas: no hay variacion que correlacionar
(y su c_A=0.90, donde vive el +8.83, esta fuera de esta tabla por el asunto del `lr-1e-5`).

Lo que **si** aguanta sobre los 54 pares es una afirmacion de una sola direccion:
**ningun par con t0 < 93 mueve el Δ sel mas de 1.67** (0 de 33), mientras que **6 de 21
pares con t0 ≥ 93 superan |2|**. Interpolar es **necesario pero no suficiente**. Ojo que
un corte en 95 en vez de 93 ya no separa limpio (el maximo del lado bajo sube a 8.89),
asi que el umbral exacto no es un hallazgo, solo la direccion.

**Todos los p-values estan inflados** y no deberian citarse como tales: los pares vienen
agrupados de a 3 por celda (semillas) y las celdas agrupadas por dataset, asi que las
observaciones no son independientes.

**Sugerencia para el texto:** esto reemplaza "la L2 ayuda donde el problema es convexo"
por algo mas especifico y mas defendible — la L2 restituye gradiente a una cabeza inerte
y el objetivo decide el destino — pero hay que enunciarlo como **mecanismo plausible con
estas dos evidencias y sus limites, no como ley**.

---

## 5. Tendencia del +8.83 sobre el eje de correlacion

Waterbirds, GDRO-FT, Δ sel por nivel de correlacion: c=0.00 **+0.26**, 0.25 **+0.00**,
0.50 **+0.16**, 0.75 **+2.02**, 0.90 **+8.83**. El +8.83 no es una anomalia suelta: es
el extremo de una tendencia monotona. CelebA hace lo mismo en FT (+0.00, +1.30, +0.93,
+0.93, **+6.29**). Los dos datasets donde el control no es vacuo muestran el mismo perfil:
el efecto aparece donde el problema es mas dificil.
