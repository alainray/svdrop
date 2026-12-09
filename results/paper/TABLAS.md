# Tablas del paper, version legible

Generado por `analysis/tablas_paper.py` desde los CSV de
`results/paper/`. No editar a mano: se regenera.

`sel` es la epoca de mejor worst-group de validacion (que ya es early
stopping); `ult` es la ultima epoca. WGA y accuracy en porcentaje, media
entre 3 semillas.

## tab:wg_summary — columnas end-to-end

La fila ERM aparece con los dos criterios de seleccion de epoca.
`avg_acc` es la decision de Alain del 2026-12-08 y es el unico
criterio para el que existe un checkpoint de ERM en disco.

| dataset | c_A | ERM val_worst | ERM avg_acc | dWGA | RW | GDRO |
|---|---|---|---|---|---|---|
| Waterbirds | 0.0 | 89.20 ± 0.39 | **87.38 ± 1.63** | -1.82 | 89.20 ± 0.50 | 90.50 ± 0.41 |
| Waterbirds | 0.25 | 89.72 ± 0.27 | **85.77 ± 0.86** | -3.95 | 89.87 ± 1.53 | 89.50 ± 3.08 |
| Waterbirds | 0.5 | 87.85 ± 0.87 | **84.84 ± 0.50** | -3.01 | 88.84 ± 0.99 | 90.13 ± 0.50 |
| Waterbirds | 0.75 | 80.79 ± 0.89 | **78.19 ± 1.24** | -2.60 | 88.06 ± 1.64 | 87.59 ± 0.39 |
| Waterbirds | 0.9 | 69.42 ± 0.32 | **61.32 ± 1.54** | -8.10 | 84.52 ± 3.04 | 86.66 ± 0.52 |
| CelebA | 0.0 | 65.93 ± 3.90 | **56.67 ± 4.75** | -9.26 | 86.48 ± 0.85 | 90.00 ± 0.56 |
| CelebA | 0.25 | 53.33 ± 3.64 | **45.19 ± 1.16** | -8.15 | 85.37 ± 2.31 | 88.52 ± 0.85 |
| CelebA | 0.5 | 50.37 ± 2.80 | **45.56 ± 0.56** | -4.81 | 85.56 ± 1.47 | 88.70 ± 1.40 |
| CelebA | 0.75 | 57.04 ± 2.10 | **44.63 ± 5.56** | -12.41 | 85.93 ± 1.79 | 85.37 ± 0.85 |
| CelebA | 0.9 | 43.33 ± 0.56 | **34.07 ± 0.32** | -9.26 | 82.96 ± 1.40 | 85.19 ± 0.85 |
| CivilComments | 0.0 | 57.99 ± 1.19 | **48.18 ± 4.39** | -9.81 | 78.94 ± 2.94 | 73.06 ± 1.09 |
| CivilComments | 0.25 | 73.47 ± 2.84 | **62.10 ± 8.74** | -11.37 | 81.03 ± 0.49 | 79.69 ± 0.81 |
| CivilComments | 0.5 | 68.50 ± 1.93 | **60.12 ± 6.48** | -8.37 | 77.23 ± 2.12 | 75.19 ± 1.92 |
| CivilComments | 0.75 | 61.52 ± 2.79 | **52.64 ± 10.77** | -8.88 | 71.37 ± 4.67 | 69.18 ± 5.37 |
| CivilComments | 0.9 | 51.08 ± 1.35 | **47.57 ± 4.24** | -3.51 | 58.76 ± 4.61 | 59.53 ± 5.90 |
| MNIST-CIFAR | 0.0 | 88.22 ± 1.29 | **88.09 ± 1.23** | -0.13 | 88.35 ± 1.45 | 88.09 ± 1.23 |
| MNIST-CIFAR | 0.25 | 82.11 ± 0.41 | **82.11 ± 1.08** | +0.00 | 86.72 ± 2.24 | 86.59 ± 2.03 |
| MNIST-CIFAR | 0.5 | 78.08 ± 0.67 | **78.08 ± 0.67** | +0.00 | 88.50 ± 0.69 | 88.34 ± 0.58 |
| MNIST-CIFAR | 0.75 | 54.86 ± 5.04 | **54.86 ± 5.04** | +0.00 | 84.26 ± 1.13 | 83.52 ± 0.93 |
| MNIST-CIFAR | 0.9 | 29.91 ± 3.22 | **30.17 ± 2.99** | +0.26 | 84.72 ± 1.14 | 82.96 ± 0.73 |
| MultiNLI | 0.9 | 69.45 ± 2.18 | **61.59 ± 5.22** | -7.87 | 67.42 ± 3.62 | 76.13 ± 1.23 |

## tab:wb_erm_l2 — Waterbirds c=0.9, barrido de L2

Las filas ERM wd=1.0 y GDRO wd=0 / wd=1e-4 merecen nota en el texto: ver `results/wb_erm_l2.md`.

| dataset | c_A | metodo | wd | n | ep sel | WGA test sel | WGA train sel | acc sel | WGA test ult | WGA train ult | acc ult | norm^2 sel -> ult |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Waterbirds | 0.9 | ERM | 0.0001 | 6 | 163 | **65.37** ± 4.55 | 100.00 | 87.96 | **67.76** ± 1.64 | 100.00 | 87.69 | 8229 -> 8062 |
| Waterbirds | 0.9 | ERM | 0.01 | 6 | 122 | **62.93** ± 6.77 | 100.00 | 89.24 | **41.02** ± 4.46 | 96.00 | 84.44 | 2204 -> 110 |
| Waterbirds | 0.9 | ERM | 0.1 | 6 | 15 | **56.00** ± 7.62 | 89.07 | 86.75 | **7.94** ± 7.21 | 15.49 | 66.14 | 1440 -> 4 |
| Waterbirds | 0.9 | ERM | 1.0 | 6 | 0 | **0.00** ± 0.00 | 14.78 | 77.82 | **0.00** ± 0.00 | 0.00 | 77.84 | 1682 -> 0 |
| Waterbirds | 0.9 | GDRO | 0.0 | 3 | 47 | **83.90** ± 0.09 | 93.67 | 90.31 | **72.95** ± 3.94 | 99.60 | 89.91 | 8432 -> 8433 |
| Waterbirds | 0.9 | GDRO | 0.0001 | 3 | 47 | **83.90** ± 0.09 | 93.67 | 90.31 | **72.95** ± 3.94 | 99.60 | 89.92 | 8432 -> 8429 |
| Waterbirds | 0.9 | GDRO | 1.0 | 3 | 69 | **86.66** ± 0.52 | 95.26 | 91.34 | **59.06** ± 7.85 | 75.72 | 70.74 | 2973 -> 94 |

## tab:wb_l2 — barrido de L2 en GDRO-FT, Waterbirds c=0.9

wd=0, 0.01 y 0.1 dan el mismo WGA: a lr=1e-5 la penalizacion no cambia ninguna prediccion por debajo de ~0.3. El codo esta entre 0.1 y 0.3.

| dataset | c_A | metodo | wd | n | ep sel | WGA test sel | WGA train sel | acc sel | WGA test ult | WGA train ult | acc ult | norm^2 sel -> ult |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Waterbirds | 0.9 | GDRO-FT | 0.0 | 3 | 45 | **61.47** ± 1.45 | 100.00 | 89.02 | **61.68** ± 1.65 | 100.00 | 88.93 | 2 -> 2 |
| Waterbirds | 0.9 | GDRO-FT | 0.01 | 3 | 43 | **61.47** ± 1.45 | 100.00 | 89.02 | **61.73** ± 1.59 | 100.00 | 88.94 | 2 -> 2 |
| Waterbirds | 0.9 | GDRO-FT | 0.1 | 3 | 61 | **61.47** ± 1.45 | 100.00 | 88.98 | **62.67** ± 1.21 | 100.00 | 88.84 | 1 -> 1 |
| Waterbirds | 0.9 | GDRO-FT | 0.3 | 3 | 277 | **65.78** ± 0.48 | 100.00 | 88.28 | **66.25** ± 1.11 | 100.00 | 88.14 | 0 -> 0 |
| Waterbirds | 0.9 | GDRO-FT | 1.0 | 3 | 274 | **70.30** ± 1.88 | 100.00 | 90.38 | **70.66** ± 1.53 | 100.00 | 90.59 | 0 -> 0 |
| Waterbirds | 0.9 | GDRO-FT | 3.0 | 3 | 144 | **71.03** ± 1.27 | 100.00 | 90.75 | **71.13** ± 1.71 | 100.00 | 90.95 | 0 -> 0 |
| Waterbirds | 0.9 | GDRO-FT | 4.0 | 3 | 116 | **70.98** ± 1.15 | 100.00 | 90.75 | **70.98** ± 1.45 | 100.00 | 90.93 | 0 -> 0 |
| Waterbirds | 0.9 | GDRO-FT | 5.0 | 3 | 97 | **70.98** ± 1.19 | 100.00 | 90.79 | **71.03** ± 1.53 | 100.00 | 90.94 | 0 -> 0 |
| Waterbirds | 0.9 | GDRO-FT | 7.0 | 3 | 73 | **70.87** ± 1.24 | 100.00 | 90.77 | **71.03** ± 1.53 | 100.00 | 90.98 | 0 -> 0 |
| Waterbirds | 0.9 | GDRO-FT | 10.0 | 3 | 60 | **70.72** ± 1.27 | 100.00 | 90.80 | **71.24** ± 1.51 | 100.00 | 91.05 | 0 -> 0 |

## GDRO con wd=0 contra el wd de la Tabla 1

Solo las filas que ya existen en disco. El resto esta corriendo; ver `results/experimentos_estado.md`.

| dataset | c_A | metodo | wd | n | ep sel | WGA test sel | WGA train sel | acc sel | WGA test ult | WGA train ult | acc ult | norm^2 sel -> ult |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Waterbirds | 0.9 | GDRO | 0.0 | 3 | 47 | **83.90** ± 0.09 | 93.67 | 90.31 | **72.95** ± 3.94 | 99.60 | 89.91 | 8432 -> 8433 |
| Waterbirds | 0.9 | GDRO | 0.0001 | 3 | 47 | **83.90** ± 0.09 | 93.67 | 90.31 | **72.95** ± 3.94 | 99.60 | 89.92 | 8432 -> 8429 |
| Waterbirds | 0.9 | GDRO | 1.0 | 3 | 69 | **86.66** ± 0.52 | 95.26 | 91.34 | **59.06** ± 7.85 | 75.72 | 70.74 | 2973 -> 94 |
| MNIST-CIFAR | 0.9 | GDRO | 0.0 | 3 | 2768 | **82.37** ± 1.80 | 88.55 | 83.93 | **77.32** ± 2.42 | 93.90 | 81.10 | 86 -> 95 |
| CelebA | 0.9 | GDRO | 0.1 | 3 | 7 | **85.19** ± 0.85 | 88.65 | 91.40 | **54.81** ± 1.28 | 99.34 | 92.29 | 6898 -> 2333 |
| CivilComments | 0.9 | GDRO | 0.01 | 3 | 1 | **59.53** ± 5.90 | 97.82 | 81.96 | **50.55** ± 2.08 | 99.22 | 80.64 | 203769 -> 203439 |
| MNIST-CIFAR | 0.9 | GDRO | 0.0001 | 3 | 1853 | **82.96** ± 0.73 | 85.72 | 85.90 | **77.34** ± 0.82 | 94.43 | 86.73 | 82 -> 94 |
| MultiNLI | 0.9 | GDRO | 0.0 | 3 | 3 | **76.13** ± 1.23 | 86.73 | 81.60 | **74.77** ± 0.22 | 91.43 | 82.02 | 204632 -> 204684 |
