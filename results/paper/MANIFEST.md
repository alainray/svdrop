# MANIFEST de las tablas del paper

Cada seccion es una tabla o figura del paper. Los CSV se regeneran con
`python3 analysis/tablas_paper.py [tabla ...]`; ninguna cifra se escribe
a mano. Los directorios de origen salen de la columna `run_dir` del
propio CSV.

La seleccion de epoca es argmax del worst-group de validacion, igual que
`analysis/wg_results.py`. Cada CSV trae el punto elegido (`sel_*`) y la
ultima epoca (`ult_*`), ademas de `run_dir` y `criterio` por fila.

## tab:wg_summary (columnas end-to-end)

- CSV: `results/paper/tab_wg_summary_e2e.csv` (252 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-14)
- Criterios de seleccion presentes: avg_acc, val_worst
- Directorios de origen:
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_50`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_625`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_75`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_875`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/rw_erm_50`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/rw_erm_625`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/rw_erm_75`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/rw_erm_875`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/erm_0.0`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/erm_0.25`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/erm_0.5`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/erm_0.75`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/erm_0.9`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.0`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.25`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.5`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.75`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.9`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/rw_erm_0.0`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/rw_erm_0.25`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/rw_erm_0.5`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/rw_erm_0.75`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/rw_erm_0.9`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MultiNLI/erm_0.9`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MultiNLI/gdro_0.9`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MultiNLI/rw_erm_0.9`
  - `results/CUB/e2e.erm__c-50__bal-none__frac-1.0__wd-1e-04__lr-1e-3__ep-301`
  - `results/CUB/e2e.erm__c-625__bal-none__frac-1.0__wd-1e-04__lr-1e-3__ep-301`
  - `results/CUB/e2e.erm__c-75__bal-none__frac-1.0__wd-1e-04__lr-1e-3__ep-301`
  - `results/CUB/e2e.erm__c-875__bal-none__frac-1.0__wd-1e-04__lr-1e-3__ep-301`
  - `results/CUB/e2e.erm__c-95__bal-none__frac-1.0__wd-1e-4__lr-1e-3__ep-301`
  - `results/CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301`
  - `results/CUB/e2e.rw__c-95__bal-rw__frac-1.0__wd-1e-4__lr-1e-3__ep-301`
  - `results/CelebA/e2e.erm__c-0.0__bal-none__frac-1.0__wd-1e-4__lr-1e-4__ep-51`
  - `results/CelebA/e2e.erm__c-0.25__bal-none__frac-1.0__wd-1e-4__lr-1e-4__ep-51`
  - `results/CelebA/e2e.erm__c-0.5__bal-none__frac-1.0__wd-1e-4__lr-1e-4__ep-51`
  - `results/CelebA/e2e.erm__c-0.75__bal-none__frac-1.0__wd-1e-4__lr-1e-4__ep-51`
  - `results/CelebA/e2e.erm__c-0.9__bal-none__frac-1.0__wd-1e-4__lr-1e-4__ep-51`
  - `results/CelebA/e2e.gdro__c-0.0__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.25__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.5__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.75__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.rw__c-0.0__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.rw__c-0.25__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.rw__c-0.5__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.rw__c-0.75__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.rw__c-0.9__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/civilcomments/e2e.erm__c-0.0__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.erm__c-0.25__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.erm__c-0.5__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.erm__c-0.75__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.erm__c-0.9__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.0__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.25__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.5__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.75__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.rw__c-0.0__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.rw__c-0.25__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.rw__c-0.5__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.rw__c-0.75__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.rw__c-0.9__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`

## tab:wb_erm_l2

- CSV: `results/paper/tab_wb_erm_l2.csv` (33 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-14)
- Criterios de seleccion presentes: avg_acc, val_worst
- Directorios de origen:
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.erm__c-95__bal-none__frac-1.0__wd-1.0__lr-1e-3__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.erm__c-95__bal-none__frac-1.0__wd-1e-01__lr-1e-3__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.erm__c-95__bal-none__frac-1.0__wd-1e-02__lr-1e-3__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.erm__c-95__bal-none__frac-1.0__wd-1e-4__lr-1e-3__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-1e-04__lr-1e-05__ep-301`

## tab:wb_l2 / barrido de L2 en finetuning

- CSV: `results/paper/tab_wb_l2_ft.csv` (30 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-14)
- Criterios de seleccion presentes: val_worst
- Directorios de origen:
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-0.3__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-0__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-10__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-3__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-4__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-5__lr-1e-5__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-7__lr-1e-5__ep-301__bn-eval`

## nueva: GDRO con wd=0 contra el wd de la Tabla 1

- CSV: `results/paper/tab_gdro_wd0.csv` (132 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-14)
- Criterios de seleccion presentes: val_worst
- Directorios de origen:
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_50`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_625`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_75`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/CUB/gdro_875`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.0`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.25`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.5`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.75`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MNISTCIFAR/gdro_0.9`
  - `/mnt/wapol/archive/asoto/araymond/svdrop/results/MultiNLI/gdro_0.9`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-50__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-625__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-75__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-875__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/e2e.gdro__c-0.0__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/e2e.gdro__c-0.25__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/e2e.gdro__c-0.5__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/e2e.gdro__c-0.75__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/e2e.gdro__c-0.0__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/e2e.gdro__c-0.25__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/e2e.gdro__c-0.5__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/e2e.gdro__c-0.75__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/e2e.gdro__c-std__bal-rw__frac-1.0__wd-0.01__lr-2e-05__ep-6`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/e2e.gdro__c-std__bal-rw__frac-1.0__wd-0.1__lr-2e-05__ep-6`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/e2e.gdro__c-std__bal-rw__frac-1.0__wd-1.0__lr-2e-05__ep-6`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/e2e.gdro__c-0.0__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/e2e.gdro__c-0.25__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/e2e.gdro__c-0.5__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/e2e.gdro__c-0.75__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5`
  - `results/CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301`
  - `results/CelebA/e2e.gdro__c-0.0__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.25__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.5__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.75__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/CelebA/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51`
  - `results/civilcomments/e2e.gdro__c-0.0__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.25__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.5__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.75__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`
  - `results/civilcomments/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5`

## nueva: GDRO-FT con wd=0 contra el wd del recipe

- CSV: `results/paper/tab_gdro_ft_wd0.csv` (108 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-14)
- Criterios de seleccion presentes: val_worst
- Directorios de origen:
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-50__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-50__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-625__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-625__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-75__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-75__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-875__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-875__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`

## Pendientes de este manifiesto

- Las columnas de finetuning de `tab:wg_summary` (RW-FT, GDRO-FT, SUBG,
  GDRO+) no estan aca: se estan rehaciendo con el protocolo B
  (`bn-eval` + `head_split` train/val, `scripts/ft_table1.sh`). Se agregan
  cuando esa tanda cierre.
- `analysis/Compile_Results_Clean.ipynb` quedo obsoleto: usa la convencion
  de nombres antigua y un solo nivel de correlacion para CelebA,
  CivilComments y MultiNLI. No usarlo para regenerar la Tabla 1.
