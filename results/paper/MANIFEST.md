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
- Script: `analysis/tablas_paper.py` (2026-12-17)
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
- Script: `analysis/tablas_paper.py` (2026-12-17)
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
- Script: `analysis/tablas_paper.py` (2026-12-17)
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
- Script: `analysis/tablas_paper.py` (2026-12-17)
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

## nueva: GDRO-FT a lo largo del eje de lambda

- CSV: `results/paper/tab_gdro_ft_wd0.csv` (147 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-17)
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
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.001__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.01__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.1__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-1.0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-train__bal-rw__frac-1.0__wd-0.01__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-train__bal-rw__frac-1.0__wd-0.1__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-train__bal-rw__frac-1.0__wd-0__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-train__bal-rw__frac-1.0__wd-1.0__lr-2e-05__ep-5__bn-eval`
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
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-10.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-3.0__lr-1e-05__ep-5__bn-eval`

## tab:wg_summary (columnas de finetuning, ambas variantes de head_split)

- CSV: `results/paper/tab_wg_summary_ft.csv` (630 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-17)
- Criterios de seleccion presentes: val_worst
- Directorios de origen:
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-50__src-train__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-50__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-50__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-50__src-val__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-50__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-50__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-625__src-train__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-625__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-625__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-625__src-val__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-625__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-625__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-75__src-train__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-75__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-75__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-75__src-val__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-75__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-75__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-875__src-train__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-875__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-875__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-875__src-val__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-875__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-875__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-95__src-train__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-95__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-95__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-95__src-val__bal-none__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-95__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.erm__c-95__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-50__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-50__src-train__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-50__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-50__src-val__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-625__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-625__src-train__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-625__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-625__src-val__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-75__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-75__src-train__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-75__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-75__src-val__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-875__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-875__src-train__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-875__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-875__src-val__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-train__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-val__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CUB/ft.erm.gdro__c-95__src-val__bal-sub__frac-1.0__wd-1.0__lr-1e-05__ep-301__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.0__src-train__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.0__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.0__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.0__src-val__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.0__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.0__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.25__src-train__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.25__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.25__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.25__src-val__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.25__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.25__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.5__src-train__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.5__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.5__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.5__src-val__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.5__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.5__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.75__src-train__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.75__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.75__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.75__src-val__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.75__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.75__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.9__src-train__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.9__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.9__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.9__src-val__bal-none__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.9__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.erm__c-0.9__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-4__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.0__src-train__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.0__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.0__src-val__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.25__src-train__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.25__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.25__src-val__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.5__src-train__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.5__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.5__src-val__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.75__src-train__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.75__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.75__src-val__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.9__src-train__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.9__src-val__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/CelebA/ft.erm.gdro__c-0.9__src-val__bal-sub__frac-1.0__wd-0.1__lr-1e-05__ep-51__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.0__src-train__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.0__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.0__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.0__src-val__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.0__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.0__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.25__src-train__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.25__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.25__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.25__src-val__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.25__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.25__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.5__src-train__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.5__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.5__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.5__src-val__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.5__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.5__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.75__src-train__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.75__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.75__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.75__src-val__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.75__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.75__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.9__src-train__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.9__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.9__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.9__src-val__bal-none__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.9__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.erm__c-0.9__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.75__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.75__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.75__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-train__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-val__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.9__src-val__bal-sub__frac-1.0__wd-1e-4__lr-1e-3__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.erm__c-std__src-train__bal-none__frac-1.0__wd-0.1__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.erm__c-std__src-train__bal-rw__frac-1.0__wd-0.1__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.erm__c-std__src-train__bal-sub__frac-1.0__wd-0.0__lr-2e-5__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.erm__c-std__src-val__bal-none__frac-1.0__wd-0.1__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.erm__c-std__src-val__bal-rw__frac-1.0__wd-0.1__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.erm__c-std__src-val__bal-sub__frac-1.0__wd-0.0__lr-2e-5__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-train__bal-rw__frac-1.0__wd-0.1__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-train__bal-sub__frac-1.0__wd-0.0__lr-2e-5__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-val__bal-rw__frac-1.0__wd-0.1__lr-2e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MultiNLI/ft.erm.gdro__c-std__src-val__bal-sub__frac-1.0__wd-0.0__lr-2e-5__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.0__src-train__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.0__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.0__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.0__src-val__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.0__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.0__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.25__src-train__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.25__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.25__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.25__src-val__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.25__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.25__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.5__src-train__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.5__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.5__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.5__src-val__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.5__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.5__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.75__src-train__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.75__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.75__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.75__src-val__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.75__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.75__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.9__src-train__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.9__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.9__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.9__src-val__bal-none__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.9__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.erm__c-0.9__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.0__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.0__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.0__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-val__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-val__bal-sub__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`

## Pendientes de este manifiesto

- Las columnas de finetuning de `tab:wg_summary` (RW-FT, GDRO-FT, SUBG,
  GDRO+) no estan aca: se estan rehaciendo con el protocolo B
  (`bn-eval` + `head_split` train/val, `scripts/ft_table1.sh`). Se agregan
  cuando esa tanda cierre.
- `analysis/Compile_Results_Clean.ipynb` quedo obsoleto: usa la convencion
  de nombres antigua y un solo nivel de correlacion para CelebA,
  CivilComments y MultiNLI. No usarlo para regenerar la Tabla 1.

## nueva: accuracy del atributo espurio sobre las direcciones de PCA

`tab_pca_attr_seed111.csv`, `tab_pca_attr_seed222.csv`,
`tab_pca_attr_seed333.csv` -- 197 filas de datos cada uno.

Mide cuanto del atributo espurio sigue siendo decodificable desde las
features congeladas proyectadas a PCA, para contestar si GDRO y RW
*eliminan* el atributo o solo dejan de apoyarse en el. Insumo:
`pca_reps/<dataset>/<metodo>_c-<nivel>/seed_<semilla>/`, que produce
`scripts/pca_reps.sh`.

OJO: estos tres CSV NO los genera `analysis/tablas_paper.py`, asi que
regenerar el MANIFEST no los vuelve a listar; esta seccion es a mano.

Tres criterios por direccion, todos con regresion logistica
(`max_iter=1000`, `C=1.0`):

- **A** -- `class_weight="balanced"`, accuracy plana sobre el test.
- **B** -- `sample_weight` de 1/n por celda (y,a), evaluado como promedio
  no ponderado de las 4 accuracies por grupo.
- **C** -- igual que B pero conjunto, sobre las 10 primeras direcciones
  (`todas-10`) y sobre las k del dataset (`todas-k`).

Resultado de cabecera, criterio C `todas-k`, media de 3 semillas, azar 0.5:

| dataset | k | ERM | RW | GDRO |
|---|---|---|---|---|
| CelebA | 400 | 0.922 +- 0.004 | 0.900 +- 0.003 | 0.900 +- 0.001 |
| CivilComments | 50 | 0.914 +- 0.007 | 0.894 +- 0.008 | 0.912 +- 0.005 |
| Waterbirds | 200 | 0.920 +- 0.006 | 0.913 +- 0.002 | 0.918 +- 0.001 |

Lectura: el atributo espurio sigue presente en las representaciones de
GDRO y RW, apenas 1 o 2 puntos por debajo de ERM. Con `todas-10` el unico
caso aparte es RW en CivilComments (0.694), donde el atributo queda mas
repartido mas alla de las 10 primeras direcciones. La mejor direccion
individual da ~0.70 contra ~0.92 en conjunto: el atributo esta
distribuido, no concentrado en una direccion principal.

### Limitacion a declarar en MNIST-CIFAR

Los grupos del test de MNIST-CIFAR son 18 / 478 / 482 / 22. El promedio
sobre los 4 grupos de los criterios B y C tiene un error estandar de
0.041 en p=0.5 y 0.024 en p=0.9, o sea intervalos de 95% de +-7.9 y +-4.8
puntos, contra un efecto de interes de 1 a 2 puntos. B y C salen, pero no
pueden distinguir ese efecto, y su `sd_entre_grupos` queda dominada por
los dos grupos de 18 y 22 ejemplos. El criterio A, que es accuracy plana
sobre los 1000 del test, si es informativo: es el que hay que reportar
para MNIST-CIFAR.

### Que modelo es "RW" en MNIST-CIFAR

Hay dos candidatos en `pretrained_models/MNISTCIFAR/` y no son el mismo
modelo. El de la Tabla 2 es `rw_erm_0.9_<semilla>.pth`, copiado desde
`results/MNISTCIFAR/rw_erm_0.9/model_outputs_<semilla>/best_model.pth` de
la copia congelada; su `best_model` se selecciona con
`min(avg_group_acc)`, o sea val_worst, y las epocas en que lo guardo
(2737 / 2593 / 2142) coinciden con el `ep_sel` de
`tab_wg_summary_e2e.csv`. El `reweight_0.9_<semilla>.pth` que tambien
esta ahi es otra corrida y difiere en los 8 tensores: no usarlo.

Asimetria que conviene declarar: el checkpoint de ERM es el seleccionado
por `avg_acc`, no por val_worst, porque con `loss_type=erm` y sin
`reweight_groups` ese es el criterio de `best_model`. El desfase es
despreciable --el val_worst de validacion empata bajo los dos criterios,
en test difiere 0.40 / 0 / 0.40 puntos y la norma^2 se mueve 0.04-- pero
RW y GDRO entran por val_worst y ERM por avg_acc.
