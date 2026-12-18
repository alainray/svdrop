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
- Script: `analysis/tablas_paper.py` (2026-12-18)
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
- Script: `analysis/tablas_paper.py` (2026-12-18)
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
- Script: `analysis/tablas_paper.py` (2026-12-18)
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
- Script: `analysis/tablas_paper.py` (2026-12-18)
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

- CSV: `results/paper/tab_gdro_ft_wd0.csv` (171 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-18)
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
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0.1__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0.1__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0.1__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-1e-04__lr-0.001__ep-5001__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/MNISTCIFAR/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0.1__lr-0.001__ep-5001__bn-eval`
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
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.0__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.25__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.5__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.75__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-10.0__lr-1e-05__ep-5__bn-eval`
  - `/workspaces/ventress-workspace1/asoto/araymond/svdrop/results/civilcomments/ft.erm.gdro__c-0.9__src-train__bal-rw__frac-1.0__wd-3.0__lr-1e-05__ep-5__bn-eval`

## tab:wg_summary (columnas de finetuning, ambas variantes de head_split)

- CSV: `results/paper/tab_wg_summary_ft.csv` (630 filas, una por corrida x semilla x criterio)
- Script: `analysis/tablas_paper.py` (2026-12-18)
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

## accuracy del atributo espurio sobre las direcciones de PCA

- CSV: `results/paper/tab_pca_attr_seed111.csv` (330 filas), `results/paper/tab_pca_attr_seed222.csv` (330 filas), `results/paper/tab_pca_attr_seed333.csv` (330 filas)
- Script: la medicion A/B/C sobre `pca_reps/`, NO `tablas_paper.py`.
  Insumo: `pca_reps/<dataset>/<metodo>_c-<nivel>/seed_<semilla>/`, que
  produce `scripts/pca_reps.sh`.

Mide cuanto del atributo espurio sigue siendo decodificable desde las
features congeladas proyectadas a PCA: contesta si GDRO y RW *eliminan*
el atributo o solo dejan de apoyarse en el. Tres criterios, todos con
regresion logistica (`max_iter=1000`, `C=1.0`):

- **A** -- `class_weight="balanced"`, accuracy plana sobre el test.
- **B** -- `sample_weight` de 1/n por celda (y,a), evaluado como promedio
  no ponderado de la accuracy de cada grupo de test.
- **C** -- criterios de B, una sola logistica sobre varias direcciones
  juntas: las 10 primeras (`todas-10`) y las k del dataset (`todas-k`).

Lectura: el atributo espurio sigue presente en las representaciones de
GDRO y RW, 1 o 2 puntos por debajo de ERM en CelebA, CivilComments y
Waterbirds, y sin diferencia medible en MNIST-CIFAR. La mejor direccion
individual da ~0.70 contra ~0.92 en conjunto: el atributo esta
distribuido, no concentrado en una direccion principal.

Que criterio reportar cambia con el dataset, y hay que mirar la columna
`acc_mayoritaria_cruda` antes de elegir. El atributo no esta balanceado
igual en todos:

| dataset | base cruda | base por grupo | reportar |
|---|---|---|---|
| MNIST-CIFAR | 0.50 | 0.50 | A (B y C tambien valen) |
| MultiNLI | **0.93** | 0.50 | B/C; A queda por debajo de la base |
| CelebA | 0.61 | 0.50 | B/C |
| CivilComments, Waterbirds | -- | 0.50 | B/C |

En MultiNLI la negacion esta en el 7% de los ejemplos: una sonda que
prediga siempre "sin negacion" saca 0.9298, por encima del 0.8663 que
saca la sonda real, asi que el criterio A ahi es peor que el trivial. El
criterio B, que neutraliza el desbalance, da 0.82 contra una base de
0.50 y si es informativo. En MNIST-CIFAR pasa lo contrario: el atributo
esta balanceado 50/50 y la accuracy plana significa algo. Para eso estan
las columnas `acc_mayoritaria_cruda` y `acc_mayoritaria_por_grupo`.

MNIST-CIFAR merece una nota. Su train tiene phi=+0.905 y su test
phi=-0.920: el signo se invierte, cosa que no pasa en los otros cuatro.
Como A/B/C ajustan en train y evaluan en test, se verifico que eso no
contamine la medicion: la validacion cruzada dentro del test, que no
cruza la inversion, da 0.997 contra 0.992 de train->test, y la
prediccion de la sonda concuerda 0.992 con el atributo y solo 0.048 con
la clase. No hay artefacto porque el digito es casi linealmente
separable y no queda margen para que el corrimiento muerda; es otra
situacion que la informativeness, donde se predice la clase.

Tampoco hay problema de precision en MNIST-CIFAR, pese a que sus grupos
de test son 18/478/482/22. En el punto de operacion medido (p~0.996) el
error estandar del promedio de los 4 grupos es 0.0050, o sea un
intervalo de 95% de +-1.0 puntos, no los +-7.9 que daria calcularlo en
p=0.5. B y C si son informativos ahi.

Que modelo es RW en MNIST-CIFAR: hay dos candidatos en
`pretrained_models/MNISTCIFAR/` y no son el mismo modelo. El de la
Tabla 2 es `rw_erm_0.9_<semilla>.pth`, copiado desde
`results/MNISTCIFAR/rw_erm_0.9/model_outputs_<semilla>/best_model.pth`
de la copia congelada; su `best_model` se selecciona con
`min(avg_group_acc)`, o sea val_worst, y las epocas en que lo guardo
(2737/2593/2142) coinciden con el `ep_sel` de `tab_wg_summary_e2e.csv`.
El `reweight_0.9_<semilla>.pth` que tambien esta ahi es otra corrida y
difiere en los 8 tensores: no usarlo.

Asimetria a declarar: el checkpoint de ERM esta seleccionado por
`avg_acc`, no por val_worst, porque con `loss_type=erm` y sin
`reweight_groups` ese es el criterio de `best_model`. El desfase es
despreciable --el val_worst de validacion empata bajo los dos criterios,
en test difiere 0.40/0/0.40 puntos y la norma^2 se mueve 0.04-- pero RW
y GDRO entran por val_worst y ERM por avg_acc.

## Pendientes de este manifiesto

- Las columnas de finetuning de `tab:wg_summary` (RW-FT, GDRO-FT, SUBG,
  GDRO+) no estan aca: se estan rehaciendo con el protocolo B
  (`bn-eval` + `head_split` train/val, `scripts/ft_table1.sh`). Se agregan
  cuando esa tanda cierre.
- `analysis/Compile_Results_Clean.ipynb` quedo obsoleto: usa la convencion
  de nombres antigua y un solo nivel de correlacion para CelebA,
  CivilComments y MultiNLI. No usarlo para regenerar la Tabla 1.
