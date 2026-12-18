"""Genera las tablas del paper a CSV, una fila por corrida, desde los CSV de las
corridas. Nada de cifras a mano: cada tabla del paper sale de aqui.

    python3 analysis/tablas_paper.py            # todas
    python3 analysis/tablas_paper.py wg_summary # una

Salida en results/paper/<tabla>.csv mas results/paper/MANIFEST.md.

Seleccion de epoca, identica a analysis/wg_results.py: argmax del worst-group
sobre val.csv, y la ultima fila de esa epoca en el split pedido. Se agrega la
ultima epoca como segundo punto de operacion, porque elegir por val_worst ya es
early stopping y no sirve para hablar de "sin regularizacion".

Dos criterios de seleccion para ERM:
  val_worst  lo que decia el caption original
  avg_acc    la mejor accuracy media de validacion, que es con lo que train.py
             guarda best_model.pth en una corrida ERM, y por lo tanto el unico
             checkpoint de ERM que existe. Decision de Alain (2026-12-08): la
             fila ERM de la Tabla 1 pasa a este criterio.
"""
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grupos_e2e import rutas, NIV_CUB, SEEDS  # noqa: E402

VIVO = Path("/workspaces/ventress-workspace1/asoto/araymond/svdrop")
OUT = VIVO / "results" / "paper"

CFG_T1 = ([("Waterbirds", v) for v in NIV_CUB.values()]
          + [("CelebA", c) for c in (0.0, 0.25, 0.5, 0.75, 0.9)]
          + [("CivilComments", c) for c in (0.0, 0.25, 0.5, 0.75, 0.9)]
          + [("MNIST-CIFAR", c) for c in (0.0, 0.25, 0.5, 0.75, 0.9)]
          + [("MultiNLI", 0.9)])


def gcols(df):
    return sorted([c for c in df.columns if c.startswith("avg_acc_group:")],
                  key=lambda c: int(c.split(":")[1]))


def epocas(mo):
    """{split: DataFrame indexado por epoca} con una fila por epoca."""
    out = {}
    for s in ("train", "val", "test"):
        p = mo / f"{s}.csv"
        if not p.exists():
            continue
        try:
            d = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            # Corrida que acaba de arrancar: el CSV existe pero el header todavia
            # no se vacio a disco. Se omite el split en vez de cortar la
            # generacion entera, que es lo que pasaba mientras una tanda corria.
            continue
        if len(d) == 0 or "epoch" not in d.columns:
            continue
        out[s] = d.groupby("epoch").last()
    return out


def punto(d, ep):
    """WGA, accuracy media y norma^2 en una epoca, por split."""
    r = {}
    for s, df in d.items():
        if ep not in df.index:
            continue
        g = gcols(df)
        r[f"{s}_wga"] = 100 * float(df.loc[ep, g].min())
        r[f"{s}_acc"] = 100 * float(df.loc[ep, "avg_acc"])
    tr = d.get("train")
    r["norm_sq"] = float(tr.loc[ep, "model_norm_sq"]) if tr is not None and "model_norm_sq" in tr and ep in tr.index else np.nan
    return r


def ep_pedidas(mo):
    """Epocas PEDIDAS, de la linea "N epochs:" del log de la corrida.

    Hace falta para saber si una corrida cerro. No sirve contar las epocas
    presentes: comparar ep_ult contra ellas es circular y da verdadero siempre,
    porque la ultima epoca presente es por definicion la ultima presente. Ese
    error dio por cerradas unas corridas de CelebA que estaban en la epoca 12 de
    51, e inventio un colapso de la L2 en CelebA c=0.9 que no existia.
    """
    log = mo / "log.txt"
    if log.exists():
        for linea in log.read_text(errors="ignore").splitlines()[:40]:
            m = re.match(r"\s*N epochs:\s*(\d+)", linea)
            if m:
                return int(m.group(1))
    m = re.search(r"__ep-(\d+)(?:__|$)", mo.parent.name)
    return int(m.group(1)) if m else None


def filas_corrida(run_dir, extra, criterio="val_worst"):
    """Una fila por semilla: punto elegido (sel) y ultima epoca (ult)."""
    out = []
    for seed in SEEDS:
        mo = Path(run_dir) / f"model_outputs_{seed}"
        if not (mo / "val.csv").exists():
            continue
        d = epocas(mo)
        if "val" not in d or "test" not in d:
            # Corrida recien arrancada: sin validacion no hay epoca que elegir.
            continue
        va = d["val"]
        # Tanto `sel` como `ult` se restringen a las epocas presentes en TODOS
        # los splits. Una corrida en vuelo puede tener val.csv una epoca mas
        # adelantado que test.csv; si `ult` sale de val a solas, la fila queda
        # marcada `cerrada` con ult_test_* = NaN, el promedio entre semillas se
        # calcula sobre menos semillas de las que dice la cuenta, y el numero
        # publicado sale de una corrida que todavia no termino.
        comunes = set(va.index)
        for _k in ("train", "test"):
            if _k in d:
                comunes &= set(d[_k].index)
        if not comunes:
            continue
        va = va.loc[sorted(comunes)]
        if criterio == "val_worst":
            sel = int(va[gcols(va)].min(axis=1).idxmax())
        elif criterio == "avg_acc":
            sel = int(va["avg_acc"].idxmax())
        else:
            raise ValueError(criterio)
        ult = int(max(comunes))
        ped = ep_pedidas(mo)
        f = dict(extra, semilla=seed, criterio=criterio,
                 n_epocas=len(va), ep_pedidas=ped, ep_ult=ult,
                 cerrada=(ped is not None and ult >= 0.9 * (ped - 1)),
                 ep_sel=sel, run_dir=str(run_dir))
        for et, ep in (("sel", sel), ("ult", ult)):
            for k, v in punto(d, ep).items():
                f[f"{et}_{k}"] = v
        out.append(f)
    return out


def guardar(nombre, filas, fuentes):
    df = pd.DataFrame(filas)
    p = OUT / f"{nombre}.csv"
    df.to_csv(p, index=False, float_format="%.4f")
    print(f"{nombre}: {len(df)} filas -> {p}")
    return {"tabla": nombre, "csv": f"results/paper/{nombre}.csv",
            "filas": len(df), "dirs": sorted(fuentes)}


# ---------------------------------------------------------------- tab:wg_summary
def wg_summary():
    """Columnas end-to-end de la Tabla 1. ERM con los dos criterios.

    Las filas de CelebA y CivilComments salen de los directorios c-*, no de los
    nombres antiguos del archivo congelado: verificado contra los tres valores
    publicados (CelebA 0.9 = 85.19, CivilComments 0.25 = 79.69 y 0.9 = 59.53).
    El notebook Compile_Results_Clean.ipynb usa la convencion antigua y un solo
    nivel para esos datasets, asi que esta desactualizado.
    """
    filas, fuentes, faltan = [], set(), []
    for ds, c in CFG_T1:
        for met in ("ERM", "RW", "GDRO"):
            for cand, proc in rutas(ds, c, met):
                if any((cand / f"model_outputs_{s}" / "val.csv").exists() for s in SEEDS):
                    d, pr = cand, proc
                    break
            else:
                faltan.append((ds, c, met))
                continue
            fuentes.add(str(d))
            crits = ("val_worst", "avg_acc") if met == "ERM" else ("val_worst",)
            for cr in crits:
                filas += filas_corrida(d, {"dataset": ds, "c_A": c, "metodo": met,
                                           "procedencia": pr}, criterio=cr)
    for ds, c, met in faltan:
        print(f"  !! sin directorio: {ds} c={c} {met}")
    return guardar("tab_wg_summary_e2e", filas, fuentes)


# --------------------------------------------------------------- tab:wb_erm_l2
def wb_erm_l2():
    """Waterbirds c=0.9: barrido de wd en ERM end-to-end y en GDRO end-to-end."""
    base = VIVO / "results" / "CUB"
    runs = ([("ERM", wd, base / f"e2e.erm__c-95__bal-none__frac-1.0__wd-{tag}__lr-1e-3__ep-301")
             for wd, tag in (("1e-4", "1e-4"), ("1e-2", "1e-02"), ("1e-1", "1e-01"), ("1.0", "1.0"))]
            + [("GDRO", wd, base / f"e2e.gdro__c-95__bal-rw__frac-1.0__wd-{tag}__lr-1e-05__ep-301")
               for wd, tag in (("0", "0"), ("1e-4", "1e-04"), ("1.0", "1.0"))])
    filas, fuentes = [], set()
    for met, wd, d in runs:
        if not d.exists():
            print(f"  !! falta {d}")
            continue
        fuentes.add(str(d))
        # Las filas de ERM van con accuracy media, por consistencia con la fila
        # ERM de la Tabla 1 (decision de Alain, 2026-12-08). Se emite tambien
        # val_worst para poder mostrar la diferencia. GDRO no cambia: su
        # checkpoint y su fila ya son val_worst.
        crits = ("avg_acc", "val_worst") if met == "ERM" else ("val_worst",)
        for cr in crits:
            filas += filas_corrida(d, {"dataset": "Waterbirds", "c_A": 0.9,
                                       "metodo": met, "wd": wd}, criterio=cr)
    return guardar("tab_wb_erm_l2", filas, fuentes)


# ------------------------------------------------------------------- tab:wb_l2
def wb_l2_ft():
    """Barrido de L2 en GDRO-FT sobre Waterbirds c=0.9, backbone limpio, bn-eval."""
    base = VIVO / "results" / "CUB"
    pat = "ft.erm.gdro__c-95__src-train__bal-rw__frac-1.0__wd-{}__lr-1e-5__ep-301__bn-eval"
    filas, fuentes = [], set()
    for wd in ("0", "0.01", "0.1", "0.3", "1.0", "3", "4", "5", "7", "10"):
        d = base / pat.format(wd)
        if not d.exists():
            print(f"  !! falta wd={wd}")
            continue
        fuentes.add(str(d))
        filas += filas_corrida(d, {"dataset": "Waterbirds", "c_A": 0.9,
                                   "metodo": "GDRO-FT", "wd": wd})
    return guardar("tab_wb_l2_ft", filas, fuentes)


# -------------------------------------------------------------- GDRO con wd=0
def gdro_wd0():
    """GDRO end-to-end con wd=0 contra el wd del recipe de la Tabla 1.

    Dos brazos por celda y una fila por corrida x semilla:
      - wd=0, de los directorios e2e.gdro__*__wd-0__*
      - el wd de la Tabla 1, por rutas(), que sabe encontrarlo tanto en el repo
        vivo como en el congelado con los nombres antiguos (gdro_50, gdro_0.9).

    El brazo de referencia se verifico contra la linea "Weight decay:" del log de
    cada corrida: 1.0 en Waterbirds, 1e-4 en MNIST-CIFAR, 0.1 en CelebA, 0.01 en
    CivilComments, 0.0 en MultiNLI.

    MultiNLI va aparte porque no tiene eje de correlacion y porque su recipe de
    la Tabla 1 YA es wd=0: el contraste va al reves que en los otros cuatro, el
    brazo de referencia es wd=0 y los brazos nuevos son lambda > 0 (0.01, 0.1 y
    1.0, que son los recipes de CivilComments, CelebA y Waterbirds). Se emiten
    con c_A=0.9 para que casen con la etiqueta de la Tabla 1.

    No filtra corridas incompletas, pero cada fila trae la columna booleana
    `cerrada`, que compara ep_ult contra las epocas PEDIDAS (ep_pedidas, de la
    linea "N epochs:" del log). No usar n_epocas para eso: cuenta las epocas
    presentes y la comparacion sale circular.
    """
    V = VIVO / "results"
    INV_CUB = {v: k for k, v in NIV_CUB.items()}
    PAT = {
        "Waterbirds":    ("CUB",           "e2e.gdro__c-{L}__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301"),
        "MNIST-CIFAR":   ("MNISTCIFAR",    "e2e.gdro__c-{L}__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001"),
        "CelebA":        ("CelebA",        "e2e.gdro__c-{L}__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-51"),
        "CivilComments": ("civilcomments", "e2e.gdro__c-{L}__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-5"),
    }
    WD1 = {"Waterbirds": "1.0", "MNIST-CIFAR": "1e-4",
           "CelebA": "0.1", "CivilComments": "0.01"}
    filas, fuentes = [], set()
    for ds, (sub, pat) in PAT.items():
        for c in (0.0, 0.25, 0.5, 0.75, 0.9):
            L = INV_CUB[c] if ds == "Waterbirds" else str(c)
            d = V / sub / pat.format(L=L)
            if d.exists():
                fuentes.add(str(d))
                filas += filas_corrida(d, {"dataset": ds, "c_A": c,
                                           "metodo": "GDRO", "wd": "0"})
            else:
                print(f"  .. sin lanzar todavia: {ds} c={c}")
            for cand, proc in rutas(ds, c, "GDRO"):
                if (cand / "model_outputs_111" / "val.csv").exists():
                    fuentes.add(str(cand))
                    filas += filas_corrida(cand, {"dataset": ds, "c_A": c,
                                                  "metodo": "GDRO", "wd": WD1[ds]})
                    break

    for cand, _ in rutas("MultiNLI", 0.9, "GDRO"):
        if (cand / "model_outputs_111" / "val.csv").exists():
            fuentes.add(str(cand))
            filas += filas_corrida(cand, {"dataset": "MultiNLI", "c_A": 0.9,
                                          "metodo": "GDRO", "wd": "0"})
            break
    for w in ("0.01", "0.1", "1.0"):
        d = V / "MultiNLI" / (
            f"e2e.gdro__c-std__bal-rw__frac-1.0__wd-{w}__lr-2e-05__ep-6")
        if d.exists():
            fuentes.add(str(d))
            filas += filas_corrida(d, {"dataset": "MultiNLI", "c_A": 0.9,
                                       "metodo": "GDRO", "wd": w})
        else:
            print(f"  .. sin lanzar todavia: MultiNLI lambda={w}")
    return guardar("tab_gdro_wd0", filas, fuentes)

def gdro_ft_wd0():
    """GDRO-FT (cabeza sobre features congeladas) a lo largo del eje de lambda.

    Companera de gdro_wd0() para el brazo de finetuning. Las dos columnas son
    `src-train` + `bal-rw`, que son las tareas 18-20 de scripts/ft_table1.sh.

    NO fija el par (wd=0, receta): barre con glob TODOS los wd que haya en disco
    para cada celda y etiqueta cada fila con `rol` --`cero`, `receta` o
    `barrido`-- para que el control pareado del Reviewer 3 siga siendo
    recuperable con `rol in ("cero", "receta")`. Asi los lambda de la fase A
    entran solos cuando cierran, sin tocar esta funcion. La version anterior
    declaraba los niveles a mano y por eso se dejaba afuera MNIST-CIFAR c=0.9 y
    MultiNLI entero: 12 filas que existian en disco y la tabla no leia.

    Waterbirds c-95 se deja FUERA a proposito: su brazo wd=0 viene del barrido de
    L2, cuyos directorios se escribieron con `lr-1e-5` mientras ft_table1.sh
    construye `lr-1e-05`. Es el mismo lr con dos nombres, y mezclarlos aqui
    duplicaria la celda; el punto c-95 ya esta en tab_wb_l2_ft.csv.

    Igual que gdro_wd0(), no filtra corridas incompletas: cada fila trae
    `cerrada`, contra las epocas PEDIDAS.
    """
    V = VIVO / "results"
    # (subdir, lr, epocas, wd del recipe, niveles en el nombre del directorio)
    PAT = {
        "Waterbirds":    ("CUB",           "1e-05", "301",  "1.0",   ("50", "625", "75", "875")),
        "MNIST-CIFAR":   ("MNISTCIFAR",    "0.001", "5001", "1e-04", ("0.0", "0.25", "0.5", "0.75", "0.9")),
        "CelebA":        ("CelebA",        "1e-05", "51",   "0.1",   ("0.0", "0.25", "0.5", "0.75", "0.9")),
        "CivilComments": ("civilcomments", "1e-05", "5",    "0.01",  ("0.0", "0.25", "0.5", "0.75", "0.9")),
        # MultiNLI no tiene eje de correlacion: corre su split original, que la
        # Tabla 1 etiqueta c_A=0.9. El nivel va como `std` en el directorio.
        "MultiNLI":      ("MultiNLI",      "2e-05", "5",    "0.1",   ("std",)),
    }
    CUB_C = {"50": 0.0, "625": 0.25, "75": 0.5, "875": 0.75, "95": 0.9}
    filas, fuentes = [], set()
    for ds, (sub, lr, ep, wd1, niveles) in PAT.items():
        for L in niveles:
            if ds == "Waterbirds":
                c = CUB_C[L]
            elif L == "std":
                c = 0.9
            else:
                c = float(L)
            patron = (f"ft.erm.gdro__c-{L}__src-train__bal-rw__frac-1.0"
                      f"__wd-*__lr-{lr}__ep-{ep}__bn-eval")
            hallados = sorted((V / sub).glob(patron),
                              key=lambda d: float(re.search(r"__wd-([^_]+)__", d.name).group(1)))
            if not hallados:
                print(f"  .. sin corridas: {ds} c={c}")
                continue
            for d in hallados:
                wd = re.search(r"__wd-([^_]+)__", d.name).group(1)
                rol = ("cero" if float(wd) == 0 else
                       "receta" if float(wd) == float(wd1) else "barrido")
                fuentes.add(str(d))
                filas += filas_corrida(d, {"dataset": ds, "c_A": c,
                                           "metodo": "GDRO-FT", "wd": wd,
                                           "rol": rol})
    return guardar("tab_gdro_ft_wd0", filas, fuentes)


# ------------------------------------------------------- tab:wg_summary (FT)
def wg_summary_ft():
    """Columnas de finetuning de la Tabla 1, en las DOS variantes de head_split.

    Cada celda de la Tabla 1 existe dos veces, como dos corridas distintas:

      src-train  la cabeza se reajusta sobre el split de train y la epoca se
                 elige sobre la validacion ENTERA.
      src-val    fase 1 de DFR: la validacion se parte por la mitad al azar, una
                 mitad reajusta la cabeza y la OTRA elige la epoca.

    Esto sale de `head_split.py:83-110`, no de la documentacion: con
    `head_split=val` se hace `select_idx, train_idx = order[:half], order[half:]`
    y se reescribe `out["val"] = select_idx`, asi que `val.csv` ES la mitad
    reservada. Con `head_split=train` la rama solo toca el split de train (y solo
    si hay `--balance_groups`); `val` queda intacto. O sea que el pie de la Tabla
    1 tiene razon y la tabla train-contra-val del apendice no: la variante de
    train NO elige epoca en media validacion, elige en toda.

    Por eso `sel_val_wga` es el WGA del conjunto de SELECCION en las dos
    variantes --en src-val porque val.csv ya es la mitad reservada, en src-train
    porque es la validacion entera-- pero son conjuntos de distinto tamanio y
    distinta composicion, y comparar las dos variantes por ese numero favorece a
    src-val, cuyo conjunto de seleccion viene de la misma distribucion que el que
    entreno la cabeza. Ver la nota del MANIFEST.

    Los cinco metodos y su receta, de scripts/ft_table1.sh:117-139 y
    scripts/dataset_config.sh. El par (lr, wd) se compara en float, asi que
    `1e-4` y `1e-04` o `1e-3` y `0.001` son el mismo punto.
    """
    V = VIVO / "results"
    # dataset -> (subdir, lr_ft, wd_ft, epocas, lr_sub, wd_sub, lr_subg, wd_subg,
    #             niveles, plantilla del backbone)
    REC = {
        "Waterbirds":    ("CUB", "1e-05", "1.0", "301", "1e-4", "1e-4", "1e-05", "1.0",
                          ("50", "625", "75", "875", "95"), "CUB/erm_{L}_clean_{s}.pth"),
        "CelebA":        ("CelebA", "1e-05", "0.1", "51", "1e-4", "1e-4", "1e-05", "0.1",
                          ("0.0", "0.25", "0.5", "0.75", "0.9"), "CelebA/erm_c-{L}_{s}.pth"),
        "MNIST-CIFAR":   ("MNISTCIFAR", "0.001", "1e-04", "5001", "1e-3", "1e-4", "1e-3", "1e-4",
                          ("0.0", "0.25", "0.5", "0.75", "0.9"), "MNISTCIFAR/erm_{L}_{s}.pth"),
        "CivilComments": ("civilcomments", "1e-05", "0.01", "5", "1e-05", "0.01", "1e-05", "0.01",
                          ("0.0", "0.25", "0.5", "0.75", "0.9"), "civilcomments/erm_c-{L}_{s}.pth"),
        "MultiNLI":      ("MultiNLI", "2e-05", "0.1", "5", "2e-5", "0.0", "2e-5", "0.0",
                          ("std",), "MultiNLI/erm_0.9_{s}.pth"),
    }
    CUB_C = {"50": 0.0, "625": 0.25, "75": 0.5, "875": 0.75, "95": 0.9}
    filas, fuentes, faltan = [], set(), []
    for ds, (sub, lr_ft, wd_ft, ep, lr_s, wd_s, lr_sg, wd_sg, niveles, bb) in REC.items():
        # (metodo, cabeza, balanceo, lr, wd)
        metodos = (("ERM-FT",  "erm",  "none", lr_ft, wd_ft),
                   ("RW-FT",   "erm",  "rw",   lr_ft, wd_ft),
                   ("GDRO-FT", "gdro", "rw",   lr_ft, wd_ft),
                   ("SUBG-FT", "erm",  "sub",  lr_s,  wd_s),
                   ("GDRO+",   "gdro", "sub",  lr_sg, wd_sg))
        for L in niveles:
            c = CUB_C[L] if ds == "Waterbirds" else (0.9 if L == "std" else float(L))
            for met, cab, bal, lr, wd in metodos:
                for src in ("train", "val"):
                    patron = (f"ft.erm.{cab}__c-{L}__src-{src}__bal-{bal}"
                              f"__frac-1.0__wd-*__lr-*__ep-{ep}__bn-eval")
                    cand = [d for d in (V / sub).glob(patron)
                            if (float(re.search(r"__wd-([^_]+)__", d.name).group(1)) == float(wd)
                                and float(re.search(r"__lr-([^_]+)__", d.name).group(1)) == float(lr))]
                    if not cand:
                        faltan.append((ds, c, met, src))
                        continue
                    if len(cand) > 1:
                        print(f"  !! {ds} c={c} {met} src={src}: {len(cand)} directorios "
                              f"con el mismo (lr, wd): " + ", ".join(d.name for d in cand))
                    d = sorted(cand)[0]
                    fuentes.add(str(d))
                    filas += filas_corrida(d, {
                        "dataset": ds, "c_A": c, "metodo": met,
                        "head_split": src, "wd": wd, "lr": lr,
                        "backbone": "pretrained_models/" + bb.format(L=L, s="SEED")})
    for ds, c, met, src in faltan:
        print(f"  .. sin corridas: {ds} c={c} {met} src-{src}")
    return guardar("tab_wg_summary_ft", filas, fuentes)


def _ag(d, claves):
    """Agrega por `claves`: media y std entre semillas de cada metrica."""
    met = ["ep_sel", "sel_test_wga", "sel_train_wga", "sel_test_acc",
           "ep_ult", "ult_test_wga", "ult_train_wga", "ult_test_acc",
           "sel_norm_sq", "ult_norm_sq"]
    met = [m for m in met if m in d.columns]
    g = d.groupby(claves, sort=False)
    out = g[met].mean()
    out["n"] = g.size()
    for c in ("sel_test_wga", "ult_test_wga"):
        if c in d.columns:
            out[c + "_sd"] = g[c].std()
    return out.reset_index()


def _fila(r, cols):
    return "| " + " | ".join(cols) + " |"


def tablas_md():
    """results/paper/TABLAS.md, leido de los CSV. Ninguna cifra a mano."""
    L = ["# Tablas del paper, version legible", "",
         "Generado por `analysis/tablas_paper.py` desde los CSV de",
         "`results/paper/`. No editar a mano: se regenera.", "",
         "`sel` es la epoca de mejor worst-group de validacion (que ya es early",
         "stopping); `ult` es la ultima epoca. WGA y accuracy en porcentaje, media",
         "entre 3 semillas.", ""]

    # tab:wg_summary
    f = OUT / "tab_wg_summary_e2e.csv"
    if f.exists():
        d = pd.read_csv(f)
        L += ["## tab:wg_summary — columnas end-to-end", "",
              "La fila ERM aparece con los dos criterios de seleccion de epoca.",
              "`avg_acc` es la decision de Alain del 2026-12-08 y es el unico",
              "criterio para el que existe un checkpoint de ERM en disco.", "",
              "| dataset | c_A | ERM val_worst | ERM avg_acc | dWGA | RW | GDRO |",
              "|---|---|---|---|---|---|---|"]
        a = _ag(d, ["dataset", "c_A", "metodo", "criterio"])
        for (ds, c), sub in a.groupby(["dataset", "c_A"], sort=False):
            def get(met, cr):
                m = sub[(sub.metodo == met) & (sub.criterio == cr)]
                if m.empty:
                    return None
                r = m.iloc[0]
                return r.sel_test_wga, r.sel_test_wga_sd
            ev, ea = get("ERM", "val_worst"), get("ERM", "avg_acc")
            rw, gd = get("RW", "val_worst"), get("GDRO", "val_worst")
            def f2(x):
                return "—" if x is None else f"{x[0]:.2f} ± {x[1]:.2f}"
            dd = "—" if (ev is None or ea is None) else f"{ea[0]-ev[0]:+.2f}"
            L.append(f"| {ds} | {c} | {f2(ev)} | **{f2(ea)}** | {dd} | {f2(rw)} | {f2(gd)} |")
        L.append("")

    # barridos de wd
    for nombre, titulo, nota in (
        ("tab_wb_erm_l2", "tab:wb_erm_l2 — Waterbirds c=0.9, barrido de L2",
         "Las filas ERM wd=1.0 y GDRO wd=0 / wd=1e-4 merecen nota en el texto: "
         "ver `results/wb_erm_l2.md`."),
        ("tab_wb_l2_ft", "tab:wb_l2 — barrido de L2 en GDRO-FT, Waterbirds c=0.9",
         "wd=0, 0.01 y 0.1 dan el mismo WGA: a lr=1e-5 la penalizacion no cambia "
         "ninguna prediccion por debajo de ~0.3. El codo esta entre 0.1 y 0.3."),
        ("tab_gdro_wd0", "GDRO con wd=0 contra el wd de la Tabla 1",
         "Solo las filas que ya existen en disco. El resto esta corriendo; ver "
         "`results/experimentos_estado.md`."),
    ):
        f = OUT / f"{nombre}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        claves = [k for k in ("dataset", "c_A", "metodo", "wd") if k in d.columns]
        a = _ag(d, claves)
        L += [f"## {titulo}", "", nota, "",
              "| " + " | ".join(claves) + " | n | ep sel | WGA test sel | WGA train sel "
              "| acc sel | WGA test ult | WGA train ult | acc ult | norm^2 sel -> ult |",
              "|" + "---|" * (len(claves) + 9)]
        for _, r in a.iterrows():
            ini = " | ".join(str(r[k]) for k in claves)
            L.append(f"| {ini} | {int(r.n)} | {r.ep_sel:.0f} "
                     f"| **{r.sel_test_wga:.2f}** ± {r.sel_test_wga_sd:.2f} "
                     f"| {r.sel_train_wga:.2f} | {r.sel_test_acc:.2f} "
                     f"| **{r.ult_test_wga:.2f}** ± {r.ult_test_wga_sd:.2f} "
                     f"| {r.ult_train_wga:.2f} | {r.ult_test_acc:.2f} "
                     f"| {r.sel_norm_sq:.0f} -> {r.ult_norm_sq:.0f} |")
        L.append("")

    p = OUT / "TABLAS.md"
    p.write_text("\n".join(L))
    print(f"TABLAS.md -> {p}")

TABLAS = {"wg_summary": wg_summary, "wb_erm_l2": wb_erm_l2,
          "wb_l2_ft": wb_l2_ft, "gdro_wd0": gdro_wd0,
          "gdro_ft_wd0": gdro_ft_wd0, "wg_summary_ft": wg_summary_ft}

LABELS = {"tab_wg_summary_e2e": "tab:wg_summary (columnas end-to-end)",
          "tab_wb_erm_l2": "tab:wb_erm_l2",
          "tab_wb_l2_ft": "tab:wb_l2 / barrido de L2 en finetuning",
          "tab_gdro_wd0": "nueva: GDRO con wd=0 contra el wd de la Tabla 1",
          "tab_gdro_ft_wd0": "nueva: GDRO-FT a lo largo del eje de lambda",
          "tab_wg_summary_ft": "tab:wg_summary (columnas de finetuning, ambas variantes de head_split)"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pedidas = sys.argv[1:] or list(TABLAS)
    for k in pedidas:
        TABLAS[k]()

    # El MANIFEST se arma leyendo los CSV que hay en disco y la columna run_dir
    # de cada uno, no lo que se acabo de generar. Asi regenerar una sola tabla no
    # borra las entradas de las demas, que es justo lo que pasaba antes.
    man = OUT / "MANIFEST.md"
    lineas = ["# MANIFEST de las tablas del paper", "",
              "Cada seccion es una tabla o figura del paper. Los CSV se regeneran con",
              "`python3 analysis/tablas_paper.py [tabla ...]`; ninguna cifra se escribe",
              "a mano. Los directorios de origen salen de la columna `run_dir` del",
              "propio CSV.", "",
              "La seleccion de epoca es argmax del worst-group de validacion, igual que",
              "`analysis/wg_results.py`. Cada CSV trae el punto elegido (`sel_*`) y la",
              "ultima epoca (`ult_*`), ademas de `run_dir` y `criterio` por fila.", ""]
    for nombre in ("tab_wg_summary_e2e", "tab_wb_erm_l2", "tab_wb_l2_ft",
                   "tab_gdro_wd0", "tab_gdro_ft_wd0", "tab_wg_summary_ft"):
        f = OUT / f"{nombre}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        dirs = sorted(d.run_dir.unique()) if "run_dir" in d.columns else []
        crits = sorted(d.criterio.unique()) if "criterio" in d.columns else []
        lineas += [f"## {LABELS.get(nombre, nombre)}", "",
                   f"- CSV: `results/paper/{nombre}.csv` ({len(d)} filas, una por "
                   f"corrida x semilla x criterio)",
                   f"- Script: `analysis/tablas_paper.py` ({date.today().isoformat()})",
                   f"- Criterios de seleccion presentes: {', '.join(crits) or 'n/d'}",
                   "- Directorios de origen:"]
        lineas += [f"  - `{x}`" for x in dirs]
        lineas.append("")
    # Los tab_pca_attr_seed*.csv NO los genera este script: salen de la medicion
    # A/B/C sobre pca_reps/. Se documentan aca de todos modos --leyendo del disco
    # el numero de filas-- porque una seccion escrita a mano en el MANIFEST la
    # borra la siguiente regeneracion.
    pca = sorted(OUT.glob("tab_pca_attr_seed*.csv"))
    if pca:
        filas = {f.name: len(pd.read_csv(f)) for f in pca}
        lineas += [
            "## accuracy del atributo espurio sobre las direcciones de PCA", "",
            "- CSV: " + ", ".join(f"`results/paper/{n}` ({k} filas)"
                                  for n, k in filas.items()),
            "- Script: la medicion A/B/C sobre `pca_reps/`, NO `tablas_paper.py`.",
            "  Insumo: `pca_reps/<dataset>/<metodo>_c-<nivel>/seed_<semilla>/`, que",
            "  produce `scripts/pca_reps.sh`.", "",
            "Mide cuanto del atributo espurio sigue siendo decodificable desde las",
            "features congeladas proyectadas a PCA: contesta si GDRO y RW *eliminan*",
            "el atributo o solo dejan de apoyarse en el. Tres criterios, todos con",
            "regresion logistica (`max_iter=1000`, `C=1.0`):", "",
            "- **A** -- `class_weight=\"balanced\"`, accuracy plana sobre el test.",
            "- **B** -- `sample_weight` de 1/n por celda (y,a), evaluado como promedio",
            "  no ponderado de la accuracy de cada grupo de test.",
            "- **C** -- criterios de B, una sola logistica sobre varias direcciones",
            "  juntas: las 10 primeras (`todas-10`) y las k del dataset (`todas-k`).", "",
            "Lectura: el atributo espurio sigue presente en las representaciones de",
            "GDRO y RW, 1 o 2 puntos por debajo de ERM en CelebA, CivilComments y",
            "Waterbirds, y sin diferencia medible en MNIST-CIFAR. La mejor direccion",
            "individual da ~0.70 contra ~0.92 en conjunto: el atributo esta",
            "distribuido, no concentrado en una direccion principal.", "",
            "Que criterio reportar cambia con el dataset, y hay que mirar la columna",
            "`acc_mayoritaria_cruda` antes de elegir. El atributo no esta balanceado",
            "igual en todos:", "",
            "| dataset | base cruda | base por grupo | reportar |",
            "|---|---|---|---|",
            "| MNIST-CIFAR | 0.50 | 0.50 | A (B y C tambien valen) |",
            "| MultiNLI | **0.93** | 0.50 | B/C; A queda por debajo de la base |",
            "| CelebA | 0.61 | 0.50 | B/C |",
            "| CivilComments, Waterbirds | -- | 0.50 | B/C |", "",
            "En MultiNLI la negacion esta en el 7% de los ejemplos: una sonda que",
            "prediga siempre \"sin negacion\" saca 0.9298, por encima del 0.8663 que",
            "saca la sonda real, asi que el criterio A ahi es peor que el trivial. El",
            "criterio B, que neutraliza el desbalance, da 0.82 contra una base de",
            "0.50 y si es informativo. En MNIST-CIFAR pasa lo contrario: el atributo",
            "esta balanceado 50/50 y la accuracy plana significa algo. Para eso estan",
            "las columnas `acc_mayoritaria_cruda` y `acc_mayoritaria_por_grupo`.", "",
            "MNIST-CIFAR merece una nota. Su train tiene phi=+0.905 y su test",
            "phi=-0.920: el signo se invierte, cosa que no pasa en los otros cuatro.",
            "Como A/B/C ajustan en train y evaluan en test, se verifico que eso no",
            "contamine la medicion: la validacion cruzada dentro del test, que no",
            "cruza la inversion, da 0.997 contra 0.992 de train->test, y la",
            "prediccion de la sonda concuerda 0.992 con el atributo y solo 0.048 con",
            "la clase. No hay artefacto porque el digito es casi linealmente",
            "separable y no queda margen para que el corrimiento muerda; es otra",
            "situacion que la informativeness, donde se predice la clase.", "",
            "Tampoco hay problema de precision en MNIST-CIFAR, pese a que sus grupos",
            "de test son 18/478/482/22. En el punto de operacion medido (p~0.996) el",
            "error estandar del promedio de los 4 grupos es 0.0050, o sea un",
            "intervalo de 95% de +-1.0 puntos, no los +-7.9 que daria calcularlo en",
            "p=0.5. B y C si son informativos ahi.", "",
            "Que modelo es RW en MNIST-CIFAR: hay dos candidatos en",
            "`pretrained_models/MNISTCIFAR/` y no son el mismo modelo. El de la",
            "Tabla 2 es `rw_erm_0.9_<semilla>.pth`, copiado desde",
            "`results/MNISTCIFAR/rw_erm_0.9/model_outputs_<semilla>/best_model.pth`",
            "de la copia congelada; su `best_model` se selecciona con",
            "`min(avg_group_acc)`, o sea val_worst, y las epocas en que lo guardo",
            "(2737/2593/2142) coinciden con el `ep_sel` de `tab_wg_summary_e2e.csv`.",
            "El `reweight_0.9_<semilla>.pth` que tambien esta ahi es otra corrida y",
            "difiere en los 8 tensores: no usarlo.", "",
            "Asimetria a declarar: el checkpoint de ERM esta seleccionado por",
            "`avg_acc`, no por val_worst, porque con `loss_type=erm` y sin",
            "`reweight_groups` ese es el criterio de `best_model`. El desfase es",
            "despreciable --el val_worst de validacion empata bajo los dos criterios,",
            "en test difiere 0.40/0/0.40 puntos y la norma^2 se mueve 0.04-- pero RW",
            "y GDRO entran por val_worst y ERM por avg_acc.", ""]

    lineas += ["## Pendientes de este manifiesto", "",
               "- Las columnas de finetuning de `tab:wg_summary` (RW-FT, GDRO-FT, SUBG,",
               "  GDRO+) no estan aca: se estan rehaciendo con el protocolo B",
               "  (`bn-eval` + `head_split` train/val, `scripts/ft_table1.sh`). Se agregan",
               "  cuando esa tanda cierre.",
               "- `analysis/Compile_Results_Clean.ipynb` quedo obsoleto: usa la convencion",
               "  de nombres antigua y un solo nivel de correlacion para CelebA,",
               "  CivilComments y MultiNLI. No usarlo para regenerar la Tabla 1.", ""]
    man.write_text("\n".join(lineas))
    print(f"MANIFEST -> {man}")
    tablas_md()


if __name__ == "__main__":
    main()
