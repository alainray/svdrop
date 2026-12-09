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
        if p.exists():
            out[s] = pd.read_csv(p).groupby("epoch").last()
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


def filas_corrida(run_dir, extra, criterio="val_worst"):
    """Una fila por semilla: punto elegido (sel) y ultima epoca (ult)."""
    out = []
    for seed in SEEDS:
        mo = Path(run_dir) / f"model_outputs_{seed}"
        if not (mo / "val.csv").exists():
            continue
        d = epocas(mo)
        va = d["val"]
        if criterio == "val_worst":
            sel = int(va[gcols(va)].min(axis=1).idxmax())
        elif criterio == "avg_acc":
            sel = int(va["avg_acc"].idxmax())
        else:
            raise ValueError(criterio)
        ult = int(max(va.index))
        f = dict(extra, semilla=seed, criterio=criterio,
                 n_epocas=len(va), ep_sel=sel, ep_ult=ult,
                 run_dir=str(run_dir))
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
    """GDRO end-to-end con wd=0 contra el wd de la Tabla 1, por fila.

    Solo lo que existe hoy. Las filas que faltan quedan listadas por pantalla y
    en results/experimentos_estado.md.
    """
    V = VIVO / "results"
    runs = [
        ("Waterbirds", 0.9, "0", V / "CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-0__lr-1e-05__ep-301"),
        ("Waterbirds", 0.9, "1e-4", V / "CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-1e-04__lr-1e-05__ep-301"),
        ("Waterbirds", 0.9, "1.0", V / "CUB/e2e.gdro__c-95__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301"),
        ("MNIST-CIFAR", 0.9, "0", V / "MNISTCIFAR/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0__lr-0.001__ep-5001"),
        ("CelebA", 0.9, "0.1", V / "CelebA/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0.1__lr-1e-05__ep-51"),
        ("CivilComments", 0.9, "0.01", V / "civilcomments/e2e.gdro__c-0.9__bal-rw__frac-1.0__wd-0.01__lr-1e-05__ep-5"),
    ]
    filas, fuentes = [], set()
    for ds, c, wd, d in runs:
        if not d.exists():
            print(f"  !! falta {d}")
            continue
        fuentes.add(str(d))
        filas += filas_corrida(d, {"dataset": ds, "c_A": c, "metodo": "GDRO", "wd": wd})
    # el wd de Tabla 1 de MNIST-CIFAR vive en el congelado con nombre antiguo
    for cand, proc in rutas("MNIST-CIFAR", 0.9, "GDRO"):
        if (cand / "model_outputs_111" / "val.csv").exists():
            fuentes.add(str(cand))
            filas += filas_corrida(cand, {"dataset": "MNIST-CIFAR", "c_A": 0.9,
                                          "metodo": "GDRO", "wd": "1e-4"})
            break
    for cand, proc in rutas("MultiNLI", 0.9, "GDRO"):
        if (cand / "model_outputs_111" / "val.csv").exists():
            fuentes.add(str(cand))
            filas += filas_corrida(cand, {"dataset": "MultiNLI", "c_A": 0.9,
                                          "metodo": "GDRO", "wd": "0.0"})
            break
    return guardar("tab_gdro_wd0", filas, fuentes)



# ------------------------------------------------------- salida legible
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
          "wb_l2_ft": wb_l2_ft, "gdro_wd0": gdro_wd0}

LABELS = {"tab_wg_summary_e2e": "tab:wg_summary (columnas end-to-end)",
          "tab_wb_erm_l2": "tab:wb_erm_l2",
          "tab_wb_l2_ft": "tab:wb_l2 / barrido de L2 en finetuning",
          "tab_gdro_wd0": "nueva: GDRO con wd=0 contra el wd de la Tabla 1"}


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
    for nombre in ("tab_wg_summary_e2e", "tab_wb_erm_l2", "tab_wb_l2_ft", "tab_gdro_wd0"):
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
