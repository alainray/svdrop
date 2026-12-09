"""results/paper/alignment_heads.csv: alignment de cada head con u_sp y u_ns.

Agrega los 63 CSV de results/alignment__<ds>_c-<nivel>_<semilla>.csv, que ya
contienen las cuatro cabezas que pide fig:alignment_methods, incluida la cabeza
original del modelo ERM end-to-end (etiqueta "ERM e2e"). No recomputa nada: las
sondas u_sp y u_ns, la validacion balanceada por grupo y la regla de orientacion
son las de esas corridas, o sea las mismas de la figura actual.

Columnas por fila de salida: una por (dataset, c_A, cabeza), con media y std
entre las 3 semillas de proyeccion, coseno y norma, para u_sp y u_ns. El detalle
por semilla queda en el CSV largo, con sufijo _por_semilla.

El head de ERM e2e y las features sobre las que se entrenan ERM-FT, RW-FT y
GDRO-FT salen del MISMO checkpoint: pretrained_models/<ds>/erm_*.pth, que es una
copia del best_model.pth de la corrida ERM, o sea el criterio de accuracy media
(alignment.py:99-103 y scripts/ft_table1.sh:181).
"""
import glob
from pathlib import Path

import pandas as pd

VIVO = Path("/workspaces/ventress-workspace1/asoto/araymond/svdrop")
OUT = VIVO / "results" / "paper"

TABLA = {"CUB": "Waterbirds", "CelebA": "CelebA", "civilcomments": "CivilComments",
         "MNISTCIFAR": "MNIST-CIFAR", "MultiNLI": "MultiNLI"}
NIV_CUB = {"50": 0.0, "625": 0.25, "75": 0.5, "875": 0.75, "95": 0.9}

MET = ["proj_sp", "proj_ns", "cos_sp", "cos_ns", "norm_theta",
       "dot_sp", "dot_ns", "probe_acc_sp", "probe_acc_ns"]


def cargar():
    fs = sorted(glob.glob(str(VIVO / "results" / "alignment__*.csv")))
    if not fs:
        raise SystemExit("no hay results/alignment__*.csv")
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["dataset_tabla"] = d.dataset.map(TABLA)
    # c_A viene vacio en los CSV: el valor esta en `level`. En CUB el nivel es un
    # token (50/625/75/875/95) que hay que mapear; en los otros ya es el numero.
    # Sin esto el groupby descarta en silencio las filas con c_A NaN, o sea cuatro
    # de los cinco datasets.
    def nivel_a_c(fila):
        t = str(fila["level"])
        if fila["dataset"] == "CUB":
            return NIV_CUB.get(t)
        # MultiNLI corre con su split original, que la Tabla 1 etiqueta 0.9
        if t == "std":
            return 0.9
        try:
            return float(t)
        except ValueError:
            return None

    falta = d.c_A.isna()
    d.loc[falta, "c_A"] = d.loc[falta].apply(nivel_a_c, axis=1)
    if d.c_A.isna().any():
        malas = d.loc[d.c_A.isna(), ["dataset", "level"]].drop_duplicates()
        raise SystemExit(f"nivel sin mapear:\n{malas.to_string(index=False)}")
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = cargar()

    largo = OUT / "alignment_heads_por_semilla.csv"
    cols = ["dataset_tabla", "dataset", "level", "c_A", "seed", "cabeza", "D"] + MET + \
           ["s_sp", "cov_y_a", "n_probe_sp", "n_probe_ns", "backbone"]
    d[[c for c in cols if c in d.columns]].to_csv(largo, index=False, float_format="%.6f")

    g = d.groupby(["dataset_tabla", "c_A", "cabeza"], sort=False)
    ag = g[MET].agg(["mean", "std"])
    ag.columns = [f"{a}_{b}" for a, b in ag.columns]
    ag["n_semillas"] = g.size()
    # diagnosticos de la sonda, iguales para todas las cabezas de una config
    for c in ("s_sp", "cov_y_a", "n_probe_sp", "probe_acc_sp"):
        if c in d.columns:
            ag[f"{c}_config"] = g[c].first()
    ancho = OUT / "alignment_heads.csv"
    ag.reset_index().to_csv(ancho, index=False, float_format="%.6f")

    print(f"{len(d)} filas por semilla -> {largo}")
    print(f"{len(ag)} filas agregadas -> {ancho}")

    orden = ["ERM e2e", "ERM-FT (tr)", "RW-FT (tr)", "GDRO-FT (tr)"]
    piv = (d[d.cabeza.isin(orden)]
           .pivot_table(index=["dataset_tabla", "c_A"], columns="cabeza",
                        values="proj_sp", aggfunc=["mean", "std"]))
    print()
    print("## proj_sp (proyeccion sobre la direccion espuria), media ± std entre semillas")
    print("| dataset | c_A | " + " | ".join(orden) + " |")
    print("|---|---|" + "---|" * len(orden))
    for (ds, c), r in piv.iterrows():
        cel = []
        for h in orden:
            try:
                cel.append(f"{r[('mean', h)]:+.4f} ± {r[('std', h)]:.4f}")
            except KeyError:
                cel.append("—")
        print(f"| {ds} | {c} | " + " | ".join(cel) + " |")


if __name__ == "__main__":
    main()
