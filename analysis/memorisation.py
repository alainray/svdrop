"""Cuanto memoriza el ERM sus grupos, por lambda de SIGReg.

La tesis del paper es que GDRO-FT falla cuando el checkpoint del que hereda las
features ya interpola el conjunto de entrenamiento: en Waterbirds-95 el ERM
alcanza train WGA 100.00 en la epoca 5, y el checkpoint que se guarda es de la
epoca ~179, mucho despues. Subir la L2 no lo evitaba (ver el barrido de
wd=1e-2 y 1e-1, que seguian en 100.00 en la epoca elegida).

SIGReg es una palanca distinta --actua sobre la forma de la distribucion de
features, no sobre la norma de los pesos-- asi que la pregunta es si mueve esa
cifra. Lo que importa no es si el modelo *termina* memorizando, sino cuanto ha
memorizado en el checkpoint que se hereda.

Se reporta, por lambda:
  ep_100      primera epoca con train WGA = 100, o '-' si nunca
  ep_sel      epoca del checkpoint guardado. --save_best usa accuracy promedio de
              validacion para ERM (la WGA solo la usa con group_dro o reweight),
              asi que se reproduce ese criterio y no otro
  train_sel   train WGA en esa epoca  <- la cifra que decide
  train_fin   train WGA al final, para ver si la diferencia es early stopping
  test_sel    WGA de test en esa epoca
  sigreg      valor medio del estadistico en la ultima epoca registrada
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg_results import add_worst_group  # noqa: E402

ROOT = Path("results/CUB")
BASE = "e2e.erm__c-95__bal-none__frac-1.0__wd-1e-04__lr-1e-3__ep-301"
SEEDS = (111, 222, 333)


def first_full(train):
    hit = train.index[train["worst_group_acc"] >= 0.9999]
    return int(train.loc[hit[0], "epoch"]) if len(hit) else None


def last_sigreg(log_path):
    if not log_path.exists():
        return None
    vals = re.findall(r"SIGReg \(epoch \d+\): ([0-9.]+)", log_path.read_text())
    return float(vals[-1]) if vals else None


def summarise(run_dir):
    rows = []
    for seed in SEEDS:
        md = run_dir / f"model_outputs_{seed}"
        if not (md / "train.csv").exists():
            continue
        # Una corrida recien arrancada deja los CSV creados pero vacios.
        try:
            train = add_worst_group(pd.read_csv(md / "train.csv"))
            val = pd.read_csv(md / "val.csv")
            test = add_worst_group(pd.read_csv(md / "test.csv"))
        except (pd.errors.EmptyDataError, FileNotFoundError):
            continue
        if not len(val) or not len(train):
            continue
        # Criterio real de --save_best para ERM: accuracy promedio de validacion.
        ep = int(val.loc[val["avg_acc"].idxmax(), "epoch"])
        def at(df, e):
            r = df[df["epoch"] == e]
            return r.iloc[0] if len(r) else None
        tr, te = at(train, ep), at(test, ep)
        rows.append(dict(
            ep_100=first_full(train), ep_sel=ep,
            train_sel=100 * tr["worst_group_acc"] if tr is not None else np.nan,
            train_fin=100 * train.iloc[-1]["worst_group_acc"],
            test_sel=100 * te["worst_group_acc"] if te is not None else np.nan,
            sigreg=last_sigreg(md / "log.txt"),
            epochs=int(train["epoch"].max()),
        ))
    return rows

def main():
    header = ("lambda", "n", "ep_100", "ep_sel", "train_sel", "train_fin",
              "test_sel", "sigreg", "ep_max")
    print("{:>8} {:>2} {:>7} {:>7} {:>10} {:>10} {:>9} {:>8} {:>7}".format(*header))
    for lam in ("0", "0.01", "0.05", "0.2", "1.0"):
        d = ROOT / f"{BASE}__sigreg-{lam}"
        rows = summarise(d) if d.exists() else []
        if not rows:
            print("{:>8} {:>2} {:>7}".format(lam, "-", "—"))
            continue
        f = pd.DataFrame(rows)
        ep100 = f["ep_100"].dropna()
        cells = (
            lam,
            len(f),
            f"{ep100.mean():.0f}" if len(ep100) else "-",
            f"{f['ep_sel'].mean():.0f}",
            f"{f['train_sel'].mean():.2f}",
            f"{f['train_fin'].mean():.2f}",
            f"{f['test_sel'].mean():.2f}",
            f"{f['sigreg'].mean():.3f}" if f["sigreg"].notna().any() else "-",
            f"{f['epochs'].mean():.0f}",
        )
        print("{:>8} {:>2} {:>7} {:>7} {:>10} {:>10} {:>9} {:>8} {:>7}".format(*cells))
    print("\nReferencia (barrido anterior de weight decay, mismo criterio):")
    print("  wd=1e-4 ep_sel=179 train_sel=100.00 | wd=1e-2 ep_sel=191 "
          "train_sel=100.00 | wd=1e-1 ep_sel=14 train_sel=100.00")
    print("  La memorizacion ocurre en la epoca 5 y ninguna L2 la evito.")


if __name__ == "__main__":
    main()
