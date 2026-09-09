"""Genera variantes de CivilComments con distinta correlacion espuria, a igual N.

Mismo proposito que analysis/make_celeba_corr.py: el dataset solo existe en su
correlacion natural (|phi| = 0.135 entre toxicidad y mencion de identidad), asi
que no aporta la curva que si dan Waterbirds y MNIST-CIFAR. El atributo espurio es
una columna del CSV, de modo que cambiar la correlacion es submuestrear filas.

Que se mantiene fijo: N, el prior de clase P(toxico) = 0.113, y los splits de
validacion y test, intactos.

AVISO SOBRE EL NIVEL MAS ALTO. El objetivo nominal 0.9 no es alcanzable
manteniendo los dos grupos desalineados por encima de 2000 ejemplos: el techo con
ese piso es 0.879. Se genera 0.88 y se etiqueta como `c-0.9` para que las curvas
de los tres datasets sean superponibles. La correlacion real de esa variante es
0.88, no 0.9, y asi debe reportarse en el texto aunque el archivo se llame 0.9.

Forzar 0.9 de verdad exigiria bajar el piso a ~1000, y el grupo que se estrangula
es toxico-sin-identidad, que es justamente el que suele definir la worst-group
accuracy. Con 1011 ejemplos ahi, el punto mas informativo de la curva seria el de
peor senal.

El loader toma el nombre del CSV tal cual, asi que basta pasar
--metadata_csv_name all_data_with_identities_c-<nivel>.csv. Ojo con DONDE lo
busca: el root del dataset es ../datasets/jigsaw/data, que no guarda los archivos
sino symlinks a ../datasets/civilcomments. Escribir la variante solo en
civilcomments deja al loader con FileNotFoundError, asi que aqui se crea tambien
el enlace.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("../datasets/civilcomments")
# Donde el loader busca de verdad; guarda symlinks, no los archivos.
LINKS = Path("../datasets/jigsaw/data")
SRC = "all_data_with_identities.csv"
TARGET, SPURIOUS = "toxicity", "identity_any"
# (etiqueta con la que se reporta, correlacion que se construye de verdad)
LEVELS = [("0.0", 0.0), ("0.25", 0.25), ("0.5", 0.5), ("0.75", 0.75), ("0.9", 0.88)]
FLOOR = 2000
SEED = 0


def phi_of(counts):
    n = np.asarray(counts, float)
    total = n.sum()
    py = (n[2] + n[3]) / total
    pa = (n[1] + n[3]) / total
    return abs((n[3] / total - py * pa) / np.sqrt(py * (1 - py) * pa * (1 - pa)))


def composition(caps, py_fix, target, n_target=None, grid=6000):
    """Cuentas de grupo que alcanzan `target`.

    Sin n_target, maximiza N respetando el piso. Con n_target, maximiza el grupo
    mas pequeno a ese N: escalar la composicion de maximo N hasta el N comun
    encoge los grupos y puede romper el piso.
    """
    g = np.linspace(1e-5, 1 - 1e-5, grid)
    pa0, pa1 = np.meshgrid(g, g, indexing="ij")
    P = np.stack([(1 - py_fix) * (1 - pa0), (1 - py_fix) * pa0,
                  py_fix * (1 - pa1), py_fix * pa1], -1)
    pa = P[..., 1] + P[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.abs((P[..., 3] - py_fix * pa)
                     / np.sqrt(py_fix * (1 - py_fix) * pa * (1 - pa)))
        n_max = np.min(caps / np.maximum(P, 1e-12), axis=-1)
    ok = np.isfinite(phi) & (np.abs(phi - target) < 0.003)
    if n_target is None:
        ok = ok & (n_max * P.min(-1) >= FLOOR)
        if not ok.any():
            raise ValueError(f"|phi| = {target} no alcanzable con piso {FLOOR}")
        i = np.unravel_index(np.argmax(np.where(ok, n_max, -1)), n_max.shape)
        return (P[i] * n_max[i]).round().astype(int)
    ok = ok & (n_max >= n_target)
    if not ok.any():
        raise ValueError(f"|phi| = {target} no admite N = {n_target}")
    i = np.unravel_index(np.argmax(np.where(ok, P.min(-1), -1)), P.shape[:-1])
    return (P[i] * n_target).round().astype(int)


def main():
    df = pd.read_csv(BASE / SRC)
    y = (df[TARGET] >= 0.5).astype(int).values
    a = (df[SPURIOUS] >= 0.5).astype(int).values
    group = y * 2 + a
    train = np.where(df["split"].values == "train")[0]

    caps = np.array([(group[train] == k).sum() for k in range(4)], float)
    py_fix = (group[train] >= 2).mean()
    print(f"train original: n={len(train)}  |phi|={phi_of(caps):.3f}  "
          f"P(tox)={py_fix:.4f}  grupos={caps.astype(int).tolist()}")

    n_common = min(composition(caps, py_fix, t).sum() for _, t in LEVELS)
    print(f"N comun: {n_common} ({100 * n_common / len(train):.0f}% del train)\n")

    rng = np.random.default_rng(SEED)
    for tag, target in LEVELS:
        counts = composition(caps, py_fix, target, n_target=n_common)
        keep = np.sort(np.concatenate([
            rng.choice(train[group[train] == k], size=int(counts[k]), replace=False)
            for k in range(4)]))
        rows = np.sort(np.concatenate([keep, np.where(df["split"].values != "train")[0]]))
        nombre = f"all_data_with_identities_c-{tag}.csv"
        df.iloc[rows].to_csv(BASE / nombre, index=False)
        enlace = LINKS / nombre
        enlace.unlink(missing_ok=True)
        enlace.symlink_to(Path("../..") / BASE.name / nombre)

        got = np.array([(group[keep] == k).sum() for k in range(4)])
        note = "  <- se reporta como 0.9" if tag == "0.9" else ""
        print(f"  c-{tag:<5} n_train={len(keep):>6}  |phi| real={phi_of(got):.3f}  "
              f"grupos={got.tolist()}  min={got.min()}{note}")

    print("\nSe consumen con --metadata_csv_name all_data_with_identities_c-<nivel>.csv")


if __name__ == "__main__":
    main()
