"""Genera variantes de CelebA con distinta correlacion espuria, a igual N.

CelebA solo existe en su correlacion natural (|phi| = 0.307 en el split de train),
asi que no aporta la curva de correlacion que si dan Waterbirds y MNIST-CIFAR. Como
aqui el atributo espurio es una columna del CSV y no un fondo pintado en la imagen,
construir otra correlacion es submuestrear filas: exacto, reproducible y sin
regenerar nada.

Que se mantiene fijo, para que la unica variable sea la correlacion:

  - N, el numero de ejemplos de entrenamiento
  - P(y=1), el prior de clase, en su valor original 0.1491
  - los splits de validacion y test, intactos

Que cambia: la composicion por grupo del train. El nivel mas exigente (|phi| = 0.9)
es el que fija N, porque para subir la correlacion hay que descartar los grupos
donde clase y atributo discrepan.

Genera dos CSV por nivel, `list_attr_celeba_c-<phi>.csv` y
`list_eval_partition_c-<phi>.csv`, con exactamente las mismas filas y en el mismo
orden: el loader los lee por separado y los alinea por posicion, no por image_id.
Se consumen con `--metadata_csv_name c-<phi>`.

LIMITACION, hay que declararla al reportar la curva: fijar N y el prior de clase y
solo submuestrear obliga a que p(a) se mueva junto con phi. Para llevar phi a 0 hay
que igualar p(M|rubio) con p(M|no-rubio), y como rubio-hombre es el grupo mas
escaso todo se arrastra hacia el 11.5% de los rubios:

  c        p(Male) train   phi train      p(Male) test   phi test
  0.0          11.3%        +0.003            38.6%       -0.257
  0.25         40.5%        -0.247            38.6%       -0.257
  0.5          67.3%        -0.497            38.6%       -0.257
  0.75         81.2%        -0.747            38.6%       -0.257
  0.9          83.5%        -0.897            38.6%       -0.257

Val y test quedan intactos a proposito, asi que conservan la correlacion nativa de
CelebA: en c-0.0 el modelo entrena sin correlacion pero se selecciona y evalua con
phi ~ -0.26, y ademas ve 11% de hombres en train contra 39% en test. El unico nivel
donde train y test estan alineados es c-0.25.

Consecuencia: el ORDEN de los metodos es solido (GDRO supera a ERM por 24 a 42
puntos, mucho mas que estos efectos), pero la FORMA de la curva mezcla phi con p(a)
y no debe leerse como el efecto de la correlacion sola. En particular el ERM de
c-0.0 (65.93 +- 3.90 de worst-group contra 90.00 +- 0.56 de GDRO) no mide un fallo
por atajo espurio --a phi=0 no hay atajo-- sino desbalance de clase: rubio es el
14.9% de los datos y ERM ya cae a 79.6 en rubio-mujer, con 10 632 ejemplos.

WGA de test por nivel con la convencion del paper (val_worst, 3 semillas), para que
estos numeros no se vuelvan a citar de memoria:

  c_A    ERM            RW             GDRO           brecha GDRO-ERM
  0.0    65.93 +- 3.90  86.48 +- 0.85  90.00 +- 0.56  +24.07
  0.25   53.33 +- 3.64  85.37 +- 2.31  88.52 +- 0.85  +35.19
  0.5    50.37 +- 2.80  85.56 +- 1.47  88.70 +- 1.40  +38.33
  0.75   57.04 +- 2.10  85.93 +- 1.79  85.37 +- 0.85  +28.33
  0.9    43.33 +- 0.56  82.96 +- 1.40  85.19 +- 0.85  +41.85

Arreglarlo de verdad pide fijar tambien p(a)=0.386, y ahi el cuello son los 1 387
rubios-hombre del original: N <= 1387/(0.149*0.386) = 24 116, un 70% menos de datos
y los 45 baselines de nuevo. Se descarto para este paper.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("../datasets/celeba")
TARGET = "Blond_Hair"
SPURIOUS = "Male"
# 0.307 va al final para no alterar los sorteos de los niveles ya generados. Se
# genera pero no se entrena por ahora: es el nivel natural del dataset, y su
# version a N comun serviria de control del efecto del tamano.
LEVELS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.307]
FLOOR = 500          # ningun grupo por debajo de esto: sin grupo no hay worst-group
SEED = 0


def phi_of(counts):
    """Coeficiente phi entre y y a a partir de las cuatro cuentas de grupo."""
    n = np.asarray(counts, float)
    total = n.sum()
    py = (n[2] + n[3]) / total
    pa = (n[1] + n[3]) / total
    return abs((n[3] / total - py * pa) / np.sqrt(py * (1 - py) * pa * (1 - pa)))


def best_composition(caps, py_fix, target, n_target=None, grid=4000):
    """Composicion de grupos que alcanza `target` maximizando N.

    Se parametriza por P(a=1|y=0) y P(a=1|y=1), que con el prior de clase fijo
    determinan las proporciones. phi es invariante a escala, asi que para unas
    proporciones dadas el N maximo es min_g(cap_g / p_g).
    """
    g = np.linspace(1e-4, 1 - 1e-4, grid)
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
        # Fase 1: cuanto N admite este nivel, respetando el piso.
        ok = ok & (n_max * P.min(-1) >= FLOOR)
        if not ok.any():
            raise ValueError(f"|phi| = {target} no es alcanzable con piso {FLOOR}")
        idx = np.unravel_index(np.argmax(np.where(ok, n_max, -1)), n_max.shape)
        return (P[idx] * n_max[idx]).round().astype(int)

    # Fase 2: a N ya fijado, maximizar el grupo mas pequeno en vez de N. Escalar
    # la composicion optima de la fase 1 hasta el N comun encoge los grupos y
    # puede romper el piso, que es justo lo que hacia falta evitar: con el
    # minoritario por debajo de unos cientos la worst-group accuracy es ruido.
    ok = ok & (n_max >= n_target)
    if not ok.any():
        raise ValueError(f"|phi| = {target} no admite N = {n_target}")
    idx = np.unravel_index(np.argmax(np.where(ok, P.min(-1), -1)), P.shape[:-1])
    return (P[idx] * n_target).round().astype(int)


def main():
    attrs = pd.read_csv(BASE / "list_attr_celeba.csv")
    part = pd.read_csv(BASE / "list_eval_partition.csv")
    if len(attrs) != len(part) or not (attrs.image_id.values == part.image_id.values).all():
        raise ValueError("los dos CSV originales no estan alineados por fila")

    y = (attrs[TARGET] == 1).astype(int).values
    a = (attrs[SPURIOUS] == 1).astype(int).values
    group = y * 2 + a                     # 0:(0,0) 1:(0,1) 2:(1,0) 3:(1,1)
    split = part["partition"].values

    train = np.where(split == 0)[0]
    caps = np.array([(group[train] == k).sum() for k in range(4)], float)
    py_fix = (group[train] >= 2).mean()
    print(f"train original: n={len(train)}  |phi|={phi_of(caps):.3f}  "
          f"P(y=1)={py_fix:.4f}  grupos={caps.astype(int).tolist()}")

    # El nivel mas exigente fija el N comun a toda la curva.
    n_common = min(best_composition(caps, py_fix, t).sum() for t in LEVELS)
    print(f"N comun a los {len(LEVELS)} niveles: {n_common} "
          f"({100 * n_common / len(train):.0f}% del train original)\n")

    rng = np.random.default_rng(SEED)
    for level in LEVELS:
        counts = best_composition(caps, py_fix, level, n_target=n_common)
        keep = []
        for k in range(4):
            pool = train[group[train] == k]
            keep.append(rng.choice(pool, size=int(counts[k]), replace=False))
        keep = np.sort(np.concatenate(keep))
        rows = np.sort(np.concatenate([keep, np.where(split != 0)[0]]))

        tag = f"c-{level}"
        attrs.iloc[rows].to_csv(BASE / f"list_attr_celeba_{tag}.csv", index=False)
        part.iloc[rows].to_csv(BASE / f"list_eval_partition_{tag}.csv", index=False)

        got = np.array([(group[keep] == k).sum() for k in range(4)])
        print(f"  {tag:<7} n_train={len(keep):>6}  |phi|={phi_of(got):.3f}  "
              f"grupos={got.tolist()}  min={got.min()}")

    print("\nSe consumen con --metadata_csv_name c-<nivel>. "
          "Validacion y test quedan intactos en todos los niveles.")


if __name__ == "__main__":
    main()
