"""Accuracy del atributo espurio por direccion de PCA, con tres criterios.

A: logistica por direccion, ajustada en train con class_weight="balanced",
   accuracy cruda del atributo en el TEST real.
B: igual, pero el ajuste pondera cada grupo (clase x atributo) por igual y la
   evaluacion es el promedio de la accuracy de los cuatro grupos de test.
C: criterios de B, una sola logistica sobre varias direcciones juntas.

Escribe cada celda apenas termina (append a un parcial), asi que se puede matar
y relanzar: las celdas ya hechas se saltan.
"""
import sys, csv, os
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

# La raiz se deriva de donde vive este archivo, no se fija: kraken ve el repo
# en /workspaces/ventress-workspace1/... y ventress el mismo en /workspace1/...,
# asi que una ruta absoluta escrita a mano falla en uno de los dos.
RAIZ = Path(__file__).resolve().parent.parent
CELDAS = [("CelebA", "0.9", "0.9"), ("civilcomments", "0.9", "0.9"), ("CUB", "95", "0.9"),
          ("MultiNLI", "0.9", "0.9"), ("MNISTCIFAR", "0.9", "0.9")]
# MultiNLI tiene 3 clases x 2 atributos = 6 grupos, no 4. g = y*n_conf + a con
# n_conf=2, asi que g % 2 sigue dando el atributo, y por_grupo() promedia sobre
# las 6 celdas en vez de 4. MNISTCIFAR si tiene 4, pero su test es de 1000
# ejemplos repartidos 18/478/482/22: los criterios B y C salen con un CI95 de
# +-7.9 puntos y no pueden distinguir el efecto de 1 a 2 puntos que se busca.
# Para MNISTCIFAR el numero que se reporta es el criterio A.
METODOS = ["erm", "rw_erm", "gdro"]
SEMILLAS = [111, 222, 333]
NDIR = 10
COLS = ["dataset", "c_A", "metodo", "semilla", "direccion", "criterio", "accuracy",
        "acc_por_grupo", "sd_entre_grupos", "acc_mayoritaria_cruda",
        "acc_mayoritaria_por_grupo", "k_total", "n_grupo_train", "n_grupo_test"]

def cargar(ds, lvl, met, sem, split):
    o = torch.load(RAIZ / f"pca_reps/{ds}/{met}_c-{lvl}/seed_{sem}/{split}.pt",
                   map_location="cpu", weights_only=False)
    return (o["Z"].float().numpy(), o["y"].long().view(-1).numpy(),
            (o["g"] % 2).long().view(-1).numpy())

def pesos_por_grupo(y, a):
    w = np.zeros(len(y), float)
    for c in np.unique(y):
        for b in np.unique(a):
            m = (y == c) & (a == b)
            if m.sum():
                w[m] = 1.0 / int(m.sum())
    return w * (len(y) / w.sum())

def por_grupo(pred, a, y):
    """Accuracy del atributo en cada celda (y,a): media, desviacion y lista."""
    accs = []
    for c in np.unique(y):
        for b in np.unique(a):
            m = (y == c) & (a == b)
            if m.sum():
                accs.append(float((pred[m] == a[m]).mean()))
    return float(np.mean(accs)), float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, accs

def conteos(y, a):
    return "/".join(str(int(((y == c) & (a == b)).sum()))
                    for c in np.unique(y) for b in np.unique(a))

def ajustar(X, a, w=None):
    lr = LogisticRegression(max_iter=1000, C=1.0,
                            class_weight=None if w is not None else "balanced")
    lr.fit(X, a, sample_weight=w)
    return lr

dest = Path(sys.argv[1])
parcial = dest / "pca_attr_parcial.csv"
hechas = set()
if parcial.exists():
    with open(parcial) as fh:
        for r in csv.DictReader(fh):
            hechas.add((r["dataset"], r["metodo"], r["semilla"]))
    print(f"parcial con {len(hechas)} celdas ya hechas", flush=True)

nuevo = not parcial.exists()
fh = open(parcial, "a", newline="")
wtr = csv.DictWriter(fh, fieldnames=COLS)
if nuevo:
    wtr.writeheader(); fh.flush()

for ds, lvl, ca in CELDAS:
    for met in METODOS:
        for sem in SEMILLAS:
            if (ds, met, str(sem)) in hechas:
                print(f"  salto {ds} {met} s{sem}", flush=True); continue
            print(f"  -> {ds} {met} s{sem} cargando", flush=True)
            Ztr, ytr, atr = cargar(ds, lvl, met, sem, "train")
            Zte, yte, ate = cargar(ds, lvl, met, sem, "test")
            k = Ztr.shape[1]
            base = dict(dataset=ds, c_A=ca, metodo=met, semilla=sem, k_total=k,
                        n_grupo_train=conteos(ytr, atr), n_grupo_test=conteos(yte, ate),
                        acc_mayoritaria_cruda=round(float(max((ate == 0).mean(), (ate == 1).mean())), 4),
                        acc_mayoritaria_por_grupo=0.5)
            w = pesos_por_grupo(ytr, atr)
            filas = []
            for d in range(NDIR):
                p = ajustar(Ztr[:, [d]], atr).predict(Zte[:, [d]])
                filas.append({**base, "direccion": str(d), "criterio": "A",
                              "accuracy": round(float((p == ate).mean()), 4),
                              "acc_por_grupo": "", "sd_entre_grupos": ""})
                p = ajustar(Ztr[:, [d]], atr, w).predict(Zte[:, [d]])
                m, sd, accs = por_grupo(p, ate, yte)
                filas.append({**base, "direccion": str(d), "criterio": "B",
                              "accuracy": round(m, 4),
                              "acc_por_grupo": "/".join(f"{x:.3f}" for x in accs),
                              "sd_entre_grupos": round(sd, 4)})
                print(f"     dir {d} ok", flush=True)
            for etiq, kk in (("todas-10", NDIR), ("todas-k", k)):
                p = ajustar(Ztr[:, :kk], atr, w).predict(Zte[:, :kk])
                m, sd, accs = por_grupo(p, ate, yte)
                filas.append({**base, "direccion": etiq, "criterio": "C",
                              "accuracy": round(m, 4),
                              "acc_por_grupo": "/".join(f"{x:.3f}" for x in accs),
                              "sd_entre_grupos": round(sd, 4)})
                print(f"     {etiq} ok", flush=True)
            wtr.writerows(filas); fh.flush(); os.fsync(fh.fileno())
            print(f"  {ds} {met} s{sem} escrita ({len(filas)} filas)", flush=True)
fh.close()

# volcado por semilla
with open(parcial) as f:
    todas = list(csv.DictReader(f))
for sem in SEMILLAS:
    sub = [r for r in todas if r["semilla"] == str(sem)]
    out = dest / f"tab_pca_attr_seed{sem}.csv"
    with open(out, "w", newline="") as f:
        wq = csv.DictWriter(f, fieldnames=COLS); wq.writeheader(); wq.writerows(sub)
    print(f"{out}: {len(sub)} filas")
