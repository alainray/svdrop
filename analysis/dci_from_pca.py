"""Etapa 2 del DCI: disentanglement, completeness e informativeness.

Lee las proyecciones de PCA que deja analysis/make_pca_reps.py y calcula el DCI
de Eastwood & Williams: un GradientBoostingClassifier por factor --clase y
atributo espurio-- y la matriz de importancias de las k dimensiones de PCA.

Las tres metricas van entre 0 y 1, al contrario del rango efectivo que reporta
analysis/direction_selectivity.py, que se mide en numero de direcciones.

Esto es CPU puro: el GBT de sklearn es de un solo hilo y no usa GPU. Va separado
de la etapa 1 porque las features son lo caro de calcular y esto es lo que se va
a querer recalcular al cambiar los hiperparametros del GBT.

Mismas definiciones que analysis/ClassifierAlignment.ipynb, de donde salen los
numeros que ya estan en el paper.

Uso:
    python3 analysis/dci_from_pca.py --dataset CelebA --level 0.5 \
        --method erm_rw --seed 111 --out_csv results/dci_corr.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as ss
import torch
from sklearn.ensemble import GradientBoostingClassifier


def cargar(p, k=None):
    """Carga una proyeccion. Con k, se queda con las k primeras direcciones.

    La base de PCA es anidada --las componentes principales no dependen de cuantas
    se pidieron-- asi que truncar aqui equivale a haber ajustado con ese k, y
    permite elegir k sin volver a extraer features.
    """
    o = torch.load(p, map_location="cpu", weights_only=False)
    Z = o["Z"].float()
    if k is not None:
        if k > Z.shape[1]:
            raise ValueError(f"se pidio k={k} pero la proyeccion tiene {Z.shape[1]}")
        Z = Z[:, :k]
    return (Z.numpy(), o["y"].long().view(-1).numpy(),
            (o["g"] % 2).long().view(-1).numpy())


def disentanglement(imp):
    """Una dimension esta desenredada si su importancia se concentra en un factor."""
    J = imp.shape[1]
    por_dim = 1.0 - ss.entropy(imp.T + 1e-11, base=J)
    total = imp.sum()
    if total == 0.0:
        imp, total = np.ones_like(imp), float(imp.size)
    return float(np.sum(por_dim * (imp.sum(axis=1) / total)))


def completeness(imp):
    """Un factor esta completo si lo capturan pocas dimensiones."""
    D = imp.shape[0]
    por_factor = 1.0 - ss.entropy(imp + 1e-11, base=D, axis=0)
    total = imp.sum()
    if total == 0.0:
        imp, total = np.ones_like(imp), float(imp.size)
    return float(np.sum(por_factor * (imp.sum(axis=0) / total)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pca_root", default="pca_reps")
    ap.add_argument("--out_root", default="dci_pca")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--level", required=True)
    ap.add_argument("--method", required=True, help="etiqueta: erm, rw_erm o gdro")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_csv", default="results/dci_corr.csv")
    ap.add_argument("--gbt_json", default="{}",
                    help='kwargs del GradientBoostingClassifier, p.ej. \'{"n_estimators":50}\'')
    ap.add_argument("--k", type=int, default=None,
                    help="usar solo las k primeras direcciones de la proyeccion guardada")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sub = f"{args.method}_c-{args.level}/seed_{args.seed}"
    base = Path(args.pca_root) / args.dataset / sub
    destino = Path(args.out_root) / args.dataset / sub
    npz = destino / "dci_pca.npz"
    if npz.exists() and not args.overwrite:
        print(f"[ya existe] {npz}; usa --overwrite para recalcular")
        return

    Ztr, ytr, gtr = cargar(base / "train.pt", args.k)
    Zte, yte, gte = cargar(base / "test.pt", args.k)
    print(f"train {Ztr.shape}  test {Zte.shape}  clases={len(set(ytr))}", flush=True)

    gbt = dict(random_state=0, **json.loads(args.gbt_json))
    factores = ["class", "spurious"]
    imp = np.zeros((Ztr.shape[1], len(factores)))
    acc_tr, acc_te = {}, {}
    for j, (nombre, ltr, lte) in enumerate(
            zip(factores, (ytr, gtr), (yte, gte))):
        clf = GradientBoostingClassifier(**gbt).fit(Ztr, ltr)
        imp[:, j] = np.abs(clf.feature_importances_)
        acc_tr[nombre] = float(np.mean(clf.predict(Ztr) == ltr))
        acc_te[nombre] = float(np.mean(clf.predict(Zte) == lte))
        print(f"  {nombre}: acc train {acc_tr[nombre]:.4f}  test {acc_te[nombre]:.4f}",
              flush=True)

    dis, comp = disentanglement(imp), completeness(imp)
    inf_tr, inf_te = float(np.mean(list(acc_tr.values()))), float(np.mean(list(acc_te.values())))

    destino.mkdir(parents=True, exist_ok=True)
    np.savez(npz, importance_matrix=imp, disentanglement=dis, completeness=comp,
             train_acc_mean=inf_tr, test_acc_mean=inf_te,
             factors=np.array(factores, dtype=object),
             train_acc_per_factor=np.array([acc_tr], dtype=object),
             test_acc_per_factor=np.array([acc_te], dtype=object))

    fila = {"dataset": args.dataset, "method": args.method, "corr": args.level,
            "seed": args.seed, "k": int(Ztr.shape[1]),
            "N_train": int(Ztr.shape[0]), "N_test": int(Zte.shape[0]),
            "disentanglement": dis, "completeness": comp,
            "informativeness_train": inf_tr, "informativeness_test": inf_te,
            "train_acc_class": acc_tr["class"], "test_acc_class": acc_te["class"],
            "train_acc_spurious": acc_tr["spurious"], "test_acc_spurious": acc_te["spurious"],
            "npz_path": str(npz)}
    # Una fila por corrida, en su propio CSV: juntarlas despues es un concat y
    # asi dos tareas del array no se pisan escribiendo el mismo archivo.
    csv = Path(args.out_csv)
    csv = csv.with_name(f"{csv.stem}__{args.dataset}_c-{args.level}_{args.method}_{args.seed}.csv")
    csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([fila]).to_csv(csv, index=False)

    print(f"[ok] disentanglement={dis:.4f} completeness={comp:.4f} "
          f"informativeness train={inf_tr:.4f} test={inf_te:.4f}")
    print(f"     {npz}\n     {csv}")


if __name__ == "__main__":
    main()
