"""Etapa 1 del DCI: features congeladas de ERM/RW/GDRO proyectadas a PCA.

Extrae las representaciones de train y test de un checkpoint, ajusta PCA sobre
train y guarda la proyeccion, en el formato que consume analysis/dci_from_pca.py:

    pca_reps/<dataset>/<metodo>_c-<nivel>/seed_<semilla>/
        basis.pt   media, componentes, varianza explicada
        train.pt   {Z (N,k), y (N,), g (N,)}
        test.pt    idem, proyectado con la base de train

k se elige POR DATASET, para que las direcciones retenidas expliquen cerca del
90% de la varianza total. Medido sobre las bases del archivo
(`results/pca_reps/*/seed_111/basis.pt`, tabulado en `pca_explained_summary.tex`):

    dataset        k    varianza explicada
    CUB            200  91.14%
    CelebA         200  89.18%
    MNISTCIFAR     50   88.16%
    MultiNLI       50   98.91%
    civilcomments  50   99.33%

Los directorios `*_old` del archivo son las versiones a k=50 de CUB y CelebA, que
quedan por debajo del umbral (66.47% y 59.82%): son las SUPERADAS, no las
publicadas. Un k mas chico que el del dataset no es comparable con esa tabla,
porque completeness normaliza la entropia por el numero de dimensiones.

El sufijo `_c-<nivel>` en el nombre es a proposito: la convencion heredada nombra
el nivel original de CivilComments como `erm_0.9` --aunque su correlacion real sea
0.14-- asi que un barrido nombrado `erm_0.9` lo sobreescribiria.

`g` se guarda como el atributo espurio binario (`g % 2`), que es el factor que el
DCI usa junto a la clase. Con n_conf=2 y la convencion g = y*n_conf + a, eso es
exactamente `a`.

El cuerpo corre en eval y sin gradientes, asi que BatchNorm usa sus estadisticos
acumulados y las features de un ejemplo no dependen del batch en que caiga.

Uso:
    python3 analysis/make_pca_reps.py -s confounder -d CUB -t x -c x \
        --root_dir ../datasets --log_dir /tmp/scratch \
        --pca_dataset CelebA --level 0.5 --method erm --seed 111
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.data import prepare_data  # noqa: E402
from feature_cache import _extract, _split_head  # noqa: E402
from run_expt import build_parser  # noqa: E402
from utils import get_model, set_seed  # noqa: E402

# k por dataset, el que deja la varianza explicada cerca del 90%. Ver el docstring.
K_POR_DATASET = {"CUB": 200, "CelebA": 200, "MNISTCIFAR": 50, "MultiNLI": 50,
                 "civilcomments": 50}
# metodo en disco -> etiqueta que usa el pipeline de DCI
ETIQUETA = {"erm": "erm", "rw": "rw_erm", "gdro": "gdro"}


def dataset_args(base, dataset, nivel):
    """Argumentos de carga de la variante de correlacion pedida."""
    a = argparse.Namespace(**vars(base))
    if dataset == "CUB":
        a.dataset, a.target_name, a.confounder_names = "CUB", f"waterbird_complete{nivel}", ["forest2water2"]
        a.metadata_csv_name = "metadata.csv"
        a.model, a.batch_size = "resnet50", 64
    elif dataset == "CelebA":
        a.dataset, a.target_name, a.confounder_names = "CelebA", "Blond_Hair", ["Male"]
        a.metadata_csv_name = f"c-{nivel}"
        a.model, a.batch_size = "resnet50", 64
    elif dataset == "civilcomments":
        a.dataset, a.target_name, a.confounder_names = "jigsaw", "toxicity", ["identity_any"]
        a.metadata_csv_name = f"all_data_with_identities_c-{nivel}.csv"
        a.model, a.batch_size = "bert-base-uncased", 32
    elif dataset == "MNISTCIFAR":
        # El nivel viaja en confounder_names: el cargador arma la ruta con
        # MNIST_CIFAR_binary_{nivel}.pth y pisa target_name con "CIFAR", asi que
        # el valor que se pase aqui como target_name es inerte.
        a.dataset, a.target_name, a.confounder_names = "MNISTCIFAR", "CIFAR", [nivel]
        a.metadata_csv_name = "metadata.csv"
        a.model, a.batch_size = "scnn", 10000
    elif dataset == "MultiNLI":
        a.dataset = "MultiNLI"
        a.target_name, a.confounder_names = "gold_label_random", ["sentence2_has_negation"]
        a.metadata_csv_name = "metadata.csv"
        a.model, a.batch_size = "bert-base-uncased", 32
        a.augment_data = False
    else:
        raise ValueError(f"sin receta de carga para {dataset}")
    return a


@torch.no_grad()
def espectro_completo(R, chunk=8192):
    """Autovalores de TODAS las D direcciones, exactos.

    Acumula la covarianza de DxD por bloques y en float64, para que la cola del
    espectro --que es la que decide cuantas direcciones hacen falta para un umbral
    de varianza-- no se pierda en el redondeo de float32. Guardar esto hace que
    elegir k sea una decision posterior: no hay que volver a pasar el dataset por
    el backbone para probar otro valor.
    """
    N, D = R.shape
    mean = R.mean(dim=0, keepdim=True).double()
    cov = torch.zeros(D, D, dtype=torch.float64)
    for i in range(0, N, chunk):
        X = R[i:i + chunk].double() - mean
        cov += X.T @ X
    cov /= max(N - 1, 1)
    ev = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)   # descendente
    return ev, float(ev.sum())


@torch.no_grad()
def pca_fit_train(R, k):
    """PCA ajustada en train. Misma implementacion que el notebook original."""
    mean = R.mean(dim=0, keepdim=True)
    Xc = R - mean
    N, D = Xc.shape
    k_eff = int(min(k, N, D))
    _, S, V = torch.pca_lowrank(Xc, q=k_eff, center=False)
    Vk, Sk = V[:, :k_eff].contiguous(), S[:k_eff].contiguous()
    var_total = Xc.var(dim=0, unbiased=True).sum().clamp_min(1e-12)
    expl_var = (Sk ** 2) / max(N - 1, 1)
    base = {"mean": mean.squeeze(0).clone(), "components": Vk.clone(),
            "singular_values": Sk.clone(), "explained_variance": expl_var.clone(),
            "explained_ratio": (expl_var / var_total).clone(),
            "k": k_eff, "D": D, "N_train": N}
    return Xc @ Vk, base


def main():
    parser = build_parser()
    parser.add_argument("--pca_dataset", required=True,
                        choices=["CUB", "CelebA", "civilcomments", "MNISTCIFAR", "MultiNLI"])
    parser.add_argument("--level", required=True)
    parser.add_argument("--method", required=True, choices=list(ETIQUETA))
    parser.add_argument("--pca_seed", type=int, required=True)
    parser.add_argument("--out_root", default="pca_reps")
    parser.add_argument("--k", type=int, default=None,
                        help="por omision, el k del dataset (ver K_POR_DATASET)")
    args = parser.parse_args()

    ds, nivel, met, semilla = args.pca_dataset, args.level, args.method, args.pca_seed
    k = args.k if args.k is not None else K_POR_DATASET[ds]
    # CUB nombra sus checkpoints por nivel y con el sufijo clean: son los
    # reentrenados sobre la copia del dataset que hay en disco, los unicos que se
    # pueden usar en el nivel 95 (el heredado habia memorizado 963 de las 1199
    # imagenes de la validacion actual).
    if ds == "CUB":
        ckpt = Path("pretrained_models/CUB") / f"{met}_{nivel}_clean_{semilla}.pth"
    elif ds in ("MNISTCIFAR", "MultiNLI"):
        # Estos dos no llevan el prefijo c- y nombran distinto el reweighting:
        #   MNISTCIFAR -> erm_0.9_, gdro_0.9_, rw_erm_0.9_
        #   MultiNLI   -> erm_0.9_, gdro_0.9_, rw_0.9_
        # OJO: en MNISTCIFAR hay DOS candidatos a RW y no son el mismo modelo.
        # El que usa la Tabla 2 --y por lo tanto el que va aqui-- es rw_erm_0.9,
        # copiado desde results/MNISTCIFAR/rw_erm_0.9/model_outputs_<semilla>/
        # best_model.pth de la copia congelada: su best_model usa
        # min(avg_group_acc), o sea val_worst, y la epoca en que lo guardo
        # (2737/2593/2142) coincide con el ep_sel de la tabla. El reweight_0.9
        # que tambien esta en pretrained_models es otra corrida y difiere en los
        # 8 tensores; no usarlo.
        alias = {"MNISTCIFAR": {"rw": "rw_erm"}, "MultiNLI": {"rw": "rw"}}[ds]
        nom = alias.get(met, met)
        ckpt = Path("pretrained_models") / ds / f"{nom}_{nivel}_{semilla}.pth"
    else:
        ckpt = Path("pretrained_models") / ds / f"{met}_c-{nivel}_{semilla}.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"falta el checkpoint {ckpt}")

    destino = Path(args.out_root) / ds / f"{ETIQUETA[met]}_c-{nivel}" / f"seed_{semilla}"
    destino.mkdir(parents=True, exist_ok=True)

    a = dataset_args(args, ds, nivel)
    set_seed(semilla)
    train_data, _, test_data = prepare_data(a, train=True)
    n_conf = train_data.n_groups // train_data.n_classes
    if n_conf != 2:
        raise ValueError(f"{ds} tiene n_conf={n_conf}; el DCI asume atributo binario")

    model = get_model(model=a.model, pretrained=True, resume=False,
                      n_classes=train_data.n_classes, dataset=a.dataset,
                      log_dir=args.log_dir, finetune=True, unfreeze=0,
                      normalize=False, from_file=str(ckpt),
                      restart_layers=0, reinit_head=False)
    model = model.to(torch.device("cuda")).eval()
    _, forward = _split_head(model)

    salida = {}
    for nombre, datos in (("train", train_data), ("test", test_data)):
        f, y, g = _extract(forward, datos, a.batch_size, args.num_workers,
                           torch.device("cuda"))
        salida[nombre] = (f.float(), y.long().view(-1), (g % 2).long().view(-1))
        print(f"  {nombre}: features {tuple(f.shape)}", flush=True)

    ev_full, var_total_full = espectro_completo(salida["train"][0])
    ratio_full = (ev_full / max(var_total_full, 1e-12))
    acum = ratio_full.cumsum(0)
    for u in (0.80, 0.85, 0.90, 0.95):
        h = (acum >= u).nonzero()
        print(f"  varianza {u:.0%} -> k = {int(h[0, 0]) + 1 if len(h) else '>'+str(len(ev_full))}",
              flush=True)

    Ztr, base = pca_fit_train(salida["train"][0], k)
    base["eigenvalues_full"] = ev_full.float()
    base["explained_ratio_full"] = ratio_full.float()
    base["var_total_full"] = var_total_full
    mean, Vk = base["mean"].view(1, -1), base["components"]
    Zte = (salida["test"][0] - mean) @ Vk

    torch.save({"basis": base,
                "meta": {"dataset": ds, "method": ETIQUETA[met], "seed": semilla,
                         "level": nivel, "fit_split": "train", "checkpoint": str(ckpt)}},
               destino / "basis.pt")
    for nombre, Z in (("train", Ztr), ("test", Zte)):
        _, y, g = salida[nombre]
        torch.save({"Z": Z, "y": y, "g": g,
                    "meta": {"split": nombre, "k": base["k"], "D": base["D"],
                             "N": int(Z.shape[0])}},
                   destino / f"{nombre}.pt")

    print(f"[ok] {ds} c={nivel} {ETIQUETA[met]} seed={semilla} -> {destino}  "
          f"k={base['k']} D={base['D']} "
          f"varianza explicada={base['explained_ratio'].sum().item():.4f} "
          f"(espectro completo guardado, {len(ev_full)} autovalores)")


if __name__ == "__main__":
    main()
