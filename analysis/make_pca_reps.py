"""Etapa 1 del DCI: features congeladas de ERM/RW/GDRO proyectadas a PCA.

Extrae las representaciones de train y test de un checkpoint, ajusta PCA sobre
train y guarda la proyeccion, en el formato que consume analysis/dci_from_pca.py:

    pca_reps/<dataset>/<metodo>_c-<nivel>/seed_<semilla>/
        basis.pt   media, componentes, varianza explicada
        train.pt   {Z (N,k), y (N,), g (N,)}
        test.pt    idem, proyectado con la base de train

k=50, que es el valor con que se calculo el DCI que ya esta en el paper
(`pca_reps/*_old` y `pca_dci_summary_1.csv`). Los directorios `pca_reps/CelebA` y
`pca_reps/CUB` del archivo tienen k=200 y NO corresponden a esos numeros.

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

K = 50
# metodo en disco -> etiqueta que usa el pipeline de DCI
ETIQUETA = {"erm": "erm", "rw": "rw_erm", "gdro": "gdro"}


def dataset_args(base, dataset, nivel):
    """Argumentos de carga de la variante de correlacion pedida."""
    a = argparse.Namespace(**vars(base))
    if dataset == "CelebA":
        a.dataset, a.target_name, a.confounder_names = "CelebA", "Blond_Hair", ["Male"]
        a.metadata_csv_name = f"c-{nivel}"
        a.model, a.batch_size = "resnet50", 64
    elif dataset == "civilcomments":
        a.dataset, a.target_name, a.confounder_names = "jigsaw", "toxicity", ["identity_any"]
        a.metadata_csv_name = f"all_data_with_identities_c-{nivel}.csv"
        a.model, a.batch_size = "bert-base-uncased", 32
    else:
        raise ValueError(f"sin receta de carga para {dataset}")
    return a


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
    parser.add_argument("--pca_dataset", required=True, choices=["CelebA", "civilcomments"])
    parser.add_argument("--level", required=True)
    parser.add_argument("--method", required=True, choices=list(ETIQUETA))
    parser.add_argument("--pca_seed", type=int, required=True)
    parser.add_argument("--out_root", default="pca_reps")
    parser.add_argument("--k", type=int, default=K)
    args = parser.parse_args()

    ds, nivel, met, semilla = args.pca_dataset, args.level, args.method, args.pca_seed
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

    Ztr, base = pca_fit_train(salida["train"][0], args.k)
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
          f"varianza explicada={base['explained_ratio'].sum().item():.4f}")


if __name__ == "__main__":
    main()
