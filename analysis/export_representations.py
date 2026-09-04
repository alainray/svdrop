"""Exporta las representaciones de ERM, RW y GDRO para compartirlas.

Para cada dataset, nivel de correlacion, metodo y semilla, pasa los tres splits
por el backbone congelado y guarda las features junto con la etiqueta de clase y
la de grupo. El resultado es un zip por dataset.

Las features son la entrada de la cabeza --la salida del cuerpo, 2048 dimensiones
en ResNet-50 y 2688 en el SimpleCNN de MNIST-CIFAR-- que es lo que consumen los
metodos de ultima capa y los analisis de representacion.

El backbone corre en eval y sin gradientes, asi que BatchNorm usa sus estadisticos
acumulados y las features de un ejemplo no dependen del batch en que caiga. Sin
eso, la representacion de un mismo ejemplo cambiaria entre corridas.

AVISO sobre Waterbirds: los checkpoints erm_*, rw_* y gdro_* son los heredados,
entrenados sobre la generacion forest2water2 del dataset. Lo que hay en disco es
forest2water3, otro sorteo de fondos a la misma correlacion. Los tres metodos
comparten esa condicion, asi que compararlos entre si es valido; contrastarlos
con erm_<c>_clean, que si esta sobre la generacion actual, no lo es.

Estructura de cada zip:

    <dataset>/c-<corr>/<metodo>_seed<semilla>.npz
        train_features (n, d) float32   train_y (n,) int64   train_g (n,) int64
        val_features   ...              val_y                val_g
        test_features  ...              test_y               test_g
    <dataset>/MANIFEST.txt

`g` es el indice de grupo con la convencion del repo, `g = y * n_conf + a`, donde
`a` es el valor del atributo espurio. Para reconstruirlo: `y = g // n_conf`,
`a = g % n_conf`.
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.data import prepare_data  # noqa: E402
from feature_cache import _extract, _split_head  # noqa: E402
from run_expt import build_parser  # noqa: E402
from utils import get_model, set_seed  # noqa: E402

SEEDS = (111, 222, 333)

# dataset -> (correlaciones, metodos con el nombre real del checkpoint)
CONFIG = {
    "CUB": (["95", "875", "75", "625", "50"],
            {"erm": "erm", "rw": "rw", "gdro": "gdro"}),
    "MNISTCIFAR": (["0.9", "0.75", "0.5", "0.25", "0.0"],
                   {"erm": "erm", "rw": "reweight", "gdro": "gdro"}),
}


def dataset_args(base, dataset, corr):
    """Argumentos de carga para un nivel de correlacion concreto."""
    a = argparse.Namespace(**vars(base))
    if dataset == "CUB":
        a.dataset, a.target_name = "CUB", f"waterbird_complete{corr}"
        a.confounder_names, a.metadata_csv_name = ["forest2water2"], "metadata.csv"
        a.model, a.batch_size = "resnet50", 64
    else:
        a.dataset, a.target_name = "MNISTCIFAR", "CIFAR"
        a.confounder_names, a.metadata_csv_name = [corr], "metadata.csv"
        a.model, a.batch_size = "scnn", 512
    return a


def main():
    parser = build_parser()
    parser.add_argument("--export_dataset", required=True, choices=list(CONFIG))
    parser.add_argument("--out_dir", default="exports")
    parser.add_argument("--float16", action="store_true",
                        help="mitad de tamano, ~3 digitos significativos")
    args = parser.parse_args()

    dataset = args.export_dataset
    corrs, methods = CONFIG[dataset]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = np.float16 if args.float16 else np.float32
    device = torch.device("cuda")

    zip_path = out / f"representations_{dataset}.zip"
    manifest = [f"Representaciones de {dataset}", "",
                f"dtype de las features: {np.dtype(dtype).name}",
                "g = y * n_conf + a   ->   y = g // n_conf,  a = g % n_conf", ""]
    written = 0

    # ZIP_STORED y no DEFLATE: son floats, comprimen ~5% y costaria bastante CPU.
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for corr in corrs:
            a = dataset_args(args, dataset, corr)
            set_seed(SEEDS[0])
            # Los splits no dependen del metodo ni de la semilla del modelo, asi
            # que se cargan una vez por nivel de correlacion y se reutilizan.
            train_data, val_data, test_data = prepare_data(a, train=True)
            splits = {"train": train_data, "val": val_data, "test": test_data}
            n_conf = train_data.n_groups // train_data.n_classes
            print(f"\n[{dataset} c={corr}] n_groups={train_data.n_groups} "
                  f"n_conf={n_conf} " +
                  " ".join(f"{k}={len(v)}" for k, v in splits.items()), flush=True)

            for name, ckpt_name in methods.items():
                for seed in SEEDS:
                    suffix = "" if dataset == "CUB" else f"_{corr}"
                    ckpt = (Path("pretrained_models") / dataset /
                            (f"{ckpt_name}_{corr}_{seed}.pth" if dataset == "CUB"
                             else f"{ckpt_name}{suffix}_{seed}.pth"))
                    if not ckpt.exists():
                        print(f"  FALTA {ckpt}", flush=True)
                        manifest.append(f"FALTA: c-{corr}/{name}_seed{seed}")
                        continue

                    model = get_model(
                        model=a.model, pretrained=True, resume=False,
                        n_classes=train_data.n_classes, dataset=a.dataset,
                        log_dir=args.log_dir, finetune=True, unfreeze=0,
                        normalize=False, from_file=str(ckpt),
                        restart_layers=0, reinit_head=False)
                    model = model.to(device).eval()
                    _, forward = _split_head(model)

                    payload = {}
                    for split, ds in splits.items():
                        f, y, g = _extract(forward, ds, a.batch_size,
                                           args.num_workers, device)
                        payload[f"{split}_features"] = f.numpy().astype(dtype)
                        payload[f"{split}_y"] = y.numpy().astype(np.int64)
                        payload[f"{split}_g"] = g.numpy().astype(np.int64)

                    buf = io.BytesIO()
                    np.savez(buf, **payload)
                    entry = f"{dataset}/c-{corr}/{name}_seed{seed}.npz"
                    zf.writestr(entry, buf.getvalue())
                    written += 1
                    mb = len(buf.getvalue()) / 1e6
                    print(f"  {entry}  {payload['train_features'].shape}  "
                          f"{mb:.0f} MB", flush=True)
                    manifest.append(
                        f"c-{corr}/{name}_seed{seed}: "
                        f"train={payload['train_features'].shape} "
                        f"val={payload['val_features'].shape} "
                        f"test={payload['test_features'].shape}")

                    del model, payload
                    torch.cuda.empty_cache()

        zf.writestr(f"{dataset}/MANIFEST.txt", "\n".join(manifest) + "\n")

    size = zip_path.stat().st_size / 1e9
    print(f"\n{zip_path}: {written} modelos, {size:.2f} GB")


if __name__ == "__main__":
    main()
