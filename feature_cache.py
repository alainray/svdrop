"""Precompute backbone features once so last-layer retraining is cheap.

When --finetune freezes the backbone and --train_frozen is off, the backbone is a
fixed function: parameters do not move, BatchNorm no longer adapts to the batch
composition and dropout is off. With --augment_data off the image transforms are
deterministic too (Resize + CenterCrop), and the text datasets feed fixed token
ids. Under those conditions the representation of an example never changes.

Running the full network every epoch is then pure waste. For Waterbirds a
301-epoch last-layer run spends hours recomputing the same ~12k vectors; for
MultiNLI every epoch pushes 412k examples through twelve transformer layers,
which is why those runs were capped at five or six epochs.

This module extracts the representations once, in memory, and hands back
tensor-backed datasets plus the head alone, so the training loop in train.py is
unchanged but each epoch becomes a handful of matrix products. Nothing is
written to disk: the cache depends on the checkpoint, the seed and the dataset
variant, so it is cheaper to recompute it per run than to manage it.

This makes long-budget sweeps practical, which is the only way to tell a
truncated optimisation budget apart from a regularisation effect.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data import dro_dataset
from head_split import apply_head_split
from utils import StandardizeFeatures


class TensorGroupDataset(Dataset):
    """In-memory (x, y, g, idx) dataset with the interface DRODataset expects."""

    def __init__(self, features, y, g):
        self.features = features
        self.y = y
        self.g = g

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return self.features[idx], self.y[idx], self.g[idx], idx

    def get_group_array(self):
        return self.g.numpy()

    def get_label_array(self):
        return self.y.numpy()


def _split_head(model):
    """Detach the trainable head from the frozen feature extractor.

    Returns (head, forward) where `forward` maps a batch of raw inputs to the
    representation the head consumes.
    """
    if hasattr(model, "fc"):
        head = model.fc
        model.fc = nn.Identity()
        return head, lambda x: model(x)

    if hasattr(model, "classifier") and hasattr(model, "bert"):
        # BertForSequenceClassification. The cached files under glue_data are
        # tokenized inputs (input_ids / input_mask / segment_ids), not
        # representations, so the whole encoder runs on every forward. What the
        # classifier consumes is the pooled [CLS] vector, which is what we cache.
        head = model.classifier

        def forward(x):
            return model.bert(
                input_ids=x[:, :, 0],
                attention_mask=x[:, :, 1],
                token_type_ids=x[:, :, 2],
            )[1]

        return head, forward

    raise ValueError(
        "--cache_features does not know how to split a head off this model."
    )


@torch.no_grad()
def _extract(forward, dataset, batch_size, num_workers, device):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    feats, ys, gs = [], [], []
    for batch in loader:
        x, y, g = batch[0].to(device), batch[1], batch[2]
        feats.append(forward(x).detach().cpu())
        ys.append(y)
        gs.append(g)
    return torch.cat(feats), torch.cat(ys), torch.cat(gs)


def build_cached_data(model, data, args, logger, device):
    """Replace the image datasets with cached features and return the head.

    Returns (cached_data, head). `cached_data` has the same keys as `data`, so
    train() does not need to know the difference.
    """
    if args.augment_data:
        raise ValueError(
            "--cache_features needs deterministic transforms; --augment_data "
            "makes the features of an image change from epoch to epoch."
        )
    if args.train_frozen:
        raise ValueError(
            "--cache_features needs a fixed backbone; --train_frozen lets the "
            "frozen part keep adapting (BatchNorm statistics, dropout noise) "
            "during training."
        )
    if args.unfreeze > 0:
        raise ValueError(
            "--cache_features needs a fixed backbone; --unfreeze makes part of "
            "it trainable."
        )

    head, forward = _split_head(model)
    model.eval()
    model = model.to(device)

    splits, sources = {}, {}
    for split in ("train", "val", "test"):
        source = data[f"{split}_data"]
        sources[split] = source
        if source is None:
            continue
        features, y, g = _extract(forward, source, args.batch_size,
                                  args.num_workers, device)
        logger.write(f"Cached {split} features: {tuple(features.shape)}\n")
        splits[split] = (features, y, g)

    # Que split entrena la cabeza y cual la selecciona. Va antes de todo lo
    # demas: la proyeccion de direcciones espurias y los estadisticos de
    # --normalize se estiman sobre el conjunto que entrena, sea cual sea.
    if args.head_split != "train" or args.balance_groups:
        splits = apply_head_split(splits, args, sources["train"].n_groups, logger)

    if args.drop_spurious_dirs > 0:
        features, y, g = splits["train"]
        project = _spurious_directions(
            features, g, sources["train"].n_groups, sources["train"].n_classes,
            args.pca_dirs, args.drop_spurious_dirs, logger)
        splits = {name: (project(f).float(), yy, gg)
                  for name, (f, yy, gg) in splits.items()}

    # DFR ajusta el StandardScaler y lo aplica sin cambios a los demas splits.
    scaler = head[0] if isinstance(head, nn.Sequential) and isinstance(
        head[0], StandardizeFeatures) else None
    if scaler is not None:
        scaler.fit(splits["train"][0])
        logger.write(f"Standardised features on {len(splits['train'][1])} "
                     f"examples of the head's training split\n")

    cached = {}
    for split in ("train", "val", "test"):
        source = sources[split]
        if source is None:
            cached[f"{split}_data"] = None
            cached[f"{split}_loader"] = None
            continue
        features, y, g = splits[split]
        cached[f"{split}_data"] = dro_dataset.DRODataset(
            TensorGroupDataset(features, y, g),
            process_item_fn=None,
            n_groups=source.n_groups,
            n_classes=source.n_classes,
            group_str_fn=source.group_str,
        )

    loader_kwargs = {"batch_size": args.batch_size, "num_workers": 0,
                     "pin_memory": True}
    cached["train_loader"] = dro_dataset.get_loader(
        cached["train_data"], train=True,
        reweight_groups=args.reweight_groups, **loader_kwargs)
    for split in ("val", "test"):
        if cached[f"{split}_data"] is not None:
            cached[f"{split}_loader"] = dro_dataset.get_loader(
                cached[f"{split}_data"], train=False, reweight_groups=None,
                **loader_kwargs)

    # The head is the whole model now, so model_norm_sq and reg_loss in the CSVs
    # report the head's L2 rather than the full network's. That is the quantity
    # the weight decay actually acts on.
    return cached, head.to(device)


def _spurious_directions(features, g, n_groups, n_classes, n_pca, k, logger):
    """Find the principal directions of the training features that carry the
    spurious attribute, and return a projection that removes them.

    This is the idea the repository is named after. The frozen ERM features are
    decomposed into their principal directions; a linear probe is fitted on those
    coordinates to predict the spurious attribute; and the k directions that
    contribute most to that prediction are zeroed out. The head then sees
    features from which the spurious subspace has been removed.

    Everything is estimated on the training split alone and applied unchanged to
    validation and test, so no label of any kind leaks from the evaluation sets.
    """
    n_conf = n_groups // n_classes
    if n_conf != 2:
        raise ValueError(
            f"--drop_spurious_dirs assumes a binary spurious attribute, got "
            f"{n_conf} values."
        )
    s = (g % n_conf).float() * 2.0 - 1.0          # atributo espurio en {-1, +1}

    mu = features.mean(0, keepdim=True)
    X = (features - mu).double()
    q = min(n_pca, X.shape[1], X.shape[0])
    _, _, V = torch.pca_lowrank(X, q=q, center=False)   # V: (D, q)
    Z = X @ V                                           # (N, q)

    # Sonda ridge sobre las coordenadas principales. En esa base las columnas son
    # ortogonales, asi que el coeficiente de cada direccion mide directamente
    # cuanto aporta a predecir el atributo espurio.
    ZtZ = Z.T @ Z
    ridge = 1e-6 * torch.diag(ZtZ).mean() * torch.eye(q, dtype=Z.dtype)
    w = torch.linalg.solve(ZtZ + ridge, Z.T @ s.double())

    # Las coordenadas principales no estan correlacionadas, asi que la varianza
    # de la prediccion se descompone sin terminos cruzados: Var(s_hat) = sum_i
    # w_i^2 sigma_i^2. Cada direccion tiene entonces una cuota exacta de la senal
    # espuria, y quedarse con las k mayores es la eleccion optima para el subconjunto
    # de tamano k, no una aproximacion voraz.
    share = (w * Z.std(0)).pow(2).cpu()
    order = torch.argsort(share, descending=True)
    dropped = order[:k]

    mask = torch.ones(q, dtype=X.dtype)
    mask[dropped] = 0.0

    var = Z.var(0)
    logger.write(
        f"Dropping {k} of {q} principal directions most aligned with the "
        f"spurious attribute: indices {sorted(dropped.tolist())}\n"
        f"  they carry {100 * var[dropped].sum() / var.sum():.2f}% of the "
        f"feature variance and {100 * share[dropped].sum() / share.sum():.2f}% "
        f"of the variance of the spurious probe's prediction\n"
    )

    drop = 1.0 - mask

    def project(F):
        # Restar solo las componentes senaladas. Proyectar con (X @ V) @ V.T
        # descartaria ademas todo lo que queda fuera del subespacio de las q
        # componentes principales, que no es lo que se quiere medir.
        Xf = (F - mu).double()
        return Xf - ((Xf @ V) * drop) @ V.T + mu.double()

    return project
