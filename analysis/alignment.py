"""Alineamiento de las cabezas con las sondas espuria y de clase (Figura 1).

Para un (dataset, nivel, semilla): extrae las features congeladas del backbone
ERM de ese nivel, ajusta dos sondas lineales sobre la VALIDACION balanceada, y
proyecta sobre ellas la direccion de cada cabeza que vive en esas mismas features.

Convenciones, las mismas de analysis/ClassifierAlignment.ipynb salvo el signo:

  theta binario   = W[1] - W[0]
  theta MultiNLI  = W[0] - 0.5*(W[1] + W[2])     (contradiction vs resto)
  sonda           = nn.Linear(D, C), CrossEntropy, Adam lr 1e-2, wd 0,
                    30 epocas, batch 512, sobre la validacion balanceada
                    (espuria balanceada por el atributo, clase balanceada por y)

SIGNO, regla computable que reemplaza al SIGN_MAP escrito a mano del notebook.
El SIGN_MAP solo tenia una entrada (CelebA spurious = -1) y dejaba el resto en +1,
asi que para un dataset nuevo la orientacion quedaba a merced del ordenamiento
arbitrario de clases de la sonda. Aqui se deriva del dato:

  s_sp = sign( cov(y_contraste, a) ) en el train del nivel

donde `y_contraste` es el indicador del lado positivo de theta: y mismo en los
binarios, y 1[y = contradiction] en MultiNLI. Usar la etiqueta cruda ahi invierte
el signo, porque el indice de clase es nominal y contradiction es el indice 0.

con lo que la proyeccion positiva significa "a favor del atajo": en los grupos
mayoritarios el atributo coincide con la etiqueta, y theta apunta hacia y=1 por
construccion, asi que orientar u_sp hacia el valor del atributo que acompana a
y=1 hace que usar el atajo de proyeccion > 0.

OJO: a correlacion 0 el signo no esta definido (cov ~ 0) y lo que salga ahi es
arbitrario. En CelebA el signo cambia entre c=0.0 (cov > 0) y c>=0.25 (cov < 0),
porque los grupos mayoritarios pasan de la diagonal a la antidiagonal; eso NO es
un bug, es que el atajo se da vuelta. Se reporta `s_sp` en el CSV para que la
figura pueda declararlo.

u_ns no se reorienta, y no hace falta: la sonda de clase se entrena sobre y y se
le aplica el MISMO wdir() que a theta, asi que su direccion ya es "positivo = y=1"
en los binarios y "positivo = predice contradiction" en MultiNLI. Es decir, u_ns
y theta comparten contraste por construccion.

Uso:
    python3 analysis/alignment.py -s confounder -d CUB -t x -c x \
        --root_dir ../datasets --log_dir /tmp/scratch \
        --align_dataset CUB --level 95 --align_seed 111
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.data import prepare_data  # noqa: E402
from feature_cache import _extract, _split_head  # noqa: E402
from run_expt import build_parser  # noqa: E402
from utils import get_model, set_seed  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# lr / wd / epocas de finetuning por dataset (dataset_config.sh), para las cabezas
# cuyo nombre de experimento hay que reconstruir.
FT = {"CUB":          dict(lr="1e-05", wd="1.0",  wd_sub="1e-4", lr_sub="1e-4", ep=301),
      "CelebA":       dict(lr="1e-05", wd="0.1",  wd_sub="1e-4", lr_sub="1e-4", ep=51),
      "MNISTCIFAR":   dict(lr="1e-3",  wd="1e-4", wd_sub="1e-4", lr_sub="1e-3", ep=5001),
      "MultiNLI":     dict(lr="2e-5",  wd="0.1",  wd_sub="0.0",  lr_sub="2e-5", ep=5),
      "civilcomments":dict(lr="1e-05", wd="0.01", wd_sub="0.01", lr_sub="1e-05", ep=5)}


def dataset_args(base, ds, nivel):
    a = argparse.Namespace(**vars(base))
    if ds == "CUB":
        a.dataset, a.target_name, a.confounder_names = "CUB", f"waterbird_complete{nivel}", ["forest2water2"]
        a.metadata_csv_name, a.model, a.batch_size = "metadata.csv", "resnet50", 64
    elif ds == "CelebA":
        a.dataset, a.target_name, a.confounder_names = "CelebA", "Blond_Hair", ["Male"]
        a.metadata_csv_name, a.model, a.batch_size = f"c-{nivel}", "resnet50", 64
    elif ds == "civilcomments":
        a.dataset, a.target_name, a.confounder_names = "jigsaw", "toxicity", ["identity_any"]
        a.metadata_csv_name = f"all_data_with_identities_c-{nivel}.csv"
        a.model, a.batch_size = "bert-base-uncased", 32
    elif ds == "MNISTCIFAR":
        a.dataset, a.target_name, a.confounder_names = "MNISTCIFAR", "CIFAR", [str(nivel)]
        a.metadata_csv_name, a.model, a.batch_size = "metadata.csv", "scnn", 10000
    elif ds == "MultiNLI":
        a.dataset, a.target_name, a.confounder_names = "MultiNLI", "gold_label_random", ["sentence2_has_negation"]
        a.metadata_csv_name, a.model, a.batch_size = "metadata.csv", "bert-base-uncased", 32
    else:
        raise ValueError(ds)
    return a


def backbone_erm(ds, nivel, semilla):
    if ds == "CUB":            return Path(f"pretrained_models/CUB/erm_{nivel}_clean_{semilla}.pth")
    if ds == "CelebA":         return Path(f"pretrained_models/CelebA/erm_c-{nivel}_{semilla}.pth")
    if ds == "civilcomments":  return Path(f"pretrained_models/civilcomments/erm_c-{nivel}_{semilla}.pth")
    if ds == "MNISTCIFAR":     return Path(f"pretrained_models/MNISTCIFAR/erm_{nivel}_{semilla}.pth")
    if ds == "MultiNLI":       return Path(f"pretrained_models/MultiNLI/erm_0.9_{semilla}.pth")
    raise ValueError(ds)


def balanced_idx(lbl, seed=42):
    """Indices con el mismo numero de ejemplos por valor de `lbl`."""
    rng = np.random.default_rng(seed)
    lbl = np.asarray(lbl).reshape(-1)
    grupos = [np.where(lbl == v)[0] for v in np.unique(lbl)]
    if any(len(g) == 0 for g in grupos) or len(grupos) < 2:
        raise ValueError(f"no se puede balancear: {[len(g) for g in grupos]}")
    k = min(len(g) for g in grupos)
    sel = np.concatenate([rng.permutation(g)[:k] for g in grupos])
    rng.shuffle(sel)
    return sel


def sonda(X, lab, C, epochs=30, bs=512, lr=1e-2, seed=0):
    """nn.Linear(D,C) con CE, el recipe del notebook."""
    torch.manual_seed(seed)
    head = nn.Linear(X.shape[1], C).to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=0.0)
    crit = nn.CrossEntropyLoss()
    Xd, yd = X.to(DEV), lab.to(DEV)
    n = len(Xd)
    head.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            loss = crit(head(Xd[j]), yd[j])
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    return head.cpu()


def wdir(W, ds):
    W = W.float()
    if W.shape[0] == 2:
        return (W[1] - W[0]).reshape(-1)
    if W.shape[0] == 3 and ds == "MultiNLI":
        return (W[0] - 0.5 * (W[1] + W[2])).reshape(-1)
    raise ValueError(f"{ds}: C={W.shape[0]}")


@torch.no_grad()
def acc(head, X, lab):
    return float((head(X).argmax(1) == lab).float().mean())


def cabezas(ds, nivel, semilla):
    """{etiqueta: ruta de best_model.pth} de las cabezas sobre features ERM."""
    c = FT[ds]
    R = Path("results") / ds
    out = {}
    # Solo las cabezas de la Figura 1: ERM, RW y GDRO. SUBG-FT y GDRO+ quedan
    # fuera (GDRO+ ya no esta en el paper). Las tres que quedan comparten lr, wd y
    # epocas, que es lo que permite leer la proyeccion sin que la norma la mezcle.
    for nom, head, bal, wd, lr in (
            ("RW-FT",   "erm",  "rw",   c["wd"], c["lr"]),
            ("GDRO-FT", "gdro", "rw",   c["wd"], c["lr"]),
            ("ERM-FT",  "erm",  "none", c["wd"], c["lr"])):
        for src in ("train", "val"):
            # wd y lr se comparan como NUMEROS, no como texto: la misma receta se
            # escribe distinto segun el script que creo el directorio (1e-4 contra
            # 1e-04, 1e-3 contra 0.001, 1e-05 contra 1e-5). Con el glob sobre el
            # texto exacto, MNIST-CIFAR no encontraba ninguna cabeza.
            pat = f"ft.erm.{head}__c-{nivel}__src-{src}__bal-{bal}__frac-1.0__wd-*__lr-*__ep-{c['ep']}__bn-eval"
            hits = []
            for q in sorted(R.glob(pat)):
                try:
                    wq = float(q.name.split("__wd-")[1].split("__")[0])
                    lq = float(q.name.split("__lr-")[1].split("__")[0])
                except (IndexError, ValueError):
                    continue
                if abs(wq - float(wd)) < 1e-12 and abs(lq - float(lr)) < 1e-12:
                    hits.append(q)
            for p in hits:
                f = p / f"model_outputs_{semilla}" / "best_model.pth"
                if f.exists():
                    out[f"{nom} ({'tr' if src=='train' else 'val'})"] = f
                    break
    return out


def main():
    ap = build_parser()
    ap.add_argument("--align_dataset", required=True,
                    choices=["CUB", "CelebA", "civilcomments", "MNISTCIFAR", "MultiNLI"])
    ap.add_argument("--level", required=True)
    ap.add_argument("--align_seed", type=int, required=True)
    ap.add_argument("--out_root", default="alignment")
    ap.add_argument("--out_csv", default="results/alignment.csv")
    # Cabezas extra, ademas de las de la figura: un glob de directorios de
    # finetuning. Sirve para el barrido de L2 de GDRO-FT, donde cabezas() filtra
    # por el wd de la figura y deja fuera los otros nueve puntos. La etiqueta
    # sale del token wd- del nombre.
    ap.add_argument("--heads_glob", default=None,
                    help="glob de directorios de corrida para agregar como cabezas")
    # Sonda espuria alternativa: logistica L2 convergida en vez del recipe de la
    # Figura 1. Reporta cos(u_fig1, u_lr), su accuracy y las proyecciones sobre
    # ella. En Waterbirds las dos recetas dan cos = 0.65.
    ap.add_argument("--sonda_lr", action="store_true",
                    help="ademas, sonda u_sp por logistica L2 convergida")
    ap.add_argument("--sonda_lr_C", type=float, default=1.0)
    # Signo empirico del atajo, por grupo. El cambio de margen al mover una
    # cabeza en +eps*u_sp es  dm_i = eps * s_i * (u_sp . x_i), con s_i el signo
    # del contraste de clase, asi que el sesgo y la cabeza se cancelan: el signo
    # depende solo de u_sp y de los datos. Si la orientacion es la que asumimos,
    # la mediana por grupo sale positiva en los grupos alineados y negativa en
    # los contrarios.
    ap.add_argument("--signo_grupos", action="store_true",
                    help="mediana de s_i*(u_sp . x_i) por grupo, en test")
    args = ap.parse_args()

    ds, nivel, semilla = args.align_dataset, args.level, args.align_seed
    ck = backbone_erm(ds, nivel, semilla)
    if not ck.exists():
        raise FileNotFoundError(f"falta el backbone ERM {ck}")

    a = dataset_args(args, ds, nivel)
    set_seed(semilla)
    train_data, val_data, test_data = prepare_data(a, train=True)
    n_cls = train_data.n_classes
    n_conf = train_data.n_groups // n_cls
    if n_conf != 2:
        raise ValueError(f"{ds}: n_conf={n_conf}, se asume atributo binario")

    model = get_model(model=a.model, pretrained=True, resume=False, n_classes=n_cls,
                      dataset=a.dataset, log_dir=args.log_dir, finetune=True, unfreeze=0,
                      normalize=False, from_file=str(ck), restart_layers=0, reinit_head=False)
    model = model.to(DEV).eval()
    fc, forward = _split_head(model)

    feats = {}
    for nom, datos in (("train", train_data), ("val", val_data), ("test", test_data)):
        f, y, g = _extract(forward, datos, a.batch_size, args.num_workers, DEV)
        feats[nom] = (f.float(), y.long().view(-1), (g % 2).long().view(-1))
        print(f"  {nom}: {tuple(f.shape)}", flush=True)

    Xv, yv, av = feats["val"]
    Xt, yt, at = feats["test"]
    ytr, atr = feats["train"][1].numpy(), feats["train"][2].numpy()

    # Signo computable del atajo. OJO: hay que medirlo sobre el MISMO contraste
    # que define theta, no sobre la etiqueta cruda. En los binarios
    # theta = W[1]-W[0] ("positivo = y=1") y cov(y, a) ya es ese contraste. En
    # MultiNLI theta = W[0]-0.5*(W[1]+W[2]) ("positivo = contradiction"), y el
    # indice de clase es NOMINAL, no ordinal: como contradiction es el indice 0,
    # cov(indice, a) sale negativa (-0.0444) justo cuando el atajo
    # negacion -> contradiction es positivo (cov(1[y=0], a) = +0.0304,
    # phi = +0.251). Usar el indice invertia el signo de todo lo espurio de
    # MultiNLI y lo hacia parecer la unica excepcion del barrido.
    y_contraste = (ytr == 0).astype(float) if n_cls == 3 else ytr.astype(float)
    cov = float(np.cov(y_contraste, atr.astype(float))[0, 1])
    s_sp = 1.0 if cov >= 0 else -1.0

    # sondas sobre la validacion balanceada
    i_sp = balanced_idx(av.numpy())
    i_ns = balanced_idx(yv.numpy())
    h_sp = sonda(Xv[i_sp], av[i_sp], 2, seed=semilla)
    h_ns = sonda(Xv[i_ns], yv[i_ns], n_cls, seed=semilla)
    acc_sp, acc_ns = acc(h_sp, Xt, at), acc(h_ns, Xt, yt)
    v_sp = s_sp * wdir(h_sp.weight.detach(), ds)
    v_ns = wdir(h_ns.weight.detach(), ds)
    u_sp, u_ns = v_sp / v_sp.norm(), v_ns / v_ns.norm()
    print(f"  sonda espuria: acc test {acc_sp:.4f}  ||v||={v_sp.norm():.4f}  s_sp={s_sp:+.0f} (cov={cov:+.5f})")
    print(f"  sonda clase  : acc test {acc_ns:.4f}  ||v||={v_ns.norm():.4f}", flush=True)

    mapa_cabezas = cabezas(ds, nivel, semilla)
    if args.heads_glob:
        from glob import glob as _glob
        extra = 0
        for q in sorted(_glob(args.heads_glob)):
            f = Path(q) / f"model_outputs_{semilla}" / "best_model.pth"
            if not f.exists():
                continue
            nm = Path(q).name
            wd = nm.split("__wd-")[1].split("__")[0] if "__wd-" in nm else "?"
            mapa_cabezas[f"GDRO-FT wd={wd}"] = f
            extra += 1
        print(f"  cabezas extra desde el glob: {extra}", flush=True)
        if extra == 0:
            raise SystemExit(f"--heads_glob no encontro ninguna cabeza: {args.heads_glob}")

    thetas = {"ERM e2e": wdir(fc.weight.detach().cpu(), ds)}
    for nom, p in mapa_cabezas.items():
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if "1.weight" in sd:
            # Cabeza con --normalize (SUBG-FT y GDRO+): es Sequential(Normalize,
            # Linear) y sus pesos viven en coordenadas estandarizadas, no en las
            # features crudas donde estan las sondas. El logit es
            #   W @ ((x - mean)/scale) + b = (W/scale) @ x + const
            # asi que la direccion en el espacio de features es W/scale. Sin esto
            # la proyeccion compara dos bases distintas y el numero no significa
            # nada --y el error seria silencioso, porque sale un float plausible.
            W = sd["1.weight"].float() / sd["0.scale"].float().clamp_min(1e-12)
        elif "weight" in sd:
            W = sd["weight"].float()
        else:
            raise KeyError(f"{p}: no reconozco el formato, claves={list(sd.keys())[:6]}")
        thetas[nom] = wdir(W, ds)

    # Sonda espuria por logistica L2 convergida. El recipe de la Figura 1 es un
    # Linear entrenado con Adam 30 epocas: sirve para proyectar sobre UNA
    # direccion, pero su solucion conserva bastante de la inicializacion. Esta
    # es la comparacion que pide el chequeo de validez.
    u_lr, acc_lr, cos_f1_lr = None, float("nan"), float("nan")
    if args.sonda_lr:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=args.sonda_lr_C, max_iter=5000)
        clf.fit(Xv[i_sp].numpy(), av[i_sp].numpy())
        w = torch.from_numpy(clf.coef_[0]).float()
        b0 = float(clf.intercept_[0])
        acc_lr = float((((Xt @ w + b0) > 0).long() == at).float().mean())
        v_lr = s_sp * w
        u_lr = v_lr / v_lr.norm()
        cos_f1_lr = float(torch.dot(u_sp, u_lr))
        print(f"  sonda espuria LR (C={args.sonda_lr_C}): acc test {acc_lr:.4f} "
              f"n_iter={int(clf.n_iter_[0])}  cos(u_fig1,u_lr)={cos_f1_lr:+.4f}", flush=True)

    # Signo empirico por grupo, sobre test.
    signo = {}
    if args.signo_grupos:
        s_i = torch.where(yt == 0, 1.0, -1.0) if n_cls == 3 else torch.where(yt == 1, 1.0, -1.0)
        for nom_u, uu in (("fig1", u_sp), ("lr", u_lr)):
            if uu is None:
                continue
            d_m = s_i * (Xt @ uu)
            g_full = (yt * 2 + at).long()   # (clase, atributo) -> indice de grupo
            for gv in sorted(set(g_full.tolist())):
                m = g_full == gv
                signo[f"dmargen_{nom_u}_group:{gv}"] = float(d_m[m].median())
                signo[f"n_{nom_u}_group:{gv}"] = int(m.sum())
            print(f"  signo por grupo ({nom_u}): "
                  + "  ".join(f"g{gv}={signo[f'dmargen_{nom_u}_group:{gv}']:+.4f}"
                              for gv in sorted(set(g_full.tolist()))), flush=True)

    filas = []
    for nom, th in thetas.items():
        nt = float(th.norm())
        filas.append(dict(
            dataset=ds, level=nivel, c_A=None, seed=semilla, cabeza=nom, D=th.numel(),
            dot_sp=float(v_sp @ th), dot_ns=float(v_ns @ th),
            proj_sp=float(u_sp @ th), proj_ns=float(u_ns @ th),
            cos_sp=float(u_sp @ th) / nt, cos_ns=float(u_ns @ th) / nt,
            norm_theta=nt, norm_v_sp=float(v_sp.norm()), norm_v_ns=float(v_ns.norm()),
            probe_acc_sp=acc_sp, probe_acc_ns=acc_ns, s_sp=s_sp, cov_y_a=cov,
            n_probe_sp=len(i_sp), n_probe_ns=len(i_ns), backbone=str(ck),
            # columnas de los chequeos de validez de la sonda; NaN si no se pidieron
            probe_acc_sp_lr=acc_lr, cos_fig1_lr=cos_f1_lr,
            proj_sp_lr=(float(u_lr @ th) if u_lr is not None else float("nan")),
            cos_sp_lr=(float(u_lr @ th) / nt if u_lr is not None else float("nan")),
            **signo))

    dest = Path(args.out_root) / ds / f"c-{nivel}" / f"seed_{semilla}"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "probes.npz", v_sp=v_sp.numpy(), v_ns=v_ns.numpy(),
             s_sp=s_sp, cov_y_a=cov, probe_acc_sp=acc_sp, probe_acc_ns=acc_ns)
    csv = Path(args.out_csv)
    csv = csv.with_name(f"{csv.stem}__{ds}_c-{nivel}_{semilla}.csv")
    csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(csv, index=False)
    print(f"[ok] {len(filas)} cabezas -> {csv}")
    for f in filas:
        print(f"     {f['cabeza']:<16} proj_sp={f['proj_sp']:+.4f}  proj_ns={f['proj_ns']:+.4f}  "
              f"cos_sp={f['cos_sp']:+.4f}  ||theta||={f['norm_theta']:.4f}")


if __name__ == "__main__":
    main()
