"""Cuanta clase y cuanto atributo espurio lleva cada direccion principal.

`--drop_spurious_dirs` ordena las direcciones por su cuota de la varianza de la
prediccion de una sonda espuria y quita las K mayores. El barrido K=1..4 sobre
Waterbirds-95 hundio la WGA de 69.99 a ~47, y el train WGA se atasco en ~50: la
cabeza ya no puede ni ajustar el conjunto de entrenamiento. Eso admite dos
explicaciones distintas y este script las separa.

  (a) El criterio es tosco. Las direcciones elegidas son espurias pero ademas
      cargan mucha clase, y existen otras que son espurias sin serlo. Entonces
      un criterio selectivo rescata el metodo.

  (b) En este backbone la clase y el atributo espurio viven en las mismas
      direcciones. Entonces no hay nada que rescatar, y esa es la razon de fondo
      por la que GDRO-FT falla en Waterbirds y no en los otros cuatro datasets.

Se ajustan DOS sondas sobre las mismas coordenadas principales, con la misma
receta que usa feature_cache.py: una para el atributo espurio y otra para la
clase. Como las coordenadas de PCA no estan correlacionadas, la varianza de cada
prediccion se descompone sin terminos cruzados y cada direccion tiene una cuota
exacta de cada senal. La razon entre ambas cuotas es la selectividad.

No entrena nada ni escribe checkpoints: extrae las features una vez y hace
algebra lineal.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.data import prepare_data  # noqa: E402
from feature_cache import _extract, _split_head  # noqa: E402
from run_expt import build_parser  # noqa: E402
from utils import get_model, set_seed  # noqa: E402


def probe(Z, target):
    """Sonda ridge sobre las coordenadas principales, como en feature_cache.py.

    Devuelve (w, cuota por direccion, R^2). La cuota es w_i^2 sigma_i^2
    normalizada: la fraccion exacta de Var(prediccion) que aporta la direccion i.
    """
    ZtZ = Z.T @ Z
    ridge = 1e-6 * torch.diag(ZtZ).mean() * torch.eye(Z.shape[1], dtype=Z.dtype)
    w = torch.linalg.solve(ZtZ + ridge, Z.T @ target)
    share = (w * Z.std(0)).pow(2)
    pred = Z @ w
    r2 = 1.0 - (target - pred).var() / target.var()
    return w, share / share.sum(), r2.item()


def main():
    parser = build_parser()
    parser.add_argument("--top", type=int, default=8,
                        help="cuantas direcciones listar en cada ranking")
    args = parser.parse_args()

    set_seed(args.seed)
    train_data, _, _ = prepare_data(args, train=True)

    model = get_model(
        model=args.model,
        pretrained=not args.train_from_scratch,
        resume=False,
        n_classes=train_data.n_classes,
        dataset=args.dataset,
        log_dir=args.log_dir,
        finetune=args.finetune,
        unfreeze=args.unfreeze,
        normalize=args.normalize,
        from_file=args.pretrained_path,
        restart_layers=args.restart_layers,
        reinit_head=False,
    )
    device = torch.device("cuda")
    model = model.to(device).eval()

    _, forward = _split_head(model)
    features, y, g = _extract(forward, train_data, args.batch_size,
                              args.num_workers, device)

    n_classes = train_data.n_classes
    n_conf = train_data.n_groups // n_classes
    if n_conf != 2 or n_classes != 2:
        raise ValueError("El script asume atributo espurio y clase binarios, "
                         f"tiene n_conf={n_conf}, n_classes={n_classes}.")

    s = (g % n_conf).double() * 2.0 - 1.0
    c = y.double() * 2.0 - 1.0

    X = (features - features.mean(0, keepdim=True)).double()
    q = min(args.pca_dirs, X.shape[1], X.shape[0])
    _, _, V = torch.pca_lowrank(X, q=q, center=False)
    Z = X @ V

    var = Z.var(0)
    var_share = var / var.sum()

    _, spur, spur_r2 = probe(Z, s)
    _, cls, cls_r2 = probe(Z, c)

    print(f"\nfeatures: {tuple(features.shape)}   direcciones de PCA: {q}   "
          f"({100 * var.sum() / X.var(0).sum():.1f}% de la varianza total)")
    print(f"R^2 de la sonda espuria: {spur_r2:.4f}   "
          f"R^2 de la sonda de clase: {cls_r2:.4f}\n")

    # Selectividad: cuanta senal espuria por unidad de senal de clase. El epsilon
    # evita dividir por cero en direcciones que no aportan nada a la clase.
    eps = 1e-12
    sel = spur / (cls + eps)

    def table(title, order):
        print(title)
        print(f"  {'dir':>4} {'var %':>8} {'espuria %':>10} {'clase %':>9} "
              f"{'selectiv.':>10}")
        for i in order[:args.top].tolist():
            print(f"  {i:>4} {100 * var_share[i]:>8.2f} {100 * spur[i]:>10.2f} "
                  f"{100 * cls[i]:>9.2f} {sel[i]:>10.2f}")
        print()

    table("Top por cuota espuria (el criterio actual):",
          torch.argsort(spur, descending=True))
    table("Top por cuota de clase:", torch.argsort(cls, descending=True))
    table("Top por selectividad (espuria / clase):",
          torch.argsort(sel, descending=True))

    print("Que se lleva por delante el criterio actual, acumulado:")
    print(f"  {'K':>3} {'var %':>8} {'espuria %':>10} {'clase %':>9}")
    order = torch.argsort(spur, descending=True)
    for k in range(1, min(11, q) + 1):
        top = order[:k]
        print(f"  {k:>3} {100 * var_share[top].sum():>8.2f} "
              f"{100 * spur[top].sum():>10.2f} {100 * cls[top].sum():>9.2f}")

    print("\nLo mismo ordenando por selectividad:")
    print(f"  {'K':>3} {'var %':>8} {'espuria %':>10} {'clase %':>9}")
    order = torch.argsort(sel, descending=True)
    for k in range(1, min(11, q) + 1):
        top = order[:k]
        print(f"  {k:>3} {100 * var_share[top].sum():>8.2f} "
              f"{100 * spur[top].sum():>10.2f} {100 * cls[top].sum():>9.2f}")

    # La opcion 2: quitar solo la direccion que la sonda lee, en vez de los ejes
    # donde esa direccion se apoya. Su costo en varianza es el techo que cualquier
    # poda por ejes tiene que superar para valer la pena.
    w_s, _, _ = probe(Z, s)
    w_c, _, _ = probe(Z, c)
    u_s = w_s / w_s.norm()
    u_c = w_c / w_c.norm()
    print(f"\nDireccion de la sonda espuria (opcion 2): quitarla cuesta "
          f"{100 * (u_s.pow(2) * var).sum() / var.sum():.2f}% de la varianza "
          f"y anula el 100% de la prediccion espuria.")

    # Lo que decide si la opcion 2 vale la pena: cuanta clase sobrevive a esa
    # poda. Si las dos sondas leen practicamente la misma direccion, no sobrevive
    # nada y la linea entera se cierra; si difieren, hay margen.
    cos = (u_s * u_c).sum() / (u_s.norm() * u_c.norm())
    pred_s, pred_c = Z @ w_s, Z @ w_c
    corr = ((pred_s - pred_s.mean()) * (pred_c - pred_c.mean())).mean() / (
        pred_s.std() * pred_c.std())
    print(f"  coseno entre las dos direcciones de sonda: {cos:.4f}")
    print(f"  correlacion entre sus predicciones:        {corr:.4f}")

    def refit_after_removing(directions, label):
        """R^2 de ambas sondas tras anular las direcciones dadas (en la base de PCA)."""
        keep = Z.clone()
        for d in directions:
            d = d / d.norm()
            keep = keep - torch.outer(keep @ d, d)
        _, _, r2s = probe(keep, s)
        _, _, r2c = probe(keep, c)
        cost = 100 * (1 - keep.var(0).sum() / var.sum())
        print(f"  {label:<38} varianza -{cost:5.2f}%   "
              f"R^2 espuria {r2s:6.3f}   R^2 clase {r2c:6.3f}")

    # La direccion de covarianza, que es la poda correcta si lo que se quiere es
    # que NINGUNA sonda lineal lea el atributo espurio. Quitar el vector de pesos
    # w solo mata a esa sonda concreta: como las columnas de Z son ortogonales
    # pero no ortonormales, w = Sigma^-1 c no apunta donde hay que cortar, y una
    # sonda reajustada recupera la senal. Quitar c = Cov(z, s) deja Cov(z', s) = 0
    # exactamente, y entonces todas las sondas lineales caen a la vez.
    cov_s = (Z * (s - s.mean()).unsqueeze(1)).mean(0)
    cov_c = (Z * (c - c.mean()).unsqueeze(1)).mean(0)

    print("\nQue sobrevive a cada poda (sondas reajustadas sobre lo que queda):")
    e0 = torch.zeros(q, dtype=Z.dtype); e0[0] = 1.0
    refit_after_removing([e0], "eje PC0 (lo que se corrio)")
    refit_after_removing([u_s], "direccion de pesos de la sonda")
    refit_after_removing([cov_s], "direccion de covarianza espuria")
    refit_after_removing([cov_c], "direccion de covarianza de clase")
    refit_after_removing([cov_s, cov_c], "ambas covarianzas")


if __name__ == "__main__":
    main()
