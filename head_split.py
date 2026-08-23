"""Que datos entrenan la cabeza: submuestreo balanceado sobre train o sobre val.

Los metodos de ultima capa se distinguen por el conjunto con que reajustan la
cabeza, no por el objetivo. Hasta ahora esa eleccion se hacia con CSV cocinados a
mano (`metadata_dfr.csv`, `dfr/metadata_val_as_train.csv`), uno por dataset, que
no estan todos en disco y no dicen en su nombre lo que hacen. Esto lo reemplaza
por dos flags que operan sobre las features ya extraidas.

`--head_split train`
    SUBG sobre entrenamiento. Se submuestrean los grupos del split de train al
    tamano del grupo menor, y la seleccion de modelo sigue usando el split de
    validacion completo, como en cualquier otra corrida.

`--head_split val`
    La fase 1 de DFR (Kirichenko et al.). La validacion se parte por la mitad al
    azar: una mitad, balanceada por grupo, entrena la cabeza; la otra mitad queda
    intacta y es la que elige el modelo. Las dos mitades son disjuntas, asi que no
    hay fuga entre entrenar y seleccionar.

    Aviso, porque importa para el paper: DFR reporta una segunda fase que esto no
    reproduce. Con los hiperparametros ya fijados, reajustan sobre la validacion
    *entera* 20 veces con submuestreos balanceados distintos y promedian los pesos
    (`dfr_on_validation_eval`, num_retrains=20). Esa fase entrena con el doble de
    ejemplos, asi que estos numeros quedan por debajo de los suyos por
    construccion.

El tamano del grupo menor es lo que fija el presupuesto, y no es el mismo en los
dos splits: en Waterbirds-95 el train da 4 x 55 = 220 y media validacion 4 x 65 =
260, pero en MultiNLI son 9126 contra 1818 y en MNIST-CIFAR 936 contra 56. Por eso
existe `--balance_cap`: sin el, comparar train contra val mide sobre todo cuantos
ejemplos deja cada uno.
"""
import torch


def balanced_subsample(g, n_groups, generator, cap=0):
    """Indices de un submuestreo con el mismo numero de ejemplos por grupo.

    El tamano por defecto es el del grupo mas pequeno, que es la definicion de
    SUBG y la que usa DFR (`min_g` en su codigo). Devuelve los indices ordenados
    para que la seleccion no dependa del orden en que se concatenan los grupos.

    `cap` baja ese tamano a un valor fijo. Sirve para comparar splits a
    presupuesto igual: el submuestreo balanceado deja cantidades muy distintas
    segun el split --en MultiNLI 1521 por grupo desde train y 303 desde media
    validacion-- asi que sin tope la comparacion train/val mide sobre todo el
    tamano de la muestra y no de donde salio.
    """
    per_group = [torch.where(g == k)[0] for k in range(n_groups)]
    empty = [k for k, idx in enumerate(per_group) if len(idx) == 0]
    if empty:
        raise ValueError(f"grupos vacios en el split: {empty}")
    smallest = min(len(idx) for idx in per_group)
    if cap > 0:
        if cap > smallest:
            raise ValueError(
                f"--balance_cap {cap} supera el grupo menor del split ({smallest}); "
                f"no hay tantos ejemplos que tomar.")
        smallest = cap
    keep = [idx[torch.randperm(len(idx), generator=generator)[:smallest]]
            for idx in per_group]
    return torch.sort(torch.cat(keep)).values, smallest


def _take(tensors, idx):
    return tuple(t[idx] for t in tensors)


def apply_head_split(splits, args, n_groups, logger):
    """Reescribe que tensores entrenan la cabeza y cuales la seleccionan.

    `splits` es {nombre: (features, y, g)} con las tres particiones originales.
    Devuelve un dict con la misma forma. `test` nunca se toca.
    """
    if args.head_split not in ("train", "val"):
        raise ValueError(f"--head_split desconocido: {args.head_split}")

    # Semilla propia para que la particion no cambie si cambia el orden en que el
    # resto del programa consume el generador global.
    gen = torch.Generator().manual_seed(args.seed)
    out = dict(splits)

    if args.head_split == "val":
        features, y, g = splits["val"]
        order = torch.randperm(len(y), generator=gen)
        half = len(y) // 2
        select_idx, train_idx = order[:half], order[half:]

        head_tensors = _take((features, y, g), train_idx)
        if args.balance_groups:
            keep, smallest = balanced_subsample(
                head_tensors[2], n_groups, gen, args.balance_cap)
            head_tensors = _take(head_tensors, keep)
            logger.write(f"Head trains on val: {len(train_idx)} examples "
                         f"subsampled to {len(keep)} ({smallest} per group)\n")
        else:
            logger.write(f"Head trains on val: {len(train_idx)} examples, "
                         f"unbalanced\n")

        out["train"] = head_tensors
        out["val"] = _take((features, y, g), select_idx)
        logger.write(f"Model selection on the held-out half of val: "
                     f"{len(select_idx)} examples\n")

    elif args.balance_groups:
        features, y, g = splits["train"]
        keep, smallest = balanced_subsample(g, n_groups, gen, args.balance_cap)
        out["train"] = _take((features, y, g), keep)
        logger.write(f"Head trains on train: {len(y)} examples subsampled to "
                     f"{len(keep)} ({smallest} per group)\n")
        logger.write("Model selection on the full val split\n")

    for name in ("train", "val"):
        counts = torch.bincount(out[name][2], minlength=n_groups).tolist()
        logger.write(f"  {name}: n={len(out[name][1])} per group {counts}\n")

    return out
