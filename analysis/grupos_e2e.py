"""Accuracy de test por grupo de ERM, RW y GDRO end-to-end, los 21 configs.

Solo lectura de logs y CSV: no entrena ni evalua nada. Para cada corrida toma la
epoca val_worst (la del mejor peor-grupo en validacion), que es la convencion de
la Table 1, y lee de test.csv la accuracy de cada grupo en esa epoca.

Grupos: g = y * n_a + a, con los nombres que imprime el encabezado de log.txt
("<target> = y, <confounder> = a: n = N") para train, val y test. Esa es la
fuente de n_train y n_test, y es uniforme en los cinco datasets.

ALINEADO vs CONTRARIO. Para cada clase y, el grupo alineado es aquel cuyo valor
del atributo esta sobre-representado dentro de la clase respecto de la marginal:
P(a | y) > P(a). En el caso binario eso es identico al signo de cov(y,a) --
cov > 0 <=> P(a=1|y=1) > P(a=1) -- y se generaliza sin cambios a las 3 clases de
MultiNLI. A c_A=0 la correlacion de train es ~0 y el signo no esta definido; ahi
se marca con el split de TEST y la columna `signo_de` lo dice.

PROCEDENCIA. No todas las corridas estan en el repo vivo. RW y GDRO e2e de
Waterbirds existen con el backbone clean solo en c-95; en 50/625/75/875 la unica
corrida e2e de esos dos metodos esta en la copia congelada. Verifique que esas
congeladas leen los MISMOS splits que el CSV actual (val y test coinciden exacto),
asi que son comparables, pero son otra corrida de entrenamiento. La columna
`procedencia` lo deja explicito fila por fila.

Salidas: results/grupos_e2e.csv y results/grupos_e2e.md
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

L = Path(".")
A = Path("/mnt/wapol/archive/asoto/araymond/svdrop")
SEEDS = (111, 222, 333)
NIV_CUB = {"50": 0.0, "625": 0.25, "75": 0.5, "875": 0.75, "95": 0.9}


def rutas(ds, c, met):
    """(ruta, procedencia) en orden de preferencia: vivo/clean antes que congelado."""
    o = []
    if ds == "Waterbirds":
        n = [k for k, v in NIV_CUB.items() if v == c][0]
        wd = "1e-4" if n == "95" else "1e-04"
        if met == "ERM":
            o.append((L/f"results/CUB/e2e.erm__c-{n}__bal-none__frac-1.0__wd-{wd}__lr-1e-3__ep-301", "vivo/clean"))
        elif met == "RW":
            o.append((L/f"results/CUB/e2e.rw__c-{n}__bal-rw__frac-1.0__wd-1e-4__lr-1e-3__ep-301", "vivo/clean"))
            o.append((A/f"results/CUB/rw_erm_{n}", "congelado"))
        else:
            o.append((L/f"results/CUB/e2e.gdro__c-{n}__bal-rw__frac-1.0__wd-1.0__lr-1e-05__ep-301", "vivo/clean"))
            o.append((A/f"results/CUB/gdro_{n}", "congelado"))
    elif ds == "CelebA":
        m = {"ERM": ("erm", "none", "1e-4", "1e-4"), "RW": ("rw", "rw", "0.1", "1e-05"),
             "GDRO": ("gdro", "rw", "0.1", "1e-05")}[met]
        o.append((L/f"results/CelebA/e2e.{m[0]}__c-{c}__bal-{m[1]}__frac-1.0__wd-{m[2]}__lr-{m[3]}__ep-51", "vivo"))
    elif ds == "CivilComments":
        m = {"ERM": ("erm", "none"), "RW": ("rw", "rw"), "GDRO": ("gdro", "rw")}[met]
        o.append((L/f"results/civilcomments/e2e.{m[0]}__c-{c}__bal-{m[1]}__frac-1.0__wd-0.01__lr-1e-05__ep-5", "vivo"))
    elif ds == "MNIST-CIFAR":
        sub = {"ERM": f"erm_{c}", "RW": f"rw_erm_{c}", "GDRO": f"gdro_{c}"}[met]
        o.append((A/f"results/MNISTCIFAR/{sub}", "congelado"))
    elif ds == "MultiNLI":
        sub = {"ERM": "erm_0.9", "RW": "rw_erm_0.9", "GDRO": "gdro_0.9"}[met]
        o.append((A/f"results/MultiNLI/{sub}", "congelado"))
    return o


SEC = {"Training Data": "train", "Validation Data": "val", "Test Data": "test"}


def conteos(log):
    """{split: {(y,a): n}} y los nombres (target, confounder) del encabezado."""
    out, cur, nom = {}, None, None
    for ln in log.read_text().splitlines():
        s = ln.strip()
        for k, v in SEC.items():
            if s.startswith(k):
                cur = v
                out[cur] = {}
        m = re.match(r"^(\S+) = (\d+), (\S+) = (\d+): n = (\d+)$", s)
        if m and cur:
            nom = (m.group(1), m.group(3))
            out[cur][(int(m.group(2)), int(m.group(4)))] = int(m.group(5))
        if cur == "test" and out.get("test") and not m and s.startswith("Epoch"):
            break
    return out, nom


def una(d):
    """(epoca val_worst, {g: acc_test}, acc_media_test) de una semilla."""
    v = pd.read_csv(d/"val.csv").groupby("epoch").last()
    t = pd.read_csv(d/"test.csv").groupby("epoch").last()
    gv = sorted([c for c in v.columns if c.startswith("avg_acc_group:")],
                key=lambda c: int(c.split(":")[1]))
    gt = sorted([c for c in t.columns if c.startswith("avg_acc_group:")],
                key=lambda c: int(c.split(":")[1]))
    ew = v[gv].min(axis=1).idxmax()
    return ew, {i: float(t[c].loc[ew]) for i, c in enumerate(gt)}, float(t["avg_acc"].loc[ew])


def main():
    CFG = ([("Waterbirds", c) for c in NIV_CUB.values()]
           + [("CelebA", c) for c in (0.0, 0.25, 0.5, 0.75, 0.9)]
           + [("CivilComments", c) for c in (0.0, 0.25, 0.5, 0.75, 0.9)]
           + [("MNIST-CIFAR", c) for c in (0.0, 0.25, 0.5, 0.75, 0.9)]
           + [("MultiNLI", "std")])
    filas, faltan = [], []
    for ds, c in CFG:
        for met in ("ERM", "RW", "GDRO"):
            d0 = proc = None
            for cand, p in rutas(ds, c, met):
                if (cand/"model_outputs_111"/"test.csv").exists():
                    d0, proc = cand, p
                    break
            if d0 is None:
                faltan.append((ds, c, met))
                continue
            cnt, nom = conteos(d0/"model_outputs_111"/"log.txt")
            gs = sorted(cnt["train"])
            na = len({a for _, a in gs})
            accs, eps, medias = {g: [] for g in range(len(gs))}, [], []
            for s in SEEDS:
                m = d0/f"model_outputs_{s}"
                if not (m/"test.csv").exists():
                    continue
                ew, ac, mi = una(m)
                eps.append(int(ew)); medias.append(mi)
                for i in ac:
                    accs[i].append(ac[i])
            if not eps:
                faltan.append((ds, c, met)); continue

            # alineado: P(a|y) > P(a) en train (en test si c_A == 0)
            ref = "test" if c == 0.0 else "train"
            tot = sum(cnt[ref].values())
            pa = {a: sum(n for (y_, a_), n in cnt[ref].items() if a_ == a)/tot
                  for a in {a for _, a in gs}}
            orden = {g: i for i, g in enumerate(gs)}
            prom = {i: float(np.mean(accs[i])) for i in range(len(gs))}
            peor = min(prom, key=prom.get)
            for (y, a) in gs:
                i = orden[(y, a)]
                ny = sum(n for (y_, _), n in cnt[ref].items() if y_ == y)
                pay = cnt[ref][(y, a)]/ny
                filas.append(dict(
                    dataset=ds, c_A=c, metodo=met, grupo=i, y=y, a=a,
                    nombre_y=nom[0], nombre_a=nom[1],
                    n_train=cnt["train"][(y, a)], n_test=cnt["test"][(y, a)],
                    acc_mean=round(100*prom[i], 2),
                    acc_std=round(100*float(np.std(accs[i], ddof=1)), 2) if len(accs[i]) > 1 else 0.0,
                    rel="alineado" if pay > pa[a] else "contrario",
                    signo_de=ref, peor_grupo=(i == peor),
                    acc_media_test=round(100*float(np.mean(medias)), 2),
                    acc_clase=round(100*sum(cnt["test"][(y, a2)]*prom[orden[(y, a2)]]
                                            for (y2, a2) in gs if y2 == y)
                                    / sum(n for (y2, _), n in cnt["test"].items() if y2 == y), 2),
                    epocas_valworst="/".join(map(str, eps)),
                    procedencia=proc, n_seeds=len(eps), dir=str(d0)))
    df = pd.DataFrame(filas)
    out = L/"results/grupos_e2e.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} filas -> {out}")
    if faltan:
        print("SIN CORRIDA:", faltan)

    M = ["# Accuracy de test por grupo, e2e, selección val_worst", "",
         "Media ± std sobre 3 semillas. Grupo g = (y, a) con los nombres del",
         "encabezado de log.txt. `*` marca el peor grupo; `+` el alineado",
         "(P(a|y) > P(a)); sin marca, el contrario.", ""]
    for ds in df.dataset.unique():
        sub = df[df.dataset == ds]
        gs = sorted(sub.grupo.unique())
        et = {}
        for g in gs:
            r = sub[sub.grupo == g].iloc[0]
            et[g] = f"g{g} (y={r.y},a={r.a})"
        ny_ = sorted(sub.nombre_y.unique())
        nom_y = ny_[0] if len(ny_) == 1 else f"{ny_[0].rstrip('0123456789')}<nivel>"
        avisos = []
        sin = sub[(sub.rel == "contrario") & (sub.signo_de == "test")]
        for cc in sub.c_A.unique():
            g_ = sub[(sub.c_A == cc) & (sub.metodo == "ERM")]
            if not g_.empty and (g_.rel == "contrario").all():
                avisos.append(f"A c_A={cc} NINGUN grupo queda alineado: el split de "
                              "test esta exactamente balanceado, asi que el signo no "
                              "esta definido ni ahi. No es un dato faltante.")
        M += [f"## {ds}", "",
              f"Atributos: y = `{nom_y}`, a = `{sub.iloc[0].nombre_a}`. "
              f"Procedencia: {', '.join(sorted(sub.procedencia.unique()))}.", ""]
        M += ([f"OJO: {x}" for x in avisos] + [""] if avisos else []) + [
              "| c_A | método | " + " | ".join(et[g] for g in gs) + " | media | n_test |",
              "|---|---|" + "---|"*(len(gs)+2)]
        for c in sub.c_A.unique():
            for met in ("ERM", "RW", "GDRO"):
                r = sub[(sub.c_A == c) & (sub.metodo == met)]
                if r.empty:
                    continue
                cel = []
                for g in gs:
                    x = r[r.grupo == g].iloc[0]
                    cel.append(f"{'*' if x.peor_grupo else ''}{x.acc_mean:.1f} ± {x.acc_std:.1f}"
                               f"{'+' if x.rel=='alineado' else ''}")
                nt = "/".join(str(r[r.grupo == g].iloc[0].n_test) for g in gs)
                M.append(f"| {c} | {met} | " + " | ".join(cel) +
                         f" | {r.iloc[0].acc_media_test:.1f} | {nt} |")
        ntr = sub[sub.metodo == "ERM"].groupby("c_A").apply(
            lambda x: "/".join(str(x[x.grupo == g].iloc[0].n_train) for g in gs), include_groups=False)
        M += ["", "n_train por grupo: " + "; ".join(f"c_A={i}: {v}" for i, v in ntr.items()), ""]
    # Extra, no pedido pero es la lectura que separa atajo de desbalance:
    # dentro de cada clase, cuanto le saca el grupo alineado al contrario.
    M += ["## Extra: brecha alineado - contrario DENTRO de cada clase", "",
          "Promedio sobre las clases de acc(alineado) - acc(contrario), en puntos.",
          "Aisla el atajo del desbalance entre clases: compara dos grupos de la",
          "MISMA clase, que solo difieren en el atributo. Si crece con c_A es atajo.", "",
          "| dataset | c_A | ERM | RW | GDRO |", "|---|---|---|---|---|"]
    for ds in df.dataset.unique():
        sub = df[df.dataset == ds]
        for c in sub.c_A.unique():
            cel = []
            for met in ("ERM", "RW", "GDRO"):
                r = sub[(sub.c_A == c) & (sub.metodo == met)]
                if r.empty or (r.rel == "contrario").all():
                    cel.append("n/d"); continue
                gaps = []
                for y in sorted(r.y.unique()):
                    ry = r[r.y == y]
                    al = ry[ry.rel == "alineado"]["acc_mean"]
                    co = ry[ry.rel == "contrario"]["acc_mean"]
                    if len(al) and len(co):
                        gaps.append(al.mean() - co.mean())
                cel.append(f"{np.mean(gaps):+.1f}" if gaps else "n/d")
            M.append(f"| {ds} | {c} | " + " | ".join(cel) + " |")
    M += [""]

    md = L/"results/grupos_e2e.md"
    md.write_text("\n".join(M))
    print(f"-> {md}")


if __name__ == "__main__":
    main()
