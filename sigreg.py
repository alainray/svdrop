"""SIGReg: empuja las features hacia una gaussiana isotropica.

De LeJEPA (Balestriero y LeCun, arXiv 2511.08544). La idea es no medir nada en
alta dimension: se proyectan las features sobre M direcciones unitarias al azar,
a cada proyeccion 1-D se le aplica el estadistico de normalidad de Epps-Pulley
contra N(0,1), y la perdida es el promedio. Las direcciones se re-muestrean en
cada paso, asi que la isotropia se impone en esperanza.

Aqui se usa como tarea auxiliar sobre el ERM, no sobre un JEPA. Motivo: el
analisis de direcciones (analysis/direction_selectivity.py) mostro que en las
features del ERM de Waterbirds una sola componente principal se lleva el 27.65%
de la varianza y el 90%/98% de lo que leen las sondas espuria y de clase. Un
regularizador de isotropia es lo contrario de eso. Y no usa etiquetas de ningun
tipo, asi que no toca el nicho del metodo.

AVISO al interpretar los resultados: la isotropia NO implica haber separado la
clase del atributo espurio. El R^2 de una sonda por minimos cuadrados es
invariante bajo cualquier transformacion lineal invertible, asi que un blanqueo
puro dejaria las dos sondas exactamente igual de acopladas y solo cambiaria el
espectro. La metrica de exito tiene que ser corr(s_hat, c_hat) --la correlacion
entre lo que predicen ambas sondas, hoy 0.935-- que si es invariante al blanqueo.
El espectro de varianza por si solo no dice nada.
"""
import math

import torch


def _gauss_legendre(num_points, domain, dtype, device):
    """Nodos y pesos de Gauss-Legendre en [-domain, domain].

    LeJEPA integra con 17 puntos sobre [-5, 5]. numpy.polynomial da los nodos en
    [-1, 1]; se reescalan al dominio y los pesos se multiplican por el jacobiano.
    """
    import numpy as np

    nodes, weights = np.polynomial.legendre.leggauss(num_points)
    nodes = torch.as_tensor(nodes * domain, dtype=dtype, device=device)
    weights = torch.as_tensor(weights * domain, dtype=dtype, device=device)
    return nodes, weights


def epps_pulley(z, num_points=17, domain=5.0):
    """Estadistico de Epps-Pulley de cada columna de `z` contra N(0,1).

        EP = N * integral |phi_hat(t) - exp(-t^2/2)|^2 w(t) dt

    con w(t) = exp(-t^2/2) el peso gaussiano habitual. `z` es (N, M): N ejemplos
    del batch, M proyecciones. Devuelve un vector de M estadisticos.
    """
    n, _ = z.shape
    t, quad_w = _gauss_legendre(num_points, domain, z.dtype, z.device)

    # phi_hat(t) = (1/N) sum_n exp(i t z_n), separada en parte real e imaginaria.
    tz = z.unsqueeze(-1) * t                      # (N, M, T)
    re = tz.cos().mean(0)                         # (M, T)
    im = tz.sin().mean(0)

    target = torch.exp(-0.5 * t.pow(2))           # phi de N(0,1), real
    diff_sq = (re - target).pow(2) + im.pow(2)

    weight = quad_w * torch.exp(-0.5 * t.pow(2))
    return n * (diff_sq * weight).sum(-1)


def sigreg(features, num_slices=1024, num_points=17, domain=5.0, generator=None):
    """Perdida SIGReg de un batch de features (N, D).

    Se centra por la media del batch y se divide por UN escalar: la raiz de la
    varianza media por dimension. Como las direcciones son unitarias, eso deja la
    varianza *promedio* de las proyecciones en 1 y hace que el estadistico no
    dependa de la escala de las features -- pero, a diferencia de estandarizar
    cada dimension por separado, conserva las diferencias de varianza entre
    direcciones, que es justo lo que queremos que el test vea y penalice.

    Todo es diferenciable a proposito, incluida la normalizacion: es una tarea
    auxiliar y el gradiente que introduce es su razon de ser.
    """
    if features.dim() != 2:
        raise ValueError(f"SIGReg espera features (N, D), recibio {tuple(features.shape)}")
    n, d = features.shape
    if n < 2:
        raise ValueError("SIGReg necesita al menos 2 ejemplos en el batch")

    centered = features - features.mean(0, keepdim=True)
    scale = centered.pow(2).mean().clamp_min(1e-12).sqrt()
    centered = centered / scale

    directions = torch.randn(d, num_slices, dtype=features.dtype,
                             device=features.device, generator=generator)
    directions = directions / directions.norm(dim=0, keepdim=True)

    projections = centered @ directions           # (N, M)
    return epps_pulley(projections, num_points, domain).mean()


class FeatureTap:
    """Captura la entrada de la cabeza, que son las features que SIGReg regula.

    Se engancha con un forward hook en vez de partir el modelo, para que el resto
    del bucle de entrenamiento no cambie y las corridas con lambda=0 sean
    identicas a un ERM normal.
    """

    def __init__(self, model):
        head = getattr(model, "fc", None) or getattr(model, "classifier", None)
        if head is None:
            raise ValueError("SIGReg no sabe cual es la cabeza de este modelo.")
        self.features = None
        self._handle = head.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self.features = inputs[0]

    def pop(self):
        feats, self.features = self.features, None
        if feats is None:
            raise RuntimeError("SIGReg no capturo features; ¿corrio el forward?")
        return feats

    def close(self):
        self._handle.remove()
