"""Post-traitement : ajustement de taux de décroissance sur les séries temporelles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._types import FArray


@dataclass(frozen=True)
class DecayFit:
    """Ajustement y(t) − y∞ ≈ A e^{−Γ t} sur la fin de la série.

    Attributes:
        rate: Γ ajusté (None si l'ajustement n'est pas significatif).
        rate_stderr: erreur type de Γ issue de la régression.
        n_points: nombre de points utilisés.
        reason: explication si ``rate`` est None.
    """

    rate: float | None
    rate_stderr: float | None
    n_points: int
    reason: str = ""


def fit_decay(
    t: FArray,
    y: FArray,
    y_inf: float = 0.0,
    *,
    tail_fraction: float = 0.5,
    floor: float = 1e-10,
) -> DecayFit:
    """Régression linéaire de ln|y − y∞| sur la dernière fraction ``tail_fraction`` des instants.

    On ignore le transitoire initial (relaxation rapide hors de la variété du chat) et
    les points où |y − y∞| < ``floor`` (bruit d'arrondi). Il faut au moins 4 points
    de même signe et une décroissance d'au moins 1 % pour conclure.
    """
    t = np.asarray(t, dtype=float)
    d = np.asarray(y, dtype=float) - y_inf
    start = int(np.floor((1 - tail_fraction) * t.size))
    tt, dd = t[start:], d[start:]
    ok = np.abs(dd) > floor
    tt, dd = tt[ok], dd[ok]
    if tt.size < 4:
        return DecayFit(None, None, int(tt.size), "moins de 4 points exploitables")
    if not (np.all(dd > 0) or np.all(dd < 0)):
        return DecayFit(None, None, int(tt.size), "signe non constant (oscillations ou bruit)")
    logd = np.log(np.abs(dd))
    if logd[0] - logd[-1] < np.log(1.01):
        return DecayFit(None, None, int(tt.size), "décroissance < 1 % sur la fenêtre")
    coef, cov = np.polyfit(tt, logd, 1, cov=True)
    return DecayFit(float(-coef[0]), float(np.sqrt(cov[0, 0])), int(tt.size))
