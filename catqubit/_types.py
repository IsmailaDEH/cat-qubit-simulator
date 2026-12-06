"""Alias de types partagés par le moteur."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

CArray: TypeAlias = NDArray[np.complex128]
"""Tableau complexe (vecteur d'état, matrice densité, opérateur)."""
FArray: TypeAlias = NDArray[np.float64]
"""Tableau réel (grilles, observables, taux)."""
