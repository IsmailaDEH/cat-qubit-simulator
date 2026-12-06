"""Structures communes aux solveurs : résultat, tolérances, validation de la grille."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..._types import CArray, FArray
from ...errors import ConfigError
from ..diagnostics import check_density_matrix


@dataclass(frozen=True)
class Tolerances:
    """Seuils des contrôles d'invariants appliqués à chaque instant de sortie.

    Attributes:
        invariant: tolérance sur trace, hermiticité et positivité de ρ.
        tail: population maximale admise sur les 2 derniers niveaux de Fock
            (``None`` désactive le contrôle de troncature a posteriori).
        check: active ou non les contrôles (désactivable pour les benchmarks).
    """

    invariant: float = 1e-8
    tail: float | None = 1e-6
    check: bool = True


@dataclass
class Solution:
    """Résultat d'une intégration temporelle.

    Attributes:
        times: instants de sortie.
        expect: séries temporelles des observables (clé → tableau de len(times)).
        states: matrices densité aux instants de sortie (si demandé), shape (M+1, N, N).
        solver: nom du solveur.
        stats: informations numériques (pas, nombre d'évaluations, écarts max…).
    """

    times: FArray
    expect: dict[str, FArray]
    states: CArray | None
    solver: str
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def final_state(self) -> CArray | None:
        return None if self.states is None else self.states[-1]


def validate_times(times: FArray | list[float]) -> FArray:
    """Vérifie que la grille commence à 0 (ou plus) et est strictement croissante."""
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size < 1:
        raise ConfigError("La grille de temps doit être un tableau 1D non vide.")
    if not np.all(np.isfinite(t)) or t[0] < 0:
        raise ConfigError("Les instants doivent être finis et ≥ 0.")
    if t.size > 1 and np.any(np.diff(t) <= 0):
        raise ConfigError("La grille de temps doit être strictement croissante.")
    return t


def validate_rho0(rho0: CArray, N: int, tol: Tolerances) -> CArray:
    """Convertit un état pur en matrice densité et vérifie sa validité."""
    r = np.asarray(rho0, dtype=complex)
    if r.ndim == 1:
        r = np.outer(r, r.conj())
    if r.shape != (N, N):
        raise ConfigError(f"État initial de forme {r.shape}, attendu ({N}, {N}).")
    if tol.check:
        check_density_matrix(r, tol=max(tol.invariant, 1e-10), tail_tol=tol.tail)
    return r


def guard(rho: CArray, tol: Tolerances, t: float) -> float:
    """Contrôle les invariants à l'instant t ; retourne l'erreur de trace."""
    if not tol.check:
        return 0.0
    try:
        rep = check_density_matrix(rho, tol=tol.invariant, tail_tol=tol.tail)
    except Exception as exc:  # enrichit le message avec l'instant fautif
        raise type(exc)(f"t = {t:.6g} : {exc}") from exc
    return rep.trace_error
