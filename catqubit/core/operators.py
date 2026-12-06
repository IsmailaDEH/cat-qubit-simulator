"""Opérateurs de l'oscillateur harmonique dans l'espace de Fock tronqué.

L'espace est engendré par |0⟩, …, |N−1⟩. Les éléments de matrice sont exacts
(pas d'exponentielle tronquée) ; seule la relation [a, a†] = 1 est violée sur
le dernier niveau, effet de bord contrôlé par :func:`truncation_error`.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from .._types import CArray
from ..errors import ConfigError


def _check_dim(N: int) -> None:
    if not isinstance(N, (int, np.integer)) or N < 2:
        raise ConfigError(f"La dimension de Fock N doit être un entier ≥ 2 (reçu {N!r}).")


def destroy(N: int) -> CArray:
    """Opérateur d'annihilation tronqué a (N × N), a|n⟩ = √n |n−1⟩."""
    _check_dim(N)
    return np.diag(np.sqrt(np.arange(1, N, dtype=float)), k=1).astype(complex)


def create(N: int) -> CArray:
    """Opérateur de création a† = (a)†."""
    return destroy(N).conj().T.copy()


def number(N: int) -> CArray:
    """Opérateur nombre a†a = diag(0, 1, …, N−1)."""
    _check_dim(N)
    return np.diag(np.arange(N, dtype=float)).astype(complex)


def identity(N: int) -> CArray:
    """Identité N × N complexe."""
    _check_dim(N)
    return np.eye(N, dtype=complex)


def parity(N: int) -> CArray:
    """Opérateur de parité exp(iπ a†a) = diag((−1)^n), calculé exactement."""
    _check_dim(N)
    return np.diag((-1.0) ** np.arange(N)).astype(complex)


def truncation_error(N: int, alpha: complex) -> float:
    """Poids d'un état cohérent |α⟩ hors de la troncature : Σ_{n≥N} |c_n|²."""
    n = np.arange(N)
    log_p = -(abs(alpha) ** 2) + 2 * n * np.log(abs(alpha) + 1e-300) - gammaln(n + 1)
    return float(max(0.0, 1.0 - np.exp(log_p).sum()))


def suggested_dimension(alpha: complex, tol: float = 1e-10) -> int:
    """Plus petite troncature N ≥ 5 telle que le poids perdu par |α⟩ soit < tol."""
    if not 0 < tol < 1:
        raise ConfigError(f"La tolérance de troncature doit être dans ]0, 1[ (reçu {tol}).")
    N = 5
    while truncation_error(N, alpha) > tol:
        N += 1
    return N
