"""Superopérateur de Lindblad et spectre par secteur de parité.

Vectorisation par colonnes : vec(A ρ B) = (Bᵀ ⊗ A) vec(ρ), indice de ρ_mn = m + N n.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray

from .._types import CArray
from ..errors import ConfigError
from .models import SystemSpec
from .operators import suggested_dimension


def liouvillian(H: CArray, c_ops: list[CArray]) -> CArray:
    """Superopérateur de Lindblad dense (N² × N²).

    ℒρ = −i[H, ρ] + Σ_k (L_k ρ L_k† − ½{L_k† L_k, ρ}).
    """
    N = H.shape[0]
    Id = np.eye(N)
    L = -1j * (np.kron(Id, H) - np.kron(H.T, Id))
    for c in c_ops:
        cdc = c.conj().T @ c
        L += np.kron(c.conj(), c) - 0.5 * np.kron(Id, cdc) - 0.5 * np.kron(cdc.T, Id)
    out: CArray = np.asarray(L, dtype=complex)
    return out


def parity_sector(N: int, odd: bool) -> NDArray[np.intp]:
    """Indices de vec(ρ) des éléments ρ_mn avec m + n pair (ou impair).

    La parité-superopérateur ρ ↦ ΠρΠ commute avec le liouvillien quand H et
    les L_k sont de parité définie : on diagonalise séparément les deux secteurs.
    """
    m, n = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    mask = ((m + n) % 2 == 1) if odd else ((m + n) % 2 == 0)
    out: NDArray[np.intp] = np.asarray((m + N * n)[mask], dtype=np.intp)
    return out


def spectral_rates(spec: SystemSpec) -> tuple[float, float]:
    """(Γ_X, Γ_Z) : plus petits taux de relaxation des secteurs impair et pair.

    * Γ_Z (phase-flip, |C+⟩ ↔ |C−⟩) : plus petit taux non nul du secteur pair
      (le secteur pair contient l'état stationnaire, valeur propre 0). Il est nul
      si aucun processus ne change la parité (κ₁ = 0).
    * Γ_X (bit-flip, |+α⟩ ↔ |−α⟩) : plus petit taux du secteur impair.
    """
    if not spec.preserves_parity_sectors():
        raise ConfigError("Le spectre par secteur de parité exige ε_Z = 0.")
    N = spec.N
    L = liouvillian(spec.hamiltonian(), spec.jump_operators())
    rates: dict[bool, float] = {}
    for odd in (False, True):
        idx = parity_sector(N, odd)
        r = np.sort(np.abs(la.eigvals(L[np.ix_(idx, idx)]).real))
        rates[odd] = float(r[0]) if odd else (float(r[1]) if spec.kappa1 > 0 else 0.0)
    return rates[True], rates[False]


def cat_lifetimes(
    alpha: float,
    kappa2: float = 1.0,
    kappa1: float = 1e-2,
    kappa_phi: float = 0.0,
    N: int | None = None,
) -> tuple[float, float]:
    """Taux (Γ_X, Γ_Z) d'un chat purement dissipatif (API historique).

    Théorie : Γ_Z ≈ 2 κ₁ |α|², Γ_X ∝ exp(−2|α|²). La troncature par défaut
    garantit un poids perdu < 10⁻¹² pour |α⟩, plus 8 niveaux de marge.
    """
    if N is None:
        N = max(20, suggested_dimension(alpha, 1e-12) + 8)
    spec = SystemSpec(N=N, alpha=alpha, kappa2=kappa2, kappa1=kappa1, kappa_phi=kappa_phi)
    return spectral_rates(spec)


def steady_state(spec: SystemSpec) -> CArray:
    """État stationnaire ρ∞ (noyau de ℒ, normalisé par Tr ρ = 1 ; docs/modele.md §8.4).

    Unique si le noyau est de dimension 1 (vrai dès que κ₁ > 0 pour le chat dissipatif).
    """
    N = spec.N
    L = liouvillian(spec.hamiltonian(), spec.jump_operators())
    A = L.copy()
    A[0, :] = np.eye(N).reshape(-1, order="F")  # ligne 0 ← contrainte de trace
    b = np.zeros(N * N, dtype=complex)
    b[0] = 1.0
    rho = la.solve(A, b).reshape(N, N, order="F")
    out: CArray = 0.5 * (rho + rho.conj().T)
    return out
