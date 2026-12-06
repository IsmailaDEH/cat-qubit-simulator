"""États de l'oscillateur : Fock, cohérents, chats et base logique du qubit.

Conventions du qubit de chat (voir docs/modele.md) :
|C±⟩ ∝ |α⟩ ± |−α⟩ (parité ±1), |0_L⟩ ≈ |+α⟩, |1_L⟩ ≈ |−α⟩, donc |C±⟩ = |±_L⟩.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from scipy.special import gammaln

from .._types import CArray
from ..errors import ConfigError
from .operators import _check_dim


def fock(N: int, n: int) -> CArray:
    """État de Fock |n⟩ dans un espace de dimension N."""
    _check_dim(N)
    if not 0 <= n < N:
        raise ConfigError(f"Niveau de Fock n = {n} hors de [0, {N - 1}].")
    psi = np.zeros(N, dtype=complex)
    psi[n] = 1.0
    return psi


def coherent(N: int, alpha: complex) -> CArray:
    """État cohérent |α⟩ à partir de ses coefficients de Fock analytiques.

    c_n = exp(−|α|²/2) αⁿ / √(n!). Contrairement à D(α)|0⟩ calculé par
    exponentielle de matrice tronquée, cette forme est exacte sur chaque
    composante ; on renormalise pour absorber la queue coupée.
    """
    _check_dim(N)
    if alpha == 0:
        return fock(N, 0)
    n = np.arange(N)
    log_mod = -(abs(alpha) ** 2) / 2 + n * np.log(abs(alpha)) - 0.5 * gammaln(n + 1)
    c = np.exp(log_mod) * np.exp(1j * n * np.angle(alpha))
    out: CArray = c / la.norm(c)
    return out


def cat(N: int, alpha: complex, sign: int = +1) -> CArray:
    """État chat normalisé |C±⟩ ∝ |α⟩ ± |−α⟩ (``sign`` > 0 : pair, sinon impair)."""
    if alpha == 0 and sign <= 0:
        raise ConfigError("Le chat impair |C−⟩ n'existe pas pour α = 0.")
    psi = coherent(N, alpha) + (1 if sign > 0 else -1) * coherent(N, -alpha)
    out: CArray = psi / la.norm(psi)
    return out


def ket2dm(psi: CArray) -> CArray:
    """Matrice densité |ψ⟩⟨ψ| d'un état pur."""
    return np.outer(psi, psi.conj())


def logical_basis(N: int, alpha: complex) -> tuple[CArray, CArray]:
    """Base logique orthonormée (|0_L⟩, |1_L⟩) = ((|C+⟩ + |C−⟩)/√2, (|C+⟩ − |C−⟩)/√2).

    Pour |α|² ≳ 2, |0_L⟩ ≈ |+α⟩ et |1_L⟩ ≈ |−α⟩ à e^{−2|α|²} près ; contrairement
    à (|+α⟩, |−α⟩), cette base est exactement orthonormée pour tout α ≠ 0.
    """
    cp, cm = cat(N, alpha, +1), cat(N, alpha, -1)
    return (cp + cm) / np.sqrt(2.0), (cp - cm) / np.sqrt(2.0)
