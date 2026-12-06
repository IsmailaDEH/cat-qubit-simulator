"""États de l'oscillateur : Fock, cohérents, chats et base logique du qubit.

Conventions du qubit de chat (voir docs/modele.md) :
|C±⟩ ∝ |α⟩ ± |−α⟩ (parité ±1), |0_L⟩ ≈ |+α⟩, |1_L⟩ ≈ |−α⟩, donc |C±⟩ = |±_L⟩.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from scipy.special import gammaln

from .._types import CArray
from ..errors import ConfigError, TruncationError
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
    nrm = la.norm(c)
    if not np.isfinite(nrm) or nrm < 1e-150:
        raise TruncationError(
            f"|α| = {abs(alpha):.3g} hors de portée de N = {N} niveaux (poids conservé nul) : augmenter N."
        )
    out: CArray = c / nrm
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


def thermal_dm(N: int, nbar: float) -> CArray:
    """État thermique tronqué, p_n ∝ n̄ⁿ / (1 + n̄)^{n+1}, renormalisé sur N niveaux."""
    _check_dim(N)
    if nbar < 0:
        raise ConfigError(f"n̄ doit être ≥ 0 (reçu {nbar}).")
    if nbar == 0:
        return ket2dm(fock(N, 0))
    n = np.arange(N)
    p = (nbar / (1 + nbar)) ** n
    return np.diag(p / p.sum()).astype(complex)


INITIAL_STATE_KINDS = (
    "vacuum",
    "fock",
    "coherent",
    "cat_plus",
    "cat_minus",
    "logical_0",
    "logical_1",
    "thermal",
)


def initial_state(
    kind: str,
    N: int,
    alpha: float,
    *,
    amplitude: complex | None = None,
    n: int | None = None,
    nbar: float | None = None,
) -> CArray:
    """Construit l'état initial nommé ``kind`` (vecteur, ou matrice pour ``thermal``).

    ``coherent`` utilise ``amplitude`` (défaut : α du système) ; ``fock`` utilise ``n`` ;
    ``thermal`` utilise ``nbar`` ; les états de chat utilisent α du système.
    """
    if kind == "vacuum":
        return fock(N, 0)
    if kind == "fock":
        if n is None:
            raise ConfigError("L'état 'fock' exige le paramètre n.")
        return fock(N, n)
    if kind == "coherent":
        return coherent(N, alpha if amplitude is None else amplitude)
    if kind == "thermal":
        if nbar is None:
            raise ConfigError("L'état 'thermal' exige le paramètre nbar.")
        return thermal_dm(N, nbar)
    if kind in ("cat_plus", "cat_minus", "logical_0", "logical_1") and alpha <= 0:
        raise ConfigError(f"L'état '{kind}' exige α > 0.")
    if kind == "cat_plus":
        return cat(N, alpha, +1)
    if kind == "cat_minus":
        return cat(N, alpha, -1)
    if kind == "logical_0":
        return logical_basis(N, alpha)[0]
    if kind == "logical_1":
        return logical_basis(N, alpha)[1]
    raise ConfigError(f"État initial inconnu '{kind}' ; choix : {', '.join(INITIAL_STATE_KINDS)}.")
