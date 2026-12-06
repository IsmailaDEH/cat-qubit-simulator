"""Fonction de Wigner exacte d'un état tronqué.

Convention : x = (a + a†)/√2, p = (a − a†)/(i√2), ∫∫ W dx dp = 1,
W_vide = exp(−x² − p²)/π, W(0, 0) = ⟨Π⟩/π.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la

from .._types import CArray, FArray
from .operators import destroy, parity


def wigner(state: CArray, xvec: FArray, pvec: FArray) -> FArray:
    """Fonction de Wigner W[p, x] d'un état pur (vecteur) ou mixte (matrice).

    On utilise la récurrence sur les éléments de matrice de Wigner des
    projecteurs |m⟩⟨n| (formule de Laguerre). Le résultat est exact pour
    l'état tronqué, sans exponentielle de matrice : chaque point coûte O(N²)
    opérations au lieu d'une diagonalisation N × N.
    """
    rho = np.outer(state, state.conj()) if state.ndim == 1 else state
    M = rho.shape[0]
    X, P = np.meshgrid(xvec, pvec)
    A = (X + 1j * P) / np.sqrt(2.0)  # = α du point (x, p)

    Wlist = [np.zeros_like(A) for _ in range(M)]
    Wlist[0] = np.exp(-2.0 * np.abs(A) ** 2) / np.pi
    W = np.real(rho[0, 0]) * np.real(Wlist[0])
    for n in range(1, M):
        Wlist[n] = 2.0 * A * Wlist[n - 1] / np.sqrt(n)
        W = W + 2.0 * np.real(rho[0, n] * Wlist[n])
    for m in range(1, M):
        temp = Wlist[m].copy()
        Wlist[m] = (2.0 * np.conj(A) * temp - np.sqrt(m) * Wlist[m - 1]) / np.sqrt(m)
        W = W + np.real(rho[m, m] * Wlist[m])
        for n in range(m + 1, M):
            temp2 = (2.0 * A * Wlist[n - 1] - np.sqrt(m) * temp) / np.sqrt(n)
            temp = Wlist[n].copy()
            Wlist[n] = temp2
            W = W + 2.0 * np.real(rho[m, n] * Wlist[n])
    # La récurrence donne W sur le plan complexe (mesure d²α) ; sur (x, p),
    # d²α = dx dp / 2, d'où le facteur 1/2 × 2 = 1 avec ce choix de Wlist[0].
    out: FArray = np.asarray(W, dtype=float)
    return out


def wigner_bruteforce(state: CArray, xvec: FArray, pvec: FArray) -> FArray:
    """Référence lente : W(x, p) = (1/π) ⟨ψ| D(β) Π D(β)† |ψ⟩, β = (x+ip)/√2.

    Calculée dans un espace élargi (N + 40) pour que D(β) soit fiable ; sert aux tests.
    """
    N0 = len(state)
    N = N0 + 40
    psi = np.zeros(N, dtype=complex)
    psi[:N0] = state
    a = destroy(N)
    Pi = parity(N)
    W = np.zeros((len(pvec), len(xvec)))
    for i, p in enumerate(pvec):
        for j, x in enumerate(xvec):
            b = (x + 1j * p) / np.sqrt(2)
            D = la.expm(b * a.conj().T - np.conj(b) * a)
            W[i, j] = np.vdot(psi, D @ Pi @ D.conj().T @ psi).real / np.pi
    return W
