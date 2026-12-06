"""Superopérateur de Lindblad et spectre par secteur de parité.

Vectorisation par colonnes : vec(A ρ B) = (Bᵀ ⊗ A) vec(ρ), indice de ρ_mn = m + N n.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.linalg import eigs, spsolve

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


def liouvillian_sparse(H: CArray, c_ops: list[CArray]) -> sp.csr_matrix:
    """Superopérateur de Lindblad creux (CSR), même convention que :func:`liouvillian` (§10.1)."""
    N = H.shape[0]
    Id = sp.identity(N, dtype=complex, format="csr")
    Hs = sp.csr_matrix(H)
    L = -1j * (sp.kron(Id, Hs) - sp.kron(Hs.T, Id))
    for c in c_ops:
        cs = sp.csr_matrix(c)
        cdc = (cs.conj().T @ cs).tocsr()
        L = L + sp.kron(cs.conj(), cs) - 0.5 * sp.kron(Id, cdc) - 0.5 * sp.kron(cdc.T, Id)
    out = sp.csr_matrix(L)
    out.eliminate_zeros()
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


def _sector_rates_sparse(Ls: sp.csr_matrix, n_ev: int, sigma: float) -> np.ndarray:
    """Taux |Re λ| des ``n_ev`` valeurs propres les plus proches de σ (shift-invert, §10.2)."""
    k = min(n_ev, Ls.shape[0] - 2)
    vals = eigs(Ls.tocsc(), k=k, sigma=sigma, which="LM", return_eigenvectors=False, tol=0)
    return np.sort(np.abs(vals.real))


def spectral_rates(spec: SystemSpec, method: str = "dense") -> tuple[float, float]:
    """(Γ_X, Γ_Z) : plus petits taux de relaxation des secteurs impair et pair.

    ``method = "dense"`` : diagonalisation complète (référence, O(N⁶)) ;
    ``"sparse"`` : itération inverse décalée sur le liouvillien creux (§10.2), qui
    cible les valeurs propres de plus petit module (le mode le plus lent est aussi
    le plus petit en module pour les chats dissipatifs ; vérifié contre ``dense``).

    * Γ_Z (phase-flip, |C+⟩ ↔ |C−⟩) : plus petit taux non nul du secteur pair
      (le secteur pair contient l'état stationnaire, valeur propre 0). Il est nul
      si aucun processus ne change la parité (κ₁ = 0).
    * Γ_X (bit-flip, |+α⟩ ↔ |−α⟩) : plus petit taux du secteur impair.
    """
    if not spec.preserves_parity_sectors():
        raise ConfigError("Le spectre par secteur de parité exige ε_Z = 0.")
    if method not in ("dense", "sparse"):
        raise ConfigError(f"Méthode spectrale inconnue '{method}' (dense ou sparse).")
    N = spec.N
    rates: dict[bool, float] = {}
    if method == "sparse":
        Lsp = liouvillian_sparse(spec.hamiltonian(), spec.jump_operators())
        norm1 = float(abs(Lsp).sum(axis=0).max())
        zero_tol = 1e-12 * norm1
        for odd in (False, True):
            idx = parity_sector(N, odd)
            # secteur pair singulier (état stationnaire) : décalage −10⁻⁶‖ℒ‖₁ pour un
            # conditionnement ~10⁶ ; secteur impair inversible : σ = 0 (précision maximale)
            sigma = 0.0 if odd else -1e-6 * norm1
            try:
                r = _sector_rates_sparse(Lsp[idx][:, idx], 6, sigma)
            except RuntimeError:  # factorisation singulière : on décale
                r = _sector_rates_sparse(Lsp[idx][:, idx], 6, -1e-6 * norm1)
            if odd:
                rates[odd] = float(r[0])
            else:
                nz = r[r > zero_tol]  # écarte la valeur propre nulle de l'état stationnaire
                rates[odd] = float(nz[0]) if (spec.kappa1 > 0 and nz.size) else 0.0
        return rates[True], rates[False]
    L = liouvillian(spec.hamiltonian(), spec.jump_operators())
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
    method: str = "dense",
) -> tuple[float, float]:
    """Taux (Γ_X, Γ_Z) d'un chat purement dissipatif (API historique).

    Théorie : Γ_Z ≈ 2 κ₁ |α|², Γ_X ∝ exp(−2|α|²). La troncature par défaut
    garantit un poids perdu < 10⁻¹² pour |α⟩, plus 8 niveaux de marge.
    """
    if N is None:
        N = max(20, suggested_dimension(alpha, 1e-12) + 8)
    spec = SystemSpec(N=N, alpha=alpha, kappa2=kappa2, kappa1=kappa1, kappa_phi=kappa_phi)
    return spectral_rates(spec, method)


def steady_state(spec: SystemSpec, method: str = "dense") -> CArray:
    """État stationnaire ρ∞ (noyau de ℒ, normalisé par Tr ρ = 1 ; docs/modele.md §8.4).

    Unique si le noyau est de dimension 1 (vrai dès que κ₁ > 0 pour le chat dissipatif).
    """
    N = spec.N
    b = np.zeros(N * N, dtype=complex)
    b[0] = 1.0
    trace_row = np.eye(N).reshape(-1, order="F")
    if method == "sparse":  # même système, factorisation LU creuse (§10)
        Ls = liouvillian_sparse(spec.hamiltonian(), spec.jump_operators())
        A_sp = sp.vstack([sp.csr_matrix(trace_row.astype(complex)), Ls[1:]]).tocsc()
        rho_s = spsolve(A_sp, b).reshape(N, N, order="F")
        out_s: CArray = 0.5 * (rho_s + rho_s.conj().T)
        return out_s
    L = liouvillian(spec.hamiltonian(), spec.jump_operators())
    A = L.copy()
    A[0, :] = trace_row  # ligne 0 ← contrainte de trace
    rho = la.solve(A, b).reshape(N, N, order="F")
    out: CArray = 0.5 * (rho + rho.conj().T)
    return out
