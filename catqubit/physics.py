"""Moteur physique du simulateur de qubit de chat.

Conventions
-----------
* Espace de Fock tronqué à ``N`` niveaux, opérateur d'annihilation ``a``.
* Quadratures : x = (a + a†)/√2, p = (a − a†)/(i√2), donc [x, p] = i.
* Fonction de Wigner normalisée sur le plan (x, p) : ∫∫ W dx dp = 1,
  vide : W = exp(−x² − p²)/π.
* Qubit de chat : |C±⟩ ∝ |α⟩ ± |−α⟩ (états propres de la parité, valeurs ±1).
  Base logique : |0_L⟩ ≈ |+α⟩, |1_L⟩ ≈ |−α⟩, donc |C±⟩ = |±_L⟩.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

# --------------------------------------------------------------------------- #
# Opérateurs et états                                                         #
# --------------------------------------------------------------------------- #


def destroy(N: int) -> np.ndarray:
    """Opérateur d'annihilation tronqué (N × N)."""
    return np.diag(np.sqrt(np.arange(1, N)), k=1).astype(complex)


def parity(N: int) -> np.ndarray:
    """Opérateur de parité exp(iπ a†a) = diag((−1)^n), calculé exactement."""
    return np.diag((-1.0) ** np.arange(N)).astype(complex)


def coherent(N: int, alpha: complex) -> np.ndarray:
    """État cohérent |α⟩ à partir de ses coefficients de Fock analytiques.

    c_n = exp(−|α|²/2) αⁿ / √(n!). Contrairement à D(α)|0⟩ calculé par
    exponentielle de matrice tronquée, cette forme est exacte sur chaque
    composante ; on renormalise pour absorber la queue coupée.
    """
    n = np.arange(N)
    if alpha == 0:
        c = np.zeros(N, dtype=complex)
        c[0] = 1.0
        return c
    log_mod = -abs(alpha) ** 2 / 2 + n * np.log(abs(alpha)) - 0.5 * gammaln(n + 1)
    c = np.exp(log_mod) * np.exp(1j * n * np.angle(alpha))
    return c / la.norm(c)


def cat(N: int, alpha: complex, sign: int = +1) -> np.ndarray:
    """État chat normalisé |C±⟩ ∝ |α⟩ ± |−α⟩."""
    psi = coherent(N, alpha) + (1 if sign > 0 else -1) * coherent(N, -alpha)
    return psi / la.norm(psi)


def truncation_error(N: int, alpha: complex) -> float:
    """Poids d'un état cohérent |α⟩ hors de la troncature (n ≥ N)."""
    n = np.arange(N)
    log_p = -abs(alpha) ** 2 + 2 * n * np.log(abs(alpha) + 1e-300) - gammaln(n + 1)
    return float(max(0.0, 1.0 - np.exp(log_p).sum()))


def suggested_dimension(alpha: complex, tol: float = 1e-10) -> int:
    """Plus petite troncature telle que le poids perdu par |α⟩ soit < tol."""
    N = 5
    while truncation_error(N, alpha) > tol:
        N += 1
    return N


# --------------------------------------------------------------------------- #
# Fonction de Wigner (méthode itérative exacte, polynômes de Laguerre)        #
# --------------------------------------------------------------------------- #


def wigner(state: np.ndarray, xvec: np.ndarray, pvec: np.ndarray) -> np.ndarray:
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
    return W


def wigner_bruteforce(state: np.ndarray, xvec, pvec) -> np.ndarray:
    """Référence lente : W(x, p) = (1/π) ⟨ψ| D(β) Π D(β)† |ψ⟩, β = (x+ip)/√2.

    Calculée dans un espace élargi pour que D(β) soit fiable ; sert aux tests.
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


# --------------------------------------------------------------------------- #
# Porte Z sur un chat de Kerr                                                 #
# --------------------------------------------------------------------------- #


def kerr_cat_hamiltonian(N: int, alpha: float, K: float = 1.0) -> np.ndarray:
    """H = −K a†² a² + ε₂ (a†² + a²), avec ε₂ = K α².

    Les états |±α⟩ sont des états propres dégénérés de H : ils forment le
    sous-espace du qubit, séparé du reste par un gap ≈ 4Kα².
    """
    a = destroy(N)
    ad = a.conj().T
    eps2 = K * alpha**2
    return -K * (ad @ ad @ a @ a) + eps2 * (ad @ ad + a @ a)


def z_gate_fidelity(eps_z: float, N: int, alpha: float, T: float = 1.0, K: float = 1.0) -> float:
    """Probabilité de transférer |C+⟩ → |C−⟩ sous H_cat + ε_Z (a + a†) pendant T."""
    a = destroy(N)
    H = kerr_cat_hamiltonian(N, alpha, K) + eps_z * (a + a.conj().T)
    psi = la.expm(-1j * H * T) @ cat(N, alpha, +1)
    return float(abs(np.vdot(cat(N, alpha, -1), psi)) ** 2)


def z_gate_theory(alpha: float, T: float = 1.0) -> float:
    """Amplitude idéale : dans le sous-espace du chat, a + a† ≈ 2α Z_L, donc
    U = exp(−i 2 ε_Z α T Z_L) réalise X|C+⟩ ↔ |C−⟩ pour 2 ε_Z α T = π/2."""
    return np.pi / (4.0 * alpha * T)


def calibrate_z_gate(N: int, alpha: float, T: float = 1.0, K: float = 1.0):
    """Calibre ε_Z en maximisant la fidélité (recherche bornée à 1 paramètre).

    Retourne (ε_Z optimal, fidélité).
    """
    guess = z_gate_theory(alpha, T)
    res = minimize_scalar(
        lambda e: 1.0 - z_gate_fidelity(e, N, alpha, T, K),
        bounds=(0.3 * guess, 1.7 * guess),
        method="bounded",
        options={"xatol": 1e-7},
    )
    return float(res.x), float(1.0 - res.fun)


# --------------------------------------------------------------------------- #
# Chat dissipatif : protection exponentielle contre les bit-flips             #
# --------------------------------------------------------------------------- #


def liouvillian(H: np.ndarray, c_ops: list[np.ndarray]) -> np.ndarray:
    """Superopérateur de Lindblad (vectorisation par colonnes).

    vec(A ρ B) = (Bᵀ ⊗ A) vec(ρ).
    """
    N = H.shape[0]
    Id = np.eye(N)
    L = -1j * (np.kron(Id, H) - np.kron(H.T, Id))
    for c in c_ops:
        cdc = c.conj().T @ c
        L += np.kron(c.conj(), c) - 0.5 * np.kron(Id, cdc) - 0.5 * np.kron(cdc.T, Id)
    return L


def _sector(N: int, odd: bool) -> np.ndarray:
    """Indices de vec(ρ) des éléments ρ_mn avec m + n pair (ou impair).

    La parité-superopérateur ρ ↦ ΠρΠ commute avec le liouvillien choisi :
    on peut diagonaliser séparément les deux secteurs.
    """
    m, n = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    mask = ((m + n) % 2 == 1) if odd else ((m + n) % 2 == 0)
    # vectorisation par colonnes : indice = m + N n
    return (m + N * n)[mask]


def cat_lifetimes(alpha: float, kappa2: float = 1.0, kappa1: float = 1e-2,
                  kappa_phi: float = 0.0, N: int | None = None):
    """Taux de décroissance des deux observables logiques d'un chat dissipatif.

    Dissipation à deux photons L₂ = √κ₂ (a² − α²) qui stabilise |±α⟩,
    perte d'un photon L₁ = √κ₁ a et déphasage L_φ = √κ_φ a†a.

    * Γ_Z (phase-flip, |C+⟩ ↔ |C−⟩) : plus petit taux non nul du secteur
      pair. Théorie : Γ_Z ≈ 2 κ₁ |α|² (chaque photon perdu change la parité).
    * Γ_X (bit-flip, |+α⟩ ↔ |−α⟩) : plus petit taux du secteur impair,
      exponentiellement supprimé, ∝ exp(−2|α|²).

    Retourne (Γ_X, Γ_Z).
    """
    if N is None:
        N = max(20, suggested_dimension(alpha, 1e-12) + 8)
    a = destroy(N)
    c_ops = [np.sqrt(kappa2) * (a @ a - alpha**2 * np.eye(N))]
    if kappa1 > 0:
        c_ops.append(np.sqrt(kappa1) * a)
    if kappa_phi > 0:
        c_ops.append(np.sqrt(kappa_phi) * a.conj().T @ a)
    L = liouvillian(np.zeros((N, N), dtype=complex), c_ops)

    rates = {}
    for odd in (False, True):
        idx = _sector(N, odd)
        r = np.sort(np.abs(la.eigvals(L[np.ix_(idx, idx)]).real))
        # Le secteur pair contient l'état stationnaire (valeur propre nulle) :
        # le taux de phase-flip est la suivante. Sans perte d'un photon, la
        # parité est conservée et ce taux est nul.
        rates[odd] = r[0] if odd else (r[1] if kappa1 > 0 else 0.0)
    return float(rates[True]), float(rates[False])
