"""Porte Z sur un chat de Kerr (évolution unitaire, sans dissipation).

Dans le sous-espace {|+α⟩, |−α⟩}, a + a† ≈ 2α Z_L : la commande ε_Z (a + a†)
pendant T réalise exp(−i 2 ε_Z α T Z_L). Le transfert |C+⟩ → |C−⟩ exige
2 ε_Z α T = π/2, soit ε_Z = π / (4 α T). Validité : ε_Z ≪ gap ≈ 4 K α².
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize_scalar

from .._types import CArray
from ..errors import ConfigError
from .models import SystemSpec
from .states import cat


def kerr_cat_hamiltonian(N: int, alpha: float, K: float = 1.0) -> CArray:
    """H = −K a†² a² + ε₂ (a†² + a²), ε₂ = K α² ; |±α⟩ sont états propres dégénérés."""
    return SystemSpec(N=N, alpha=alpha, K=K).hamiltonian()


def z_gate_fidelity(eps_z: float, N: int, alpha: float, T: float = 1.0, K: float = 1.0) -> float:
    """Probabilité de transfert |C+⟩ → |C−⟩ sous H_cat + ε_Z (a + a†) pendant T."""
    H = SystemSpec(N=N, alpha=alpha, K=K, eps_z=eps_z).hamiltonian()
    psi = la.expm(-1j * H * T) @ cat(N, alpha, +1)
    return float(abs(np.vdot(cat(N, alpha, -1), psi)) ** 2)


def z_gate_theory(alpha: float | np.ndarray, T: float = 1.0) -> float | np.ndarray:
    """Amplitude idéale ε_Z = π / (4 α T)."""
    return np.pi / (4.0 * alpha * T)


def calibrate_z_gate(N: int, alpha: float, T: float = 1.0, K: float = 1.0) -> tuple[float, float]:
    """Calibre ε_Z en maximisant la fidélité (recherche bornée autour de la théorie).

    Retourne (ε_Z optimal, fidélité).
    """
    if alpha <= 0 or T <= 0:
        raise ConfigError("La calibration exige α > 0 et T > 0.")
    guess = float(z_gate_theory(alpha, T))
    res = minimize_scalar(
        lambda e: 1.0 - z_gate_fidelity(e, N, alpha, T, K),
        bounds=(0.3 * guess, 1.7 * guess),
        method="bounded",
        options={"xatol": 1e-7},
    )
    return float(res.x), float(1.0 - res.fun)
