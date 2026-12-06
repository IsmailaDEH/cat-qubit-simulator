"""Observables suivies pendant l'évolution (docs/modele.md §2 et §8.3)."""

from __future__ import annotations

import numpy as np

from .._types import CArray, FArray
from .models import SystemSpec
from .operators import number, parity
from .states import cat, logical_basis

OBSERVABLE_NAMES = ("n", "parity", "Z_L", "X_L", "purity")


def standard_observables(spec: SystemSpec) -> dict[str, CArray]:
    """Opérateurs hermitiens suivis par défaut : n, Π et, si α > 0, Z_L et X_L."""
    N = spec.N
    obs: dict[str, CArray] = {"n": number(N), "parity": parity(N)}
    if spec.alpha > 0:
        z0, z1 = logical_basis(N, spec.alpha)
        cp, cm = cat(N, spec.alpha, +1), cat(N, spec.alpha, -1)
        obs["Z_L"] = np.outer(z0, z0.conj()) - np.outer(z1, z1.conj())
        obs["X_L"] = np.outer(cp, cp.conj()) - np.outer(cm, cm.conj())
    return obs


def expect_dm(op: CArray, rho: CArray) -> float:
    """Tr(O ρ) pour O hermitien (partie réelle ; O(N²))."""
    return float(np.real(np.sum(op.T * rho)))


def expect_ket(op: CArray, psi: CArray) -> float:
    """⟨ψ|O|ψ⟩ pour O hermitien et |ψ⟩ normé."""
    return float(np.real(np.vdot(psi, op @ psi)))


def purity(rho: CArray) -> float:
    """Tr ρ² (= 1 pour un état pur)."""
    return float(np.real(np.sum(rho * rho.T)))


def measure_dm(ops: dict[str, CArray], rho: CArray) -> dict[str, float]:
    """Toutes les observables de ``ops`` plus la pureté, pour une matrice densité."""
    out = {k: expect_dm(o, rho) for k, o in ops.items()}
    out["purity"] = purity(rho)
    return out


def as_arrays(rows: list[dict[str, float]]) -> dict[str, FArray]:
    """Convertit une liste de mesures (une par instant) en séries temporelles."""
    keys = rows[0].keys() if rows else []
    return {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
