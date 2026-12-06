"""Contrôles d'invariants : trace, hermiticité, positivité, norme, troncature.

Ces fonctions lèvent une :class:`~catqubit.errors.NumericalError` dès qu'un
invariant est violé au-delà de la tolérance, au lieu de laisser un résultat
faux se propager.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._types import CArray
from ..errors import NumericalInstabilityError, TruncationError
from .operators import truncation_error


@dataclass(frozen=True)
class DensityReport:
    """Écarts mesurés d'une matrice densité à ses invariants."""

    trace_error: float
    hermiticity_error: float
    min_eigenvalue: float
    tail_population: float


def tail_population(rho: CArray, k: int = 2) -> float:
    """Population des k derniers niveaux de Fock (indicateur a posteriori de troncature)."""
    d = np.real(np.diag(rho)) if rho.ndim == 2 else np.abs(rho) ** 2
    return float(np.sum(d[-k:]))


def density_report(rho: CArray) -> DensityReport:
    """Mesure les invariants de ρ sans lever d'exception."""
    herm = float(np.max(np.abs(rho - rho.conj().T)))
    ev = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    return DensityReport(
        trace_error=float(abs(np.trace(rho) - 1.0)),
        hermiticity_error=herm,
        min_eigenvalue=float(ev[0]),
        tail_population=tail_population(rho),
    )


def check_density_matrix(rho: CArray, tol: float = 1e-8, tail_tol: float | None = None) -> DensityReport:
    """Vérifie que ρ est une matrice densité valide ; lève une erreur sinon."""
    if not np.all(np.isfinite(rho)):
        raise NumericalInstabilityError("ρ contient des valeurs non finies (NaN/inf).")
    rep = density_report(rho)
    if rep.trace_error > tol:
        raise NumericalInstabilityError(
            f"Trace non conservée : |Tr ρ − 1| = {rep.trace_error:.2e} > {tol:.0e}."
        )
    if rep.hermiticity_error > tol:
        raise NumericalInstabilityError(f"ρ non hermitienne : écart {rep.hermiticity_error:.2e} > {tol:.0e}.")
    if rep.min_eigenvalue < -tol:
        raise NumericalInstabilityError(
            f"ρ non positive : valeur propre {rep.min_eigenvalue:.2e} < −{tol:.0e}."
        )
    if tail_tol is not None and rep.tail_population > tail_tol:
        raise TruncationError(
            f"Population {rep.tail_population:.2e} sur les derniers niveaux de Fock "
            f"(> {tail_tol:.0e}) : augmenter N."
        )
    return rep


def check_state_vector(psi: CArray, tol: float = 1e-8) -> float:
    """Vérifie que |ψ⟩ est fini et normé ; retourne l'écart de norme."""
    if not np.all(np.isfinite(psi)):
        raise NumericalInstabilityError("|ψ⟩ contient des valeurs non finies (NaN/inf).")
    err = float(abs(np.linalg.norm(psi) - 1.0))
    if err > tol:
        raise NumericalInstabilityError(f"Norme non conservée : écart {err:.2e} > {tol:.0e}.")
    return err


def check_truncation(N: int, alpha: complex, tol: float = 1e-8) -> float:
    """Vérifie que |α⟩ tient dans N niveaux (poids perdu < tol) ; retourne ce poids."""
    w = truncation_error(N, alpha)
    if w > tol:
        raise TruncationError(
            f"Troncature insuffisante : |α| = {abs(alpha):.3g} perd un poids {w:.2e} > {tol:.0e} "
            f"avec N = {N}. Augmenter N."
        )
    return w
