"""Module historique, conservé pour compatibilité : réexporte le cœur de calcul.

Les nouvelles fonctionnalités vivent dans :mod:`catqubit.core`.
"""

from .core.gates import calibrate_z_gate, kerr_cat_hamiltonian, z_gate_fidelity, z_gate_theory
from .core.lindblad import cat_lifetimes, liouvillian, parity_sector
from .core.operators import destroy, parity, suggested_dimension, truncation_error
from .core.states import cat, coherent
from .core.wigner import wigner, wigner_bruteforce

_sector = parity_sector

__all__ = [
    "calibrate_z_gate",
    "cat",
    "cat_lifetimes",
    "coherent",
    "destroy",
    "kerr_cat_hamiltonian",
    "liouvillian",
    "parity",
    "suggested_dimension",
    "truncation_error",
    "wigner",
    "wigner_bruteforce",
    "z_gate_fidelity",
    "z_gate_theory",
]
