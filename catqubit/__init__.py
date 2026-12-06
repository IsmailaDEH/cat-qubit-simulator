"""catqubit — moteur de simulation de qubits de chat bosoniques.

API publique : états, Wigner, chat de Kerr, liouvillien, solveurs (voir docs/modele.md).
"""

from .core.diagnostics import check_density_matrix, check_state_vector, check_truncation
from .core.gates import calibrate_z_gate, kerr_cat_hamiltonian, z_gate_fidelity, z_gate_theory
from .core.lindblad import cat_lifetimes, liouvillian, spectral_rates
from .core.models import SystemSpec
from .core.operators import create, destroy, number, parity, suggested_dimension, truncation_error
from .core.states import cat, coherent, fock, ket2dm, logical_basis
from .core.wigner import wigner
from .errors import CatQubitError, ConfigError, NumericalError, NumericalInstabilityError, TruncationError

__version__ = "0.2.0"

__all__ = [
    "CatQubitError",
    "ConfigError",
    "NumericalError",
    "NumericalInstabilityError",
    "SystemSpec",
    "TruncationError",
    "__version__",
    "calibrate_z_gate",
    "cat",
    "cat_lifetimes",
    "check_density_matrix",
    "check_state_vector",
    "check_truncation",
    "coherent",
    "create",
    "destroy",
    "fock",
    "kerr_cat_hamiltonian",
    "ket2dm",
    "liouvillian",
    "logical_basis",
    "number",
    "parity",
    "spectral_rates",
    "suggested_dimension",
    "truncation_error",
    "wigner",
    "z_gate_fidelity",
    "z_gate_theory",
]
