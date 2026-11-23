"""Simulateur de qubit de chat bosonique (états, Wigner, porte Z, dissipation)."""
from .physics import (  # noqa: F401
    destroy, parity, coherent, cat, wigner, kerr_cat_hamiltonian,
    z_gate_fidelity, z_gate_theory, calibrate_z_gate, liouvillian,
    cat_lifetimes, suggested_dimension, truncation_error,
)
