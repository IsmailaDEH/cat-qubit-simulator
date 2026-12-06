"""Phase 1 : opérateurs, états, modèle, diagnostics et compatibilité de l'API."""

import itertools

import numpy as np
import pytest

import catqubit
from catqubit import physics
from catqubit.core.diagnostics import (
    check_density_matrix,
    check_state_vector,
    check_truncation,
    density_report,
)
from catqubit.core.lindblad import liouvillian, parity_sector, spectral_rates
from catqubit.core.models import SystemSpec
from catqubit.core.operators import create, destroy, number, parity, suggested_dimension, truncation_error
from catqubit.core.states import cat, coherent, fock, ket2dm, logical_basis
from catqubit.errors import ConfigError, NumericalInstabilityError, TruncationError

N = 25


# --- opérateurs -------------------------------------------------------------- #
def test_commutator_is_identity_except_last_level():
    a, ad = destroy(N), create(N)
    comm = a @ ad - ad @ a
    np.testing.assert_allclose(np.diag(comm)[:-1], 1.0)
    assert comm[-1, -1] == pytest.approx(-(N - 1))  # artefact de troncature connu


def test_number_operator():
    np.testing.assert_allclose(create(N) @ destroy(N), number(N), atol=1e-14)


@pytest.mark.parametrize("bad", [0, 1, -3, 2.5])
def test_invalid_dimension_raises(bad):
    with pytest.raises(ConfigError):
        destroy(bad)


def test_truncation_error_monotonic_and_suggested_dimension():
    errs = [truncation_error(n, 2.0) for n in range(5, 40)]
    assert all(e1 >= e2 for e1, e2 in itertools.pairwise(errs))
    n = suggested_dimension(2.0, 1e-10)
    assert truncation_error(n, 2.0) < 1e-10 <= truncation_error(n - 1, 2.0)
    with pytest.raises(ConfigError):
        suggested_dimension(1.0, tol=0.0)


# --- états ------------------------------------------------------------------- #
def test_coherent_photon_number_and_vacuum():
    psi = coherent(40, 1.7 + 0.3j)
    assert np.vdot(psi, number(40) @ psi).real == pytest.approx(abs(1.7 + 0.3j) ** 2, rel=1e-10)
    np.testing.assert_array_equal(coherent(5, 0), fock(5, 0))


def test_fock_out_of_range():
    with pytest.raises(ConfigError):
        fock(4, 4)


def test_odd_cat_at_zero_amplitude_rejected():
    with pytest.raises(ConfigError):
        cat(10, 0.0, -1)


def test_logical_basis_orthonormal_and_close_to_coherent():
    z0, z1 = logical_basis(N, 2.0)
    assert abs(np.vdot(z0, z1)) < 1e-14
    assert np.linalg.norm(z0) == pytest.approx(1.0)
    assert abs(np.vdot(coherent(N, 2.0), z0)) ** 2 > 1 - 1e-6
    assert abs(np.vdot(coherent(N, -2.0), z1)) ** 2 > 1 - 1e-6


# --- modèle ------------------------------------------------------------------- #
def test_spec_validation():
    with pytest.raises(ConfigError):
        SystemSpec(N=10, alpha=1.0, kappa1=-1.0)
    with pytest.raises(ConfigError):
        SystemSpec(N=10, alpha=float("nan"))
    with pytest.raises(ConfigError):
        SystemSpec(N=1, alpha=1.0)


def test_spec_operators_and_labels():
    spec = SystemSpec(N=12, alpha=1.0, K=1.0, kappa2=1.0, kappa1=0.1, kappa_phi=0.01, n_th=0.2)
    H = spec.hamiltonian()
    np.testing.assert_allclose(H, H.conj().T)
    assert spec.jump_labels() == ["two_photon", "photon_loss", "thermal_gain", "dephasing"]
    assert len(spec.jump_operators()) == 4


def test_kerr_cat_coherent_states_are_degenerate_eigenstates():
    spec = SystemSpec(N=40, alpha=2.0, K=1.0)
    H = spec.hamiltonian()
    for s in (+1, -1):
        psi = coherent(40, s * 2.0)
        # H = −K(a†² − α²)(a² − α²) + Kα⁴ et a²|±α⟩ = α²|±α⟩ ⇒ H|±α⟩ = Kα⁴|±α⟩
        assert np.linalg.norm((H @ psi - 2.0**4 * psi)[:-4]) < 1e-8


def test_two_photon_dissipator_annihilates_coherent_states():
    L2 = SystemSpec(N=40, alpha=1.5, kappa2=1.0).jump_operators()[0]
    assert np.linalg.norm((L2 @ coherent(40, -1.5))[:-4]) < 1e-10


# --- liouvillien --------------------------------------------------------------- #
def test_liouvillian_trace_preserving():
    spec = SystemSpec(N=8, alpha=1.0, K=0.5, kappa2=1.0, kappa1=0.1, eps_z=0.2)
    L = liouvillian(spec.hamiltonian(), spec.jump_operators())
    vec_id = np.eye(8).reshape(-1, order="F")
    # Tr(ℒρ) = 0 ∀ρ ⇔ vec(1)† ℒ = 0
    assert np.max(np.abs(vec_id @ L)) < 1e-12


def test_parity_sectors_partition():
    ev, od = parity_sector(6, False), parity_sector(6, True)
    assert sorted(np.concatenate([ev, od]).tolist()) == list(range(36))


def test_spectral_rates_requires_no_drive():
    with pytest.raises(ConfigError):
        spectral_rates(SystemSpec(N=8, alpha=1.0, kappa2=1.0, eps_z=0.1))


# --- diagnostics ------------------------------------------------------------------ #
def test_diagnostics_accept_valid_state():
    rho = ket2dm(cat(N, 1.5, +1))
    rep = check_density_matrix(rho, tail_tol=1e-10)
    assert rep.trace_error < 1e-14 and rep.min_eigenvalue > -1e-14
    assert check_state_vector(cat(N, 1.5)) < 1e-14


@pytest.mark.parametrize(
    "rho",
    [
        np.diag([0.6, 0.6, 0.0]).astype(complex),  # trace
        np.array([[0.5, 0.3], [0.0, 0.5]], dtype=complex),  # hermiticité
        np.diag([1.2, -0.2]).astype(complex),  # positivité
        np.array([[np.nan, 0], [0, 1]], dtype=complex),
    ],
)
def test_diagnostics_reject_invalid(rho):
    with pytest.raises(NumericalInstabilityError):
        check_density_matrix(rho)


def test_tail_population_and_truncation_checks():
    rho = ket2dm(coherent(8, 2.5))
    assert density_report(rho).tail_population > 1e-3
    with pytest.raises(TruncationError):
        check_density_matrix(rho, tail_tol=1e-6)
    with pytest.raises(TruncationError):
        check_truncation(8, 2.5)
    assert check_truncation(30, 2.5) < 1e-8
    with pytest.raises(NumericalInstabilityError):
        check_state_vector(2 * cat(10, 1.0))


# --- compatibilité ------------------------------------------------------------------ #
def test_legacy_module_matches_new_api():
    assert physics.cat_lifetimes is catqubit.cat_lifetimes
    np.testing.assert_array_equal(physics.parity(5), parity(5))
    assert catqubit.__version__ == "0.2.0"
