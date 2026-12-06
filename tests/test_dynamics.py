"""Phase 2 : intégration temporelle (référence exacte et RK4), docs/modele.md §8."""

import logging

import numpy as np
import pytest

from catqubit.core.gates import z_gate_fidelity
from catqubit.core.lindblad import spectral_rates, steady_state
from catqubit.core.models import SystemSpec
from catqubit.core.observables import expect_dm
from catqubit.core.operators import parity
from catqubit.core.solvers import Tolerances, solve_exact, solve_rk4, stable_step
from catqubit.core.states import cat, coherent, fock, ket2dm, logical_basis
from catqubit.errors import ConfigError, NumericalInstabilityError, TruncationError

SOLVERS = [solve_exact, solve_rk4]


# --- solutions analytiques ---------------------------------------------------------- #
@pytest.mark.parametrize("solve", SOLVERS)
def test_damped_oscillator_coherent_state(solve):
    beta, k1, N = 2.0 - 0.5j, 0.7, 30
    spec = SystemSpec(N=N, alpha=0.0, kappa1=k1)
    t = np.linspace(0, 3, 13)
    sol = solve(spec, coherent(N, beta), t, store_states=True)
    nb = abs(beta) ** 2 * np.exp(-k1 * t)
    np.testing.assert_allclose(sol.expect["n"], nb, rtol=1e-8)
    np.testing.assert_allclose(sol.expect["parity"], np.exp(-2 * nb), rtol=1e-7)
    # l'état reste pur et cohérent : |β e^{−κt/2}⟩
    psi_T = coherent(N, beta * np.exp(-k1 * t[-1] / 2))
    assert expect_dm(ket2dm(psi_T), sol.final_state) == pytest.approx(1.0, abs=1e-8)
    np.testing.assert_allclose(sol.expect["purity"], 1.0, atol=1e-8)


@pytest.mark.parametrize("solve", SOLVERS)
def test_thermal_bath_mean_photon_number(solve):
    k1, nth, N = 0.5, 0.3, 25
    spec = SystemSpec(N=N, alpha=0.0, kappa1=k1, n_th=nth)
    t = np.linspace(0, 4, 9)
    sol = solve(spec, fock(N, 2), t)
    expected = 2 * np.exp(-k1 * t) + nth * (1 - np.exp(-k1 * t))
    np.testing.assert_allclose(sol.expect["n"], expected, rtol=1e-8)


@pytest.mark.parametrize("solve", SOLVERS)
def test_pure_dephasing_coherences(solve):
    kphi, N = 0.4, 12
    spec = SystemSpec(N=N, alpha=0.0, kappa_phi=kphi)
    rho0 = ket2dm(coherent(N, 1.0))
    T = 1.7
    sol = solve(spec, rho0, [0.0, T], store_states=True)
    m, n = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    np.testing.assert_allclose(sol.final_state, rho0 * np.exp(-kphi * (m - n) ** 2 * T / 2), atol=1e-10)


@pytest.mark.parametrize("solve", SOLVERS)
def test_driven_kerr_cat_is_unitary_and_matches_gate(solve):
    N, alpha, eps = 30, 2.0, 0.3
    spec = SystemSpec(N=N, alpha=alpha, K=1.0, eps_z=eps)
    sol = solve(spec, cat(N, alpha, +1), [0.0, 0.5, 1.0], store_states=True)
    np.testing.assert_allclose(sol.expect["purity"], 1.0, atol=1e-8)
    fid = expect_dm(ket2dm(cat(N, alpha, -1)), sol.final_state)
    assert fid == pytest.approx(z_gate_fidelity(eps, N, alpha), abs=1e-8)


# --- spectre ↔ dynamique -------------------------------------------------------------- #
def test_decay_rates_match_liouvillian_spectrum():
    N = 20
    spec = SystemSpec(N=N, alpha=1.0, kappa2=1.0, kappa1=0.1)
    gx, gz = spectral_rates(spec)
    z0, _ = logical_basis(N, 1.0)
    t = np.linspace(0, 40, 81)
    # bit-flip : ⟨Z_L⟩ → 0 par symétrie a → −a
    zl = solve_exact(spec, z0, t).expect["Z_L"]
    late = t >= 20
    slope_x = np.polyfit(t[late], np.log(np.abs(zl[late])), 1)[0]
    assert -slope_x == pytest.approx(gx, rel=1e-3)
    # phase-flip : ⟨Π⟩ → ⟨Π⟩∞
    p_inf = expect_dm(parity(N), steady_state(spec))
    tp = np.linspace(0, 12, 49)
    par = solve_exact(spec, cat(N, 1.0, +1), tp).expect["parity"] - p_inf
    late = tp >= 6
    slope_z = np.polyfit(tp[late], np.log(np.abs(par[late])), 1)[0]
    assert -slope_z == pytest.approx(gz, rel=1e-3)


def test_steady_state_is_valid_and_stationary():
    spec = SystemSpec(N=16, alpha=1.2, kappa2=1.0, kappa1=0.05, kappa_phi=0.01)
    rho = steady_state(spec)
    assert np.trace(rho).real == pytest.approx(1.0)
    assert np.linalg.eigvalsh(rho)[0] > -1e-10
    sol = solve_exact(spec, rho, [0.0, 5.0], store_states=True)
    np.testing.assert_allclose(sol.final_state, rho, atol=1e-9)


# --- RK4 : précision, ordre, stabilité ---------------------------------------------------- #
def _mixed_spec(N=14):
    return SystemSpec(N=N, alpha=1.2, K=0.5, kappa2=1.0, kappa1=0.1, kappa_phi=0.02, n_th=0.05, eps_z=0.2)


def test_rk4_agrees_with_exact_reference():
    spec = _mixed_spec()
    rho0 = cat(spec.N, 1.2, +1)
    t = np.linspace(0, 2, 11)
    ref = solve_exact(spec, rho0, t, store_states=True)
    sol = solve_rk4(spec, rho0, t, store_states=True)
    assert np.max(np.abs(sol.states - ref.states)) < 1e-8
    for k in ref.expect:
        np.testing.assert_allclose(sol.expect[k], ref.expect[k], atol=1e-8)


def test_rk4_convergence_order_is_four():
    spec = _mixed_spec()
    rho0 = cat(spec.N, 1.2, +1)
    T = 1.0
    ref = solve_exact(spec, rho0, [0, T], store_states=True).final_state
    h0 = stable_step(spec)  # erreur ~1e-11 à h0 : on mesure l'ordre au-dessus de l'arrondi
    hs = h0 * np.array([2.0, 1.5, 1.0, 0.75])
    errs = [
        np.max(np.abs(solve_rk4(spec, rho0, [0, T], dt=h, store_states=True).final_state - ref)) for h in hs
    ]
    order = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    assert order == pytest.approx(4.0, abs=0.15)


def test_rk4_hits_output_times_exactly_and_counts_steps():
    spec = _mixed_spec()
    sol = solve_rk4(spec, cat(spec.N, 1.2), [0.0, 0.1, 0.35], dt=0.01)
    np.testing.assert_array_equal(sol.times, [0.0, 0.1, 0.35])
    assert sol.stats["n_steps"] == 10 + 25


def test_rk4_unstable_step_warns_then_fails(caplog):
    spec = SystemSpec(N=20, alpha=2.0, kappa2=1.0)
    with caplog.at_level(logging.WARNING), pytest.raises(NumericalInstabilityError):
        solve_rk4(spec, cat(20, 2.0), np.linspace(0, 5, 6), dt=20 * stable_step(spec))
    assert "stabilité" in caplog.text


def test_rk4_step_calibration_meets_target():
    spec = SystemSpec(N=30, alpha=0.0, kappa1=0.7)  # non raide : la précision limite le pas
    rho0 = coherent(30, 2 - 0.5j)
    ref = solve_exact(spec, rho0, [0, 3], store_states=True).final_state
    for target in (1e-7, 1e-10):
        sol = solve_rk4(spec, rho0, [0, 3], target_error=target, store_states=True)
        assert sol.stats["dt_max"] < stable_step(spec)
        assert np.max(np.abs(sol.final_state - ref)) < 3 * target


def test_trace_is_conserved_by_rk4():
    spec = _mixed_spec()
    sol = solve_rk4(spec, cat(spec.N, 1.2), np.linspace(0, 3, 7))
    assert sol.stats["max_trace_error"] < 1e-12


# --- troncature -------------------------------------------------------------------------- #
def test_convergence_in_truncation():
    t = [0.0, 2.0]
    vals = []
    for N in (10, 14, 18, 22, 26):
        spec = SystemSpec(N=N, alpha=2.0, kappa2=1.0, kappa1=0.1)
        vals.append(solve_exact(spec, cat(N, 2.0), t, tol=Tolerances(tail=None)).expect["n"][-1])
    diffs = np.abs(np.diff(vals))
    assert np.all(diffs[1:] < diffs[:-1]) and diffs[-1] < 1e-6


def test_truncation_detected_during_evolution():
    spec = SystemSpec(N=6, alpha=0.0, kappa1=1.0, n_th=3.0)  # chauffage vers n̄ = 3
    with pytest.raises(TruncationError, match="t = "):
        solve_rk4(spec, fock(6, 0), np.linspace(0, 5, 6))


# --- entrées invalides -------------------------------------------------------------------- #
@pytest.mark.parametrize("times", [[0.0, 1.0, 1.0], [1.0, 0.5], [], [-1.0, 0.0], [0.0, np.nan]])
def test_invalid_time_grids(times):
    with pytest.raises(ConfigError):
        solve_exact(SystemSpec(N=4, alpha=0.0), fock(4, 0), times)


def test_invalid_initial_state_and_step():
    spec = SystemSpec(N=4, alpha=0.0, kappa1=1.0)
    with pytest.raises(ConfigError):
        solve_exact(spec, fock(5, 0), [0, 1])
    with pytest.raises(NumericalInstabilityError):
        solve_exact(spec, 2 * np.eye(4, dtype=complex) / 4 * 1.5, [0, 1])
    with pytest.raises(ConfigError):
        solve_rk4(spec, fock(4, 0), [0, 1], dt=-0.1)
