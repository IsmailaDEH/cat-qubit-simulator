"""Phase 3 : trajectoires quantiques Monte-Carlo, docs/modele.md §9."""

import numpy as np
import pytest
from scipy import stats

from catqubit.core.models import SystemSpec
from catqubit.core.observables import expect_dm
from catqubit.core.operators import number
from catqubit.core.solvers import solve_exact, solve_mcwf
from catqubit.core.solvers.mcwf import spawn_generators
from catqubit.core.states import cat, fock
from catqubit.errors import ConfigError, NumericalInstabilityError, TruncationError

Z_MAX = 4.5  # écart réduit max admis (≈ 30 tests par cas : risque de faux positif < 1e-3)


def zscores(mc, ex):
    out = {}
    for k, se in mc.stderr.items():
        diff = np.abs(mc.expect[k] - ex.expect[k])
        out[k] = np.where(diff < 1e-12, 0.0, diff / np.maximum(se, 1e-12))
    return out


CASES = {
    "chat_dissipatif_fock": (SystemSpec(N=12, alpha=1.0, kappa2=1.0, kappa1=0.2, kappa_phi=0.1), fock(12, 2)),
    "kerr_commande_thermique": (
        SystemSpec(N=14, alpha=1.2, K=0.5, kappa2=0.5, kappa1=0.3, n_th=0.2, eps_z=0.3),
        cat(14, 1.2, +1),
    ),
    "etat_initial_mixte": (
        SystemSpec(N=10, alpha=0.8, kappa2=1.0, kappa1=0.3),
        np.diag([0.5, 0.3, 0.2] + [0.0] * 7).astype(complex),
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_trajectory_average_matches_lindblad(name):
    spec, psi0 = CASES[name]
    t = np.linspace(0, 2, 9)
    ex = solve_exact(spec, psi0, t)
    mc = solve_mcwf(spec, psi0, t, n_traj=400, seed=123)
    for k, z in zscores(mc, ex).items():
        assert z.max() < Z_MAX, (k, z.max())


@pytest.mark.slow
def test_statistical_error_scales_as_inverse_sqrt():
    # |1⟩ sous perte pure : chaque trajectoire donne n ∈ {0, 1}, Bernoulli de paramètre e^{−κt}
    spec = SystemSpec(N=4, alpha=0.0, kappa1=1.0)
    t = np.array([0.0, 0.5, 1.0, 2.0])
    p = np.exp(-t)
    Ms = np.array([25, 100, 400, 1600])
    rms = []
    for M in Ms:
        errs = [solve_mcwf(spec, fock(4, 1), t, n_traj=int(M), seed=s).expect["n"] - p for s in range(14)]
        rms.append(np.sqrt(np.mean(np.square(errs))))
    rms = np.array(rms)
    slope = np.polyfit(np.log(Ms), np.log(rms), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.15)
    theory = np.sqrt(np.mean(p * (1 - p)) / Ms)  # erreur RMS attendue par le TCL
    np.testing.assert_allclose(rms / theory, 1.0, atol=0.4)


def test_truncation_detected_in_trajectories():
    spec = SystemSpec(N=6, alpha=0.0, kappa1=1.0, n_th=3.0)
    with pytest.raises(TruncationError, match="t = "):
        solve_mcwf(spec, fock(6, 0), np.linspace(0, 5, 6), n_traj=50)


def test_same_seed_is_bitwise_reproducible_and_prefix_stable():
    spec, psi0 = CASES["kerr_commande_thermique"]
    t = np.linspace(0, 1, 5)
    a = solve_mcwf(spec, psi0, t, n_traj=20, seed=7, store_samples=True)
    b = solve_mcwf(spec, psi0, t, n_traj=20, seed=7, store_samples=True)
    c = solve_mcwf(spec, psi0, t, n_traj=40, seed=7, store_samples=True)
    d = solve_mcwf(spec, psi0, t, n_traj=20, seed=8)
    for k in a.expect:
        np.testing.assert_array_equal(a.expect[k], b.expect[k])
        # trajectoire i indépendante du nombre total : découpage en lots possible
        np.testing.assert_array_equal(a.samples[k], c.samples[k][:20])
    assert not np.array_equal(a.expect["n"], d.expect["n"])
    assert a.jump_times == b.jump_times


def test_independent_streams():
    g = spawn_generators(0, 3)
    draws = [x.random(5) for x in g]
    assert not np.allclose(draws[0], draws[1])


def test_no_jump_operators_reproduces_unitary_dynamics():
    spec = SystemSpec(N=20, alpha=1.5, K=1.0, eps_z=0.2)
    t = np.linspace(0, 1, 5)
    ex = solve_exact(spec, cat(20, 1.5), t)
    mc = solve_mcwf(spec, cat(20, 1.5), t, n_traj=3, seed=0)
    for k in mc.expect:
        np.testing.assert_allclose(mc.expect[k], ex.expect[k], atol=1e-10)
        assert np.max(mc.stderr[k]) < 1e-12
    assert mc.jump_counts.size == 0


def test_mean_jump_count_equals_integrated_rate():
    k1 = 0.4
    spec = SystemSpec(N=14, alpha=1.0, kappa2=1.0, kappa1=k1)
    T = 3.0
    M = 600
    mc = solve_mcwf(spec, fock(14, 3), [0.0, T], n_traj=M, seed=5)
    tt = np.linspace(0, T, 301)
    nbar = solve_exact(spec, fock(14, 3), tt).expect["n"]
    expected = k1 * np.trapezoid(nbar, tt)
    col = mc.jump_channels.index("photon_loss")
    counts = mc.jump_counts[:, col]
    z = abs(counts.mean() - expected) / (counts.std(ddof=1) / np.sqrt(M))
    assert z < Z_MAX


def test_single_photon_waiting_time_is_exponential():
    k1 = 1.0
    spec = SystemSpec(N=4, alpha=0.0, kappa1=k1)
    mc = solve_mcwf(spec, fock(4, 1), [0.0, 30.0], n_traj=800, seed=11)
    assert np.all(mc.jump_counts[:, 0] == 1)  # P(aucun saut avant 30) = e^{−30}
    times = np.array([jt[0] for jt in mc.jump_times])
    assert stats.kstest(times, "expon", args=(0, 1 / k1)).pvalue > 1e-3
    # l'état final est le vide : ⟨n⟩ = 0 exactement
    assert mc.expect["n"][-1] == pytest.approx(0.0, abs=1e-12)


def test_trajectory_states_stay_normalised():
    from catqubit.core.solvers.base import Tolerances
    from catqubit.core.solvers.mcwf import build_problem, run_trajectory

    spec, psi0 = CASES["chat_dissipatif_fock"]
    t = np.linspace(0, 2, 9)
    prob = build_problem(spec, psi0, t, Tolerances())
    # avec l'observable identité ajoutée, ⟨1⟩ = ‖ψ‖² doit valoir 1 à chaque instant
    prob = type(prob)(**{**prob.__dict__, "obs_ops": (*prob.obs_ops, np.eye(12, dtype=complex))})
    assert "_tail" in prob.obs_names
    for rng in spawn_generators(3, 10):
        out, _, _ = run_trajectory(prob, rng)
        np.testing.assert_allclose(out[:, -1], 1.0, atol=1e-12)


def test_invalid_inputs():
    spec = SystemSpec(N=5, alpha=0.0, kappa1=1.0)
    with pytest.raises(ConfigError):
        solve_mcwf(spec, fock(5, 1), [0, 1], n_traj=1)
    with pytest.raises(NumericalInstabilityError):
        solve_mcwf(spec, 2 * fock(5, 1), [0, 1])
    with pytest.raises(ConfigError):
        solve_mcwf(spec, fock(4, 1), [0, 1])


def test_expectation_helper_consistency():
    rho = np.diag([0.2, 0.8, 0, 0, 0]).astype(complex)
    assert expect_dm(number(5), rho) == pytest.approx(0.8)
