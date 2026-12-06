"""Phase 6 : les versions optimisées reproduisent la référence (docs/modele.md §10)."""

import numpy as np
import pytest
from click.testing import CliRunner

from catqubit.cli import main
from catqubit.core.lindblad import (
    cat_lifetimes,
    liouvillian,
    liouvillian_sparse,
    spectral_rates,
    steady_state,
)
from catqubit.core.models import SystemSpec
from catqubit.core.solvers import solve_exact, solve_mcwf, solve_sparse
from catqubit.core.states import cat, fock

SPECS = [
    SystemSpec(N=14, alpha=1.2, K=0.5, kappa2=1.0, kappa1=0.1, kappa_phi=0.02, n_th=0.05, eps_z=0.2),
    SystemSpec(N=24, alpha=1.8, kappa2=1.0, kappa1=0.01),
    SystemSpec(N=20, alpha=0.0, kappa1=0.7),
]


@pytest.mark.parametrize("spec", SPECS)
def test_sparse_liouvillian_equals_dense(spec):
    H, c = spec.hamiltonian(), spec.jump_operators()
    Ls = liouvillian_sparse(H, c)
    assert np.max(np.abs(Ls.toarray() - liouvillian(H, c))) < 1e-13
    assert Ls.nnz <= 12 * spec.N**2  # réellement creux : O(N²) éléments (et non N⁴)


@pytest.mark.parametrize("spec", SPECS)
def test_sparse_solver_matches_exact_reference(spec):
    psi = cat(spec.N, max(spec.alpha, 1.0))
    t = np.linspace(0, 3, 13)
    ref = solve_exact(spec, psi, t, store_states=True)
    sol = solve_sparse(spec, psi, t, store_states=True)
    assert np.max(np.abs(sol.states - ref.states)) < 1e-11
    sol_nu = solve_sparse(spec, psi, [0.0, 0.1, 0.5, 2.0], store_states=True)  # grille non uniforme
    ref_nu = solve_exact(spec, psi, [0.0, 0.1, 0.5, 2.0], store_states=True)
    assert np.max(np.abs(sol_nu.states - ref_nu.states)) < 1e-11


@pytest.mark.parametrize("nbar", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("kphi", [0.0, 0.01])
def test_sparse_spectrum_matches_dense(nbar, kphi):
    a = float(np.sqrt(nbar))
    d = cat_lifetimes(a, kappa1=1e-2, kappa_phi=kphi)
    s = cat_lifetimes(a, kappa1=1e-2, kappa_phi=kphi, method="sparse")
    assert s[1] == pytest.approx(d[1], rel=1e-9)  # Γ_Z
    assert s[0] == pytest.approx(d[0], rel=1e-6)  # Γ_X (dense limité à ~1e-12 en absolu)


def test_sparse_spectrum_more_accurate_for_tiny_bitflip_rate():
    # |α|² = 6 : Γ_X ≈ 7e-10, au plancher de précision du dense. Le creux est stable en N.
    a = float(np.sqrt(6.0))
    vals = [spectral_rates(SystemSpec(N=N, alpha=a, kappa2=1.0, kappa1=1e-2), "sparse")[0] for N in (40, 50)]
    assert vals[1] == pytest.approx(vals[0], rel=2e-5)
    assert vals[0] == pytest.approx(6.9744e-10, rel=1e-4)


def test_sparse_spectrum_without_photon_loss():
    assert spectral_rates(SystemSpec(N=16, alpha=1.2, kappa2=1.0, kappa_phi=0.01), "sparse")[1] == 0.0


def test_sparse_steady_state():
    spec = SPECS[0]
    assert np.max(np.abs(steady_state(spec, "sparse") - steady_state(spec))) < 1e-12


@pytest.mark.slow
def test_parallel_mcwf_is_bitwise_identical():
    spec = SystemSpec(N=12, alpha=1.0, kappa2=1.0, kappa1=0.2)
    t = np.linspace(0, 2, 6)
    seq = solve_mcwf(spec, fock(12, 2), t, n_traj=40, seed=4, n_jobs=1, store_samples=True)
    par = solve_mcwf(spec, fock(12, 2), t, n_traj=40, seed=4, n_jobs=3, store_samples=True)
    for k in seq.expect:
        np.testing.assert_array_equal(seq.samples[k], par.samples[k])
    assert seq.jump_times == par.jump_times
    np.testing.assert_array_equal(seq.jump_counts, par.jump_counts)


def test_invalid_methods():
    from catqubit.errors import ConfigError

    with pytest.raises(ConfigError):
        spectral_rates(SPECS[1], "magic")
    with pytest.raises(ConfigError):
        solve_mcwf(SPECS[2], fock(20, 1), [0, 1], n_jobs=0)


def test_cli_sparse_method(tmp_path):
    import yaml

    cfg = {
        "name": "creux",
        "system": {"N": 20, "alpha": 1.2, "kappa2": 1.0, "kappa1": 0.05},
        "initial_state": {"kind": "logical_0"},
        "time": {"t_final": 40.0, "n_points": 81},
        "solver": {"method": "sparse"},
        "output": {"plots": False},
    }
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    res = CliRunner().invoke(main, ["run", str(p), "-o", str(tmp_path / "r")])
    assert res.exit_code == 0, res.output
    import json

    s = json.loads((tmp_path / "r" / "summary.json").read_text())
    assert s["method"] == "sparse"
    assert s["rates"]["Gamma_X_fit_over_spectral"] == pytest.approx(1.0, rel=1e-6)


def test_bench_command_quick_smoke(tmp_path, monkeypatch):
    from catqubit import benchmark

    monkeypatch.setattr(benchmark, "LIMITS", {k: 10 for k in benchmark.LIMITS})
    res = CliRunner().invoke(main, ["bench", "--quick", "--no-parallel", "-o", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "scaling.csv").is_file() and (tmp_path / "scaling.png").is_file()
