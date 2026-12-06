"""Études numériques réutilisables (calcul pur, sans figure ni fichier).

Chaque fonction renvoie des tableaux et scalaires ; ``analyse.py`` les trace et les
archive, les tests de non-régression comparent leurs résultats à des valeurs figées.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .core.gates import calibrate_z_gate, z_gate_fidelity, z_gate_theory
from .core.lindblad import cat_lifetimes
from .core.models import SystemSpec
from .core.solvers import Tolerances, solve_exact, solve_mcwf, solve_rk4, stable_step
from .core.states import cat, coherent, fock
from .core.wigner import wigner


def wigner_cats(alpha: float = 2.0, N: int = 40, extent: float = 4.5, n_grid: int = 241) -> dict[str, Any]:
    """Wigner de |C+⟩, |C−⟩ (α) et |C+⟩ (α = 1), et contrôles de normalisation et de parité."""
    g = np.linspace(-extent, extent, n_grid)
    maps = {
        f"C+ alpha={alpha:g}": wigner(cat(N, alpha, +1), g, g),
        f"C- alpha={alpha:g}": wigner(cat(N, alpha, -1), g, g),
        "C+ alpha=1": wigner(cat(N, 1.0, +1), g, g),
    }
    gl = np.linspace(-8, 8, 321)
    Wl = wigner(cat(N, alpha, +1), gl, gl)
    return {
        "grid": g,
        "maps": maps,
        "normalisation": float(Wl.sum() * (gl[1] - gl[0]) ** 2),
        "W00_times_pi": float(Wl[160, 160] * np.pi),
    }


def z_gate_study(alphas: np.ndarray | None = None, N: int = 40) -> dict[str, Any]:
    """Calibration de la porte Z en fonction de α et robustesse à l'erreur d'amplitude (α = 2)."""
    alphas = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]) if alphas is None else alphas
    cal = [calibrate_z_gate(N, float(a)) for a in alphas]
    eps = np.array([c[0] for c in cal])
    fid = np.array([c[1] for c in cal])
    theory = np.pi / (4.0 * alphas)
    e0 = float(z_gate_theory(2.0))
    ratios = np.linspace(0.6, 1.4, 61)
    robust = np.array([z_gate_fidelity(r * e0, N, 2.0) for r in ratios])
    return {
        "alpha": alphas,
        "eps_calibrated": eps,
        "eps_theory": theory,
        "fidelity": fid,
        "max_rel_dev_alpha_ge_2": float(np.max(np.abs(eps / theory - 1)[alphas >= 2])),
        "robust_ratio": ratios,
        "robust_fidelity": robust,
    }


def lifetimes_study(nbar: np.ndarray | None = None, kappa1: float = 1e-2) -> dict[str, Any]:
    """Γ_X et Γ_Z d'un chat dissipatif en fonction de |α|² (spectre creux, §10.2).

    Le spectre dense est aussi calculé : l'écart relatif sur Γ_X montre son plancher
    de précision absolu (~10⁻¹²) quand Γ_X devient petit.
    """
    nbar = np.arange(0.5, 6.01, 0.5) if nbar is None else nbar
    rates = np.array([cat_lifetimes(float(np.sqrt(x)), kappa1=kappa1, method="sparse") for x in nbar])
    dense = np.array([cat_lifetimes(float(np.sqrt(x)), kappa1=kappa1, method="dense") for x in nbar])
    gx, gz = rates[:, 0], rates[:, 1]
    mask = nbar >= 2
    return {
        "nbar": nbar,
        "kappa1": kappa1,
        "Gamma_X": gx,
        "Gamma_Z": gz,
        "GammaX_rel_dev_dense": np.abs(dense[:, 0] / gx - 1),
        "slope_ln_GammaX": float(np.polyfit(nbar[mask], np.log(gx[mask]), 1)[0]),
        "GammaZ_over_2k1nbar_last": float(gz[-1] / (2 * kappa1 * nbar[-1])),
    }


def rk4_convergence(
    N: int = 14, T: float = 1.0, factors: tuple[float, ...] = (2.0, 1.5, 1.0, 0.75, 0.5)
) -> dict[str, Any]:
    """Erreur max de RK4 sur ρ(T) contre la référence exacte, en fonction du pas."""
    spec = SystemSpec(N=N, alpha=1.2, K=0.5, kappa2=1.0, kappa1=0.1, kappa_phi=0.02, n_th=0.05, eps_z=0.2)
    rho0 = cat(N, 1.2, +1)
    ref = solve_exact(spec, rho0, [0, T], store_states=True).final_state
    h0 = stable_step(spec)
    hs = h0 * np.array(factors)
    errs = []
    for h in hs:
        st = solve_rk4(spec, rho0, [0, T], dt=float(h), store_states=True).final_state
        assert st is not None and ref is not None
        errs.append(float(np.max(np.abs(st - ref))))
    err = np.array(errs)
    return {"h": hs, "h_stable": h0, "error": err, "order": float(np.polyfit(np.log(hs), np.log(err), 1)[0])}


def truncation_convergence(
    Ns: tuple[int, ...] = (8, 10, 12, 14, 16, 18, 20, 22), T: float = 2.0
) -> dict[str, Any]:
    """⟨n⟩(T) d'un chat dissipatif (α = 2) en fonction de N, écart à N max."""
    vals = []
    for N in Ns:
        spec = SystemSpec(N=N, alpha=2.0, kappa2=1.0, kappa1=0.1)
        sol = solve_exact(spec, cat(N, 2.0), [0.0, T], tol=Tolerances(tail=None))
        vals.append(float(sol.expect["n"][-1]))
    v = np.array(vals)
    return {"N": np.array(Ns), "n_final": v, "abs_dev_to_last": np.abs(v - v[-1])}


def mc_convergence(Ms: tuple[int, ...] = (25, 100, 400, 1600), n_seeds: int = 14) -> dict[str, Any]:
    """Erreur RMS du Monte-Carlo contre ⟨n⟩(t) = e^{−t} (|1⟩ sous perte), en fonction de M."""
    spec = SystemSpec(N=4, alpha=0.0, kappa1=1.0)
    t = np.array([0.0, 0.5, 1.0, 2.0])
    p = np.exp(-t)
    rms = []
    for M in Ms:
        errs = [solve_mcwf(spec, fock(4, 1), t, n_traj=M, seed=s).expect["n"] - p for s in range(n_seeds)]
        rms.append(float(np.sqrt(np.mean(np.square(errs)))))
    Ma = np.array(Ms, dtype=float)
    r = np.array(rms)
    return {
        "M": Ma,
        "rms": r,
        "theory": np.sqrt(np.mean(p * (1 - p)) / Ma),
        "slope": float(np.polyfit(np.log(Ma), np.log(r), 1)[0]),
    }


def trajectories_vs_lindblad(n_traj: int = 400, seed: int = 2026, n_show: int = 6) -> dict[str, Any]:
    """Quelques trajectoires de parité, leur moyenne et la solution exacte (chat dissipatif)."""
    N = 16
    spec = SystemSpec(N=N, alpha=1.0, kappa2=1.0, kappa1=0.2, kappa_phi=0.05)
    t = np.linspace(0, 5, 101)
    mc = solve_mcwf(spec, fock(N, 2), t, n_traj=n_traj, seed=seed, store_samples=True)
    ex = solve_exact(spec, fock(N, 2), t)
    assert mc.samples is not None
    z = np.abs(mc.expect["parity"] - ex.expect["parity"]) / np.maximum(mc.stderr["parity"], 1e-12)
    return {
        "t": t,
        "samples": mc.samples["parity"][:n_show],
        "mean": mc.expect["parity"],
        "stderr": mc.stderr["parity"],
        "exact": ex.expect["parity"],
        "max_zscore": float(
            np.max(np.where(np.abs(mc.expect["parity"] - ex.expect["parity"]) < 1e-12, 0, z))
        ),
        "mean_jumps": dict(zip(mc.jump_channels, mc.jump_counts.mean(axis=0).tolist(), strict=True)),
    }


def damped_oscillator_residuals(beta: complex = 2 - 0.5j, kappa1: float = 1.0, N: int = 30) -> dict[str, Any]:
    """Résidus des trois solveurs contre la solution analytique ⟨n⟩ = |β|² e^{−κ₁t}."""
    spec = SystemSpec(N=N, alpha=0.0, kappa1=kappa1)
    t = np.linspace(0, 4, 41)
    exact_n = abs(beta) ** 2 * np.exp(-kappa1 * t)
    psi = coherent(N, beta)
    out: dict[str, Any] = {"t": t, "analytic": exact_n}
    out["exact"] = solve_exact(spec, psi, t).expect["n"] - exact_n
    out["rk4"] = solve_rk4(spec, psi, t).expect["n"] - exact_n
    mc = solve_mcwf(spec, psi, t, n_traj=200, seed=1)
    out["mcwf"] = mc.expect["n"] - exact_n
    out["mcwf_stderr"] = mc.stderr["n"]
    return out
