"""Service d'exécution : configuration → solveur → résultat et synthèse (sans entrée/sortie).

Ce module relie la configuration validée au cœur de calcul. Il ne lit ni n'écrit
aucun fichier : la persistance est dans :mod:`catqubit.io`, l'interface dans
:mod:`catqubit.cli`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._types import CArray
from .config import SimulationConfig
from .core.analysis import fit_decay
from .core.lindblad import spectral_rates, steady_state
from .core.models import SystemSpec
from .core.observables import expect_dm
from .core.operators import parity
from .core.solvers import Solution, Tolerances, solve_exact, solve_mcwf, solve_rk4, solve_sparse
from .core.solvers.mcwf import MCSolution
from .core.states import initial_state
from .errors import ConfigError

log = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    """Résultat d'une simulation : configuration résolue, solution et synthèse."""

    config: SimulationConfig
    spec: SystemSpec
    solution: Solution
    summary: dict[str, Any]
    wall_time_s: float


def estimate_memory_gb(cfg: SimulationConfig, N: int) -> float:
    """Estimation grossière de la mémoire de travail (Go) du solveur choisi."""
    c16 = 16.0
    if cfg.solver.method == "exact":
        mem = 6 * (N**2) ** 2 * c16  # ℒ, propagateur et tampons de expm
    elif cfg.solver.method == "sparse":
        mem = 40 * N**2 * c16 + cfg.time.n_points * N**2 * c16  # ℒ CSR (~nnz) + vecteurs de sortie
    elif cfg.solver.method == "rk4":
        mem = 12 * N**2 * c16
    else:
        mem = (N**2) * c16 * 4 + cfg.solver.n_traj * cfg.time.n_points * 5 * 8
    if cfg.output.store_states:
        mem += cfg.time.n_points * N**2 * c16
    return mem / 1e9


def build_problem(cfg: SimulationConfig) -> tuple[SystemSpec, CArray, np.ndarray]:
    """Spécification physique, état initial et grille de temps issus de la configuration."""
    N = cfg.resolved_N()
    spec = cfg.system.to_spec(N)
    ic = cfg.initial_state
    psi0 = initial_state(ic.kind, N, spec.alpha, amplitude=ic.complex_amplitude(), n=ic.n, nbar=ic.nbar)
    return spec, psi0, cfg.time.grid()


def check_resources(cfg: SimulationConfig, N: int) -> float:
    """Refuse un calcul dont la mémoire estimée dépasse ``solver.max_memory_gb``."""
    mem = estimate_memory_gb(cfg, N)
    if mem > cfg.solver.max_memory_gb:
        hint = " ; utiliser solver.method = 'rk4' ou 'mcwf'" if cfg.solver.method == "exact" else ""
        raise ConfigError(
            f"Mémoire estimée {mem:.2f} Go > solver.max_memory_gb = {cfg.solver.max_memory_gb} Go "
            f"(N = {N}, méthode {cfg.solver.method}){hint}."
        )
    return mem


def run_simulation(cfg: SimulationConfig) -> SimulationResult:
    """Exécute la simulation décrite par ``cfg`` et calcule sa synthèse."""
    cfg = cfg.resolved()
    spec, psi0, times = build_problem(cfg)
    mem = check_resources(cfg, spec.N)
    tol = Tolerances(invariant=cfg.tolerances.invariant, tail=cfg.tolerances.tail)
    log.info(
        "Simulation '%s' : méthode %s, N = %d, %d instants, mémoire estimée %.3f Go",
        cfg.name,
        cfg.solver.method,
        spec.N,
        times.size,
        mem,
        extra={"event": "start", "N": spec.N, "method": cfg.solver.method},
    )
    t0 = time.perf_counter()
    sol: Solution
    if cfg.solver.method == "exact":
        sol = solve_exact(spec, psi0, times, store_states=cfg.output.store_states, tol=tol)
    elif cfg.solver.method == "sparse":
        sol = solve_sparse(spec, psi0, times, store_states=cfg.output.store_states, tol=tol)
    elif cfg.solver.method == "rk4":
        sol = solve_rk4(
            spec,
            psi0,
            times,
            dt=cfg.solver.dt,
            target_error=cfg.solver.target_error,
            store_states=cfg.output.store_states,
            tol=tol,
        )
    else:
        sol = solve_mcwf(
            spec,
            psi0,
            times,
            n_traj=cfg.solver.n_traj,
            seed=cfg.seed,
            store_samples=cfg.output.store_samples,
            tol=tol,
            n_jobs=cfg.solver.n_jobs,
        )
    wall = time.perf_counter() - t0
    summary = summarize(cfg, spec, sol)
    summary["wall_time_s"] = wall
    log.info("Simulation terminée en %.2f s", wall, extra={"event": "done", "wall_time_s": wall})
    return SimulationResult(config=cfg, spec=spec, solution=sol, summary=summary, wall_time_s=wall)


def _clean(x: Any) -> Any:
    """Convertit les scalaires numpy en types JSON natifs (None pour NaN/inf)."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def summarize(cfg: SimulationConfig, spec: SystemSpec, sol: Solution) -> dict[str, Any]:
    """Synthèse : valeurs finales, diagnostics, taux ajustés, spectraux et théoriques."""
    s: dict[str, Any] = {
        "name": cfg.name,
        "method": sol.solver,
        "N": spec.N,
        "seed": cfg.seed,
        "t_final": float(sol.times[-1]),
        "initial": {k: float(v[0]) for k, v in sol.expect.items()},
        "final": {k: float(v[-1]) for k, v in sol.expect.items()},
        "diagnostics": {k: v for k, v in sol.stats.items() if k != "wall_time_s"},
    }
    if isinstance(sol, MCSolution):
        s["final_stderr"] = {k: float(v[-1]) for k, v in sol.stderr.items()}
        s["jumps"] = {
            "channels": sol.jump_channels,
            "mean_per_trajectory": [float(x) for x in sol.jump_counts.mean(axis=0)]
            if sol.jump_counts.size
            else [],
        }

    rates: dict[str, Any] = {}
    symmetric = spec.eps_z == 0  # ⟨Z_L⟩ → 0 par symétrie a → −a
    spectrum_ok = cfg.analysis.spectrum and symmetric and spec.N <= cfg.analysis.spectrum_max_N
    if spectrum_ok:
        gx, gz = spectral_rates(spec, cfg.analysis.spectrum_method)
        rates["Gamma_X_spectral"] = gx
        rates["Gamma_Z_spectral"] = gz
    if spec.kappa1 > 0:
        rates["Gamma_Z_theory_2k1nbar"] = 2 * spec.kappa1 * (1 + 2 * spec.n_th) * spec.alpha**2
    if cfg.analysis.fit_rates and symmetric:
        if "Z_L" in sol.expect and abs(sol.expect["Z_L"][0]) > 0.1:
            fx = fit_decay(sol.times, sol.expect["Z_L"], 0.0)
            rates["Gamma_X_fit"] = fx.rate
            rates["Gamma_X_fit_stderr"] = fx.rate_stderr
            if fx.rate is None:
                rates["Gamma_X_fit_note"] = fx.reason
        if spec.kappa1 > 0 and spectrum_ok and abs(sol.expect["parity"][0]) > 0.1:
            p_inf = expect_dm(parity(spec.N), steady_state(spec, cfg.analysis.spectrum_method))
            fz = fit_decay(sol.times, sol.expect["parity"], p_inf)
            rates["parity_steady_state"] = p_inf
            rates["Gamma_Z_fit"] = fz.rate
            rates["Gamma_Z_fit_stderr"] = fz.rate_stderr
            if fz.rate is None:
                rates["Gamma_Z_fit_note"] = fz.reason
    for a in ("X", "Z"):
        fit, spe = rates.get(f"Gamma_{a}_fit"), rates.get(f"Gamma_{a}_spectral")
        if fit is not None and spe:
            rates[f"Gamma_{a}_fit_over_spectral"] = fit / spe
    s["rates"] = rates
    out: dict[str, Any] = _clean(s)
    return out
