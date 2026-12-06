"""Benchmarks : temps, pic mémoire, scaling en N, précision contre la référence, profil.

Utilisé par ``catqubit bench`` (et ``benchmarks/bench.py``). Les mesures portent sur
le chat dissipatif de référence : α = 1,5, κ₂ = 1, κ₁ = 0,01, |C+⟩, t ∈ [0, 5], 21 instants.
"""

from __future__ import annotations

import cProfile
import io
import pstats
import statistics
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np

from .core.lindblad import spectral_rates
from .core.models import SystemSpec
from .core.solvers import Tolerances, solve_exact, solve_mcwf, solve_rk4, solve_sparse
from .core.states import cat, fock

TOL = Tolerances(tail=None, check=False)  # on mesure le calcul, pas les contrôles
T_GRID = np.linspace(0.0, 5.0, 21)

# Limites au-delà desquelles une méthode n'est pas lancée (temps ou mémoire prohibitifs)
LIMITS = {"exact": 40, "spectrum_dense": 40, "rk4": 60, "sparse": 120, "spectrum_sparse": 120, "mcwf": 120}


def bench_spec(N: int) -> SystemSpec:
    return SystemSpec(N=N, alpha=1.5, kappa2=1.0, kappa1=0.01)


def timed(fn: Callable[[], Any], repeat: int = 3) -> tuple[float, Any]:
    """Médiane du temps de ``repeat`` exécutions (s) et dernier résultat."""
    times, out = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def peak_memory_mb(fn: Callable[[], Any]) -> float:
    """Pic d'allocations Python/NumPy (tracemalloc) d'une exécution, en Mo."""
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1e6


def _tasks(N: int, n_traj: int) -> dict[str, Callable[[], Any]]:
    spec = bench_spec(N)
    psi = cat(N, 1.5)
    return {
        "exact": lambda: solve_exact(spec, psi, T_GRID, tol=TOL),
        "sparse": lambda: solve_sparse(spec, psi, T_GRID, tol=TOL),
        "rk4": lambda: solve_rk4(spec, psi, T_GRID, tol=TOL),
        "mcwf": lambda: solve_mcwf(
            SystemSpec(N=N, alpha=1.5, kappa2=1.0, kappa1=0.2),
            fock(N, 2),
            T_GRID,
            n_traj=n_traj,
            seed=0,
            tol=TOL,
        ),
        "spectrum_dense": lambda: spectral_rates(spec, "dense"),
        "spectrum_sparse": lambda: spectral_rates(spec, "sparse"),
    }


def scaling(Ns: list[int], n_traj: int = 100, repeat: int = 3, memory: bool = True) -> list[dict[str, Any]]:
    """Temps, mémoire et précision de chaque méthode pour chaque N."""
    rows: list[dict[str, Any]] = []
    for N in Ns:
        tasks = _tasks(N, n_traj)
        ref: dict[str, Any] = {}
        for name, fn in tasks.items():
            if N > LIMITS[name]:
                continue
            t, out = timed(fn, repeat=1 if name == "mcwf" else repeat)
            row: dict[str, Any] = {"N": N, "method": name, "time_s": t}
            if memory:
                row["peak_mb"] = peak_memory_mb(fn)
            if name in ("exact", "spectrum_dense"):
                ref[name] = out
            if name in ("sparse", "rk4") and "exact" in ref:
                row["max_abs_dev_vs_exact"] = max(
                    float(np.max(np.abs(out.expect[k] - ref["exact"].expect[k]))) for k in ref["exact"].expect
                )
            if name == "spectrum_sparse" and "spectrum_dense" in ref:
                row["rel_dev_GammaZ_vs_dense"] = abs(out[1] / ref["spectrum_dense"][1] - 1)
            rows.append(row)
    return rows


def fitted_exponents(rows: list[dict[str, Any]], last: int = 3) -> dict[str, float]:
    """Exposant p de time ∝ N^p ajusté sur les ``last`` plus grands N de chaque méthode."""
    out: dict[str, float] = {}
    for m in sorted({r["method"] for r in rows}):
        pts = sorted((r["N"], r["time_s"]) for r in rows if r["method"] == m)[-last:]
        if len(pts) >= 2:
            x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
            out[m] = float(np.polyfit(x, y, 1)[0])
    return out


def profile(method: str, N: int, top: int = 12) -> str:
    """Profil cProfile (fonctions triées par temps cumulé) d'une méthode à N donné."""
    fn = _tasks(N, 100)[method]
    pr = cProfile.Profile()
    pr.enable()
    fn()
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(top)
    return s.getvalue()


def parallel_speedup(n_traj: int = 1000, jobs: tuple[int, ...] = (1, 2, 4)) -> list[dict[str, Any]]:
    """Accélération du Monte-Carlo parallèle et vérification de l'identité bit à bit."""
    spec = SystemSpec(N=16, alpha=1.0, kappa2=1.0, kappa1=0.2, kappa_phi=0.05)
    t = np.linspace(0, 5, 51)
    rows, ref = [], None
    for j in jobs:
        t0 = time.perf_counter()
        sol = solve_mcwf(spec, fock(16, 2), t, n_traj=n_traj, seed=1, n_jobs=j, tol=TOL)
        dt = time.perf_counter() - t0
        if ref is None:
            ref = sol
        same = all(np.array_equal(sol.expect[k], ref.expect[k]) for k in ref.expect)
        rows.append({"n_jobs": j, "time_s": dt, "identical_to_sequential": same})
    for r in rows:
        r["speedup"] = rows[0]["time_s"] / r["time_s"]
    return rows
