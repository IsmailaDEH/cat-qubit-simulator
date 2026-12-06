"""Solveur de référence : propagateur exact e^{ℒΔt} (docs/modele.md §8.1)."""

from __future__ import annotations

import time

import numpy as np
import scipy.linalg as la

from ..._types import CArray, FArray
from ..lindblad import liouvillian
from ..models import SystemSpec
from ..observables import as_arrays, measure_dm, standard_observables
from .base import Solution, Tolerances, guard, validate_rho0, validate_times


def solve_exact(
    spec: SystemSpec,
    rho0: CArray,
    times: FArray | list[float],
    *,
    store_states: bool = False,
    tol: Tolerances | None = None,
    observables: dict[str, CArray] | None = None,
) -> Solution:
    """Intègre dρ/dt = ℒρ par exponentielle exacte du liouvillien dense."""
    tol = tol or Tolerances()
    t = validate_times(times)
    N = spec.N
    rho = validate_rho0(rho0, N, tol)
    ops = observables if observables is not None else standard_observables(spec)
    t_start = time.perf_counter()

    L = liouvillian(spec.hamiltonian(), spec.jump_operators())
    v = rho.reshape(-1, order="F")
    if t[0] > 0:
        v = la.expm(L * t[0]) @ v
    dts = np.diff(t)
    uniform = dts.size > 0 and np.allclose(dts, dts[0], rtol=1e-12, atol=0.0)
    P = la.expm(L * dts[0]) if uniform else None

    rows, states, max_trace_err = [], [], 0.0
    for i in range(t.size):
        if i > 0:
            v = (P if P is not None else la.expm(L * dts[i - 1])) @ v
        r = v.reshape(N, N, order="F")
        max_trace_err = max(max_trace_err, guard(r, tol, float(t[i])))
        rows.append(measure_dm(ops, r))
        if store_states:
            states.append(r.copy())

    return Solution(
        times=t,
        expect=as_arrays(rows),
        states=np.array(states) if store_states else None,
        solver="exact",
        stats={
            "N": N,
            "uniform_grid": bool(uniform),
            "max_trace_error": max_trace_err,
            "wall_time_s": time.perf_counter() - t_start,
        },
    )
