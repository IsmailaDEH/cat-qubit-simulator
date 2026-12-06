"""Évolution par action de l'exponentielle du liouvillien creux (docs/modele.md §10.1).

``expm_multiply`` (Al-Mohy & Higham) calcule e^{ℒt} vec(ρ₀) sur toute la grille
sans former de matrice dense : mémoire O(N²), pas de condition de stabilité.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse.linalg import expm_multiply

from ..._types import CArray, FArray
from ..lindblad import liouvillian_sparse
from ..models import SystemSpec
from ..observables import as_arrays, measure_dm, standard_observables
from .base import Solution, Tolerances, guard, validate_rho0, validate_times


def solve_sparse(
    spec: SystemSpec,
    rho0: CArray,
    times: FArray | list[float],
    *,
    store_states: bool = False,
    tol: Tolerances | None = None,
    observables: dict[str, CArray] | None = None,
) -> Solution:
    """Intègre dρ/dt = ℒρ par ``expm_multiply`` sur le liouvillien CSR."""
    tol = tol or Tolerances()
    t = validate_times(times)
    N = spec.N
    rho = validate_rho0(rho0, N, tol)
    ops = observables if observables is not None else standard_observables(spec)
    t_start = time.perf_counter()
    L = liouvillian_sparse(spec.hamiltonian(), spec.jump_operators()).tocsc()
    v0 = rho.reshape(-1, order="F")
    dts = np.diff(t)
    uniform = t.size > 1 and np.allclose(dts, dts[0], rtol=1e-12, atol=0.0)
    if t.size == 1:
        V = (expm_multiply(L * t[0], v0) if t[0] > 0 else v0)[None, :]
    elif uniform:
        V = expm_multiply(L, v0, start=t[0], stop=t[-1], num=t.size, endpoint=True)
    else:
        vs = [expm_multiply(L * t[0], v0) if t[0] > 0 else v0]
        for dt in dts:
            vs.append(expm_multiply(L * dt, vs[-1]))
        V = np.array(vs)
    rows, states, max_trace_err = [], [], 0.0
    for i in range(t.size):
        r = V[i].reshape(N, N, order="F")
        max_trace_err = max(max_trace_err, guard(r, tol, float(t[i])))
        rows.append(measure_dm(ops, r))
        if store_states:
            states.append(r.copy())
    return Solution(
        times=t,
        expect=as_arrays(rows),
        states=np.array(states) if store_states else None,
        solver="sparse",
        stats={
            "N": N,
            "nnz_liouvillian": int(L.nnz),
            "max_trace_error": max_trace_err,
            "wall_time_s": time.perf_counter() - t_start,
        },
    )
