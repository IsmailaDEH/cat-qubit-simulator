"""Runge–Kutta d'ordre 4 à pas fixe sur la forme matricielle (docs/modele.md §8.2)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

import numpy as np

from ..._types import CArray, FArray
from ...errors import ConfigError
from ..models import SystemSpec
from ..observables import as_arrays, measure_dm, standard_observables
from .base import Solution, Tolerances, guard, validate_rho0, validate_times

log = logging.getLogger(__name__)

RK4_REAL_STABILITY = 2.785  # |hλ| max sur l'axe réel négatif


def spectral_bound(spec: SystemSpec) -> float:
    """Majorant Λ = 2‖H‖₂ + 2 Σ ‖L_k‖₂² du rayon spectral du liouvillien."""
    H = spec.hamiltonian()
    b = 2.0 * float(np.linalg.norm(H, 2))
    for c in spec.jump_operators():
        b += 2.0 * float(np.linalg.norm(c, 2)) ** 2
    return b


def stable_step(spec: SystemSpec, safety: float = 2.5) -> float:
    """Pas h = safety / Λ, garanti dans la région de stabilité de RK4."""
    lam = spectral_bound(spec)
    return math.inf if lam == 0 else safety / lam


def _rk4_step(f: Callable[[CArray], CArray], r: CArray, h: float) -> CArray:
    k1 = f(r)
    k2 = f(r + 0.5 * h * k1)
    k3 = f(r + 0.5 * h * k2)
    k4 = f(r + h * k3)
    out: CArray = r + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return out


def calibrate_step(
    f: Callable[[CArray], CArray], rho0: CArray, h_max: float, horizon: float, target: float
) -> tuple[float, float]:
    """Pas fixe h ≤ h_max tel que l'erreur globale estimée sur ``horizon`` soit ≤ ``target``.

    Erreur locale estimée par doublement de pas depuis ρ₀ (Richardson, ordre 4) :
    e(h) ≈ ‖Φ_h(ρ) − Φ_{h/2}∘Φ_{h/2}(ρ)‖_max / 15, erreur globale ≈ e(h) · horizon / h.
    Retourne (h, erreur globale estimée).
    """
    h = h_max
    for _ in range(40):
        full = _rk4_step(f, rho0, h)
        half = _rk4_step(f, _rk4_step(f, rho0, 0.5 * h), 0.5 * h)
        local = float(np.max(np.abs(full - half))) / 15.0
        glob = local * max(1.0, horizon / h)
        if glob <= target:
            return h, glob
        h *= 0.5
    return h, glob


def _rhs_factory(spec: SystemSpec) -> Callable[[CArray], CArray]:
    H = spec.hamiltonian()
    c_ops = spec.jump_operators()
    Heff = H - 0.5j * sum((c.conj().T @ c for c in c_ops), np.zeros_like(H))
    mHeff = -1j * Heff
    mHeff_dag = mHeff.conj().T  # = +i Heff†
    c_dag = [c.conj().T for c in c_ops]

    def f(rho: CArray) -> CArray:
        out = mHeff @ rho + rho @ mHeff_dag
        for c, cd in zip(c_ops, c_dag, strict=True):
            out += c @ rho @ cd
        return out

    return f


def solve_rk4(
    spec: SystemSpec,
    rho0: CArray,
    times: FArray | list[float],
    *,
    dt: float | None = None,
    target_error: float = 1e-9,
    store_states: bool = False,
    tol: Tolerances | None = None,
    observables: dict[str, CArray] | None = None,
) -> Solution:
    """Intègre dρ/dt = ℒρ par RK4 à pas fixe ≤ dt.

    Si ``dt`` est None, le pas est le plus grand pas stable (§8.2) réduit par
    doublement jusqu'à ce que l'erreur globale estimée soit ≤ ``target_error``.
    """
    tol = tol or Tolerances()
    t = validate_times(times)
    rho = validate_rho0(rho0, spec.N, tol)
    ops = observables if observables is not None else standard_observables(spec)
    lam = spectral_bound(spec)
    f = _rhs_factory(spec)
    est_err = None
    if dt is None:
        horizon = float(t[-1]) or 1.0
        h_max = min(stable_step(spec), horizon)  # inf si système trivial
        dt, est_err = calibrate_step(f, rho, h_max, horizon, target_error)
    elif not (dt > 0 and math.isfinite(dt)):
        raise ConfigError(f"Le pas de temps dt doit être > 0 (reçu {dt}).")
    elif dt * lam > RK4_REAL_STABILITY:
        log.warning(
            "Pas dt = %.3g au-delà du critère de stabilité garanti (dt·Λ = %.2f > %.2f).",
            dt,
            dt * lam,
            RK4_REAL_STABILITY,
        )
    t_start = time.perf_counter()

    def advance(r: CArray, span: float) -> tuple[CArray, int]:
        n = max(1, math.ceil(span / dt - 1e-12))
        h = span / n
        for _ in range(n):
            r = _rk4_step(f, r, h)
        return r, n

    n_steps = 0
    if t[0] > 0:
        rho, n = advance(rho, float(t[0]))
        n_steps += n
    rows, states, max_trace_err = [], [], 0.0
    for i in range(t.size):
        if i > 0:
            rho, n = advance(rho, float(t[i] - t[i - 1]))
            n_steps += n
        max_trace_err = max(max_trace_err, guard(rho, tol, float(t[i])))
        rows.append(measure_dm(ops, rho))
        if store_states:
            states.append(rho.copy())

    return Solution(
        times=t,
        expect=as_arrays(rows),
        states=np.array(states) if store_states else None,
        solver="rk4",
        stats={
            "N": spec.N,
            "dt_max": dt,
            "n_steps": n_steps,
            "rhs_evaluations": 4 * n_steps,
            "dt_times_bound": dt * lam,
            "estimated_global_error": est_err,
            "max_trace_error": max_trace_err,
            "wall_time_s": time.perf_counter() - t_start,
        },
    )
