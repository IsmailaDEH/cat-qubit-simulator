"""Trajectoires quantiques Monte-Carlo (dépliement en sauts), docs/modele.md §9.

Méthode du temps d'attente : propagation exacte par e^{−iH_eff Δt} entre instants
de sortie, instant de saut localisé par la méthode de Brent. Le processus est
exact en loi ; l'écart à l'équation de Lindblad est purement statistique.
"""

from __future__ import annotations

import itertools
import os
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from ..._types import CArray, FArray
from ...errors import ConfigError, NumericalInstabilityError, TruncationError
from ..diagnostics import check_density_matrix
from ..models import SystemSpec
from ..observables import standard_observables
from .base import Solution, Tolerances, validate_times

BRENT_XTOL = 1e-12
TAIL_KEY = "_tail"
_BLAS_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass
class MCSolution(Solution):
    """Résultat Monte-Carlo : moyennes, erreurs types et statistiques de sauts.

    Attributes:
        stderr: erreur type de chaque observable (σ̂/√M) à chaque instant.
        n_traj: nombre de trajectoires M.
        seed: graine maître.
        jump_counts: nombre de sauts par trajectoire et par canal, shape (M, n_canaux).
        jump_channels: noms des canaux (ordre des colonnes de ``jump_counts``).
        jump_times: instants de saut, une liste par trajectoire.
        jump_kinds: indice de canal de chaque saut, une liste par trajectoire.
        samples: observables de chaque trajectoire, shape (M, len(times)) par clé
            (si ``store_samples``).
    """

    stderr: dict[str, FArray] = field(default_factory=dict)
    n_traj: int = 0
    seed: int | None = None
    jump_counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=int))
    jump_channels: list[str] = field(default_factory=list)
    jump_times: list[list[float]] = field(default_factory=list)
    jump_kinds: list[list[int]] = field(default_factory=list)
    samples: dict[str, FArray] | None = None


@dataclass(frozen=True)
class _Problem:
    """Données partagées par toutes les trajectoires (lecture seule)."""

    Heff: CArray
    c_ops: tuple[CArray, ...]
    obs_names: tuple[str, ...]
    obs_ops: tuple[CArray, ...]
    times: FArray
    U_step: CArray | None  # propagateur de l'intervalle de sortie si grille uniforme
    init_states: CArray  # vecteurs propres de ρ₀ (colonnes)
    init_probs: FArray


def _propagator(Heff: CArray, dt: float) -> CArray:
    out: CArray = la.expm(-1j * Heff * dt)
    return out


def build_problem(spec: SystemSpec, rho0: CArray, times: FArray, tol: Tolerances) -> _Problem:
    """Prépare H_eff, propagateurs, observables et décomposition de l'état initial."""
    N = spec.N
    r = np.asarray(rho0, dtype=complex)
    if r.ndim == 1:
        if r.shape != (N,):
            raise ConfigError(f"État initial de taille {r.shape}, attendu ({N},).")
        nrm = np.linalg.norm(r)
        if not np.isfinite(nrm) or abs(nrm - 1) > 1e-8:
            raise NumericalInstabilityError(f"État initial non normé (‖ψ‖ = {nrm:.6g}).")
        init_states, init_probs = r.reshape(N, 1), np.array([1.0])
    else:
        if r.shape != (N, N):
            raise ConfigError(f"État initial de forme {r.shape}, attendu ({N}, {N}).")
        if tol.check:
            check_density_matrix(r, tol=max(tol.invariant, 1e-10), tail_tol=tol.tail)
        w, v = np.linalg.eigh(0.5 * (r + r.conj().T))
        keep = w > 1e-14
        init_states, init_probs = v[:, keep], w[keep] / w[keep].sum()
    H = spec.hamiltonian()
    c_ops = tuple(spec.jump_operators())
    Heff = H - 0.5j * sum((c.conj().T @ c for c in c_ops), np.zeros_like(H))
    dts = np.diff(times)
    uniform = dts.size > 0 and np.allclose(dts, dts[0], rtol=1e-12, atol=0.0)
    obs = standard_observables(spec)
    tail = np.zeros((N, N), dtype=complex)
    tail[-2:, -2:] = np.eye(2)  # population des 2 derniers niveaux (contrôle de troncature)
    obs[TAIL_KEY] = tail
    return _Problem(
        Heff=Heff,
        c_ops=c_ops,
        obs_names=tuple(obs),
        obs_ops=tuple(obs.values()),
        times=times,
        U_step=_propagator(Heff, float(dts[0])) if uniform else None,
        init_states=init_states,
        init_probs=init_probs,
    )


def _measure(prob: _Problem, psi: CArray) -> FArray:
    return np.array([np.real(np.vdot(psi, o @ psi)) for o in prob.obs_ops])


def run_trajectory(prob: _Problem, rng: np.random.Generator) -> tuple[FArray, list[float], list[int]]:
    """Une trajectoire : observables (len(times), n_obs), instants et canaux des sauts."""
    t = prob.times
    k0 = 0 if prob.init_probs.size == 1 else int(rng.choice(prob.init_probs.size, p=prob.init_probs))
    psi = prob.init_states[:, k0].astype(complex)
    r = rng.random()
    jt: list[float] = []
    jk: list[int] = []
    out = np.empty((t.size, len(prob.obs_ops)))

    def evolve(psi: CArray, t0: float, t1: float, U: CArray | None) -> CArray:
        """Propage ψ non normalisé de t0 à t1 en appliquant les sauts rencontrés."""
        nonlocal r
        while True:
            Ufull = U if U is not None else _propagator(prob.Heff, t1 - t0)
            nxt = Ufull @ psi
            if np.vdot(nxt, nxt).real > r or not prob.c_ops:
                return nxt

            # saut dans ]t0, t1] : racine de ‖e^{−iH_eff s} ψ‖² − r (monotone)
            def g(s: float, psi: CArray = psi, target: float = r) -> float:
                v = _propagator(prob.Heff, s) @ psi
                return float(np.vdot(v, v).real) - target

            s = brentq(g, 0.0, t1 - t0, xtol=BRENT_XTOL) if g(0.0) > 0 else 0.0
            psi = _propagator(prob.Heff, s) @ psi
            psi = psi / np.linalg.norm(psi)
            weights = np.array([np.vdot(c @ psi, c @ psi).real for c in prob.c_ops])
            k = int(rng.choice(len(prob.c_ops), p=weights / weights.sum()))
            psi = prob.c_ops[k] @ psi
            psi = psi / np.linalg.norm(psi)
            t0 = t0 + s
            jt.append(t0)
            jk.append(k)
            r = rng.random()
            U = None  # intervalle restant non standard

    if t[0] > 0:
        psi = evolve(psi, 0.0, float(t[0]), None)
    out[0] = _measure(prob, psi / np.linalg.norm(psi))
    for i in range(1, t.size):
        psi = evolve(psi, float(t[i - 1]), float(t[i]), prob.U_step)
        nrm = np.linalg.norm(psi)
        if not np.isfinite(nrm) or nrm == 0:
            raise NumericalInstabilityError(f"t = {t[i]:.6g} : norme de trajectoire invalide ({nrm}).")
        out[i] = _measure(prob, psi / nrm)
    return out, jt, jk


def spawn_generators(seed: int | None, n_traj: int) -> list[np.random.Generator]:
    """Un générateur PCG64 indépendant par trajectoire (SeedSequence.spawn)."""
    return [np.random.Generator(np.random.PCG64(s)) for s in np.random.SeedSequence(seed).spawn(n_traj)]


_Chunk = tuple[FArray, list[list[float]], list[list[int]]]


def _run_chunk(prob: _Problem, seqs: list[np.random.SeedSequence]) -> _Chunk:
    """Exécute un lot de trajectoires (fonction de niveau module : sérialisable pour les processus)."""
    data = np.empty((len(seqs), prob.times.size, len(prob.obs_ops)))
    jts: list[list[float]] = []
    jks: list[list[int]] = []
    for i, sq in enumerate(seqs):
        data[i], jt, jk = run_trajectory(prob, np.random.Generator(np.random.PCG64(sq)))
        jts.append(jt)
        jks.append(jk)
    return data, jts, jks


def _run_all(prob: _Problem, seed: int | None, n_traj: int, n_jobs: int) -> _Chunk:
    """Toutes les trajectoires, en séquentiel ou réparties sur ``n_jobs`` processus (§10.3).

    La trajectoire i utilise toujours SeedSequence(seed).spawn(n_traj)[i] : le résultat
    est identique bit à bit quel que soit ``n_jobs``.
    """
    seqs = np.random.SeedSequence(seed).spawn(n_traj)
    if n_jobs <= 1 or n_traj < 2 * n_jobs:
        # BLAS mono-thread aussi en séquentiel : les produits N × N sont trop petits pour
        # amortir les threads (mesuré à N = 80 : 188 s multi-thread contre 6,3 s), et
        # l'arithmétique est alors celle des processus fils.
        with threadpool_limits(limits=1, user_api="blas"):
            return _run_chunk(prob, seqs)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    bounds = np.linspace(0, n_traj, n_jobs + 1).round().astype(int)
    chunks = [seqs[a:b] for a, b in itertools.pairwise(bounds) if b > a]
    # BLAS mono-thread dans les processus fils (hérité de l'environnement au démarrage) :
    # sans cela, n_jobs × n_cœurs threads OpenBLAS se disputent les cœurs (mesuré : blocage).
    saved = {k: os.environ.get(k) for k in _BLAS_VARS}
    os.environ.update(dict.fromkeys(_BLAS_VARS, "1"))
    try:
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(_run_chunk, [prob] * len(chunks), chunks))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    data = np.concatenate([p[0] for p in parts])
    return data, [j for p in parts for j in p[1]], [k for p in parts for k in p[2]]


def solve_mcwf(
    spec: SystemSpec,
    rho0: CArray,
    times: FArray | list[float],
    *,
    n_traj: int = 500,
    seed: int | None = 0,
    store_samples: bool = False,
    tol: Tolerances | None = None,
    n_jobs: int = 1,
) -> MCSolution:
    """Moyenne de ``n_traj`` trajectoires quantiques (graine maître ``seed``).

    Observables : celles de :func:`standard_observables` (n, Π, Z_L, X_L). La pureté
    Tr ρ² n'est pas une moyenne d'observable sur les trajectoires (chacune est
    pure) : elle n'est pas estimée ici. ``n_jobs`` > 1 répartit les trajectoires sur
    plusieurs processus sans changer le résultat (§10.3).
    """
    if not isinstance(n_traj, (int, np.integer)) or n_traj < 2:
        raise ConfigError(f"n_traj doit être un entier ≥ 2 (reçu {n_traj!r}).")
    tol = tol or Tolerances()
    t = validate_times(times)
    prob = build_problem(spec, rho0, t, tol)
    if not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1:
        raise ConfigError(f"n_jobs doit être un entier ≥ 1 (reçu {n_jobs!r}).")
    t_start = time.perf_counter()
    data, jts, jks = _run_all(prob, seed, n_traj, int(n_jobs))
    n_ch = len(prob.c_ops)
    counts = np.zeros((n_traj, n_ch), dtype=int)
    if n_ch:
        for i, jk in enumerate(jks):
            counts[i] = np.bincount(jk, minlength=n_ch)
    sol = assemble(spec, prob, data, counts, jts, jks, seed, store_samples, time.perf_counter() - t_start)
    check_tail(sol, tol)
    return sol


def check_tail(sol: MCSolution, tol: Tolerances) -> None:
    """Contrôle a posteriori de la troncature sur la population moyenne des derniers niveaux."""
    tail = sol.expect.pop(TAIL_KEY)
    sol.stderr.pop(TAIL_KEY)
    if sol.samples is not None:
        sol.samples.pop(TAIL_KEY)
    sol.stats["max_tail_population"] = float(tail.max())
    if tol.check and tol.tail is not None and tail.max() > tol.tail:
        i = int(tail.argmax())
        raise TruncationError(
            f"t = {sol.times[i]:.6g} : population {tail[i]:.2e} sur les derniers niveaux de Fock "
            f"(> {tol.tail:.0e}) : augmenter N."
        )


def assemble(
    spec: SystemSpec,
    prob: _Problem,
    data: FArray,
    counts: np.ndarray,
    jts: list[list[float]],
    jks: list[list[int]],
    seed: int | None,
    store_samples: bool,
    wall: float,
) -> MCSolution:
    """Réduit les trajectoires en moyennes et erreurs types."""
    M = data.shape[0]
    mean = data.mean(axis=0)
    se = data.std(axis=0, ddof=1) / np.sqrt(M)
    expect = {k: mean[:, j] for j, k in enumerate(prob.obs_names)}
    stderr = {k: se[:, j] for j, k in enumerate(prob.obs_names)}
    samples = {k: data[:, :, j].copy() for j, k in enumerate(prob.obs_names)} if store_samples else None
    return MCSolution(
        times=prob.times,
        expect=expect,
        states=None,
        solver="mcwf",
        stats={
            "N": spec.N,
            "n_traj": M,
            "mean_jumps_per_traj": float(counts.sum(axis=1).mean()) if counts.size else 0.0,
            "wall_time_s": wall,
        },
        stderr=stderr,
        n_traj=M,
        seed=seed,
        jump_counts=counts,
        jump_channels=spec.jump_labels(),
        jump_times=jts,
        jump_kinds=jks,
        samples=samples,
    )
