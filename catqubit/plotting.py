"""Figures diagnostiques (matplotlib, backend Agg, aucune fenêtre).

Les fonctions ``fig_*`` construisent une figure à partir de données ; ``plot_run``
et ``plot_sweep`` lisent un dossier de résultats et écrivent ``figures/*.png``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .core.wigner import wigner

plt.rcParams.update({"font.size": 10, "figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})

LABELS = {
    "n": "⟨n⟩",
    "parity": "⟨Π⟩",
    "Z_L": "⟨Z_L⟩",
    "X_L": "⟨X_L⟩",
    "purity": "Tr ρ²",
}


def save_figure(fig: Figure, path: Path) -> Path:
    """Enregistre et ferme une figure."""
    return _save(fig, path)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
def fig_timeseries(ts: pd.DataFrame, summary: dict[str, Any], title: str = "") -> Figure:
    """Observables en fonction du temps (bandes ±2σ pour le Monte-Carlo)."""
    keys = [k for k in LABELS if k in ts.columns and not np.allclose(ts[k], ts[k].iloc[0], atol=1e-12)]
    keys = keys or [k for k in LABELS if k in ts.columns][:1]
    fig, axes = plt.subplots(
        1, len(keys), figsize=(3.6 * len(keys), 3.2), constrained_layout=True, squeeze=False
    )
    t = ts["t"].to_numpy()
    for ax, k in zip(axes[0], keys, strict=True):
        y = ts[k].to_numpy()
        ax.plot(t, y, color="C0", lw=1.6)
        if f"{k}_stderr" in ts.columns:
            se = ts[f"{k}_stderr"].to_numpy()
            ax.fill_between(t, y - 2 * se, y + 2 * se, color="C0", alpha=0.25, lw=0, label="±2σ")
            ax.legend(loc="best", fontsize=8)
        ax.set(xlabel="t", title=LABELS[k])
    if title:
        fig.suptitle(title)
    return fig


def fig_decay(ts: pd.DataFrame, summary: dict[str, Any]) -> Figure | None:
    """|⟨Z_L⟩| et |⟨Π⟩ − ⟨Π⟩∞| en échelle log, avec exponentielles des taux ajustés et spectraux."""
    rates = summary.get("rates", {})
    panels = []
    if rates.get("Gamma_X_fit") is not None:
        panels.append(("Z_L", 0.0, "X"))
    if rates.get("Gamma_Z_fit") is not None:
        panels.append(("parity", rates.get("parity_steady_state", 0.0), "Z"))
    if not panels:
        return None
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.6 * len(panels), 3.4), constrained_layout=True, squeeze=False
    )
    t = ts["t"].to_numpy()
    for ax, (k, yinf, a) in zip(axes[0], panels, strict=True):
        d = np.abs(ts[k].to_numpy() - yinf)
        ax.semilogy(t, d, "o", ms=3, color="C0", label="simulation")
        i0 = len(t) // 2
        for key, style, lab in (
            (f"Gamma_{a}_fit", "-", "ajustement"),
            (f"Gamma_{a}_spectral", "--", "spectre ℒ"),
        ):
            g = rates.get(key)
            if g:
                ax.semilogy(
                    t, d[i0] * np.exp(-g * (t - t[i0])), style, color="k", lw=1, label=f"{lab} Γ = {g:.4g}"
                )
        ax.set(xlabel="t", ylabel=f"|{LABELS[k]} − y∞|", title=f"Décroissance Γ_{a}")
        ax.legend(fontsize=8)
    return fig


def fig_jumps(jumps: pd.DataFrame, n_traj: int, t_final: float) -> Figure:
    """Distribution du nombre de sauts par trajectoire et des instants de saut, par canal."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    channels = list(pd.unique(jumps["channel"])) if len(jumps) else []
    for i, ch in enumerate(channels):
        sub = jumps[jumps["channel"] == ch]
        counts = np.bincount(sub["trajectory"].to_numpy(), minlength=n_traj)
        bins = np.arange(counts.max() + 2) - 0.5
        axes[0].hist(counts, bins=bins, alpha=0.6, color=f"C{i}", label=str(ch))
        axes[1].hist(sub["t"], bins=30, range=(0, t_final), alpha=0.6, color=f"C{i}", label=str(ch))
    axes[0].set(xlabel="nombre de sauts par trajectoire", ylabel="trajectoires", title="Comptage")
    axes[1].set(xlabel="instant du saut", ylabel="sauts", title="Instants des sauts")
    for ax in axes:
        if channels:
            ax.legend(fontsize=8)
    return fig


def fig_wigner_snapshots(t: np.ndarray, rho: np.ndarray, n_snap: int = 3, extent: float = 4.0) -> Figure:
    """Fonction de Wigner à quelques instants (premier, milieu, dernier)."""
    idx = np.unique(np.linspace(0, len(t) - 1, n_snap).round().astype(int))
    g = np.linspace(-extent, extent, 121)
    fig, axes = plt.subplots(
        1, len(idx), figsize=(3.4 * len(idx), 3.2), constrained_layout=True, squeeze=False
    )
    im = None
    for ax, i in zip(axes[0], idx, strict=True):
        W = wigner(rho[i], g, g)
        im = ax.contourf(g, g, W, levels=50, cmap="RdBu_r", vmin=-1 / np.pi, vmax=1 / np.pi)
        ax.set(title=f"t = {t[i]:.3g}", xlabel="x", ylabel="p", aspect="equal")
        ax.grid(False)
    assert im is not None
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, label="W(x, p)")
    return fig


def fig_sweep(table: pd.DataFrame, param: str) -> Figure:
    """Grandeurs finales et taux en fonction du premier paramètre balayé."""
    cols = [c for c in table.columns if c.startswith("final.") and not c.endswith("_stderr")]
    rate_cols = [
        c for c in table.columns if c.startswith("rates.Gamma_") and not c.endswith(("stderr", "note"))
    ]
    rate_cols = [c for c in rate_cols if pd.api.types.is_numeric_dtype(table[c]) and table[c].notna().any()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    x = table[param].to_numpy(dtype=float)
    order = np.argsort(x)
    for c in cols:
        axes[0].plot(x[order], table[c].to_numpy()[order], "o-", ms=3, label=c.removeprefix("final."))
    axes[0].set(xlabel=param, title="Valeurs finales")
    axes[0].legend(fontsize=8)
    for c in rate_cols:
        y = table[c].to_numpy(dtype=float)[order]
        if np.all(y[np.isfinite(y)] > 0):
            axes[1].semilogy(x[order], y, "o-", ms=3, label=c.removeprefix("rates."))
    axes[1].set(xlabel=param, title="Taux")
    if rate_cols:
        axes[1].legend(fontsize=8)
    return fig


def fig_scaling(table: pd.DataFrame) -> Figure:
    """Temps et pic mémoire en fonction de N, par méthode (échelles log)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    for i, (m, sub) in enumerate(table.groupby("method")):
        sub = sub.sort_values("N")
        axes[0].loglog(sub["N"], sub["time_s"], "o-", ms=3, color=f"C{i}", label=str(m))
        if "peak_mb" in sub:
            axes[1].loglog(sub["N"], sub["peak_mb"], "o-", ms=3, color=f"C{i}", label=str(m))
    axes[0].set(xlabel="troncature N", ylabel="temps (s)", title="Temps de calcul")
    axes[1].set(xlabel="troncature N", ylabel="pic mémoire (Mo)", title="Mémoire")
    axes[0].legend(fontsize=8)
    return fig


# --------------------------------------------------------------------------- #
def plot_run(run_dir: str | Path) -> list[Path]:
    """Écrit les figures diagnostiques d'un run dans ``<run>/figures/``."""
    import h5py

    from .storage import read_run

    run = read_run(run_dir)
    out = Path(run_dir) / "figures"
    title = f"{run.config.name} ({run.summary['method']}, N = {run.summary['N']})"
    paths = [_save(fig_timeseries(run.timeseries, run.summary, title), out / "observables.png")]
    dec = fig_decay(run.timeseries, run.summary)
    if dec is not None:
        paths.append(_save(dec, out / "decroissance.png"))
    if run.jumps is not None:
        fig = fig_jumps(run.jumps, run.config.solver.n_traj, run.config.time.t_final)
        paths.append(_save(fig, out / "sauts.png"))
    states = Path(run_dir) / "states.h5"
    if states.is_file():
        with h5py.File(states) as h:
            t, rho = h["t"][()], h["rho"][()]
        paths.append(_save(fig_wigner_snapshots(t, rho), out / "wigner.png"))
    return paths


def plot_sweep(sweep_dir: str | Path) -> list[Path]:
    """Figure de synthèse d'un balayage (premier paramètre en abscisse)."""
    import json

    d = Path(sweep_dir)
    table = pd.read_parquet(d / "sweep.parquet")
    params = json.loads((d / "sweep.json").read_text(encoding="utf-8"))["parameters"]
    return [_save(fig_sweep(table, params[0]), d / "figures" / "balayage.png")]
