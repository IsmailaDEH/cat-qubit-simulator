"""Interface en ligne de commande ``catqubit`` (aucun calcul ici).

Codes de sortie : 0 succès · 1 erreur interne · 2 entrée invalide (configuration,
options, dossier) · 3 échec numérique (troncature, instabilité) · 130 interruption.
Les résultats (chemins, tableaux) vont sur stdout, les messages sur stderr.
"""

from __future__ import annotations

import itertools
import json
import logging
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar

import click
import numpy as np

from . import __version__
from .config import SimulationConfig, apply_overrides, dump_yaml, parse_config, read_config_file
from .errors import CatQubitError, ConfigError
from .logs import FileLog, setup_console

log = logging.getLogger("catqubit.cli")
F = TypeVar("F", bound=Callable[..., Any])

EXIT_INTERRUPTED = 130


def handle_errors(func: F) -> F:
    """Transforme les exceptions connues en message clair et code de sortie."""

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except CatQubitError as exc:
            click.echo(f"Erreur : {exc}", err=True)
            sys.exit(exc.exit_code)
        except KeyboardInterrupt:
            click.echo("Interrompu : aucun résultat partiel n'a été conservé.", err=True)
            sys.exit(EXIT_INTERRUPTED)
        except click.exceptions.ClickException:
            raise
        except Exception as exc:  # erreur inattendue : trace complète en mode -vv seulement
            log.debug("Trace :\n%s", traceback.format_exc())
            click.echo(f"Erreur interne inattendue ({type(exc).__name__}) : {exc}", err=True)
            sys.exit(1)

    return wrapper  # type: ignore[return-value]


def _load(config: Path, overrides: tuple[str, ...], seed: int | None = None) -> SimulationConfig:
    data = apply_overrides(read_config_file(config), list(overrides))
    if seed is not None:
        data["seed"] = seed
    return parse_config(data)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="catqubit")
@click.option("-v", "--verbose", count=True, help="Plus de messages (-v : progression, -vv : débogage).")
@click.option("-q", "--quiet", is_flag=True, help="N'afficher que les erreurs.")
def main(verbose: int, quiet: bool) -> None:
    """Simulation de qubits de chat bosoniques (Lindblad, RK4, trajectoires quantiques)."""
    setup_console(verbose, quiet)


# --------------------------------------------------------------------------- #
CONFIG_ARG = click.argument("config", type=click.Path(dir_okay=False, path_type=Path))
SET_OPT = click.option(
    "--set",
    "overrides",
    multiple=True,
    metavar="CLE=VALEUR",
    help="Surcharge un paramètre, ex. --set system.alpha=2.5 (répétable).",
)


@main.command()
@CONFIG_ARG
@SET_OPT
@handle_errors
def validate(config: Path, overrides: tuple[str, ...]) -> None:
    """Vérifie une configuration sans lancer de calcul et affiche sa version résolue."""
    from .core.diagnostics import check_truncation
    from .runner import build_problem, check_resources, estimate_memory_gb

    cfg = _load(config, overrides).resolved()
    spec, _, _ = build_problem(cfg)
    if cfg.tolerances.tail is not None and spec.alpha > 0:
        check_truncation(spec.N, spec.alpha, tol=cfg.tolerances.tail)
    mem = estimate_memory_gb(cfg, spec.N)
    click.echo(dump_yaml(cfg), nl=False)
    click.echo(f"# OK : N = {spec.N}, mémoire estimée {mem:.3f} Go", err=True)
    check_resources(cfg, spec.N)


@main.command()
@CONFIG_ARG
@SET_OPT
@click.option("-o", "--output", type=click.Path(file_okay=False, path_type=Path), help="Dossier du run.")
@click.option(
    "--runs-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("runs"),
    show_default=True,
    help="Dossier parent si -o n'est pas donné.",
)
@click.option("--seed", type=click.IntRange(min=0), help="Remplace la graine de la configuration.")
@click.option("--force", is_flag=True, help="Remplace un run existant de même nom.")
@click.option("--no-plots", is_flag=True, help="Ne génère pas les figures.")
@handle_errors
def run(
    config: Path,
    overrides: tuple[str, ...],
    output: Path | None,
    runs_dir: Path,
    seed: int | None,
    force: bool,
    no_plots: bool,
) -> None:
    """Lance une simulation et écrit ses résultats ; affiche le chemin du run sur stdout."""
    cfg = _load(config, overrides, seed)
    path = execute(cfg, output or runs_dir / _run_name(cfg), force=force, plots=not no_plots)
    click.echo(str(path))


def _run_name(cfg: SimulationConfig) -> str:
    from .storage import default_run_name

    return default_run_name(cfg)


def execute(cfg: SimulationConfig, target: Path, *, force: bool = False, plots: bool = True) -> Path:
    """Simulation + écriture atomique du dossier de run (avec journal JSON lines)."""
    from .runner import run_simulation
    from .storage import atomic_run_dir, write_results

    with atomic_run_dir(target, force=force) as tmp, FileLog(tmp / "run.log"):
        log.info("Run → %s", target, extra={"event": "run", "target": str(target)})
        result = run_simulation(cfg)
        write_results(result, tmp)
        if plots and cfg.output.plots:
            _make_plots(tmp)
    return target.resolve()


def _make_plots(run_dir: Path) -> None:
    from .plotting import plot_run

    plot_run(run_dir)


# --------------------------------------------------------------------------- #
def parse_param(spec: str) -> tuple[str, list[Any]]:
    """``cle=debut:fin:nombre`` (linspace) ou ``cle=v1,v2,...`` (valeurs YAML)."""
    import yaml

    if "=" not in spec:
        raise ConfigError(f"--param '{spec}' : format attendu cle=debut:fin:nombre ou cle=v1,v2,…")
    key, raw = spec.split("=", 1)
    key = key.strip()
    if ":" in raw and raw.count(":") != 2:  # « 1:2 » serait lu 62 en YAML 1.1 (sexagésimal)
        raise ConfigError(f"--param '{spec}' : intervalle invalide (debut:fin:nombre).")
    if raw.count(":") == 2:
        try:
            a, b, n = raw.split(":")
            n_i = int(n)
            if n_i < 1:
                raise ValueError
            return key, [float(x) for x in np.linspace(float(a), float(b), n_i)]
        except ValueError:
            raise ConfigError(f"--param '{spec}' : intervalle invalide (debut:fin:nombre).") from None
    values = [yaml.safe_load(v) for v in raw.split(",") if v.strip()]
    if not values:
        raise ConfigError(f"--param '{spec}' : aucune valeur.")
    return key, values


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[f"{prefix}{k}"] = v
    return out


@main.command()
@CONFIG_ARG
@SET_OPT
@click.option(
    "-p",
    "--param",
    "params",
    multiple=True,
    required=True,
    help="Paramètre balayé : cle=debut:fin:nombre ou cle=v1,v2 (répétable : produit cartésien).",
)
@click.option("-o", "--output", type=click.Path(file_okay=False, path_type=Path), help="Dossier du balayage.")
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("runs"))
@click.option("--force", is_flag=True, help="Remplace un balayage existant de même nom.")
@click.option("--no-plots", is_flag=True, help="Ne génère pas les figures des points.")
@handle_errors
def sweep(
    config: Path,
    overrides: tuple[str, ...],
    params: tuple[str, ...],
    output: Path | None,
    runs_dir: Path,
    force: bool,
    no_plots: bool,
) -> None:
    """Balayage paramétrique : un run par point et un tableau de synthèse sweep.parquet."""
    import pandas as pd

    from .runner import run_simulation
    from .storage import MARKER, atomic_run_dir, write_json, write_results

    base = apply_overrides(read_config_file(config), list(overrides))
    axes = [parse_param(p) for p in params]
    keys = [k for k, _ in axes]
    grid = list(itertools.product(*[v for _, v in axes]))
    # validation de tous les points avant tout calcul
    cfgs = [
        parse_config(apply_overrides(base, [f"{k}={json.dumps(v)}" for k, v in zip(keys, pt, strict=True)]))
        for pt in grid
    ]
    name = cfgs[0].name
    target = output or runs_dir / f"{name}-sweep-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    rows = []
    with atomic_run_dir(target, force=force) as tmp, FileLog(tmp / "sweep.log"):
        for i, (pt, cfg) in enumerate(zip(grid, cfgs, strict=True)):
            click.echo(
                f"[{i + 1}/{len(grid)}] " + ", ".join(f"{k}={v}" for k, v in zip(keys, pt, strict=True)),
                err=True,
            )
            point_dir = tmp / f"point-{i:03d}"
            point_dir.mkdir()
            with FileLog(point_dir / "run.log"):
                result = run_simulation(cfg)
                write_results(result, point_dir)
                if not no_plots and cfg.output.plots:
                    _make_plots(point_dir)
            row: dict[str, Any] = {"point": i, **dict(zip(keys, pt, strict=True))}
            row.update(_flatten(result.summary))
            rows.append(row)
        table = pd.DataFrame(rows)
        table.to_parquet(tmp / "sweep.parquet", index=False)
        write_json(tmp / "sweep.json", {"parameters": keys, "points": len(grid), "base_config": str(config)})
        write_json(tmp / MARKER, {"kind": "sweep", "catqubit_version": __version__, "argv": sys.argv})
        if not no_plots:
            from .plotting import plot_sweep

            plot_sweep(tmp)
    click.echo(str(target.resolve()))


# --------------------------------------------------------------------------- #
def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return "—" if v is None else str(v)


@main.command()
@click.argument("run_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Affiche summary.json brut.")
@handle_errors
def show(run_dir: Path, as_json: bool) -> None:
    """Affiche la synthèse d'un run (ou le tableau d'un balayage)."""
    if (run_dir / "sweep.parquet").is_file():
        import pandas as pd

        df = pd.read_parquet(run_dir / "sweep.parquet")
        click.echo(df.to_json(orient="records", indent=2) if as_json else df.to_string(index=False))
        return
    from .storage import read_run

    r = read_run(run_dir)
    if as_json:
        click.echo(json.dumps(r.summary, indent=2, ensure_ascii=False))
        return
    s, c = r.summary, r.config
    click.echo(f"Run        : {r.path}")
    click.echo(f"Nom        : {c.name}   méthode : {s['method']}   N = {s['N']}   graine : {s['seed']}")
    sy = c.system
    click.echo(
        f"Système    : α = {sy.alpha}, K = {sy.K}, κ₂ = {sy.kappa2}, κ₁ = {sy.kappa1}, "
        f"κ_φ = {sy.kappa_phi}, n_th = {sy.n_th}, ε_Z = {sy.eps_z}"
    )
    duree = _fmt(s.get("wall_time_s"))
    click.echo(f"État init. : {c.initial_state.kind}   t ∈ [0, {s['t_final']}]   durée {duree} s")
    click.echo("Observables (initial → final) :")
    for k in s["final"]:
        se = s.get("final_stderr", {}).get(k)
        extra = f" ± {se:.2g}" if se is not None else ""
        click.echo(f"  {k:<8} {_fmt(s['initial'][k]):>12} → {_fmt(s['final'][k])}{extra}")
    if s.get("rates"):
        click.echo("Taux :")
        for k, v in s["rates"].items():
            click.echo(f"  {k:<28} {_fmt(v)}")
    if s.get("jumps", {}).get("channels"):
        click.echo("Sauts moyens par trajectoire :")
        for ch, m in zip(s["jumps"]["channels"], s["jumps"]["mean_per_trajectory"], strict=True):
            click.echo(f"  {ch:<14} {m:.4g}")


@main.command()
@click.argument("run_dir", type=click.Path(file_okay=False, path_type=Path))
@handle_errors
def plot(run_dir: Path) -> None:
    """(Re)génère les figures d'un run ou d'un balayage ; affiche leurs chemins."""
    from .plotting import plot_run, plot_sweep
    from .storage import RunDirError, is_run_dir

    if (run_dir / "sweep.parquet").is_file():
        paths = plot_sweep(run_dir)
    elif is_run_dir(run_dir):
        paths = plot_run(run_dir)
    else:
        raise RunDirError(f"{run_dir} n'est ni un run ni un balayage catqubit.")
    for p in paths:
        click.echo(str(p))


@main.command()
@click.option("--quick", is_flag=True, help="Petites tailles seulement (~30 s).")
@click.option(
    "-o",
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("benchmarks/results"),
    show_default=True,
)
@click.option(
    "--profile",
    "profile_method",
    type=click.Choice(["exact", "sparse", "rk4", "mcwf"]),
    help="Profil cProfile.",
)
@click.option("--no-parallel", is_flag=True, help="Ne mesure pas l'accélération du Monte-Carlo parallèle.")
@handle_errors
def bench(quick: bool, output: Path, profile_method: str | None, no_parallel: bool) -> None:
    """Mesure temps, mémoire et scaling en N de chaque solveur ; écrit CSV, JSON et figure."""
    import pandas as pd

    from . import benchmark
    from .plotting import fig_scaling, save_figure
    from .storage import write_json

    Ns = [8, 12, 16, 20, 25, 30] if quick else [8, 12, 16, 20, 25, 30, 35, 40, 50, 60, 80, 100]
    output.mkdir(parents=True, exist_ok=True)
    click.echo(f"Scaling N = {Ns} …", err=True)
    rows = benchmark.scaling(Ns, n_traj=50 if quick else 100, repeat=1 if quick else 3)
    table = pd.DataFrame(rows)
    table.to_csv(output / "scaling.csv", index=False)
    result: dict[str, Any] = {"exponents": benchmark.fitted_exponents(rows), "quick": quick}
    if not no_parallel:
        click.echo("Monte-Carlo parallèle …", err=True)
        result["parallel"] = benchmark.parallel_speedup(n_traj=400 if quick else 2000)
    if profile_method:
        text = benchmark.profile(profile_method, 20 if quick else 35)
        (output / f"profile_{profile_method}.txt").write_text(text, encoding="utf-8")
    write_json(output / "summary.json", result)
    save_figure(fig_scaling(table), output / "scaling.png")
    click.echo(table.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    click.echo(
        "Exposants (temps ∝ N^p) : " + ", ".join(f"{k} {v:.2f}" for k, v in result["exponents"].items())
    )
    for r in result.get("parallel", []):
        click.echo(
            f"n_jobs={r['n_jobs']} : {r['time_s']:.2f} s, ×{r['speedup']:.2f}, "
            f"identique={r['identical_to_sequential']}"
        )
    click.echo(str(output.resolve()))


@main.command(name="list")
@click.argument("root", type=click.Path(file_okay=False, path_type=Path), default=Path("runs"))
@handle_errors
def list_cmd(root: Path) -> None:
    """Liste les runs complets sous ROOT (défaut : runs/)."""
    from .storage import list_runs

    paths = list_runs(root)
    if not paths:
        click.echo(f"Aucun run dans {root}.", err=True)
        return
    click.echo(f"{'méthode':<7} {'N':>4} {'t_final':>8} {'durée (s)':>10}  chemin")
    for p in paths:
        try:
            meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
            if meta.get("kind") == "sweep":
                click.echo(f"{'sweep':<7} {'':>4} {'':>8} {'':>10}  {p}")
                continue
            s = json.loads((p / "summary.json").read_text(encoding="utf-8"))
            click.echo(
                f"{s['method']:<7} {s['N']:>4} {s['t_final']:>8.4g} {s.get('wall_time_s', 0):>10.3g}  {p}"
            )
        except (OSError, KeyError, ValueError):
            click.echo(f"{'?':<7} {'':>4} {'':>8} {'':>10}  {p} (illisible)")


if __name__ == "__main__":  # pragma: no cover
    main()
