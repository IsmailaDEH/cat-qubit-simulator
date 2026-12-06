"""Persistance des runs : dossier atomique, séries (Parquet/CSV), états (HDF5), JSON.

Structure d'un dossier de run ::

    <run>/
    ├── config.resolved.yaml   configuration complète (N résolu, valeurs par défaut)
    ├── metadata.json          versions, plateforme, commit git, graine, durée, commande
    ├── summary.json           synthèse (valeurs finales, taux, diagnostics)
    ├── timeseries.parquet     t, observables (et *_stderr pour mcwf)   [ou .csv]
    ├── jumps.parquet          sauts quantiques (mcwf) : trajectory, t, channel
    ├── states.h5              ρ(t) (option output.store_states)
    ├── samples.h5             observables par trajectoire (option output.store_samples)
    ├── run.log                journal JSON lines
    └── figures/               figures diagnostiques (phase 5)

Le dossier est d'abord écrit sous un nom temporaire puis renommé : un run
interrompu ne laisse jamais un dossier à moitié écrit sous son nom final.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from . import __version__
from .config import SimulationConfig, dump_yaml, parse_config
from .core.solvers.mcwf import MCSolution
from .errors import CatQubitError, ConfigError
from .runner import SimulationResult

MARKER = "metadata.json"  # présent dans tout dossier créé par catqubit


class RunDirError(CatQubitError):
    """Dossier de sortie inutilisable (existe déjà, illisible, non créé par catqubit)."""

    exit_code = 2


def default_run_name(cfg: SimulationConfig, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{cfg.name}-{now:%Y%m%d-%H%M%S}-{cfg.digest()}"


def is_run_dir(path: Path) -> bool:
    return (path / MARKER).is_file()


def git_commit() -> dict[str, Any]:
    """Commit et état du dépôt contenant le paquet (si disponible) ; jamais bloquant."""
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3
        )
        if head.returncode != 0:
            return {"commit": None}
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return {"commit": head.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None}


def build_metadata(result: SimulationResult, argv: list[str] | None = None) -> dict[str, Any]:
    import scipy

    return {
        "catqubit_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_digest": result.config.digest(),
        "seed": result.config.seed,
        "wall_time_s": result.wall_time_s,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "git": git_commit(),
        "argv": argv if argv is not None else sys.argv,
    }


@contextmanager
def atomic_run_dir(target: Path, force: bool = False) -> Iterator[Path]:
    """Fournit un dossier temporaire renommé en ``target`` à la sortie sans erreur.

    Si ``target`` existe : erreur, sauf ``force`` et ``target`` créé par catqubit
    (garde-fou : on ne supprime jamais un dossier inconnu).
    """
    target = target.resolve()
    if target.exists():
        if not force:
            raise RunDirError(f"Le dossier {target} existe déjà (utiliser --force pour le remplacer).")
        if not is_run_dir(target):
            raise RunDirError(f"Refus de remplacer {target} : ce n'est pas un dossier de run catqubit.")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent))
    try:
        yield tmp
        if target.exists():
            backup = target.with_name(f".{target.name}.old")
            os.replace(target, backup)
            os.replace(tmp, target)
            shutil.rmtree(backup)
        else:
            os.replace(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def timeseries_frame(result: SimulationResult) -> pd.DataFrame:
    sol = result.solution
    cols: dict[str, Any] = {"t": sol.times}
    for k, v in sol.expect.items():
        cols[k] = v
    if isinstance(sol, MCSolution):
        for k, v in sol.stderr.items():
            cols[f"{k}_stderr"] = v
    return pd.DataFrame(cols)


def jumps_frame(sol: MCSolution) -> pd.DataFrame:
    rows_i, rows_t, rows_c = [], [], []
    for i, (ts, ks) in enumerate(zip(sol.jump_times, sol.jump_kinds, strict=True)):
        rows_i += [i] * len(ts)
        rows_t += ts
        rows_c += [sol.jump_channels[k] for k in ks]
    return pd.DataFrame({"trajectory": rows_i, "t": rows_t, "channel": pd.Categorical(rows_c)})


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_results(result: SimulationResult, directory: Path, argv: list[str] | None = None) -> None:
    """Écrit tous les fichiers d'un run dans ``directory`` (supposé vide)."""
    cfg = result.config
    (directory / "config.resolved.yaml").write_text(dump_yaml(cfg), encoding="utf-8")
    write_json(directory / "summary.json", result.summary)
    df = timeseries_frame(result)
    if cfg.output.timeseries_format == "parquet":
        df.to_parquet(directory / "timeseries.parquet", index=False)
    else:
        df.to_csv(directory / "timeseries.csv", index=False)
    sol = result.solution
    if isinstance(sol, MCSolution):
        jf = jumps_frame(sol)
        if cfg.output.timeseries_format == "parquet":
            jf.to_parquet(directory / "jumps.parquet", index=False)
        else:
            jf.to_csv(directory / "jumps.csv", index=False)
        if sol.samples is not None:
            with h5py.File(directory / "samples.h5", "w") as h:
                h.create_dataset("t", data=sol.times)
                for k, v in sol.samples.items():
                    h.create_dataset(k, data=v, compression="gzip")
                h.attrs["seed"] = -1 if cfg.seed is None else cfg.seed
    if sol.states is not None:
        with h5py.File(directory / "states.h5", "w") as h:
            h.create_dataset("t", data=sol.times)
            h.create_dataset("rho", data=sol.states, compression="gzip")
            h.attrs["N"] = result.spec.N
            h.attrs["vectorisation"] = "rho[i] = ρ(t[i]), matrice N × N"
    # écrit en dernier : sa présence signe un run complet
    write_json(directory / MARKER, build_metadata(result, argv))


@dataclass
class StoredRun:
    """Run relu depuis le disque."""

    path: Path
    config: SimulationConfig
    metadata: dict[str, Any]
    summary: dict[str, Any]
    timeseries: pd.DataFrame
    jumps: pd.DataFrame | None


def read_run(path: str | Path) -> StoredRun:
    p = Path(path)
    if not p.is_dir():
        raise RunDirError(f"Dossier de run introuvable : {p}")
    if not is_run_dir(p):
        raise RunDirError(f"{p} n'est pas un run catqubit complet ({MARKER} absent).")
    try:
        import yaml

        cfg = parse_config(yaml.safe_load((p / "config.resolved.yaml").read_text(encoding="utf-8")))
        meta = json.loads((p / MARKER).read_text(encoding="utf-8"))
        summary = json.loads((p / "summary.json").read_text(encoding="utf-8"))
        if (p / "timeseries.parquet").is_file():
            ts = pd.read_parquet(p / "timeseries.parquet")
        else:
            ts = pd.read_csv(p / "timeseries.csv")
        jumps = None
        if (p / "jumps.parquet").is_file():
            jumps = pd.read_parquet(p / "jumps.parquet")
        elif (p / "jumps.csv").is_file():
            jumps = pd.read_csv(p / "jumps.csv")
    except (OSError, ValueError, ConfigError) as exc:
        raise RunDirError(f"Run {p} illisible ou corrompu : {exc}") from None
    return StoredRun(p, cfg, meta, summary, ts, jumps)


def list_runs(root: str | Path) -> list[Path]:
    """Dossiers de run complets sous ``root`` (récursif sur 2 niveaux, triés par nom)."""
    r = Path(root)
    if not r.is_dir():
        return []
    found = [m.parent for m in r.glob(MARKER)] + [m.parent for m in r.glob(f"*/{MARKER}")]
    found += [m.parent for m in r.glob(f"*/*/{MARKER}")]
    return sorted(set(found))
