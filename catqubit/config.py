"""Configuration d'une simulation : schéma validé, chargement YAML/JSON/TOML, surcharges.

Toutes les valeurs par défaut sont explicites ici et recopiées dans
``config.resolved.yaml`` à chaque exécution : une simulation est entièrement
décrite par ce fichier (plus la version du code, enregistrée dans les métadonnées).
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .core.models import SystemSpec
from .core.operators import suggested_dimension
from .core.states import INITIAL_STATE_KINDS
from .errors import ConfigError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SystemConfig(_Strict):
    """Paramètres physiques (docs/modele.md §4). ``N = "auto"`` choisit la troncature."""

    N: int | Literal["auto"] = "auto"
    alpha: float = Field(2.0, ge=0)
    K: float = 0.0
    kappa2: float = Field(1.0, ge=0)
    kappa1: float = Field(0.0, ge=0)
    kappa_phi: float = Field(0.0, ge=0)
    n_th: float = Field(0.0, ge=0)
    eps_z: float = 0.0
    truncation_tol: float = Field(1e-8, gt=0, lt=1)
    margin: int = Field(8, ge=0)

    @field_validator("N")
    @classmethod
    def _n_min(cls, v: int | str) -> int | str:
        if isinstance(v, int) and v < 2:
            raise ValueError("N doit être ≥ 2")
        return v

    def resolved_N(self, extra_amplitude: float = 0.0) -> int:
        if isinstance(self.N, int):
            return self.N
        amp = max(self.alpha, extra_amplitude)
        return max(10, suggested_dimension(amp, self.truncation_tol) + self.margin)

    def to_spec(self, N: int) -> SystemSpec:
        return SystemSpec(
            N=N,
            alpha=self.alpha,
            K=self.K,
            kappa2=self.kappa2,
            kappa1=self.kappa1,
            kappa_phi=self.kappa_phi,
            n_th=self.n_th,
            eps_z=self.eps_z,
        )


class InitialStateConfig(_Strict):
    """État initial (docs/modele.md §2) : ``kind`` et ses paramètres éventuels."""

    kind: str = "logical_0"
    amplitude: tuple[float, float] | float | None = None  # (Re, Im) ou réel, pour 'coherent'
    n: int | None = Field(None, ge=0)
    nbar: float | None = Field(None, ge=0)

    @field_validator("kind")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in INITIAL_STATE_KINDS:
            raise ValueError(f"état inconnu '{v}' (choix : {', '.join(INITIAL_STATE_KINDS)})")
        return v

    def complex_amplitude(self) -> complex | None:
        if self.amplitude is None:
            return None
        if isinstance(self.amplitude, tuple):
            return complex(*self.amplitude)
        return complex(self.amplitude)


class TimeConfig(_Strict):
    """Grille de sortie uniforme sur [0, t_final] avec ``n_points`` instants."""

    t_final: float = Field(10.0, gt=0)
    n_points: int = Field(101, ge=2, le=100_000)

    def grid(self) -> np.ndarray:
        return np.linspace(0.0, self.t_final, self.n_points)


class SolverConfig(_Strict):
    """Choix et réglages du solveur (docs/modele.md §8–9)."""

    method: Literal["exact", "sparse", "rk4", "mcwf"] = "exact"
    dt: float | None = Field(None, gt=0)
    target_error: float = Field(1e-9, gt=0)
    n_traj: int = Field(500, ge=2)
    n_jobs: int = Field(1, ge=1, le=256)  # processus pour mcwf (résultat identique)
    max_memory_gb: float = Field(2.0, gt=0)


class TolerancesConfig(_Strict):
    invariant: float = Field(1e-8, gt=0)
    tail: float | None = Field(1e-6, gt=0)


class OutputConfig(_Strict):
    timeseries_format: Literal["parquet", "csv"] = "parquet"
    store_states: bool = False  # ρ(t) en HDF5 (solveurs déterministes)
    store_samples: bool = False  # observables par trajectoire (mcwf), HDF5
    plots: bool = True


class AnalysisConfig(_Strict):
    fit_rates: bool = True
    spectrum: bool = True  # taux spectraux Γ_X, Γ_Z si ε_Z = 0 et N ≤ spectrum_max_N
    spectrum_method: Literal["dense", "sparse"] = "sparse"
    spectrum_max_N: int = Field(80, ge=2)


class SimulationConfig(_Strict):
    """Configuration complète d'une simulation."""

    name: str = "simulation"
    seed: int | None = Field(0, ge=0)
    system: SystemConfig = SystemConfig()
    initial_state: InitialStateConfig = InitialStateConfig()
    time: TimeConfig = TimeConfig()
    solver: SolverConfig = SolverConfig()
    tolerances: TolerancesConfig = TolerancesConfig()
    output: OutputConfig = OutputConfig()
    analysis: AnalysisConfig = AnalysisConfig()

    @field_validator("name")
    @classmethod
    def _safe_name(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", v):
            raise ValueError("nom invalide : lettres, chiffres, '_', '-', '.' (64 car. max, sans '/')")
        return v

    @model_validator(mode="after")
    def _coherence(self) -> SimulationConfig:
        if self.output.store_samples and self.solver.method != "mcwf":
            raise ValueError("output.store_samples n'a de sens qu'avec solver.method = 'mcwf'")
        if self.output.store_states and self.solver.method == "mcwf":
            raise ValueError("output.store_states n'est pas disponible avec 'mcwf' (états purs aléatoires)")
        return self

    # ------------------------------------------------------------------ #
    def resolved_N(self) -> int:
        amp = self.initial_state.complex_amplitude()
        return self.system.resolved_N(abs(amp) if amp is not None else 0.0)

    def resolved(self) -> SimulationConfig:
        """Copie avec N numérique (``auto`` résolu) : c'est elle qui est archivée."""
        return self.model_copy(update={"system": self.system.model_copy(update={"N": self.resolved_N()})})

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def digest(self) -> str:
        """Empreinte SHA-256 (8 car.) de la configuration résolue, stable entre exécutions."""
        import hashlib

        blob = json.dumps(self.resolved().to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:8]


# ---------------------------------------------------------------------- #
def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "(racine)"
        lines.append(f"  - {loc} : {e['msg']}")
    return "Configuration invalide :\n" + "\n".join(lines)


def parse_config(data: dict[str, Any]) -> SimulationConfig:
    """Valide un dictionnaire ; lève ConfigError avec un message lisible."""
    if not isinstance(data, dict):
        raise ConfigError("La configuration doit être un dictionnaire (table) à la racine.")
    try:
        return SimulationConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from None


def read_config_file(path: str | Path) -> dict[str, Any]:
    """Lit un fichier YAML (.yaml/.yml), JSON (.json) ou TOML (.toml)."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Fichier de configuration introuvable : {p}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    try:
        if suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        elif suffix == ".json":
            data = json.loads(text)
        elif suffix == ".toml":
            data = tomllib.loads(text)
        else:
            raise ConfigError(f"Extension non reconnue '{suffix}' (attendu .yaml, .yml, .json ou .toml).")
    except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Fichier {p.name} illisible : {exc}") from None
    return data if data is not None else {}


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Applique des surcharges ``chemin.pointé=valeur`` (valeur interprétée en YAML)."""
    out: dict[str, Any] = json.loads(json.dumps(data))  # copie profonde, types JSON simples
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Surcharge '{item}' invalide : format attendu cle.sous_cle=valeur.")
        key, raw = item.split("=", 1)
        parts = [k for k in key.strip().split(".") if k]
        if not parts:
            raise ConfigError(f"Surcharge '{item}' : clé vide.")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Surcharge '{item}' : valeur illisible ({exc}).") from None
        node = out
        for k in parts[:-1]:
            nxt = node.setdefault(k, {})
            if not isinstance(nxt, dict):
                raise ConfigError(f"Surcharge '{item}' : '{k}' n'est pas une section.")
            node = nxt
        node[parts[-1]] = value
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> SimulationConfig:
    """Lit, surcharge et valide un fichier de configuration."""
    return parse_config(apply_overrides(read_config_file(path), overrides or []))


def dump_yaml(cfg: SimulationConfig) -> str:
    return yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True)
