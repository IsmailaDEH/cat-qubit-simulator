"""Spécification physique d'un oscillateur stabilisé en chat (Kerr et/ou dissipatif).

Hamiltonien (référentiel tournant à la fréquence de la pompe, ħ = 1) :

    H = −K a†² a² + K α² (a†² + a²) + ε_Z (a + a†)

Opérateurs de saut (omis si leur taux est nul) :

    L₂ = √κ₂ (a² − α²)               dissipation à deux photons
    L₁ = √(κ₁ (1 + n_th)) a          perte d'un photon
    L₊ = √(κ₁ n_th) a†               gain thermique
    L_φ = √κ_φ a†a                    déphasage pur

Toutes les grandeurs sont sans dimension (taux et énergies dans une même unité
arbitraire, temps dans l'unité inverse). Voir docs/modele.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .._types import CArray
from ..errors import ConfigError
from .operators import destroy, identity


@dataclass(frozen=True)
class SystemSpec:
    """Paramètres d'un mode bosonique stabilisé en chat.

    Attributes:
        N: dimension de l'espace de Fock tronqué (≥ 2).
        alpha: amplitude réelle ≥ 0 des états stabilisés |±α⟩.
        K: non-linéarité de Kerr (chat de Kerr si > 0).
        kappa2: taux de dissipation à deux photons (chat dissipatif si > 0).
        kappa1: taux de perte d'un photon.
        kappa_phi: taux de déphasage pur.
        n_th: occupation thermique du bain (≥ 0).
        eps_z: amplitude de la commande ε_Z (a + a†) réalisant la porte Z.
    """

    N: int
    alpha: float
    K: float = 0.0
    kappa2: float = 0.0
    kappa1: float = 0.0
    kappa_phi: float = 0.0
    n_th: float = 0.0
    eps_z: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.N, (int, np.integer)) or self.N < 2:
            raise ConfigError(f"N doit être un entier ≥ 2 (reçu {self.N!r}).")
        for name in ("alpha", "K", "kappa2", "kappa1", "kappa_phi", "n_th", "eps_z"):
            v = getattr(self, name)
            if not math.isfinite(v):
                raise ConfigError(f"Le paramètre {name} doit être fini (reçu {v!r}).")
        for name in ("alpha", "kappa2", "kappa1", "kappa_phi", "n_th"):
            if getattr(self, name) < 0:
                raise ConfigError(f"Le paramètre {name} doit être ≥ 0 (reçu {getattr(self, name)}).")

    # ------------------------------------------------------------------ #
    def hamiltonian(self) -> CArray:
        """Hamiltonien H (matrice N × N hermitienne)."""
        a = destroy(self.N)
        ad = a.conj().T
        H = np.zeros((self.N, self.N), dtype=complex)
        if self.K != 0:
            H += -self.K * (ad @ ad @ a @ a) + self.K * self.alpha**2 * (ad @ ad + a @ a)
        if self.eps_z != 0:
            H += self.eps_z * (a + ad)
        return H

    def jump_operators(self) -> list[CArray]:
        """Liste des opérateurs de saut L_k (taux inclus dans la normalisation)."""
        a = destroy(self.N)
        ad = a.conj().T
        ops: list[CArray] = []
        if self.kappa2 > 0:
            ops.append(np.sqrt(self.kappa2) * (a @ a - self.alpha**2 * identity(self.N)))
        if self.kappa1 > 0:
            ops.append(np.sqrt(self.kappa1 * (1 + self.n_th)) * a)
            if self.n_th > 0:
                ops.append(np.sqrt(self.kappa1 * self.n_th) * ad)
        if self.kappa_phi > 0:
            ops.append(np.sqrt(self.kappa_phi) * (ad @ a))
        return ops

    def jump_labels(self) -> list[str]:
        """Noms des canaux de saut, dans l'ordre de :meth:`jump_operators`."""
        labels: list[str] = []
        if self.kappa2 > 0:
            labels.append("two_photon")
        if self.kappa1 > 0:
            labels.append("photon_loss")
            if self.n_th > 0:
                labels.append("thermal_gain")
        if self.kappa_phi > 0:
            labels.append("dephasing")
        return labels

    def preserves_parity_sectors(self) -> bool:
        """Vrai si le liouvillien commute avec ρ ↦ ΠρΠ (aucune commande ε_Z)."""
        return self.eps_z == 0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)
