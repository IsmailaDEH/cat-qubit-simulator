"""Hiérarchie d'exceptions du moteur et codes de sortie associés.

Chaque exception porte un ``exit_code`` utilisé par la CLI :

* ``2`` : entrée invalide (configuration, paramètre hors domaine) ;
* ``3`` : échec numérique (troncature insuffisante, instabilité, perte de trace).
"""

from __future__ import annotations


class CatQubitError(Exception):
    """Classe de base de toutes les erreurs connues du moteur."""

    exit_code: int = 1


class ConfigError(CatQubitError, ValueError):
    """Paramètre ou configuration invalide (détecté avant tout calcul)."""

    exit_code = 2


class NumericalError(CatQubitError, ArithmeticError):
    """Le calcul a produit un résultat non fiable."""

    exit_code = 3


class TruncationError(NumericalError):
    """L'espace de Fock tronqué est trop petit pour l'état considéré."""


class NumericalInstabilityError(NumericalError):
    """Violation d'un invariant (trace, hermiticité, positivité, norme, NaN)."""
