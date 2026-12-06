"""Phase 5 : non-régression contre des valeurs figées (tests/data/reference.json)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"
spec = importlib.util.spec_from_file_location("make_reference", DATA / "make_reference.py")
make_reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_reference)

REF = json.loads((DATA / "reference.json").read_text())
NOW = make_reference.compute()

# Tolérances : 1e-9 pour les calculs déterministes ; Γ_X (petit, sensible à LAPACK) 1e-6 ;
# Monte-Carlo : même graine ⇒ mêmes sauts, écarts d'arrondi seulement.
TOL = {
    "Gamma_X_nbar_1_2_3": 1e-6,
    "mcwf_seed42_n": 1e-8,
}


@pytest.mark.parametrize("key", sorted(REF))
def test_matches_reference(key):
    np.testing.assert_allclose(NOW[key], REF[key], rtol=TOL.get(key, 1e-9), atol=1e-12)
