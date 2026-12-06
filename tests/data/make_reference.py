"""Régénère tests/data/reference.json (à n'exécuter qu'après un changement VOULU des résultats).

python tests/data/make_reference.py
"""

import json
from pathlib import Path

import numpy as np

from catqubit import studies
from catqubit.core.lindblad import cat_lifetimes
from catqubit.core.models import SystemSpec
from catqubit.core.solvers import solve_exact, solve_mcwf
from catqubit.core.states import cat, fock


def compute() -> dict:
    w = studies.wigner_cats(n_grid=61)
    rates = [cat_lifetimes(float(np.sqrt(x)), kappa1=1e-2) for x in (1.0, 2.0, 3.0)]
    spec = SystemSpec(N=14, alpha=1.2, K=0.5, kappa2=1.0, kappa1=0.1, eps_z=0.2)
    ex = solve_exact(spec, cat(14, 1.2), np.linspace(0, 2, 5))
    mspec = SystemSpec(N=12, alpha=1.0, kappa2=1.0, kappa1=0.2)
    mc = solve_mcwf(mspec, fock(12, 2), np.linspace(0, 2, 5), n_traj=50, seed=42)
    return {
        "wigner_normalisation": w["normalisation"],
        "wigner_W00_times_pi": w["W00_times_pi"],
        "Gamma_X_nbar_1_2_3": [r[0] for r in rates],
        "Gamma_Z_nbar_1_2_3": [r[1] for r in rates],
        "exact_mixed_n": ex.expect["n"].tolist(),
        "exact_mixed_X_L": ex.expect["X_L"].tolist(),
        "mcwf_seed42_n": mc.expect["n"].tolist(),
        "mcwf_seed42_jump_total": int(mc.jump_counts.sum()),
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("reference.json")
    out.write_text(json.dumps(compute(), indent=2) + "\n")
    print(f"écrit {out}")
