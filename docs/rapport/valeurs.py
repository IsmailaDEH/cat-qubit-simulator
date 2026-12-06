"""Écrit ``valeurs.tex`` : les chiffres cités par le rapport, en macros LaTeX.

Sources : ``resultats.json`` (``python analyse.py``) et ``benchmarks/results/``
(``catqubit bench``). Le rapport n'écrit aucun chiffre à la main : relancer ce script
après une régénération des résultats suffit à le mettre à jour.

Usage : ``python docs/rapport/valeurs.py`` (depuis n'importe quel dossier).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / "benchmarks" / "results"


def num(x: float, digits: int = 3) -> str:
    """Nombre au format siunitx (``\\num{}``), ``digits`` chiffres significatifs."""
    if x == 0:
        return r"\num{0}"
    e = math.floor(math.log10(abs(x)))
    if -3 <= e <= 4:
        dec = max(digits - 1 - e, 0)
        return rf"\num{{{x:.{dec}f}}}"
    mant, exp = f"{x:.{digits - 1}e}".split("e")
    return rf"\num{{{mant}e{int(exp)}}}"


def main() -> int:
    res = json.loads((ROOT / "resultats.json").read_text(encoding="utf-8"))
    summary = json.loads((BENCH / "summary.json").read_text(encoding="utf-8"))
    with (BENCH / "scaling.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    cd, cv, pz = res["chat_dissipatif"], res["convergence"], res["porte_z"]
    i2 = pz["alpha"].index(2.0)
    v: dict[str, str] = {
        "WignerNorm": num(1 - res["wigner_normalisation"], 2),
        "ZGateMaxDev": num(pz["ecart_relatif_max_alpha>=2"], 2),
        "ZGateFidTwo": num(100 * pz["fidelite"][i2], 4),
        "SlopeGammaX": num(cd["pente_ln_GammaX_vs_nbar(nbar>=2)"], 3),
        "GammaZRatio": num(cd["Gamma_Z_sur_2kappa1_nbar(nbar=6)"], 4),
        "BitflipGain": num(cd["gain_bitflip_nbar_1_a_6"], 2),
        "GammaXLast": num(cd["Gamma_X"][-1], 4),
        "OrderRKfour": num(cv["ordre_rk4"], 4),
        "SlopeMC": num(cv["pente_monte_carlo"], 2),
        "TruncDev": num(cv["ecart_troncature_N20_vs_N22"], 2),
        "MaxZscore": num(res["trajectoires"]["ecart_reduit_max"], 3),
        "ResExact": num(res["residus_max"]["exact"], 2),
        "ResRKfour": num(res["residus_max"]["rk4"], 2),
        "ResMC": num(res["residus_max"]["mcwf"], 2),
    }
    for m, p in summary["exponents"].items():
        v["Exp" + m.replace("_", "").replace("4", "four").capitalize()] = num(p, 3)
    for r in summary.get("parallel", []):
        words = {1: "One", 2: "Two", 4: "Four", 8: "Eight"}
        if int(r["n_jobs"]) in words:
            v["Speedup" + words[int(r["n_jobs"])]] = num(r["speedup"], 3)

    def cell(method: str, N: int, key: str) -> str | None:
        for r in rows:
            if r["method"] == method and int(r["N"]) == N and r.get(key):
                return r[key]
        return None

    def put(name: str, method: str, N: int, key: str, digits: int = 2) -> None:
        x = cell(method, N, key)
        v[name] = num(float(x), digits) if x is not None else "---"

    put("TimeExactForty", "exact", 40, "time_s")
    put("TimeSparseForty", "sparse", 40, "time_s")
    put("TimeSparseHundred", "sparse", 100, "time_s")
    put("TimeRKfourSixty", "rk4", 60, "time_s")
    put("TimeMCEighty", "mcwf", 80, "time_s")
    put("TimeSpecDenseForty", "spectrum_dense", 40, "time_s")
    put("TimeSpecSparseForty", "spectrum_sparse", 40, "time_s")
    put("TimeSpecSparseHundred", "spectrum_sparse", 100, "time_s")
    put("MemExactForty", "exact", 40, "peak_mb", 3)
    put("MemSparseForty", "sparse", 40, "peak_mb", 2)
    devs = [
        float(r["max_abs_dev_vs_exact"])
        for r in rows
        if r["method"] == "sparse" and r["max_abs_dev_vs_exact"]
    ]
    v["SparseMaxDev"] = num(max(devs), 2) if devs else "---"

    lines = ["% Fichier généré par docs/rapport/valeurs.py : ne pas modifier à la main."]
    lines += [rf"\newcommand{{\val{k}}}{{{x}}}" for k, x in sorted(v.items())]
    (HERE / "valeurs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"valeurs.tex : {len(v)} macros", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
