"""Régénère figures/ et resultats.json à partir des études de catqubit.studies.

    python analyse.py            (~1 min)

Ce script ne contient aucun calcul : il appelle le moteur, trace et archive.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from catqubit import studies
from catqubit.plotting import LABELS

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
plt.rcParams.update({"font.size": 11, "figure.dpi": 130})


def save(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}")


def main() -> None:
    res: dict = {}

    print("1. Fonctions de Wigner")
    w = studies.wigner_cats()
    g = w["grid"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)
    for ax, (lab, W) in zip(axes, w["maps"].items(), strict=True):
        im = ax.contourf(g, g, W, levels=60, cmap="RdBu_r", vmin=-1 / np.pi, vmax=1 / np.pi)
        ax.set(
            title=lab.replace("C+", "|C+⟩,").replace("C-", "|C−⟩,").replace("alpha", "α "),
            xlabel="x",
            ylabel="p",
        )
        ax.set_aspect("equal")
    fig.colorbar(im, ax=axes, shrink=0.85, label="W(x, p)")
    save(fig, "01_wigner_chats.png")
    res["wigner_normalisation"] = w["normalisation"]
    res["wigner_origine_C+_fois_pi"] = w["W00_times_pi"]

    print("2. Porte Z sur un chat de Kerr")
    z = studies.z_gate_study()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    aa = np.linspace(0.9, 3.1, 100)
    ax[0].plot(aa, np.pi / (4 * aa), "k-", label="théorie π/(4αT)")
    ax[0].plot(z["alpha"], z["eps_calibrated"], "o", color="C3", label="calibration numérique")
    ax[0].set(xlabel="α", ylabel="ε_Z optimal (unités de K)", title="Porte Z sur un chat de Kerr (T = 1/K)")
    ax[0].legend()
    ax[1].semilogy(z["alpha"], 1 - z["fidelity"], "s-", color="C0")
    ax[1].set(xlabel="α", ylabel="1 − fidélité", title="Erreur résiduelle (fuite hors du qubit)")
    save(fig, "02_calibration_porte_z.png")
    fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    ax.plot(z["robust_ratio"], z["robust_fidelity"])
    ax.axvline(1, color="k", ls=":")
    ax.set(
        xlabel="ε_Z / ε_théorie",
        ylabel="fidélité |⟨C−|U|C+⟩|²",
        title="Sensibilité à l'erreur d'amplitude (α = 2)",
    )
    save(fig, "03_robustesse_porte_z.png")
    res["porte_z"] = {
        "alpha": z["alpha"].tolist(),
        "eps_calibre": z["eps_calibrated"].round(6).tolist(),
        "eps_theorie": z["eps_theory"].round(6).tolist(),
        "ecart_relatif_max_alpha>=2": z["max_rel_dev_alpha_ge_2"],
        "fidelite": z["fidelity"].round(6).tolist(),
    }

    print("3. Chat dissipatif : bit-flip contre phase-flip")
    lt = studies.lifetimes_study()
    nb, k1 = lt["nbar"], lt["kappa1"]
    fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
    ax.semilogy(nb, 1 / lt["Gamma_X"], "o-", color="C3", label="temps de bit-flip 1/Γ_X")
    ax.semilogy(nb, 1 / lt["Gamma_Z"], "s-", color="C0", label="temps de phase-flip 1/Γ_Z")
    ax.semilogy(nb, 1 / (2 * k1 * nb), "k--", lw=1, label="théorie 1/(2κ₁|α|²)")
    ax.set(
        xlabel="nombre moyen de photons |α|²",
        ylabel="temps de vie (unités de 1/κ₂)",
        title=f"Chat dissipatif, κ₁/κ₂ = {k1:g}",
    )
    ax.legend()
    save(fig, "04_bitflip_vs_phaseflip.png")
    res["chat_dissipatif"] = {
        "kappa1_sur_kappa2": k1,
        "nbar": nb.tolist(),
        "Gamma_X": lt["Gamma_X"].tolist(),
        "Gamma_Z": lt["Gamma_Z"].tolist(),
        "pente_ln_GammaX_vs_nbar(nbar>=2)": lt["slope_ln_GammaX"],
        "Gamma_Z_sur_2kappa1_nbar(nbar=6)": lt["GammaZ_over_2k1nbar_last"],
        "gain_bitflip_nbar_1_a_6": float(lt["Gamma_X"][1] / lt["Gamma_X"][-1]),
        "methode_spectre": "creux (shift-invert)",
        "ecart_relatif_GammaX_dense_vs_creux": lt["GammaX_rel_dev_dense"].tolist(),
    }

    print("4. Convergence des solveurs")
    rk = studies.rk4_convergence()
    tr = studies.truncation_convergence()
    mc = studies.mc_convergence()
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    ax[0].loglog(rk["h"], rk["error"], "o-", label=f"RK4, pente {rk['order']:.2f}")
    ax[0].loglog(rk["h"], rk["error"][-1] * (rk["h"] / rk["h"][-1]) ** 4, "k--", lw=1, label="pente 4")
    ax[0].axvline(rk["h_stable"], color="C3", ls=":", label="pas stable garanti h₀")
    ax[0].set(xlabel="pas h", ylabel="max |ρ_RK4 − ρ_exact|", title="Ordre de RK4")
    ax[0].legend(fontsize=9)
    ax[1].semilogy(tr["N"][:-1], tr["abs_dev_to_last"][:-1], "s-", color="C2")
    ax[1].set(
        xlabel="troncature N",
        ylabel=f"|⟨n⟩_N − ⟨n⟩_{{N={tr['N'][-1]}}}|",
        title="Convergence en troncature (α = 2)",
    )
    ax[2].loglog(mc["M"], mc["rms"], "o-", color="C1", label=f"Monte-Carlo, pente {mc['slope']:.2f}")
    ax[2].loglog(mc["M"], mc["theory"], "k--", lw=1, label="TCL √(p(1−p)/M)")
    ax[2].set(xlabel="trajectoires M", ylabel="erreur RMS sur ⟨n⟩", title="Convergence statistique")
    ax[2].legend(fontsize=9)
    save(fig, "05_convergence.png")
    res["convergence"] = {
        "ordre_rk4": rk["order"],
        "pente_monte_carlo": mc["slope"],
        "rms_sur_theorie_tcl": (mc["rms"] / mc["theory"]).round(3).tolist(),
        "ecart_troncature_N20_vs_N22": float(tr["abs_dev_to_last"][-2]),
    }

    print("5. Trajectoires quantiques contre Lindblad")
    tj = studies.trajectories_vs_lindblad()
    fig, ax = plt.subplots(figsize=(7.5, 4.3), constrained_layout=True)
    for i, s in enumerate(tj["samples"]):
        ax.plot(tj["t"], s, color="0.6", lw=0.8, label="trajectoires individuelles" if i == 0 else None)
    ax.fill_between(
        tj["t"], tj["mean"] - 2 * tj["stderr"], tj["mean"] + 2 * tj["stderr"], color="C0", alpha=0.3, lw=0
    )
    ax.plot(tj["t"], tj["mean"], color="C0", lw=2, label="moyenne (400 trajectoires) ± 2σ")
    ax.plot(tj["t"], tj["exact"], "k--", lw=1.5, label="Lindblad exact")
    ax.set(xlabel="t (1/κ₂)", ylabel=LABELS["parity"], title="Parité d'un chat dissipatif partant de |2⟩")
    ax.legend(fontsize=9)
    save(fig, "06_trajectoires_vs_lindblad.png")
    res["trajectoires"] = {"ecart_reduit_max": tj["max_zscore"], "sauts_moyens": tj["mean_jumps"]}

    print("6. Résidus contre la solution analytique (oscillateur amorti)")
    dr = studies.damped_oscillator_residuals()
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    for k, c in (("exact", "C0"), ("rk4", "C1"), ("mcwf", "C2")):
        ax.semilogy(dr["t"][1:], np.abs(dr[k][1:]) + 1e-17, "o-", ms=3, color=c, label=k)
    ax.set(xlabel="t", ylabel="|⟨n⟩ − |β|²e^{−κ₁t}|", title="Résidus des trois solveurs")
    ax.legend()
    save(fig, "07_residus_analytiques.png")
    res["residus_max"] = {k: float(np.max(np.abs(dr[k]))) for k in ("exact", "rk4", "mcwf")}

    (HERE / "resultats.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("resultats.json écrit.")


if __name__ == "__main__":
    main()
