"""Régénère toutes les figures et resultats.json.

python analyse.py        (~30 s)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from catqubit.physics import (
    calibrate_z_gate,
    cat,
    cat_lifetimes,
    wigner,
    z_gate_fidelity,
    z_gate_theory,
)

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 130})
res = {}

# 1. Fonctions de Wigner -------------------------------------------------------
N = 40
g = np.linspace(-4.5, 4.5, 241)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)
for ax, (alpha, s, lab) in zip(
    axes, [(2.0, +1, "|C+⟩, α = 2"), (2.0, -1, "|C−⟩, α = 2"), (1.0, +1, "|C+⟩, α = 1")], strict=True
):
    W = wigner(cat(N, alpha, s), g, g)
    im = ax.contourf(g, g, W, levels=60, cmap="RdBu_r", vmin=-1 / np.pi, vmax=1 / np.pi)
    ax.set(title=lab, xlabel="x", ylabel="p", aspect="equal")
fig.colorbar(im, ax=axes, shrink=0.85, label="W(x, p)")
fig.savefig(FIG / "01_wigner_chats.png")
plt.close(fig)
gl = np.linspace(-8, 8, 321)  # grille large pour l'intégrale
W = wigner(cat(N, 2.0, +1), gl, gl)
res["wigner_normalisation"] = float(W.sum() * (gl[1] - gl[0]) ** 2)
res["wigner_origine_C+_fois_pi"] = float(W[160, 160] * np.pi)  # parité +1 → +1/π

# 2. Calibration de la porte Z ---------------------------------------------------
alphas = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
eps_opt, fids = [], []
for a in alphas:
    e, f = calibrate_z_gate(40, a)
    eps_opt.append(e)
    fids.append(f)
eps_opt = np.array(eps_opt)
fids = np.array(fids)
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
aa = np.linspace(0.9, 3.1, 100)
ax[0].plot(aa, z_gate_theory(aa), "k-", label="théorie π/(4αT)")
ax[0].plot(alphas, eps_opt, "o", color="C3", label="calibration numérique")
ax[0].set(xlabel="α", ylabel="ε_Z optimal (unités de K)", title="Porte Z sur un chat de Kerr (T = 1/K)")
ax[0].legend()
ax[1].semilogy(alphas, 1 - fids, "s-", color="C0")
ax[1].set(xlabel="α", ylabel="1 − fidélité", title="Erreur résiduelle (fuite hors du qubit)")
fig.savefig(FIG / "02_calibration_porte_z.png")
plt.close(fig)
res["porte_z"] = {
    "alpha": alphas.tolist(),
    "eps_calibre": eps_opt.round(6).tolist(),
    "eps_theorie": z_gate_theory(alphas).round(6).tolist(),
    "ecart_relatif_max_alpha>=2": float(np.max(np.abs(eps_opt / z_gate_theory(alphas) - 1)[alphas >= 2])),
    "fidelite": fids.round(6).tolist(),
}

# Courbe fidélité vs amplitude (robustesse)
e0 = z_gate_theory(2.0)
ee = np.linspace(0.6 * e0, 1.4 * e0, 61)
ff = [z_gate_fidelity(e, 40, 2.0) for e in ee]
fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
ax.plot(ee / e0, ff)
ax.axvline(1, color="k", ls=":")
ax.set(
    xlabel="ε_Z / ε_théorie",
    ylabel="fidélité |⟨C−|U|C+⟩|²",
    title="Sensibilité à l'erreur d'amplitude (α = 2)",
)
fig.savefig(FIG / "03_robustesse_porte_z.png")
plt.close(fig)

# 3. Chat dissipatif : bit-flip vs phase-flip ------------------------------------
n_bar = np.arange(0.5, 6.01, 0.5)
k1 = 1e-2
GX, GZ = [], []
for nb in n_bar:
    gx, gz = cat_lifetimes(np.sqrt(nb), kappa2=1.0, kappa1=k1)
    GX.append(gx)
    GZ.append(gz)
GX, GZ = np.array(GX), np.array(GZ)
mask = n_bar >= 2
slope = np.polyfit(n_bar[mask], np.log(GX[mask]), 1)[0]
fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
ax.semilogy(n_bar, 1 / GX, "o-", color="C3", label="temps de bit-flip 1/Γ_X")
ax.semilogy(n_bar, 1 / GZ, "s-", color="C0", label="temps de phase-flip 1/Γ_Z")
ax.semilogy(n_bar, 1 / (2 * k1 * n_bar), "k--", lw=1, label="théorie 1/(2κ₁|α|²)")
ax.set(
    xlabel="nombre moyen de photons |α|²",
    ylabel="temps de vie (unités de 1/κ₂)",
    title=f"Chat dissipatif, κ₁/κ₂ = {k1:g}",
)
ax.legend()
fig.savefig(FIG / "04_bitflip_vs_phaseflip.png")
plt.close(fig)
res["chat_dissipatif"] = {
    "kappa1_sur_kappa2": k1,
    "nbar": n_bar.tolist(),
    "Gamma_X": GX.tolist(),
    "Gamma_Z": GZ.tolist(),
    "pente_ln_GammaX_vs_nbar(nbar>=2)": float(slope),
    "Gamma_Z_sur_2kappa1_nbar(nbar=6)": float(GZ[-1] / (2 * k1 * n_bar[-1])),
    "gain_bitflip_nbar_1_a_6": float(GX[1] / GX[-1]),
}

(Path(__file__).parent / "resultats.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))
print(
    "pente bit-flip :",
    round(slope, 3),
    "| Γ_Z/2κ₁n̄ :",
    round(res["chat_dissipatif"]["Gamma_Z_sur_2kappa1_nbar(nbar=6)"], 4),
    "| écart porte Z :",
    res["porte_z"]["ecart_relatif_max_alpha>=2"],
)
