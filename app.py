"""Interface interactive : streamlit run app.py"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from catqubit.physics import (
    calibrate_z_gate,
    cat,
    cat_lifetimes,
    suggested_dimension,
    wigner,
    z_gate_theory,
)

st.set_page_config(page_title="Simulateur de qubit de chat", layout="wide")
st.title("🐈 Simulateur de qubit de chat bosonique")
st.caption(
    "États chats, fonction de Wigner exacte, porte Z sur un chat de Kerr, "
    "protection contre les bit-flips d'un chat dissipatif."
)

alpha = st.sidebar.slider("Amplitude α", 0.5, 3.0, 2.0, 0.1)
N = max(25, suggested_dimension(alpha, 1e-12) + 10)
st.sidebar.write(f"Troncature de Fock : **N = {N}** (poids perdu < 10⁻¹²)")


@st.cache_data
def _wigner(alpha, sign, N):
    g = np.linspace(-4.5, 4.5, 161)
    return g, wigner(cat(N, alpha, sign), g, g)


@st.cache_data
def _lifetimes(k1, kphi):
    nb = np.arange(0.5, 5.01, 0.5)
    r = np.array([cat_lifetimes(np.sqrt(x), kappa1=k1, kappa_phi=kphi) for x in nb])
    return nb, r


tab1, tab2, tab3 = st.tabs(["Fonctions de Wigner", "Porte Z", "Bit-flip vs phase-flip"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Photons moyens |α|²", f"{alpha**2:.2f}")
    c2.metric("Recouvrement ⟨−α|α⟩", f"{np.exp(-2 * alpha**2):.2e}")
    c3.metric("W(0, 0) de |C+⟩ × π", "+1 (parité paire)")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    for ax, s, lab in zip(axes, (+1, -1), ("|C+⟩", "|C−⟩"), strict=True):
        g, W = _wigner(alpha, s, N)
        im = ax.contourf(g, g, W, levels=50, cmap="RdBu_r", vmin=-1 / np.pi, vmax=1 / np.pi)
        ax.set(title=f"{lab}, α = {alpha}", xlabel="x", ylabel="p", aspect="equal")
    fig.colorbar(im, ax=axes, shrink=0.85)
    st.pyplot(fig)
    st.markdown(
        "Les franges au centre sont des interférences quantiques : la valeur "
        "W(0,0) = ±1/π mesure directement la parité du chat."
    )

with tab2:
    T = st.slider("Durée de la porte T (unités de 1/K)", 0.5, 5.0, 1.0, 0.25)
    if st.button("🚀 Calibrer la porte Z"):
        eps, fid = calibrate_z_gate(N, alpha, T)
        th = z_gate_theory(alpha, T)
        c1, c2, c3 = st.columns(3)
        c1.metric("ε_Z calibré", f"{eps:.4f}")
        c2.metric("ε_Z théorique π/(4αT)", f"{th:.4f}", f"{(eps / th - 1) * 100:+.2f} %")
        c3.metric("Fidélité", f"{fid * 100:.3f} %")
        if fid < 0.99:
            st.warning(
                "Fidélité limitée : α trop petit ou porte trop rapide, la "
                "commande fait fuir l'état hors du sous-espace du qubit."
            )

with tab3:
    k1 = st.select_slider("κ₁/κ₂ (perte d'un photon)", [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 1e-2)
    kphi = st.select_slider("κ_φ/κ₂ (déphasage)", [0.0, 1e-3, 1e-2, 1e-1], 0.0)
    nb, r = _lifetimes(k1, kphi)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(nb, 1 / r[:, 0], "o-", color="C3", label="bit-flip 1/Γ_X")
    ax.semilogy(nb, 1 / r[:, 1], "s-", color="C0", label="phase-flip 1/Γ_Z")
    ax.set(xlabel="|α|²", ylabel="temps de vie (1/κ₂)")
    ax.legend()
    st.pyplot(fig)
    st.markdown(
        "Le temps de bit-flip croît exponentiellement avec |α|² tandis que le "
        "temps de phase-flip ne décroît que comme 1/|α|² : c'est le biais de bruit "
        "exploité par les qubits de chat."
    )
