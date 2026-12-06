import numpy as np
import pytest

from catqubit.physics import (
    calibrate_z_gate,
    cat,
    cat_lifetimes,
    coherent,
    destroy,
    parity,
    suggested_dimension,
    wigner,
    wigner_bruteforce,
    z_gate_theory,
)

N = 30


def test_coherent_is_eigenstate_of_a():
    alpha = 1.3 - 0.4j
    psi = coherent(N, alpha)
    resid = destroy(N) @ psi - alpha * psi
    assert np.linalg.norm(resid[:-1]) < 1e-10  # dernière composante : troncature


@pytest.mark.parametrize("sign", [+1, -1])
def test_cat_parity(sign):
    psi = cat(N, 2.0, sign)
    assert np.vdot(psi, parity(N) @ psi).real == pytest.approx(sign, abs=1e-12)


def test_cats_orthogonal():
    assert abs(np.vdot(cat(N, 1.5, +1), cat(N, 1.5, -1))) < 1e-12


@pytest.mark.parametrize(
    "state",
    [
        coherent(N, 1 + 0.5j),
        cat(N, 1.5, -1),
        np.eye(N)[1],
        np.eye(N)[3],
    ],
)
def test_wigner_matches_displaced_parity(state):
    x = np.linspace(-3, 3, 9)
    assert np.max(np.abs(wigner(state, x, x) - wigner_bruteforce(state, x, x))) < 1e-10


def test_wigner_normalised_and_fock1_negative():
    g = np.linspace(-7, 7, 281)
    W = wigner(cat(N, 2.0, +1), g, g)
    assert W.sum() * (g[1] - g[0]) ** 2 == pytest.approx(1.0, abs=1e-6)
    W1 = wigner(np.eye(N)[1], np.array([0.0]), np.array([0.0]))
    assert W1[0, 0] == pytest.approx(-1 / np.pi)


def test_wigner_peak_position():
    g = np.linspace(-3, 3, 601)
    W = wigner(coherent(N, 1 + 0.5j), g, g)
    i, j = np.unravel_index(W.argmax(), W.shape)
    assert g[j] == pytest.approx(np.sqrt(2) * 1.0, abs=0.02)
    assert g[i] == pytest.approx(np.sqrt(2) * 0.5, abs=0.02)


def test_suggested_dimension_grows_with_alpha():
    assert suggested_dimension(3.0) > suggested_dimension(1.0)


@pytest.mark.parametrize("alpha", [2.0, 2.5])
def test_z_gate_calibration_matches_theory(alpha):
    eps, fid = calibrate_z_gate(40, alpha)
    assert eps == pytest.approx(z_gate_theory(alpha), rel=5e-3)
    assert fid > 0.998


def test_phase_flip_rate_linear_in_nbar():
    k1 = 1e-2
    _, gz = cat_lifetimes(np.sqrt(5.0), kappa1=k1)
    assert gz == pytest.approx(2 * k1 * 5.0, rel=0.02)


def test_bit_flip_exponentially_suppressed():
    gx2, _ = cat_lifetimes(np.sqrt(2.0))
    gx4, _ = cat_lifetimes(np.sqrt(4.0))
    assert gx4 < gx2 / 50  # ≥ e^(2 × 2) ≈ 55 attendu


def test_no_phase_flip_without_photon_loss():
    _, gz = cat_lifetimes(1.5, kappa1=0.0, kappa_phi=1e-2)
    assert gz == 0.0
