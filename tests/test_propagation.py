from itertools import combinations

import numpy as np
import pytest

from wavez import OperatorPropagation, to_cartesian, to_circular

RHO = 1e-5
Z = 5000.0


def dEps(r):
    return 7e-5 * (r / 8.0)**2


def make_effects(fibre):
    return {
        "spin_orbit": True,
        "rho": RHO,
        "dn2": 1e-4 * np.exp(-((fibre.X - 1)**2 + fibre.Y**2) / 20),
        "dEps": dEps,
    }


EFFECT_SETS = [c for n in range(5) for c in combinations(("spin_orbit", "rho", "dn2", "dEps"), n)]


def build(fibre, beam, names):
    effects = {"spin_orbit": False}
    effects.update({name: make_effects(fibre)[name] for name in names})
    return OperatorPropagation(fibre, *beam, **effects)


def grid_matrix(fibre, weight):
    """int weight psi_i^* psi_j dx dy by direct summation over the 2D grid."""
    LG = fibre.LG_modes.reshape(-1, len(fibre.modes))
    return (LG.conj().T * weight.ravel()) @ LG * fibre.dx**2


@pytest.fixture(scope="module")
def full(fibre, beam):
    return build(fibre, beam, ("spin_orbit", "rho", "dn2", "dEps"))


# ---- matrices -------------------------------------------------------------------------
def test_G_diagonal_and_antisymmetry(fibre, full):
    l = np.tile(fibre.modes[:, 1], 2)
    sigma = np.repeat([-1, 1], full.N)
    G = full.G * fibre.b**2
    np.testing.assert_allclose(np.diag(G), -(1 + l * sigma), atol=1e-5)
    off_diagonal = G - np.diag(np.diag(G))
    np.testing.assert_allclose(off_diagonal, -off_diagonal.T, atol=1e-5)


def test_G_known_elements(fibre, full):
    """Analytic values; the signs depend on the sign convention of the radial functions."""
    def element(state_i, state_j):
        i, j = (fibre.mode_index(p, l) + (full.N if sigma == 1 else 0)
                for l, p, sigma in (state_i, state_j))
        return abs(full.G[i, j]) * fibre.b**2

    assert element((0, 0, 1), (0, 1, 1)) == pytest.approx(1, abs=1e-5)
    assert element((1, 0, 1), (3, 0, -1)) == pytest.approx(np.sqrt(6), abs=1e-5)
    assert element((-1, 0, 1), (1, 0, -1)) == pytest.approx(0, abs=1e-5)


def test_X_equals_2D_integral(fibre, full):
    expected = np.kron(np.eye(2), grid_matrix(fibre, fibre.X))
    np.testing.assert_allclose(full.X, expected, atol=1e-6 * np.abs(expected).max())


def test_I_equals_2D_integral(fibre, full):
    """The perturbation (eps_r - eps_phi)/2 (rr - phiphi) couples sigma to -sigma."""
    weight = 0.5 * dEps(fibre.r) * np.exp(2j * fibre.phi)
    upper = grid_matrix(fibre, weight)                # row sigma = -1, column sigma = +1
    zero = np.zeros_like(upper)
    expected = np.block([[zero, upper], [upper.conj().T, zero]])
    np.testing.assert_allclose(full.I, expected, atol=1e-6 * np.abs(expected).max())


# ---- propagation ----------------------------------------------------------------------
@pytest.mark.parametrize("names", EFFECT_SETS, ids=lambda names: "+".join(names) or "ideal")
def test_all_combinations(fibre, beam, names):
    model = build(fibre, beam, names)
    field = np.array(model.calculate_field(Z))

    # independent route without the modes of the real fibre
    np.testing.assert_allclose(field, model.calculate_field_exp(Z), atol=1e-8)
    # batch and transmission matrix
    np.testing.assert_allclose(np.array(model.calculate_fields([0, Z]))[:, 1], field, atol=1e-12)
    c_z = model.transmission_matrix(Z) @ model.c_in
    np.testing.assert_allclose(model._compose(c_z), field, atol=1e-12)
    # without G the operator is Hermitian, so the power is conserved
    if "spin_orbit" not in names:
        assert np.linalg.norm(c_z) == pytest.approx(np.linalg.norm(model.c_in), rel=1e-8)


def test_field_at_zero_is_the_guided_part_of_the_input(fibre, beam, full):
    np.testing.assert_allclose(full.calculate_field(0), full._compose(full.c_in), atol=1e-12)


def test_linear_polarisation_rotates(fibre):
    """A linearly polarised mode with l rotates by l z / (2 k n0 b^2) (first order in G)."""
    l = 2
    mode = fibre.LG_modes[..., fibre.mode_index(1, l)]
    model = OperatorPropagation(fibre, *to_circular(mode, np.zeros_like(mode)))
    z = 0.3 * 2 * fibre.k * fibre.n0 * fibre.b**2 / l           # expected angle 0.3 rad
    Ex, Ey = to_cartesian(*model.calculate_field(z))
    brightest = np.unravel_index(np.argmax(np.abs(mode)), mode.shape)
    assert (Ey / Ex)[brightest] == pytest.approx(np.tan(0.3), abs=5e-3)


def test_bend_shifts_the_fundamental_mode(fibre, beam):
    """The index gradient -2 n0^2 rho x moves the centre of the parabola to x = -rho b^2."""
    model = build(fibre, beam, ("rho",))
    E_minus, E_plus = model._compose(model.V[:, np.argmax(model.beta.real)])
    intensity = np.abs(E_minus)**2 + np.abs(E_plus)**2
    centre = np.sum(intensity * fibre.X) / np.sum(intensity)
    assert centre == pytest.approx(-RHO * fibre.b**2, rel=1e-3)


def test_circular_cartesian_round_trip():
    rng = np.random.default_rng(0)
    Ex, Ey = rng.normal(size=(2, 5)) + 1j * rng.normal(size=(2, 5))
    np.testing.assert_allclose(to_cartesian(*to_circular(Ex, Ey)), (Ex, Ey))


def test_invalid_input(fibre, beam):
    with pytest.raises(ValueError, match="E_minus has shape"):
        OperatorPropagation(fibre, np.ones((3, 3)), beam[1])
    with pytest.raises(ValueError, match="dn2 has shape"):
        OperatorPropagation(fibre, *beam, dn2=np.ones((3, 3)))
    with pytest.raises(TypeError, match="dEps must be a function"):
        OperatorPropagation(fibre, *beam, dEps=1e-5)
