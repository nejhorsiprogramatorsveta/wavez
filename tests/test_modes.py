import numpy as np
import pytest

from wavez import CalculateFibreModes, HG_mode, LG_mode


def test_modes_are_orthonormal(fibre):
    LG = fibre.LG_modes.reshape(-1, len(fibre.modes))
    overlap = LG.conj().T @ LG * fibre.dx**2
    np.testing.assert_allclose(overlap, np.eye(len(fibre.modes)), atol=1e-6)


def test_radial_parts_are_normalised(fibre):
    r = fibre.r_rad
    norm = 2 * np.pi * np.sum(r * fibre.F_radial_values**2, axis=1) * (r[1] - r[0])
    np.testing.assert_allclose(norm, 1, atol=1e-6)


def test_LG_mode_equals_precalculated_modes(fibre):
    for i, (p, l) in enumerate(fibre.modes):
        single = LG_mode(p, l, fibre.alpha, fibre.X, fibre.Y)
        np.testing.assert_allclose(single, fibre.LG_modes[..., i], atol=1e-12)
        assert fibre.mode_index(p, l) == i


def test_HG_modes_are_orthonormal(fibre):
    pairs = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    HG = np.array([HG_mode(nx, ny, fibre.alpha, fibre.X, fibre.Y).ravel() for nx, ny in pairs])
    np.testing.assert_allclose(HG.conj() @ HG.T * fibre.dx**2, np.eye(6), atol=1e-6)


def test_LG_and_HG_agree(fibre):
    """LG (0, 1) is a circular combination of HG (1, 0) and (0, 1)."""
    grid = fibre.alpha, fibre.X, fibre.Y
    expected = (HG_mode(1, 0, *grid) + 1j * HG_mode(0, 1, *grid)) / np.sqrt(2)
    np.testing.assert_allclose(LG_mode(0, 1, *grid), expected, atol=1e-12)


def test_invalid_input(fibre):
    k, n0, b, R = fibre.k, fibre.n0, fibre.b, fibre.R
    with pytest.raises(ValueError, match="one-dimensional"):
        CalculateFibreModes(k, n0, b, fibre.X, R)
    with pytest.raises(ValueError, match="uniformly"):
        CalculateFibreModes(k, n0, b, np.array([0.0, 1.0, 3.0]), R)
    with pytest.raises(ValueError, match="no mode"):
        CalculateFibreModes(k, n0, b, fibre.x, R=0.5)
    with pytest.raises(ValueError, match="not guided"):
        fibre.mode_index(50, 0)
    with pytest.raises(ValueError, match="overflows"):
        LG_mode(100, 100, fibre.alpha, fibre.X, fibre.Y)
