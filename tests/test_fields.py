import matplotlib.image as mpimg
import numpy as np
import pytest

from wavez import fields, to_cartesian

x = np.linspace(-10, 10, 81)
X, Y = np.meshgrid(x, x)
dx = x[1] - x[0]


def power(E_minus, E_plus):
    return np.sum(np.abs(E_minus)**2 + np.abs(E_plus)**2) * dx**2


@pytest.mark.parametrize("kind", ["linear", "circular+", "circular-", "general"])
def test_polarize_has_unit_power(kind):
    assert power(*fields.polarize(fields.letter_L(X, Y, 8), dx, kind)) == pytest.approx(1)


def test_linear_polarisation_angle():
    Ex, Ey = to_cartesian(*fields.polarize(np.ones_like(X), dx, "linear", angle_deg=30))
    np.testing.assert_allclose(Ey / Ex, np.tan(np.deg2rad(30)))


def test_general_polarisation():
    E_minus, E_plus = fields.polarize(np.ones_like(X), dx, "general", plus_share=0.8)
    assert np.sum(np.abs(E_plus)**2) * dx**2 == pytest.approx(0.8)
    # equal shares with the phase -60 deg are linear polarisation at 30 deg
    Ex, Ey = to_cartesian(*fields.polarize(np.ones_like(X), dx, "general", phase_deg=-60))
    np.testing.assert_allclose(Ey / Ex, np.tan(np.deg2rad(30)))


def test_polarize_errors():
    with pytest.raises(ValueError, match="Unknown"):
        fields.polarize(np.ones_like(X), dx, "elliptic")
    with pytest.raises(ValueError, match="zero everywhere"):
        fields.polarize(np.zeros_like(X), dx)


def test_plane_wave_tilt():
    wave = fields.plane_wave(X, Y, k=1.0, theta_deg=30, phi_deg=90)
    np.testing.assert_allclose(wave, np.exp(0.5j * Y))


def test_binary_image_from_file(tmp_path):
    picture = np.ones((10, 10, 3))
    picture[:5] = 0                                    # upper half black
    mpimg.imsave(tmp_path / "picture.png", picture)
    image = fields.load_image(tmp_path / "picture.png")
    lit = fields.binary_image(X, Y, image, size=10)
    inverted = fields.binary_image(X, Y, image, size=10, invert=True)
    row = {y: np.argmin(np.abs(x - y)) for y in (-3, 3, 8)}
    middle = np.argmin(np.abs(x))
    assert [lit[row[y], middle] for y in (3, -3, 8)] == [1, 0, 0]
    assert [inverted[row[y], middle] for y in (3, -3, 8)] == [0, 1, 0]
