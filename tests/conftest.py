import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from wavez import CalculateFibreModes  # noqa: E402


@pytest.fixture(scope="session")
def fibre():
    """Small fibre (28 modes) on a grid wide enough for accurate 2D integrals."""
    R, NA, n0 = 8.0, 0.2, 1.45
    x = np.linspace(-2.2 * R, 2.2 * R, 160)
    return CalculateFibreModes(k=2 * np.pi / 0.6328, n0=n0, b=n0 * R / NA, x=x, R=R)


@pytest.fixture(scope="session")
def beam(fibre):
    """Asymmetric input with different E_minus and E_plus."""
    X, Y = fibre.X, fibre.Y
    E_minus = np.exp(-((X - 2)**2 + Y**2) / 9) * np.exp(0.3j * X)
    E_plus = 0.5j * np.exp(-(X**2 + (Y + 1)**2) / 12)
    return E_minus, E_plus
