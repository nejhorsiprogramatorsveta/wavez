r"""
Self-imaging in an ideal fibre
==============================

The propagation constants of an ideal parabolic fibre are almost equally spaced, so the input
image reappears after the length

.. math:: L_{rep} \approx 2\pi b - \frac{\pi R^2}{2b}

The second term is a correction for the quadratic dependence of the propagation constants on the
mode group.
"""
import matplotlib.pyplot as plt
import numpy as np

from wavez import CalculateFibreModes, OperatorPropagation, fields
from wavez.plotting import hue

# %%
# Fibre parameters and the grid. The modes are calculated only once.

R = 15                      # core radius (um)
NA = 0.2                    # numerical aperture
n0 = 1.45                   # index on the axis
k = 2 * np.pi / 0.532       # vacuum wavenumber (1/um)
b = n0 * R / NA             # length scale of the parabolic profile (um)

x = np.linspace(-1.3 * R, 1.3 * R, 200)
fibre = CalculateFibreModes(k, n0, b, x, R)
print(f"{len(fibre.modes)} guided modes, b = {b:.1f} um")

# %%
# The input is the letter L with circular polarisation. With ``spin_orbit=False`` and no other
# effect the fibre is ideal.

letter = fields.letter_L(fibre.X, fibre.Y, R)
E_minus, E_plus = fields.polarize(letter, fibre.dx, "circular+")
ideal = OperatorPropagation(fibre, E_minus, E_plus, spin_orbit=False)

L_rep = 2 * np.pi * b - np.pi * R**2 / (2 * b)
positions = {"0": 0, "L_{rep}/4": L_rep / 4, "L_{rep}/2": L_rep / 2, "L_{rep}": L_rep}

fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
for ax, (label, z) in zip(axes.flat, positions.items(), strict=True):
    _, E_plus_z = ideal.calculate_field(z)
    hue.plot(E_plus_z, R=R, x=x, ax=ax)
    ax.set_title(f"$z = {label}$")
plt.show()

# %%
# The image at :math:`z=0` is already smoothed, because only guided modes are included. At half of
# the repetition length the image is inverted through the fibre axis.
