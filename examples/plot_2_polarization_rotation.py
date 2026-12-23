r"""
Rotation of linear polarisation
===============================

Spin-orbit coupling shifts the squared propagation constant of the state :math:`(l, \sigma)` by
:math:`-(1+\sigma l)/b^2`. The two circular components of a linearly polarised mode therefore
acquire different phases and the polarisation rotates by

.. math:: \theta(z) = \frac{l z}{2 k n_0 b^2}

in the direction given by the orbital angular momentum.
"""
import matplotlib.pyplot as plt
import numpy as np

from wavez import CalculateFibreModes, OperatorPropagation, to_cartesian, to_circular

R, NA, n0 = 10, 0.2, 1.45
k = 2 * np.pi / 0.6328
b = n0 * R / NA
x = np.linspace(-1.5 * R, 1.5 * R, 120)
fibre = CalculateFibreModes(k, n0, b, x, R)

# %%
# Modes polarised along x enter the fibre. The polarisation angle is read in the brightest point
# of the mode.

z_values = np.linspace(0, 1e5, 11)          # up to 10 cm

fig, ax = plt.subplots(constrained_layout=True)
for l in (-2, 0, 1, 3):
    mode = fibre.LG_modes[..., fibre.mode_index(0, l)]
    model = OperatorPropagation(fibre, *to_circular(mode, np.zeros_like(mode)))
    Ex, Ey = to_cartesian(*model.calculate_fields(z_values))

    row, column = np.unravel_index(np.argmax(np.abs(mode)), mode.shape)
    angle = np.arctan((Ey / Ex)[:, row, column].real)
    angle = np.unwrap(angle, period=np.pi)      # polarisation angle is defined modulo 180 deg
    theory = l * z_values / (2 * k * n0 * b**2)
    points, = ax.plot(z_values * 1e-4, np.rad2deg(angle), "o", label=f"l = {l}")
    ax.plot(z_values * 1e-4, np.rad2deg(theory), color=points.get_color())

ax.set_xlabel("z (cm)")
ax.set_ylabel("Polarisation angle (deg)")
ax.set_title("Points: simulation, lines: first-order theory")
ax.legend()
plt.show()
