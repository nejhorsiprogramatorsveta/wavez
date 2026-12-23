r"""
Modes of a bent fibre
=====================

Bending acts as an additional linear slope of the refractive index,
:math:`\Delta n^2 = -2 n_0^2 \rho x`. A parabola plus a linear function is a shifted parabola, so
the modes of a bent fibre are the original modes moved by

.. math:: \Delta x = -\rho b^2
"""
import matplotlib.pyplot as plt
import numpy as np

from wavez import CalculateFibreModes, OperatorPropagation, fields

R, NA, n0 = 10, 0.2, 1.45
k = 2 * np.pi / 0.6328
b = n0 * R / NA
x = np.linspace(-1.3 * R, 1.3 * R, 200)
fibre = CalculateFibreModes(k, n0, b, x, R)
E_minus, E_plus = fields.polarize(fields.plane_wave(fibre.X, fibre.Y, k), fibre.dx, "circular+")

# %%
# The columns of ``V`` are the modes of the real fibre. The fundamental mode has the largest
# propagation constant.

bend_radii = [np.inf, 10e3, 5e3]            # um

fig, ax = plt.subplots(constrained_layout=True)
for bend_radius in bend_radii:
    rho = 1 / bend_radius
    model = OperatorPropagation(fibre, E_minus, E_plus, rho=rho)
    v = model.V[:, np.argmax(model.beta.real)]
    intensity = (np.abs(fibre.LG_modes @ v[:model.N])**2
                 + np.abs(fibre.LG_modes @ v[model.N:])**2)
    profile = intensity.sum(axis=0) * fibre.dx
    label = "straight" if rho == 0 else f"bend radius {bend_radius * 1e-3:g} mm"
    line, = ax.plot(x, profile, label=label)
    ax.axvline(-rho * b**2, color=line.get_color(), linestyle="--", linewidth=1)

ax.set_xlim(-5, 5)
ax.set_xlabel("x (um)")
ax.set_ylabel("Intensity integrated over y (1/um)")
ax.set_title(r"Fundamental mode; dashed: $-\rho b^2$")
ax.legend()
plt.show()
