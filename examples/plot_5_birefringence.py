r"""
Birefringence and the transmission matrix
=========================================

Birefringence with radial and azimuthal axes, :math:`\Delta\varepsilon(r) = \varepsilon_r -
\varepsilon_\varphi`, couples the states :math:`(l,\sigma)` and :math:`(l+2\sigma,-\sigma)`.

.. warning::

   The strength ``D`` below is an **illustrative value**, not the parameter of a real fibre.
"""
import matplotlib.pyplot as plt
import numpy as np

from wavez import CalculateFibreModes, OperatorPropagation

R, NA, n0 = 10, 0.2, 1.45
k = 2 * np.pi / 0.6328
b = n0 * R / NA
x = np.linspace(-1.3 * R, 1.3 * R, 120)
fibre = CalculateFibreModes(k, n0, b, x, R)

D = 1e-4                    # illustrative value of dEps at the core boundary


def dEps(r):
    return D * (r / R)**2


# %%
# The input is the mode :math:`p=0, l=1` with :math:`\sigma=-1`. It is coupled to the degenerate
# state :math:`l=-1, \sigma=+1`, so the light oscillates between both polarisations. For two
# degenerate states the transferred power is
#
# .. math:: P_{+}(z) = \sin^2\left(\frac{k I_{12}}{2 n_0} z\right), \qquad
#           I_{12} = \frac{D}{\alpha R^2}

mode = fibre.LG_modes[..., fibre.mode_index(0, 1)]
model = OperatorPropagation(fibre, mode, np.zeros_like(mode), dEps=dEps)

z_values = np.linspace(0, 1e5, 60)
power_plus = []
for z in z_values:
    c_z = model.transmission_matrix(z) @ model.c_in
    power_plus.append(np.sum(np.abs(c_z[model.N:])**2))

I12 = D / (fibre.alpha * R**2)
fig, ax = plt.subplots(constrained_layout=True)
ax.plot(z_values * 1e-4, power_plus, "o", label="simulation")
ax.plot(z_values * 1e-4, np.sin(k * I12 / (2 * n0) * z_values)**2, label="two-state theory")
ax.set_xlabel("z (cm)")
ax.set_ylabel(r"Power in $\sigma=+1$")
ax.legend()
plt.show()

# %%
# The transmission matrix after 5 cm. The off-diagonal blocks are the conversion of polarisation.

T = model.transmission_matrix(5e4)
fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
image = ax.imshow(np.abs(T), cmap="Greys", vmin=0, vmax=1)
for border in (model.N - 0.5,):
    ax.axhline(border, color="tab:red", linewidth=1)
    ax.axvline(border, color="tab:red", linewidth=1)
ax.set_xlabel("input state")
ax.set_ylabel("output state")
ax.set_title(r"$|T|$; first half $\sigma=-1$, second half $\sigma=+1$")
fig.colorbar(image, ax=ax)
plt.show()
