r"""
Hedgehog and bagel modes
========================

The states :math:`(l,\sigma)=(1,-1)` and :math:`(-1,1)` have the same total angular momentum
:math:`l+\sigma=0`. Their sum is polarised radially (*hedgehog*) and their difference azimuthally
(*bagel*).
"""
import matplotlib.pyplot as plt
import numpy as np

from wavez import CalculateFibreModes, OperatorPropagation, to_cartesian

R, NA, n0 = 10, 0.2, 1.45
k = 2 * np.pi / 0.6328
b = n0 * R / NA
x = np.linspace(-1.3 * R, 1.3 * R, 131)
fibre = CalculateFibreModes(k, n0, b, x, R)

psi_plus = fibre.LG_modes[..., fibre.mode_index(0, 1)]
psi_minus = fibre.LG_modes[..., fibre.mode_index(0, -1)]
states = {
    "Hedgehog": (psi_plus / np.sqrt(2), psi_minus / np.sqrt(2)),
    "Bagel": (psi_plus / np.sqrt(2), -psi_minus / np.sqrt(2)),
}

# %%
# Both states are launched into a fibre with spin-orbit coupling. After 1 m the polarisation
# pattern is unchanged. Arrows show the real part of the electric field; a global phase is removed
# so that the arrows have the maximum length.

fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
step = slice(5, None, 5)
for ax, (name, (E_minus, E_plus)) in zip(axes, states.items(), strict=True):
    model = OperatorPropagation(fibre, E_minus, E_plus)
    Ex, Ey = to_cartesian(*model.calculate_field(1e6))
    phase = np.exp(-0.5j * np.angle(np.sum(Ex**2 + Ey**2)))
    Ex, Ey = (Ex * phase).real, (Ey * phase).real
    ax.imshow(Ex**2 + Ey**2, extent=(x[0], x[-1], x[0], x[-1]), origin="lower")
    ax.quiver(fibre.X[step, step], fibre.Y[step, step], Ex[step, step], Ey[step, step],
              color="black", pivot="mid", scale=12 * Ex.max(), width=0.007)
    ax.set(title=name, xlabel="x (um)", ylabel="y (um)", xlim=(-6, 6), ylim=(-6, 6))
plt.show()
