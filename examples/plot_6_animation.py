"""
GIF animation of a propagating beam
===================================

``calculate_fields`` evaluates many positions at once and its output can be passed directly to
the animation functions.
"""
import numpy as np

from wavez import CalculateFibreModes, OperatorPropagation, fields
from wavez.plotting import gif_animation

R, NA, n0 = 10, 0.2, 1.45
k = 2 * np.pi / 0.6328
b = n0 * R / NA
x = np.linspace(-1.3 * R, 1.3 * R, 100)
fibre = CalculateFibreModes(k, n0, b, x, R)

beam = fields.gaussian_beam(fibre.X, fibre.Y, k, w0=2.5, x0=4, theta_deg=5, phi_deg=90)
E_minus, E_plus = fields.polarize(beam, fibre.dx, "linear")
model = OperatorPropagation(fibre, E_minus, E_plus)

z_values = np.linspace(0, 2 * np.pi * b, 30, endpoint=False)
E_minus_z, E_plus_z = model.calculate_fields(z_values)

# %%
# With ``save=True`` (default) the animation is also written to ``filename``, a path relative to
# the current working directory.

fig, animation = gif_animation.intensity_gif(
    np.abs(E_minus_z)**2 + np.abs(E_plus_z)**2, z_values, R=R, x=x,
    filename="beam_light.gif", save=False,
)

# %%
# The phase of the field changes along z much faster than the frames are sampled (its period is
# below one micrometre), so only the relative phase within one frame is meaningful.

fig, animation = gif_animation.hue_gif(
    [E_minus_z, E_plus_z], z_values, R=R, x=x, field_num=2,
    titles=[r"$E_{-}$", r"$E_{+}$"], filename="beam_hue.gif", save=False,
)
