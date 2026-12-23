# wavez

Simulation of light propagation in multimode graded-index (GRIN) optical fibres.

`wavez` expands a vector field into the Laguerre-Gauss modes of an ideal parabolic fibre and
propagates it through a real one. These effects can be combined freely:

- spin-orbit coupling,
- bending,
- perturbation of the refractive index,
- birefringence with radial and azimuthal axes.

It also computes transmission matrices and draws complex fields as hue images (phase as colour,
amplitude as brightness) and GIF animations.

**Documentation:** https://wavez.readthedocs.io

## Installation

    pip install wavez

Development version:

    pip install git+https://github.com/nejhorsiprogramatorsveta/wavez@dev

## Example

```python
import matplotlib.pyplot as plt
import numpy as np

from wavez import CalculateFibreModes, OperatorPropagation, fields
from wavez.plotting import hue

# fibre (all lengths in micrometres)
R, NA, n0 = 10, 0.2, 1.45
k = 2 * np.pi / 0.6328
b = n0 * R / NA
x = np.linspace(-1.3 * R, 1.3 * R, 200)
fibre = CalculateFibreModes(k, n0, b, x, R)

# input: shifted Gaussian beam, linear polarisation
beam = fields.gaussian_beam(fibre.X, fibre.Y, k, w0=2.5, x0=4)
E_minus, E_plus = fields.polarize(beam, fibre.dx, "linear")

# fibre with spin-orbit coupling, bent with a radius of 5 cm
model = OperatorPropagation(fibre, E_minus, E_plus, rho=1 / 5e4)
E_minus_z, E_plus_z = model.calculate_field(z=1000)

hue.plot_polarization(E_minus_z, E_plus_z, R=R, x=x)
plt.show()
```

## License

MIT
