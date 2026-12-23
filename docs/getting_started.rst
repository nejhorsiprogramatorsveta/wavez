Getting started
===============

Installation
------------

wavez needs Python 3.11 or newer.

.. code-block:: bash

   pip install wavez

The development version contains the latest fixes, but may be unstable:

.. code-block:: bash

   pip install git+https://github.com/nejhorsiprogramatorsveta/wavez@dev

First simulation
----------------

A simulation has three steps: calculate the modes of the ideal fibre, prepare the input field and
propagate it. All lengths are in micrometres.

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

   from wavez import CalculateFibreModes, OperatorPropagation, fields
   from wavez.plotting import hue

   # 1. fibre
   R, NA, n0 = 10, 0.2, 1.45               # core radius, numerical aperture, axis index
   k = 2 * np.pi / 0.6328                  # vacuum wavenumber
   b = n0 * R / NA                         # length scale of the parabolic profile
   x = np.linspace(-1.3 * R, 1.3 * R, 200)
   fibre = CalculateFibreModes(k, n0, b, x, R)

   # 2. input: shifted Gaussian beam, linear polarisation
   beam = fields.gaussian_beam(fibre.X, fibre.Y, k, w0=2.5, x0=4)
   E_minus, E_plus = fields.polarize(beam, fibre.dx, "linear")

   # 3. propagation; the fibre is bent with a radius of 5 cm
   model = OperatorPropagation(fibre, E_minus, E_plus, rho=1 / 5e4)
   E_minus_z, E_plus_z = model.calculate_field(z=1000)

   hue.plot_polarization(E_minus_z, E_plus_z, R=R, x=x)
   plt.show()

Switching effects on and off
----------------------------

Every effect has its own parameter of :class:`~wavez.OperatorPropagation`:

=============================  ==============================  ===================
effect                         parameter                       default
=============================  ==============================  ===================
spin-orbit coupling            ``spin_orbit=True``             **on**
bending                        ``rho`` (curvature, 1/um)       off
isotropic index perturbation   ``dn2`` (array on the grid)     off
birefringence                  ``dEps`` (function of r)        off
=============================  ==============================  ===================

``spin_orbit=False`` without other effects gives an ideal fibre, in which both polarisations
propagate as independent scalar fields.
