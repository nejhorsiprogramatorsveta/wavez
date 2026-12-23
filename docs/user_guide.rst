User guide
==========

Units
-----

All lengths are in micrometres, so wavenumbers and propagation constants are in 1/um and the
curvature of a fibre with a bend radius of 5 cm is ``rho = 1 / 5e4``. Functions of the radius
(``dEps``) also receive ``r`` in micrometres.

Fibre and grid
--------------

The refractive index profile is

.. math:: n^2(r) = n_0^2\left(1-\frac{r^2}{b^2}\right), \qquad b = \frac{n_0 R}{\mathrm{NA}}

The grid is square and centred by the user: ``x = np.linspace(-1.3 * R, 1.3 * R, 200)``. Arrays on
the grid have the shape ``(Ny, Nx)``, the **row index is y** and the column index is x.

* Extend the grid beyond the core. Modes that are cut off at the edge are no longer orthogonal and
  the projection of the input is wrong.
* Choose the step so that the highest mode is well sampled. A quick check is that the overlap
  matrix of the modes is close to the identity:

.. code-block:: python

   LG = fibre.LG_modes.reshape(-1, len(fibre.modes))
   overlap = LG.conj().T @ LG * fibre.dx**2
   print(abs(overlap - np.eye(len(fibre.modes))).max())

Modes
-----

A mode has the radial index p and the azimuthal index l, always in the order ``(p, l)``. Guided
modes satisfy

.. math:: 2p+|l| < \frac{\alpha R^2}{2}-1, \qquad \alpha=\frac{kn_0}{b}

``fibre.modes`` lists them and ``fibre.LG_modes[..., i]`` is the i-th mode on the grid. The
position of a given mode is ``fibre.mode_index(p, l)``.

Polarisation
------------

Fields are described by circular components:

.. math:: \hat{\mathbf e}_{\sigma}=\frac{\hat{\mathbf x}+i\sigma\hat{\mathbf y}}{\sqrt 2},
          \qquad E_{\pm}=\frac{E_x\mp iE_y}{\sqrt 2}

:func:`~wavez.to_circular` and :func:`~wavez.to_cartesian` convert between both descriptions.
Functions take and return the pair in the order ``E_minus, E_plus``.

Order of the basis states
-------------------------

With N scalar modes there are 2N basis states. All vectors and matrices use the same order:

==================  =============  ==========================
indices             polarisation   mode
==================  =============  ==========================
``0 .. N-1``        sigma = -1     ``fibre.modes[i]``
``N .. 2N-1``       sigma = +1     ``fibre.modes[i - N]``
==================  =============  ==========================

Memory and speed
----------------

The modes need ``16 * Nx * Ny * N`` bytes and the number of modes grows with the square of
``k * NA * R``. A few hundred modes on a 400 x 400 grid take about 1 GB.

* The modes are calculated once per fibre and grid; reuse the ``CalculateFibreModes`` object.
* Creating :class:`~wavez.OperatorPropagation` diagonalises a 2N x 2N matrix. After that the field
  at any distance is cheap.
* For animations use ``calculate_fields``, which evaluates all distances in one matrix product.
