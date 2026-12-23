Theory
======

Wave equation
-------------

For a fibre uniform along z, the transverse field of a mode with the propagation constant
:math:`\beta` satisfies

.. math:: \left(\nabla_t^2+k^2n^2-\beta^2\right)\mathbf E_t
          =-\nabla_t\left(\mathbf E_t\cdot\nabla_t\ln n^2\right)

The right-hand side couples the polarisation to the shape of the field (spin-orbit coupling). A real
fibre is an ideal parabolic fibre with small additional terms.

Matrix form
-----------

The field is expanded into the modes :math:`\psi_i=f_i(r)e^{il_i\varphi}` of the ideal fibre,

.. math:: \mathbf E_t=\sum_{i=1}^{2N}c_i\,\psi_i(x,y)\,\hat{\mathbf e}_{\sigma_i}

which turns the wave equation into the eigenvalue problem
:math:`\hat B^2\mathbf c=\beta^2\mathbf c` with

.. math:: \hat B^2=\hat B_0^2+\hat G-2k^2n_0^2\rho\hat X+k^2\hat M+k^2\hat I

Ideal fibre
~~~~~~~~~~~

.. math:: \left(\hat B_0^2\right)_{ij}=\delta_{ij}\left[k^2n_0^2-2\alpha(2p_i+|l_i|+1)\right],
          \qquad \alpha=\frac{kn_0}{b}

Spin-orbit coupling
~~~~~~~~~~~~~~~~~~~

.. math:: G_{ij}=\frac{2\pi}{b^2}\,\delta_{l_i+\sigma_i,\,l_j+\sigma_j}
          \int_0^\infty r\left[rf_i^{\prime}-l_i\sigma_if_i\right]f_j\,dr

The total angular momentum :math:`l+\sigma` is conserved. The diagonal is
:math:`-(1+l_i\sigma_i)/b^2`, the off-diagonal part is antisymmetric. The matrix is therefore **not
Hermitian** and the modes of the real fibre need not be orthogonal.

Bending
~~~~~~~

.. math:: X_{ij}=\delta_{\sigma_i\sigma_j}\int x\,\psi_i^{*}\psi_j\,dx\,dy

The curvature :math:`\rho` is the inverse bend radius; the bend lies in the xz plane.

Index perturbation
~~~~~~~~~~~~~~~~~~

.. math:: M_{ij}=\delta_{\sigma_i\sigma_j}\int\Delta n^2\,\psi_i^{*}\psi_j\,dx\,dy

Birefringence
~~~~~~~~~~~~~

If the permittivity differs for radial and azimuthal polarisation,
:math:`\Delta\varepsilon(r)=\varepsilon_r-\varepsilon_\varphi`, the anisotropic part of the
permittivity is :math:`\frac{\Delta\varepsilon}{2}(\hat{\mathbf r}\hat{\mathbf r}-
\hat{\boldsymbol\varphi}\hat{\boldsymbol\varphi})` and

.. math:: I_{ij}=\pi\,\delta_{\sigma_i,-\sigma_j}\,\delta_{l_i+\sigma_i,\,l_j+\sigma_j}
          \int_0^\infty\Delta\varepsilon(r)\,f_if_j\,r\,dr

The isotropic part :math:`(\varepsilon_r+\varepsilon_\varphi)/2` is not included; describe its
deviation from the ideal profile by ``dn2``.

Propagation
-----------

The eigenvectors of :math:`\hat B^2` (columns of :math:`\hat V`) are the modes of the real fibre and
:math:`\beta_k` are the square roots of its eigenvalues. The input is projected onto the basis and
converted to mode amplitudes, every mode acquires its phase and the result is transformed back:

.. math:: c_{in,i}=\int\psi_i^{*}E_{\sigma_i}\,dx\,dy, \qquad
          \mathbf c(z)=\hat V\,\mathrm{diag}\left(e^{i\beta_kz}\right)\hat V^{-1}\mathbf c_{in}

The matrix in front of :math:`\mathbf c_{in}` is the transmission matrix
:math:`\hat T(z)=\exp(i\hat Bz)`.

Limits of the model
-------------------

* Only forward-propagating **guided** modes are included. Radiation, losses and reflections are
  not.
* The guided modes are those of an infinite parabolic profile; the cladding only limits their
  number. Modes close to the cutoff are the least accurate.
* Bending is included in the first order in :math:`\rho x`, with a constant curvature and without
  the change of the index by mechanical stress.
* In the spin-orbit term, :math:`\nabla_t\ln n^2` is approximated by :math:`-2\mathbf r/b^2`. It
  contains neither the gradients of ``dn2`` nor those of ``dEps``.
* The perturbations must be small compared with :math:`n_0^2`. Couplings to modes that are not
  guided are neglected.

Reference
---------

H. Cao, T. Čižmár, S. Turtaev, T. Tyc, S. Rotter, *Controlling light propagation in multimode fibers
for imaging, spectroscopy, and beyond*, Adv. Opt. Photon. **15**, 524 (2023).
