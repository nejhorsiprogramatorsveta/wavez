"""
Propagation of a vector field through a real GRIN fibre with the operator B^2.

The transverse field is expanded into 2N basis states, the scalar LG modes psi_i of the ideal
fibre times the circular polarisation vectors ``e_sigma = (x_hat + i sigma y_hat) / sqrt(2)``::

    E = sum_i c_i psi_i e_sigma_i

Order of the basis states::

    0 .. N-1    sigma = -1    (coefficients of E_minus)
    N .. 2N-1   sigma = +1    (coefficients of E_plus)
"""
import numpy as np
import scipy.linalg

__all__ = ["OperatorPropagation", "to_circular", "to_cartesian"]


def to_circular(Ex, Ey):
    """
    Convert Cartesian field components to circular ones.

    Parameters
    ----------
    Ex, Ey : ndarray of complex
        Cartesian components.

    Returns
    -------
    E_minus, E_plus : ndarray of complex
        ``(Ex + i Ey) / sqrt(2)`` and ``(Ex - i Ey) / sqrt(2)``.

    See Also
    --------
    to_cartesian : The inverse transformation.
    """
    return (Ex + 1j * Ey) / np.sqrt(2), (Ex - 1j * Ey) / np.sqrt(2)


def to_cartesian(E_minus, E_plus):
    """
    Convert circular field components to Cartesian ones.

    Parameters
    ----------
    E_minus, E_plus : ndarray of complex
        Circular components, sigma = -1 and sigma = +1.

    Returns
    -------
    Ex, Ey : ndarray of complex
        ``(E_minus + E_plus) / sqrt(2)`` and ``i (E_plus - E_minus) / sqrt(2)``.

    See Also
    --------
    to_circular : The inverse transformation.
    """
    return (E_minus + E_plus) / np.sqrt(2), 1j * (E_plus - E_minus) / np.sqrt(2)


class OperatorPropagation:
    """
    Propagation of a vector field in a GRIN fibre with spin-orbit coupling, bending, an index
    perturbation and birefringence.

    The operator

    .. math:: \\hat B^2 = \\hat B_0^2 + \\hat G - 2k^2n_0^2\\rho\\hat X
              + k^2\\hat M + k^2\\hat I

    is assembled in the basis of ideal modes and diagonalised once, when the object is
    created. Evaluating the field at any distance is then cheap. Every effect can be switched
    on independently; with all of them off the fibre is ideal and both polarisations
    propagate as scalar fields.

    Parameters
    ----------
    fibre : CalculateFibreModes
        Precalculated modes of the ideal fibre.
    E_minus, E_plus : ndarray of complex, shape (Ny, Nx)
        Circular components (sigma = -1, +1) of the input field at z = 0, sampled on the grid
        of ``fibre``. See :func:`~wavez.to_circular` and :func:`~wavez.fields.polarize`.
    rho : float or None, default None
        Curvature of the fibre axis (1 / bend radius) in 1/um, constant along the fibre. The
        bend lies in the xz plane. ``None``: straight fibre.
    dn2 : ndarray of float, shape (Ny, Nx), or None, default None
        Isotropic perturbation of the squared index ``n^2 - n_ideal^2`` on the grid of
        ``fibre``.
    dEps : callable or None, default None
        Birefringence ``dEps(r) = eps_r - eps_phi``: the difference between the relative
        permittivity for radial and azimuthal polarisation, as a function of the distance
        ``r`` from the axis in um. Called with the 1D array ``fibre.r_rad``.
    spin_orbit : bool, default True
        Include the spin-orbit matrix G.

    Attributes
    ----------
    N : int
        Number of scalar modes; the matrices have the size 2N x 2N.
    B2 : ndarray, shape (2N, 2N)
        The operator B^2 in the basis of ideal modes.
    G, X, M, I : ndarray, shape (2N, 2N)
        The individual matrices. Each exists only if its effect is switched on.
    beta : ndarray of complex, shape (2N,)
        Propagation constants of the modes of the real fibre in 1/um.
    V : ndarray, shape (2N, 2N)
        Modes of the real fibre: column ``V[:, k]`` holds the coefficients of mode ``k`` in
        the basis of ideal modes.
    c_in : ndarray of complex, shape (2N,)
        Input field in the basis of ideal modes.
    a : ndarray of complex, shape (2N,)
        Amplitudes of the modes of the real fibre excited by the input.

    Raises
    ------
    ValueError
        If ``E_minus``, ``E_plus`` or ``dn2`` does not match the grid of ``fibre``.
    TypeError
        If ``dEps`` is not callable.

    Notes
    -----
    Only the part of the input carried by guided modes propagates; the rest of the field is
    lost in the projection at z = 0.

    G is not Hermitian, so the modes of the real fibre need not be orthogonal. The amplitudes
    are therefore computed as ``a = V^(-1) c_in`` and not as overlaps.

    Examples
    --------
    >>> import numpy as np
    >>> from wavez import CalculateFibreModes, OperatorPropagation, fields
    >>> k, n0, R, NA = 2 * np.pi / 0.6328, 1.45, 8, 0.2
    >>> x = np.linspace(-1.3 * R, 1.3 * R, 100)
    >>> fibre = CalculateFibreModes(k, n0, b=n0 * R / NA, x=x, R=R)
    >>> beam = fields.gaussian_beam(fibre.X, fibre.Y, k, w0=2, x0=3)
    >>> E_minus, E_plus = fields.polarize(beam, fibre.dx, "linear")
    >>> bent = OperatorPropagation(fibre, E_minus, E_plus, rho=1e-5)
    >>> E_minus_z, E_plus_z = bent.calculate_field(1000.0)
    >>> E_minus_z.shape
    (100, 100)
    """

    def __init__(self, fibre, E_minus, E_plus, rho=None, dn2=None, dEps=None, spin_orbit=True):
        E_minus, E_plus = np.asarray(E_minus), np.asarray(E_plus)
        if dn2 is not None:
            dn2 = np.asarray(dn2)
        for name, array in (("E_minus", E_minus), ("E_plus", E_plus), ("dn2", dn2)):
            if array is not None and array.shape != fibre.X.shape:
                raise ValueError(
                    f"{name} has shape {array.shape}, but the grid of the fibre has shape "
                    f"{fibre.X.shape}."
                )
        if dEps is not None and not callable(dEps):
            raise TypeError(f"dEps must be a function of r, got {type(dEps).__name__}.")

        self.fibre = fibre
        self.E_minus = E_minus
        self.E_plus = E_plus
        self.rho = rho
        self.dn2 = dn2
        self.dEps = dEps
        self.spin_orbit = spin_orbit
        self.N = len(fibre.modes)

        # quantum numbers of the 2N basis states
        l = fibre.modes[:, 1]
        self._l2 = np.concatenate([l, l])
        self._sigma2 = np.concatenate([-np.ones(self.N, dtype=int), np.ones(self.N, dtype=int)])

        self.c_in_vec()
        self.op_B2()
        self.calculate_eigens()

    # ---- matrices of the operator B^2 ------------------------------------------------
    def op_B0ij(self):
        """
        Matrix of the ideal fibre: squared propagation constants on the diagonal.

        Returns
        -------
        ndarray, shape (2N, 2N)
        """
        b2_0 = self.fibre.beta_LG_values**2
        return np.diag(np.concatenate([b2_0, b2_0]))

    def op_Gij(self):
        """
        Spin-orbit matrix G.

        Couples only states with the same total angular momentum ``l + sigma``. The diagonal
        is ``-(1 + l sigma) / b^2``; the off-diagonal part is antisymmetric.

        Returns
        -------
        ndarray, shape (2N, 2N)
        """
        J = self._l2 + self._sigma2
        same_J = J[:, None] == J[None, :]

        r = self.fibre.r_rad
        dr = r[1] - r[0]
        F = self.fibre.F_radial_values
        rdF = self.fibre.rdF_radial_values

        Pij = np.einsum("in,jn->ij", r * rdF, F, optimize=True) * dr
        Qij = np.einsum("in,jn->ij", r * F, F, optimize=True) * dr
        P = np.tile(Pij, (2, 2))
        Q = np.tile(Qij, (2, 2))

        G = 2 * np.pi / self.fibre.b**2 * (P - (self._l2 * self._sigma2)[:, None] * Q)
        self.G = np.where(same_J, G, 0)
        return self.G

    def op_Xij(self):
        """
        Matrix X of the coordinate x (bending), in um.

        Couples states with the same polarisation whose ``l`` differ by one.

        Returns
        -------
        ndarray, shape (2N, 2N)
        """
        same_sigma = self._sigma2[:, None] == self._sigma2[None, :]
        neighbour_l = np.abs(self._l2[:, None] - self._l2[None, :]) == 1

        r = self.fibre.r_rad
        F = self.fibre.F_radial_values
        Sij = np.einsum("in,jn->ij", F * r**2, F, optimize=True) * (r[1] - r[0])
        self.X = np.where(same_sigma & neighbour_l, np.pi * np.tile(Sij, (2, 2)), 0)
        return self.X

    def op_Mij(self):
        """
        Matrix M of the isotropic perturbation ``dn2``.

        Couples only states with the same polarisation.

        Returns
        -------
        ndarray of complex, shape (2N, 2N)
        """
        same_sigma = self._sigma2[:, None] == self._sigma2[None, :]
        LG = self.fibre.LG_modes
        Kij = np.einsum("pq,pqi,pqj->ij", self.dn2, np.conj(LG), LG, optimize=True)
        Kij *= self.fibre.dx**2
        self.M = np.where(same_sigma, np.tile(Kij, (2, 2)), 0)
        return self.M

    def op_Iij(self):
        """
        Birefringence matrix I.

        Couples only states with opposite polarisation and the same total angular momentum
        ``l + sigma``.

        Returns
        -------
        ndarray, shape (2N, 2N)
        """
        J = self._l2 + self._sigma2
        same_J = J[:, None] == J[None, :]
        opposite_sigma = self._sigma2[:, None] == -self._sigma2[None, :]

        r = self.fibre.r_rad
        F = self.fibre.F_radial_values
        Zij = np.einsum("in,jn->ij", F * self.dEps(r), F * r, optimize=True) * (r[1] - r[0])
        self.I = np.where(same_J & opposite_sigma, np.pi * np.tile(Zij, (2, 2)), 0)
        return self.I

    def op_B2(self):
        """
        Assemble the operator B^2 from all effects that are switched on.

        Returns
        -------
        ndarray, shape (2N, 2N)
        """
        k, n0 = self.fibre.k, self.fibre.n0
        self.B2 = self.op_B0ij()
        if self.spin_orbit:
            self.B2 = self.B2 + self.op_Gij()
        if self.rho is not None:
            self.B2 = self.B2 - 2 * k**2 * n0**2 * self.rho * self.op_Xij()
        if self.dn2 is not None:
            self.B2 = self.B2 + k**2 * self.op_Mij()
        if self.dEps is not None:
            self.B2 = self.B2 + k**2 * self.op_Iij()
        return self.B2

    # ---- input and modes of the real fibre -------------------------------------------
    def c_in_vec(self):
        """
        Project the input field onto the basis of ideal modes.

        Returns
        -------
        ndarray of complex, shape (2N,)
            ``c_i = int psi_i^* E_sigma_i dx dy``.
        """
        # conj(sum psi conj(E)) = sum conj(psi) E, without a conjugated copy of all modes
        LG = self.fibre.LG_modes
        c_minus = np.conj(np.einsum("ijk,ij->k", LG, np.conj(self.E_minus), optimize=True))
        c_plus = np.conj(np.einsum("ijk,ij->k", LG, np.conj(self.E_plus), optimize=True))
        self.c_in = np.concatenate([c_minus, c_plus]) * self.fibre.dx**2
        return self.c_in

    def calculate_eigens(self):
        """
        Find the modes of the real fibre and their amplitudes in the input field.

        Solves ``B^2 V = V diag(beta^2)`` and sets ``beta``, ``V``, ``V_inv`` and ``a``.
        """
        beta2, self.V = np.linalg.eig(self.B2)
        self.beta = np.sqrt(beta2.astype(complex))
        self.V_inv = np.linalg.inv(self.V)
        self.a = self.V_inv @ self.c_in

    # ---- propagation -----------------------------------------------------------------
    def calculate_field(self, z):
        """
        Field at the distance z.

        Parameters
        ----------
        z : float
            Distance along the fibre in um.

        Returns
        -------
        E_minus, E_plus : ndarray of complex, shape (Ny, Nx)
            Circular components of the field.

        See Also
        --------
        calculate_fields : Many distances at once.
        """
        a_z = self.a * np.exp(1j * self.beta * z)
        c_z = self.V @ a_z
        return self._compose(c_z)

    def calculate_fields(self, z_values):
        """
        Field at many distances at once; faster than repeated ``calculate_field``.

        Parameters
        ----------
        z_values : 1D array_like of float, length Nz
            Distances along the fibre in um.

        Returns
        -------
        E_minus, E_plus : ndarray of complex, shape (Nz, Ny, Nx)
            Circular components; frame ``n`` belongs to ``z_values[n]``. Can be passed
            directly to :func:`wavez.plotting.gif_animation.hue_gif`.

        Notes
        -----
        The result needs ``32 * Nz * Ny * Nx`` bytes.
        """
        z_values = np.asarray(z_values)
        Nz = len(z_values)
        Ny, Nx, N = self.fibre.LG_modes.shape

        A_z = self.a[:, None] * np.exp(1j * np.outer(self.beta, z_values))   # (2N, Nz)
        C_z = self.V @ A_z                                                    # (2N, Nz)

        # one matrix product for both polarisations and all z
        C_both = np.concatenate([C_z[:N], C_z[N:]], axis=1)                   # (N, 2Nz)
        E_all = self.fibre.LG_modes.reshape(Ny * Nx, N) @ C_both              # (Ny*Nx, 2Nz)
        E_minus = E_all[:, :Nz].T.reshape(Nz, Ny, Nx)
        E_plus = E_all[:, Nz:].T.reshape(Nz, Ny, Nx)
        return E_minus, E_plus

    def calculate_field_exp(self, z):
        """
        Field at the distance z from the matrix exponential ``exp(i B z)``.

        Gives the same result as :meth:`calculate_field` without using the modes of the real
        fibre. It is much slower and meant as an independent check.

        Parameters
        ----------
        z : float
            Distance along the fibre in um.

        Returns
        -------
        E_minus, E_plus : ndarray of complex, shape (Ny, Nx)
        """
        if not hasattr(self, "B"):
            self.B = scipy.linalg.sqrtm(self.B2)
        c_z = scipy.linalg.expm(1j * self.B * z) @ self.c_in
        return self._compose(c_z)

    def transmission_matrix(self, z):
        """
        Transmission matrix of a fibre of length z in the basis of ideal modes.

        Parameters
        ----------
        z : float
            Length of the fibre in um.

        Returns
        -------
        ndarray of complex, shape (2N, 2N)
            Matrix T with ``c(z) = T @ c_in``. Rows and columns ``0 .. N-1`` belong to
            sigma = -1 and ``N .. 2N-1`` to sigma = +1, in the order of ``fibre.modes``.
        """
        return (self.V * np.exp(1j * self.beta * z)) @ self.V_inv

    def _compose(self, c):
        """Field components on the grid from the 2N coefficients c."""
        return self.fibre.LG_modes @ c[:self.N], self.fibre.LG_modes @ c[self.N:]
