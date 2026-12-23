"""
Guided modes of an ideal parabolic graded-index (GRIN) fibre in the scalar approximation.

Refractive index profile::

    n^2(r) = n0^2 (1 - r^2 / b^2),        alpha = k n0 / b

Laguerre-Gauss (LG) modes, radial index p >= 0 and azimuthal index l::

    psi_pl(r, phi) = K_pl u^(|l|/2) exp(-u/2) L_p^|l|(u) exp(i l phi),     u = alpha r^2
    beta_pl^2      = k^2 n0^2 - 2 alpha (2p + |l| + 1)

Hermite-Gauss (HG) modes, indices nx, ny >= 0::

    psi_nxny(x, y) = C exp(-u/2) H_nx(sqrt(alpha) x) H_ny(sqrt(alpha) y)
    beta^2         = k^2 n0^2 - 2 alpha (nx + ny + 1)

Both families are normalised to ``int |psi|^2 dx dy = 1``. Mode indices are always given in
the order ``(p, l)``.
"""
import numpy as np
from scipy.special import eval_genlaguerre, eval_hermite, factorial
from tqdm import tqdm

__all__ = ["CalculateFibreModes", "LG_mode", "LG_radial", "HG_mode"]

# factorial(171) overflows double precision; the normalisation would silently become 0
_MAX_FACTORIAL = 170


def _K_pl(p, l, alpha):
    """Normalisation constant of the LG mode (p, l)."""
    if p + abs(l) > _MAX_FACTORIAL:
        raise ValueError(
            f"Mode (p={p}, l={l}) has p + |l| > {_MAX_FACTORIAL}; its normalisation "
            "overflows double precision."
        )
    return np.sqrt(alpha * factorial(p) / (np.pi * factorial(p + abs(l))))


def LG_radial(p, l, alpha, r):
    """
    Radial part of a Laguerre-Gauss mode.

    The full mode is ``LG_radial(p, l, alpha, r) * exp(1j * l * phi)``.

    Parameters
    ----------
    p : int
        Radial index, ``p >= 0``.
    l : int
        Azimuthal index (any sign; the radial part depends only on ``|l|``).
    alpha : float
        Mode-size parameter ``k * n0 / b`` in 1/um^2.
    r : ndarray of float
        Distance from the fibre axis in um, any shape.

    Returns
    -------
    ndarray of float, same shape as ``r``
        Real radial function f with ``2 pi int r f(r)^2 dr = 1``.

    Raises
    ------
    ValueError
        If ``p + |l| > 170`` (the normalisation constant overflows).
    """
    u = alpha * r**2
    return _K_pl(p, l, alpha) * u**(abs(l) / 2) * np.exp(-u / 2) * eval_genlaguerre(p, abs(l), u)


def LG_mode(p, l, alpha, X, Y):
    """
    Laguerre-Gauss mode of a parabolic GRIN fibre on a grid.

    Parameters
    ----------
    p : int
        Radial index, ``p >= 0``.
    l : int
        Azimuthal index; the mode carries the phase ``exp(1j * l * phi)``.
    alpha : float
        Mode-size parameter ``k * n0 / b`` in 1/um^2.
    X, Y : ndarray of float
        Coordinates in um, e.g. from ``np.meshgrid(x, x)``.

    Returns
    -------
    ndarray of complex, same shape as ``X``
        Mode normalised to ``int |psi|^2 dx dy = 1``.

    See Also
    --------
    HG_mode : Hermite-Gauss modes of the same fibre.
    CalculateFibreModes : All guided LG modes at once (much faster than a loop).

    Notes
    -----
    The function does not check whether the mode is guided.

    Examples
    --------
    >>> import numpy as np
    >>> from wavez import LG_mode
    >>> x = np.linspace(-10, 10, 201)
    >>> X, Y = np.meshgrid(x, x)
    >>> psi = LG_mode(0, 1, alpha=0.3, X=X, Y=Y)
    >>> power = np.sum(np.abs(psi)**2) * (x[1] - x[0])**2
    >>> print(round(power, 6))
    1.0
    """
    r = np.sqrt(X**2 + Y**2)
    return LG_radial(p, l, alpha, r) * np.exp(1j * l * np.arctan2(Y, X))


def HG_mode(nx, ny, alpha, X, Y):
    """
    Hermite-Gauss mode of a parabolic GRIN fibre on a grid.

    Parameters
    ----------
    nx, ny : int
        Number of nodes along x and y, both ``>= 0``.
    alpha : float
        Mode-size parameter ``k * n0 / b`` in 1/um^2.
    X, Y : ndarray of float
        Coordinates in um, e.g. from ``np.meshgrid(x, x)``.

    Returns
    -------
    ndarray of complex, same shape as ``X``
        Mode normalised to ``int |psi|^2 dx dy = 1`` (its values are real).

    See Also
    --------
    LG_mode : Laguerre-Gauss modes of the same fibre.

    Examples
    --------
    >>> import numpy as np
    >>> from wavez import HG_mode
    >>> x = np.linspace(-10, 10, 201)
    >>> X, Y = np.meshgrid(x, x)
    >>> HG_mode(2, 0, alpha=0.3, X=X, Y=Y).shape
    (201, 201)
    """
    C = np.sqrt(alpha / (np.pi * 2.0**(nx + ny) * factorial(nx) * factorial(ny)))
    s = np.sqrt(alpha)
    psi = C * np.exp(-alpha * (X**2 + Y**2) / 2) * eval_hermite(nx, s * X) * eval_hermite(ny, s * Y)
    return psi.astype(complex)


class CalculateFibreModes:
    """
    All guided LG modes of an ideal parabolic GRIN fibre, precalculated on a grid.

    The modes are the basis in which :class:`~wavez.OperatorPropagation` works. They depend
    only on the fibre and the grid, so one instance can be reused for any number of inputs,
    bends and perturbations.

    Parameters
    ----------
    k : float
        Vacuum wavenumber ``2 * pi / wavelength`` in 1/um.
    n0 : float
        Refractive index on the fibre axis.
    b : float
        Length scale of the parabolic profile in um, ``b = n0 * R / NA``.
    x : 1D ndarray of float
        Uniform coordinate axis in um. The square grid ``np.meshgrid(x, x)`` is used. It
        should reach beyond the core (e.g. from ``-1.3 * R`` to ``1.3 * R``) so that the
        modes decay before the edge.
    R : float
        Core radius in um; decides which modes are guided.
    Nr : int, default 20000
        Number of points of the 1D radial grid ``0 .. 1.5 * R`` used for the radial
        integrals of the coupling matrices.
    verbose : bool, default False
        Print the number of modes and show a progress bar.

    Attributes
    ----------
    modes : ndarray of int, shape (N, 2)
        Guided modes as rows ``(p, l)``, for one polarisation. They satisfy
        ``2p + |l| < alpha R^2 / 2 - 1``.
    beta_LG_values : ndarray of float, shape (N,)
        Propagation constants of the ideal fibre in 1/um.
    LG_modes : ndarray of complex, shape (Ny, Nx, N)
        Modes on the grid; mode ``i`` is ``LG_modes[..., i]``.
    x : ndarray, shape (Nx,)
        The coordinate axis.
    X, Y : ndarray, shape (Ny, Nx)
        Grid coordinates; row index = y, column index = x.
    dx : float
        Grid step in um.
    r, phi : ndarray, shape (Ny, Nx)
        Polar coordinates of the grid.
    alpha : float
        ``k * n0 / b`` in 1/um^2.
    r_rad : ndarray, shape (Nr,)
        1D radial grid.
    F_radial_values, rdF_radial_values : ndarray, shape (N, Nr)
        Radial parts f(r) of the modes and ``r * df/dr`` on ``r_rad``.

    Raises
    ------
    ValueError
        If ``x`` is not a uniform one-dimensional axis or if no mode is guided.

    Notes
    -----
    ``LG_modes`` needs ``16 * Nx * Ny * N`` bytes: 400 x 400 points and 300 modes take
    0.77 GB.

    Examples
    --------
    >>> import numpy as np
    >>> from wavez import CalculateFibreModes
    >>> R, NA, n0 = 8, 0.2, 1.45
    >>> x = np.linspace(-1.3 * R, 1.3 * R, 100)
    >>> fibre = CalculateFibreModes(k=2 * np.pi / 0.6328, n0=n0, b=n0 * R / NA, x=x, R=R)
    >>> len(fibre.modes)
    28
    >>> fibre.LG_modes.shape
    (100, 100, 28)
    """

    def __init__(self, k, n0, b, x, R, Nr=20000, verbose=False):
        self.k = k
        self.n0 = n0
        self.b = b
        self.R = R
        self.alpha = k * n0 / b
        self.verbose = verbose

        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.size < 2:
            raise ValueError("x must be a one-dimensional axis with at least two points.")
        if not np.allclose(np.diff(x), x[1] - x[0]):
            raise ValueError("x must be uniformly spaced.")
        self.x = x
        self.dx = x[1] - x[0]
        self.X, self.Y = np.meshgrid(x, x)
        self.r = np.sqrt(self.X**2 + self.Y**2)
        self.phi = np.arctan2(self.Y, self.X)

        self.modes = np.array(self.allowed_modes())
        self.beta_LG_values = self.beta_LG(self.modes[:, 0], self.modes[:, 1])
        self._precalculate_F_radial(Nr)
        self._precalculate_LG_modes()

    def allowed_modes(self):
        """
        List the guided modes of one polarisation (the other one has the same modes).

        Returns
        -------
        list of tuple (p, l)
            Ordered by ``l`` and then by ``p``.

        Raises
        ------
        ValueError
            If the fibre guides no mode.
        """
        N_limit = self.alpha * self.R**2 / 2 - 1
        N_max = int(np.ceil(N_limit)) - 1
        if N_max < 0:
            raise ValueError("The fibre guides no mode; increase R or NA (i.e. decrease b).")
        modes = []
        for l in range(-N_max, N_max + 1):
            p_max = (N_max - abs(l)) // 2
            for p in range(p_max + 1):
                modes.append((p, l))
        if self.verbose:
            print("Number of allowed modes:", len(modes))
        return modes

    def beta_LG(self, p, l):
        """
        Propagation constant of the ideal fibre.

        Parameters
        ----------
        p, l : int or ndarray of int
            Mode indices (scalars or arrays of equal shape).

        Returns
        -------
        float or ndarray of float
            ``sqrt(k^2 n0^2 - 2 alpha (2p + |l| + 1))`` in 1/um.
        """
        return np.sqrt(self.k**2 * self.n0**2 - 2 * self.alpha * (2*p + np.abs(l) + 1))

    def mode_index(self, p, l):
        """
        Position of the mode (p, l) in ``modes`` and in the last axis of ``LG_modes``.

        Parameters
        ----------
        p, l : int
            Mode indices.

        Returns
        -------
        int

        Raises
        ------
        ValueError
            If the mode is not guided.
        """
        found = np.flatnonzero((self.modes[:, 0] == p) & (self.modes[:, 1] == l))
        if len(found) == 0:
            raise ValueError(f"Mode (p={p}, l={l}) is not guided by this fibre.")
        return int(found[0])

    def _precalculate_F_radial(self, Nr):
        """Radial parts f_i(r) and r f_i'(r) on a fine 1D grid."""
        self.r_rad = np.linspace(0, 1.5 * self.R, Nr)
        self.F_radial_values = np.empty((len(self.modes), Nr))
        for mode_idx, (p, l) in enumerate(self.modes):
            self.F_radial_values[mode_idx] = LG_radial(p, l, self.alpha, self.r_rad)
        self.rdF_radial_values = self.r_rad * np.gradient(self.F_radial_values, self.r_rad, axis=1)

    def _precalculate_LG_modes(self):
        """
        All modes on the 2D grid.

        Uses the recurrence of Laguerre polynomials in p,
        L_p = ((2p - 1 + |l| - u) L_{p-1} - (p - 1 + |l|) L_{p-2}) / p,
        and the fact that psi_{p,-l} has the same radial part and the conjugate phase.
        """
        self.LG_modes = np.empty((*self.X.shape, len(self.modes)), dtype=complex)
        index = {(int(p), int(l)): i for i, (p, l) in enumerate(self.modes)}

        u = self.alpha * self.r**2
        sqrt_u = np.sqrt(u)
        exp_iphi = np.exp(1j * self.phi)
        u_pow = np.exp(-u / 2)                   # u^{|l|/2} e^{-u/2}, starts at |l| = 0
        exp_ilphi = np.ones_like(exp_iphi)       # e^{i|l|phi}, starts at |l| = 0

        l_max = int(np.abs(self.modes[:, 1]).max())
        for l in tqdm(range(l_max + 1), desc="Calculating LG modes", disable=not self.verbose):
            L_prev = np.zeros_like(u)            # L_{-1}
            L = np.ones_like(u)                  # L_0
            p = 0
            while (p, l) in index:               # all guided p for this |l|
                if p > 0:
                    L_prev, L = L, ((2*p - 1 + l - u) * L - (p - 1 + l) * L_prev) / p
                radial = _K_pl(p, l, self.alpha) * u_pow * L
                self.LG_modes[..., index[(p, l)]] = radial * exp_ilphi
                if l > 0:
                    self.LG_modes[..., index[(p, -l)]] = radial * np.conj(exp_ilphi)
                p += 1
            u_pow *= sqrt_u                      # |l| -> |l| + 1
            exp_ilphi *= exp_iphi
