"""
Input fields at the fibre facet z = 0.

The shape functions return a scalar complex field; :func:`polarize` turns it into the circular
components ``(E_minus, E_plus)`` expected by :class:`~wavez.OperatorPropagation`.
"""
import numpy as np

from wavez.propagation import to_circular

__all__ = ["plane_wave", "gaussian_beam", "letter_L", "load_image", "binary_image", "polarize"]


def plane_wave(X, Y, k, theta_deg=0.0, phi_deg=0.0):
    """
    Plane wave of unit amplitude, optionally tilted.

    Parameters
    ----------
    X, Y : ndarray of float
        Grid coordinates in um.
    k : float
        Wavenumber in 1/um. With the vacuum wavenumber, ``theta_deg`` is the angle in air
        in front of the facet.
    theta_deg : float, default 0
        Angle between the wave vector and the fibre axis in degrees.
    phi_deg : float, default 0
        Azimuth of the tilt in degrees (0 = towards +x, 90 = towards +y).

    Returns
    -------
    ndarray of complex, same shape as ``X``
    """
    theta, phi = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    kx = k * np.sin(theta) * np.cos(phi)
    ky = k * np.sin(theta) * np.sin(phi)
    return np.exp(1j * (kx * X + ky * Y))


def gaussian_beam(X, Y, k, w0, x0=0.0, y0=0.0, theta_deg=0.0, phi_deg=0.0):
    """
    Gaussian beam in its waist, optionally shifted and tilted.

    Parameters
    ----------
    X, Y : ndarray of float
        Grid coordinates in um.
    k : float
        Wavenumber in 1/um; used only for the tilt.
    w0 : float
        Waist radius in um; the amplitude is ``exp(-rho^2 / w0^2)``.
    x0, y0 : float, default 0
        Centre of the beam in um.
    theta_deg, phi_deg : float, default 0
        Tilt, see :func:`plane_wave`.

    Returns
    -------
    ndarray of complex, same shape as ``X``
        Field with unit amplitude in the centre of the beam.
    """
    envelope = np.exp(-((X - x0)**2 + (Y - y0)**2) / w0**2)
    return envelope * plane_wave(X, Y, k, theta_deg, phi_deg)


def letter_L(X, Y, R):
    """
    Binary letter L, a simple asymmetric test image.

    Parameters
    ----------
    X, Y : ndarray of float
        Grid coordinates in um.
    R : float
        Core radius in um; sets the size of the letter.

    Returns
    -------
    ndarray of complex, same shape as ``X``
        1 inside the letter, 0 outside.
    """
    vertical = (X >= -0.55 * R) & (X <= -0.25 * R) & (Y >= -0.50 * R) & (Y <= 0.55 * R)
    horizontal = (X >= -0.55 * R) & (X <= 0.50 * R) & (Y >= -0.50 * R) & (Y <= -0.20 * R)
    return (vertical | horizontal).astype(complex)


def load_image(path):
    """
    Read an image file as a grayscale array.

    Parameters
    ----------
    path : str or path-like
        Image file (PNG, JPG, ...). Transparent pixels are treated as white.

    Returns
    -------
    ndarray of float, shape (height, width)
        Values from 0 (black) to 1 (white); row 0 is the top of the picture.
    """
    import matplotlib.image as mpimg

    img = mpimg.imread(path)
    if np.issubdtype(img.dtype, np.integer):
        img = img / np.iinfo(img.dtype).max
    if img.ndim == 3 and img.shape[2] == 2:         # gray + alpha
        img = img[..., 0] * img[..., 1] + (1 - img[..., 1])
    if img.ndim == 3:
        if img.shape[2] == 4:                       # transparent pixels -> white background
            img = img[..., :3] * img[..., 3:] + (1 - img[..., 3:])
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114])
    return img


def binary_image(X, Y, image, size, threshold=0.5, invert=False, x0=0.0, y0=0.0):
    """
    Place a grayscale picture on the grid and threshold it to 0 and 1.

    Parameters
    ----------
    X, Y : ndarray of float
        Grid coordinates in um.
    image : ndarray of float, shape (height, width)
        Picture with values in [0, 1], e.g. from :func:`load_image`.
    size : float
        Length of the longer side of the picture on the facet in um.
    threshold : float, default 0.5
        Gray level separating dark and bright pixels.
    invert : bool, default False
        ``False``: dark pixels are lit (black drawing on white paper). ``True``: bright
        pixels are lit.
    x0, y0 : float, default 0
        Centre of the picture in um.

    Returns
    -------
    ndarray of complex, same shape as ``X``
        1 in lit points, 0 elsewhere (also outside the picture).
    """
    h, w = image.shape
    scale = size / max(h, w)                               # um per image pixel
    col = np.floor((X - x0) / scale + w / 2).astype(int)
    row = np.floor(h / 2 - (Y - y0) / scale).astype(int)   # image row 0 is the top
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    lit = np.zeros(X.shape, dtype=bool)
    values = image[row[inside], col[inside]]
    lit[inside] = values > threshold if invert else values < threshold
    return lit.astype(complex)


def polarize(u, dx, kind="linear", angle_deg=0.0, plus_share=0.5, phase_deg=0.0):
    """
    Give a scalar field a uniform polarisation and normalise it to unit power.

    Parameters
    ----------
    u : ndarray of complex
        Scalar field.
    dx : float
        Grid step in um (``fibre.dx``).
    kind : {"linear", "circular+", "circular-", "general"}, default "linear"
        * ``"linear"``: ``Ex = cos(angle) u``, ``Ey = sin(angle) u``.
        * ``"circular+"``: only ``E_plus`` (sigma = +1).
        * ``"circular-"``: only ``E_minus`` (sigma = -1).
        * ``"general"``: elliptical, given by ``plus_share`` and ``phase_deg``.
    angle_deg : float, default 0
        Angle of the linear polarisation from the x axis in degrees.
    plus_share : float, default 0.5
        Fraction of the power in ``E_plus``, from 0 to 1 (only for ``"general"``).
    phase_deg : float, default 0
        Phase of ``E_plus`` relative to ``E_minus`` in degrees (only for ``"general"``). With
        ``plus_share=0.5`` the result is linear polarisation at the angle ``-phase_deg / 2``.

    Returns
    -------
    E_minus, E_plus : ndarray of complex, same shape as ``u``
        Components with ``int (|E_minus|^2 + |E_plus|^2) dx dy = 1``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown or the field is zero everywhere.
    """
    if kind == "linear":
        angle = np.deg2rad(angle_deg)
        E_minus, E_plus = to_circular(np.cos(angle) * u, np.sin(angle) * u)
    elif kind == "circular+":
        E_minus, E_plus = np.zeros_like(u), u
    elif kind == "circular-":
        E_minus, E_plus = u, np.zeros_like(u)
    elif kind == "general":
        E_minus = np.sqrt(1 - plus_share) * u
        E_plus = np.sqrt(plus_share) * np.exp(1j * np.deg2rad(phase_deg)) * u
    else:
        raise ValueError(f"Unknown polarisation {kind!r}.")
    power = (np.sum(np.abs(E_minus)**2) + np.sum(np.abs(E_plus)**2)) * dx**2
    if power == 0:
        raise ValueError("The input field is zero everywhere.")
    return E_minus / np.sqrt(power), E_plus / np.sqrt(power)
