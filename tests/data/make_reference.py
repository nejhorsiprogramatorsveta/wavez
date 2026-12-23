"""
Create reference.npz with the results of the original thesis scripts.

The reference freezes what the original classes SelfImaging, OperatorPropagation and
Birefringence computed before they were turned into this package. It does not import wavez.
It was run once; run it again only if the original scripts change on purpose:

    python tests/data/make_reference.py PATH_TO_CODE_SRC
"""
import os
import sys
from pathlib import Path

import numpy as np

os.environ["MPLBACKEND"] = "Agg"
code_src = Path(sys.argv[1]).resolve()


def load_classes(name, end_marker):
    """Execute only the class definitions of a script, not the simulations below them."""
    path = code_src / "GRIN_fibre" / name
    source = path.read_text()
    source = source[:source.index(end_marker)]
    namespace = {"__name__": "original", "__file__": str(path)}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace


scalar = load_classes("self_imaging.py", "# %%\nx = np.linspace")
operator = load_classes("operator_propagation.py", "# %%\nx = np.linspace")
birefringence = load_classes("birefringence.py", "# %% test")

R, NA, n0, lam = 8.0, 0.2, 1.45, 0.6328
k, b, z = 2 * np.pi / lam, n0 * R / NA, 5000.0
rho, D = 1e-5, 7e-5
x = np.linspace(-1.3 * R, 1.3 * R, 48)
X, Y = np.meshgrid(x, x)
E_minus = np.exp(-((X - 2)**2 + Y**2) / 9) * np.exp(0.3j * X)
E_plus = 0.5j * np.exp(-(X**2 + (Y + 1)**2) / 12)
dn2 = 1e-4 * np.exp(-((X - 1)**2 + Y**2) / 20)

fibre = operator["CalculateFibreModes"](k, n0, b, x, R)
OP = operator["OperatorPropagation"]
result = {
    "scalar": scalar["SelfImaging"](E_minus, k, n0, b, x, R).calculate_field(z),
    "spin_orbit": OP(fibre, E_minus, E_plus).calculate_field(z),
    "bend": OP(fibre, E_minus, E_plus, rho=rho).calculate_field(z),
    "bend_dn2": OP(fibre, E_minus, E_plus, rho=rho, dn2=dn2).calculate_field(z),
}
biref = birefringence["Birefringence"](fibre, E_minus, E_plus, lambda r: D * (r / R)**2)
result["birefringence"] = biref.propagate(z)
result["birefringence_TM"] = biref.TM

np.savez_compressed(
    Path(__file__).with_name("reference.npz"),
    R=R, n0=n0, k=k, b=b, z=z, rho=rho, D=D, x=x, E_minus=E_minus, E_plus=E_plus, dn2=dn2,
    modes=fibre.modes, beta=fibre.beta_LG_values, **result,
)
