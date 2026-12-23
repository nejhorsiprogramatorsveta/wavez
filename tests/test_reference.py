"""The package must reproduce the results of the original thesis scripts."""
from pathlib import Path

import numpy as np
import pytest

from wavez import CalculateFibreModes, OperatorPropagation

ATOL = 1e-8


@pytest.fixture(scope="module")
def ref():
    with np.load(Path(__file__).parent / "data" / "reference.npz") as data:
        return dict(data)


@pytest.fixture(scope="module")
def ref_fibre(ref):
    return CalculateFibreModes(*(ref[name] for name in ("k", "n0", "b", "x", "R")))


def propagate(ref, ref_fibre, **effects):
    return OperatorPropagation(ref_fibre, ref["E_minus"], ref["E_plus"], **effects)


def test_modes(ref, ref_fibre):
    assert np.array_equal(ref_fibre.modes, ref["modes"])
    np.testing.assert_allclose(ref_fibre.beta_LG_values, ref["beta"], rtol=1e-14)


def test_ideal_fibre_equals_SelfImaging(ref, ref_fibre):
    E_minus, _ = propagate(ref, ref_fibre, spin_orbit=False).calculate_field(ref["z"])
    np.testing.assert_allclose(E_minus, ref["scalar"], atol=ATOL)


@pytest.mark.parametrize("name, effects", [
    ("spin_orbit", []),
    ("bend", ["rho"]),
    ("bend_dn2", ["rho", "dn2"]),
])
def test_OperatorPropagation(ref, ref_fibre, name, effects):
    model = propagate(ref, ref_fibre, **{effect: ref[effect] for effect in effects})
    np.testing.assert_allclose(model.calculate_field(ref["z"]), ref[name], atol=ATOL)


def test_Birefringence(ref, ref_fibre):
    model = propagate(ref, ref_fibre, spin_orbit=False,
                      dEps=lambda r: ref["D"] * (r / ref["R"])**2)
    np.testing.assert_allclose(model.calculate_field(ref["z"]), ref["birefringence"], atol=ATOL)
    np.testing.assert_allclose(model.transmission_matrix(ref["z"]), ref["birefringence_TM"],
                               atol=ATOL)
