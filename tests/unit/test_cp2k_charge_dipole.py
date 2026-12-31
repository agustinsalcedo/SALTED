"""cp2k.utils.compute_charge_and_dipole against the same sums written as loops over atoms and basis functions."""

import numpy as np
import pytest

from salted.cp2k.utils import compute_charge_and_dipole
from salted.sys_utils import first_coefficients

SYMBOLS = ["O", "H", "Au", "H", "O", "Au", "H", "H", "Au", "Au", "H"]
LMAX = {"Au": 2, "O": 1, "H": 0}
NMAX = {("Au", 0): 3, ("Au", 1): 2, ("Au", 2): 1, ("O", 0): 2, ("O", 1): 4, ("H", 0): 1}
PSEUDOCHARGE = {"Au": 11.0, "O": 6.0, "H": 1.0}
SPECIES = ["Au", "O", "H"]


def basis_functions():
    """(atom, l, n, m) of every coefficient"""
    return [(iat, l, n, m) for iat, spe in enumerate(SYMBOLS)
            for l in range(LMAX[spe] + 1) for n in range(NMAX[spe, l]) for m in range(-l, l + 1)]


def loops(coefs, coords, q, d, average, atoms_range):
    """charge, dipole and coefficients without the error of the total charge"""
    functions = basis_functions()
    coefs = coefs.copy()
    charge = sum(q[SYMBOLS[iat], 0, n] * coefs[i]
                 for i, (iat, l, n, m) in enumerate(functions) if l == 0 and iat in atoms_range)
    error = charge - sum(PSEUDOCHARGE[spe] for spe in SYMBOLS)
    dipole = np.zeros(3)
    if average:
        for iat in atoms_range:
            dipole += PSEUDOCHARGE[SYMBOLS[iat]] * coords[iat]
    for i, (iat, l, n, m) in enumerate(functions):
        spe = SYMBOLS[iat]
        if iat not in atoms_range:
            continue
        if l == 0:
            if n == NMAX[spe, 0] - 1:
                coefs[i] -= error / (q[spe, 0, n] * len(SYMBOLS))
            dipole -= coefs[i] * q[spe, 0, n] * coords[iat]
        if l == 1:
            dipole[{-1: 1, 0: 2, 1: 0}[m]] -= coefs[i] * d[spe, 1, n]  # m = -1, 0, 1 are y, z, x
    return charge, dipole, coefs


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("atoms_range", [range(11), {1, 2, 3, 7, 10}, np.arange(4, 6)])
def test_matches_loops(average, atoms_range):
    rng = np.random.default_rng(0)
    coefs, coords = rng.standard_normal(len(basis_functions())), 20 * rng.random((len(SYMBOLS), 3))
    q = {(spe, l, n): 1 + rng.random() for spe, l in NMAX for n in range(NMAX[spe, l])}
    d = {key: 1 + rng.random() for key in q}
    charge_ref, dipole_ref, coefs_ref = loops(coefs, coords, q, d, average, set(atoms_range))
    charge, dipole = compute_charge_and_dipole(PSEUDOCHARGE, len(SYMBOLS), atoms_range, SYMBOLS, coords, LMAX, NMAX,
                                               SPECIES, q, d, coefs, average, False, None)
    np.testing.assert_allclose(charge, charge_ref, rtol=1e-13)
    np.testing.assert_allclose([dipole["x"], dipole["y"], dipole["z"]], dipole_ref, rtol=1e-12)
    np.testing.assert_allclose(coefs, coefs_ref, rtol=1e-13)  # changed in place


def test_first_coefficients():
    functions = basis_functions()
    first, size = first_coefficients(SYMBOLS, LMAX, NMAX)
    assert size == len(functions)
    assert [functions[i] for i in first] == [(iat, 0, 0, 0) for iat in range(len(SYMBOLS))]
    first, size = first_coefficients(SYMBOLS, dict.fromkeys(LMAX, 0), NMAX)  # truncated at l = 0
    assert size == sum(NMAX[spe, 0] for spe in SYMBOLS) and first[1] == NMAX["O", 0]
