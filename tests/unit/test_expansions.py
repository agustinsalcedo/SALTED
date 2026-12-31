"""salted.soap and salted.lode must give the same expansions as featomic.

Models are trained with featomic's expansions, so these two (prediction.soap and prediction.lode in inp.yaml) can only
be used as long as they agree with the installed version of featomic. The tolerances, relative to the largest value for
each l, leave room for featomic's own rounding: up to 4e-12 for SOAP and 2e-13 for LODE."""

import numpy as np
import pytest
from ase import Atoms

from salted import lode, soap, sph_utils
from salted.sys_utils import build_featomic_hyper_params

CODES = {"rho": (soap, 1e-11), "V": (lode, 1e-12)}
CELLS = {
    "triclinic": [[10.0, 0.0, 0.0], [1.23, 11.0, 0.0], [-0.35, 1.12, 12.0]],
    "rectangular": [[7.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 45.0]],  # LODE has separate code for these
    "small": [[3.0, 0.0, 0.0], [0.4, 3.3, 0.0], [0.5, -0.7, 9.0]],  # smaller than the cutoff
}


def structure(cell):
    """30 atoms, not wrapped into the cell, as in a trajectory"""
    rng = np.random.default_rng(0)
    return Atoms(np.resize([79, 8, 1], 30), cell=CELLS[cell], scaled_positions=rng.uniform(-1, 2, (30, 3)), pbc=True)


def assert_same_as_featomic(atoms, type, centres=None, species=("Au", "O", "H"), neighspe=("Au", "O", "H"), **settings):
    class rep:
        rcut, sig, nrad, nang = 4.0, {"rho": 0.3, "V": 1.0}[type], 6, 6
    rep.type = type
    for name, value in settings.items():
        setattr(rep, name, value)
    code, tol = CODES[type]
    args = (atoms, type, build_featomic_hyper_params(rep), 0, list(neighspe), list(species), rep.nang, rep.nrad,
            np.arange(len(atoms)) if centres is None else centres)
    new, ref = [module.get_representation_coeffs_atomrange(*args) for module in (code, sph_utils)]
    assert new.shape == ref.shape
    for l in range(rep.nang + 1):
        np.testing.assert_allclose(new[l], ref[l], rtol=0, atol=tol * np.abs(ref[l]).max())


@pytest.mark.parametrize("type", CODES)
@pytest.mark.parametrize("cell", CELLS)
def test_periodic(type, cell):
    """also with other settings and after a change of the cell, because both codes keep tables between calls"""
    atoms = structure(cell)
    assert_same_as_featomic(atoms, type)
    assert_same_as_featomic(atoms, type, sig={"rho": 0.4, "V": 1.5}[type])
    assert_same_as_featomic(atoms, type, rcut=6.0, sig={"rho": 0.4, "V": 1.5}[type])
    assert_same_as_featomic(atoms, type, nrad=4, nang=5)
    assert_same_as_featomic(atoms, type)
    atoms.set_cell(atoms.cell * 1.01, scale_atoms=True)
    assert_same_as_featomic(atoms, type)


@pytest.mark.parametrize("type", CODES)
@pytest.mark.parametrize("cell", ["triclinic", "rectangular"])
def test_some_of_the_atoms(type, cell):
    """part of the Au atoms (density-difference model, or one MPI task), H is not among the neighbours, Cl is absent"""
    assert_same_as_featomic(structure(cell), type, centres=np.arange(6, 27, 3), species=["Au"], neighspe=["O", "Cl", "Au"])


def test_molecule():
    """no periodic images (SOAP only, LODE needs a periodic cell)"""
    rng = np.random.default_rng(1)
    assert_same_as_featomic(Atoms(np.resize([79, 8, 1], 30), positions=15 * rng.random((30, 3))), "rho")
