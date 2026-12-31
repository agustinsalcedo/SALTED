"""salted.soap (SOAP expansion as a sum over pairs, on all the cores) must reproduce featomic's SphericalExpansion, as
called by sph_utils, including the spline of its radial integral.

The tolerance, 1e-11 of the largest value for each l, leaves room for featomic's own rounding: up to 4e-12 for
l = 6 against a 40-digit calculation, where salted.soap has 4e-14. Without the spline the values change by 1e-6."""

import numba
import numpy as np
import pytest
from ase import Atoms

from salted import soap, sph_utils
from salted.sys_utils import build_featomic_hyper_params

SPECIES = ["Au", "O", "H"]
CELLS = {
    "cubic": np.diag([10.0, 10.0, 10.0]),
    "triclinic": np.array([[10.0, 0.0, 0.0], [1.23, 11.0, 0.0], [-0.35, 1.12, 12.0]]),
    "hexagonal": np.array([[10.0, 0.0, 0.0], [-5.0, 75**0.5, 0.0], [0.0, 0.0, 14.0]]),
    "small": np.array([[3.0, 0.0, 0.0], [0.4, 3.3, 0.0], [0.5, -0.7, 9.0]]),  # smaller than the cutoff
    "elongated": np.diag([5.0, 5.0, 40.0]),
}


def structure(cell="triclinic", natoms=30, seed=0):
    rng = np.random.default_rng(seed)
    return Atoms(np.resize([79, 8, 1], natoms), cell=CELLS[cell], scaled_positions=rng.random((natoms, 3)), pbc=True)


def expansions(atoms, atoms_range, species=SPECIES, neighspe=SPECIES, rcut=4.0, sig=0.3, nrad=6, nang=6):
    class rep:
        type = "rho"
    rep.rcut, rep.sig, rep.nrad, rep.nang = rcut, sig, nrad, nang
    args = (atoms, "rho", build_featomic_hyper_params(rep), 0, neighspe, species, nang, nrad, np.asarray(atoms_range))
    return soap.get_representation_coeffs_atomrange(*args), sph_utils.get_representation_coeffs_atomrange(*args)


def assert_same(new, ref):
    assert new.shape == ref.shape and new.dtype == ref.dtype
    for l in range(len(ref)):
        assert np.abs(ref[l]).max() > 0
        np.testing.assert_allclose(new[l], ref[l], rtol=0, atol=1e-11 * np.abs(ref[l]).max())


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("settings", [{}, dict(rcut=10.0, sig=0.5), dict(rcut=6.0, sig=0.4, nrad=4, nang=5)])
def test_matches_featomic(cell, settings):
    atoms = structure(cell)
    assert_same(*expansions(atoms, range(len(atoms)), **settings))


@pytest.mark.parametrize("size", [3.0, 15.0, 400.0])
def test_molecule(size):
    """no periodic images, whether the atoms are close together or mostly out of reach"""
    rng = np.random.default_rng(1)
    atoms = Atoms(np.resize([79, 8, 1], 30), positions=size * rng.random((30, 3)) - 1.0)
    atoms.positions[1] = atoms.positions[0] + [0.3, 0.8, -0.5]  # at least one pair
    assert_same(*expansions(atoms, range(len(atoms))))


def test_planar_molecule_and_single_atom():
    water = Atoms("OHH", positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]])
    assert_same(*expansions(water, range(3)))
    new, ref = expansions(Atoms("O"), [0])
    np.testing.assert_allclose(new, ref, rtol=0, atol=1e-11 * np.abs(ref).max())


def test_atoms_outside_the_cell():
    atoms = structure()
    atoms.positions += np.random.default_rng(2).integers(-2, 3, (len(atoms), 3)) @ atoms.cell.array
    assert_same(*expansions(atoms, range(len(atoms))))


def test_atoms_on_the_faces_and_neighbours_along_the_axes():
    """a crystal: atoms at 0, pairs exactly along x, y and z, and shells exactly at the cutoff"""
    atoms = Atoms("Au4", cell=[4.0, 4.0, 4.0], pbc=True,
                  scaled_positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    new, ref = expansions(atoms, range(4), species=["Au"], neighspe=["Au"])
    # by symmetry only l = 0, 4 and 6 are not zero
    np.testing.assert_allclose(new, ref, rtol=0, atol=1e-11 * np.abs(ref).max())


def test_neighbours_that_are_not_centres():
    """as in a density-difference model: Au centres that also see O and H, given in another order"""
    atoms = structure()
    centres = np.where(atoms.numbers == 79)[0]
    assert_same(*expansions(atoms, centres, species=["Au"], neighspe=["H", "Au", "O"]))


def test_ignored_and_absent_species():
    """H is not in neighspe and must not contribute, Cl is in neighspe but not in the structure"""
    atoms = structure()
    centres = np.where(atoms.numbers == 79)[0]
    new, ref = expansions(atoms, centres, species=["Au"], neighspe=["Au", "Cl", "O"])
    assert_same(new, ref)
    assert np.all(new[:, :, :, 6:12] == 0)


@pytest.mark.parametrize("nthreads", [1, 2])
def test_subset_of_centres(nthreads):
    """the atoms of one MPI rank get the same expansion as in the full calculation"""
    atoms = structure()
    full = expansions(atoms, range(len(atoms)))[0]
    before = numba.get_num_threads()
    numba.set_num_threads(min(nthreads, before))
    try:
        new, ref = expansions(atoms, range(7, 18))
    finally:
        numba.set_num_threads(before)
    assert_same(new, ref)
    np.testing.assert_array_equal(new, full[:, 7:18])


def test_table_follows_settings():
    """the splines kept between calls are used again only for the same settings"""
    atoms = structure()
    expansions(atoms, [0])
    kept = soap._table["value"]
    atoms.rattle(0.1, seed=1)
    assert_same(*expansions(atoms, range(len(atoms))))
    assert soap._table["value"] is kept
    assert_same(*expansions(atoms, range(len(atoms)), sig=0.5))
    assert soap._table["value"] is not kept


def test_output_array():
    """an array of an earlier call is overwritten if its shape fits, whatever it contains, and left alone if not"""
    class rep:
        type, rcut, sig, nrad, nang = "rho", 4.0, 0.3, 6, 6
    for cell in ("triclinic", "small"):
        atoms = structure(cell)
        args = (atoms, "rho", build_featomic_hyper_params(rep), 0, SPECIES, SPECIES, 6, 6)
        ref = soap.get_representation_coeffs_atomrange(*args, np.arange(30))
        out = np.full_like(ref, np.nan)
        assert soap.get_representation_coeffs_atomrange(*args, np.arange(30), out=out) is out
        np.testing.assert_array_equal(out, ref)
        part = soap.get_representation_coeffs_atomrange(*args, np.arange(12), out=out)
        assert part.shape[1] == 12 and not np.shares_memory(part, out)
        np.testing.assert_array_equal(out, ref)


def test_refuses_what_it_cannot_do():
    atoms = structure()
    with pytest.raises(ValueError):
        soap.get_representation_coeffs_atomrange(atoms, "V", {}, 0, SPECIES, SPECIES, 6, 6, np.arange(3))
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError):
        expansions(atoms, [0])
    with pytest.raises(ValueError):  # periodic without a cell
        expansions(Atoms("Au", pbc=True), [0])
    with pytest.raises(ValueError):  # exp(r^2/2 sig^2) overflows, featomic stops too
        expansions(structure(), [0], rcut=10.0, sig=0.05)
