"""salted.lode (LODE expansion as a matrix product) must reproduce featomic's
LodeSphericalExpansion, as called by sph_utils, including the spline of its radial integral.

The tolerance, 1e-12 of the largest value for each l, leaves room for featomic's own rounding: about
2e-13 for 6 radial functions, from the orthogonalisation of its GTOs. It grows with nrad (2e-11 for 8)."""

import numba
import numpy as np
import pytest
from ase import Atoms

from salted import lode, sph_utils
from salted.sys_utils import build_featomic_hyper_params

SPECIES = ["Au", "O", "H"]
CELLS = {
    "cubic": np.diag([10.0, 10.0, 10.0]),  # a shell of k-vectors lies exactly on the cutoff for sig = 1
    "triclinic": np.array([[10.0, 0.0, 0.0], [1.23, 11.0, 0.0], [-0.35, 1.12, 12.0]]),
    "hexagonal": np.array([[10.0, 0.0, 0.0], [-5.0, 75**0.5, 0.0], [0.0, 0.0, 14.0]]),
    "rectangular": np.diag([7.0, 9.0, 45.0]),
}


def structure(cell="triclinic", natoms=30, seed=0):
    rng = np.random.default_rng(seed)
    return Atoms(np.resize([79, 8, 1], natoms), cell=CELLS[cell], scaled_positions=rng.random((natoms, 3)), pbc=True)


def expansions(atoms, atoms_range, species=SPECIES, neighspe=SPECIES, rcut=4.0, sig=1.0, nrad=6, nang=6):
    class rep:
        type = "V"
    rep.rcut, rep.sig, rep.nrad, rep.nang = rcut, sig, nrad, nang
    args = (atoms, "V", build_featomic_hyper_params(rep), 0, neighspe, species, nang, nrad, np.asarray(atoms_range))
    return lode.get_representation_coeffs_atomrange(*args), sph_utils.get_representation_coeffs_atomrange(*args)


def assert_same(new, ref):
    assert new.shape == ref.shape and new.dtype == ref.dtype
    for l in range(len(ref)):
        assert np.abs(ref[l]).max() > 0
        np.testing.assert_allclose(new[l], ref[l], rtol=0, atol=1e-12 * np.abs(ref[l]).max())


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("settings", [{}, dict(rcut=6.0, sig=2.0, nrad=4, nang=5)])
def test_matches_featomic(cell, settings):
    atoms = structure(cell)
    assert_same(*expansions(atoms, range(len(atoms)), **settings))


@pytest.mark.parametrize("lengths", [(7.0, 9.0, 45.0), (10.0, 10.0, 10.0), (3.0, 60.0, 8.0), (3.0, 3.0, 200.0)])
def test_mirror_images_of_k(lengths, monkeypatch):
    """a rectangular cell gives the same expansion with and without the sum over mirror images"""
    atoms = structure()
    atoms.set_cell(np.diag(lengths), scale_atoms=True)
    atoms.positions[:3] = [[0.0, 0.0, 0.0], [0.5 * lengths[0], 0.0, 0.0], [0.0, 1.0, 0.5 * lengths[2]]]  # symmetric points
    args = (atoms, range(3, 30))
    new = expansions(*args)[0]
    assert len(lode._table["value"][2]) == 8  # one table for each parity
    monkeypatch.setattr(lode, "is_rectangular", lambda cell: False)
    lode._table.clear()
    ref = expansions(*args)[0]
    lode._table.clear()
    for l in range(len(ref)):
        np.testing.assert_allclose(new[l], ref[l], rtol=0, atol=2e-14 * np.abs(ref[l]).max())


def test_rectangular_cells():
    assert lode.is_rectangular(np.diag([5.0, 6.0, 7.0]))
    assert not lode.is_rectangular(np.diag([5.0, -6.0, 7.0]))
    assert not lode.is_rectangular(np.array([[0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]))
    assert not lode.is_rectangular(CELLS["triclinic"])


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
    np.testing.assert_allclose(new, full[:, 7:18], rtol=0, atol=1e-13 * np.abs(full).max())


def test_table_follows_cell_and_settings():
    """the table kept between calls is used again only for the same cell and settings"""
    atoms = structure()
    expansions(atoms, [0])
    kept = lode._table["value"]
    atoms.rattle(0.1, seed=1)
    assert_same(*expansions(atoms, range(len(atoms))))
    assert lode._table["value"] is kept
    atoms.set_cell(atoms.cell * 1.01, scale_atoms=True)
    assert_same(*expansions(atoms, range(len(atoms))))
    assert lode._table["value"] is not kept
    assert_same(*expansions(atoms, range(len(atoms)), sig=1.5))


def test_output_array():
    """an array of an earlier call is overwritten if its shape fits, whatever it contains, and left alone if not"""
    class rep:
        type, rcut, sig, nrad, nang = "V", 4.0, 1.0, 6, 6
    for cell in ("triclinic", "rectangular"):
        atoms = structure(cell)
        args = (atoms, "V", build_featomic_hyper_params(rep), 0, SPECIES, SPECIES, 6, 6)
        ref = lode.get_representation_coeffs_atomrange(*args, np.arange(30))
        out = np.full_like(ref, np.nan)
        assert lode.get_representation_coeffs_atomrange(*args, np.arange(30), out=out) is out
        np.testing.assert_array_equal(out, ref)
        part = lode.get_representation_coeffs_atomrange(*args, np.arange(12), out=out)
        assert part.shape[1] == 12 and not np.shares_memory(part, out)
        np.testing.assert_array_equal(out, ref)


def test_refuses_what_it_cannot_do():
    atoms = structure()
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError):
        expansions(atoms, [0])
    with pytest.raises(ValueError):
        lode.get_representation_coeffs_atomrange(structure(), "rho", {}, 0, SPECIES, SPECIES, 6, 6, np.arange(3))
    with pytest.raises(ValueError):  # no k-vectors below the cutoff
        expansions(Atoms("Au", cell=[2.0, 2.0, 2.0], pbc=True), [0], sig=2.0)
