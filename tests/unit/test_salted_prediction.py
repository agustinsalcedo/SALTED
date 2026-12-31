"""salted_prediction.build on a small random model (no training, no reference data).

A linear model (zeta = 1) without gradients takes a shorter way from the features to the coefficients than the general
code, which build() uses for the same model if it is asked for the gradients: that is the reference here."""

import numpy as np
import pytest
import yaml
from ase import Atoms
from test_equicomb_density import w3j_of

from salted import salted_prediction, sph_utils

LMAX = {"O": 3, "H": 1}
NMAX = {("O", 0): 4, ("O", 1): 3, ("O", 2): 2, ("O", 3): 1, ("H", 0): 2, ("H", 1): 3}
NANG, NRAD = 2, 2


def structure():
    rng = np.random.default_rng(0)
    # He is not in the model, and the cell is triclinic
    symbols = ["O", "H", "H", "He", "O", "H", "O", "H", "H", "H"]
    return Atoms(symbols, scaled_positions=rng.random((10, 3)), pbc=True,
                 cell=[[7.0, 0.0, 0.0], [0.8, 7.5, 0.0], [-0.4, 0.9, 8.0]])


@pytest.fixture
def predict(tmp_path, monkeypatch):
    """Returns predict(gradient=False, zeta=1.0, ncut=20, ...) -> output of salted_prediction.build

    rep2: other settings of the second descriptor, prediction: section of that name in inp.yaml"""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    for d in ("wigners", "basis", "coefficients/averages"):
        (tmp_path / d).mkdir(parents=True)
    for lam in range(max(LMAX.values()) + 1):
        llmax, llvec = sph_utils.get_angular_indexes_symmetric(lam, NANG, NANG)
        np.savetxt(f"wigners/wigner_lam-{lam}_lmax1-{NANG}_lmax2-{NANG}.dat", w3j_of(lam, llmax, llvec))
    for spe, charge in (("O", 6.0), ("H", 1.0)):
        np.save(f"coefficients/averages/averages_{spe}.npy", rng.random(NMAX[spe, 0]))
        np.savetxt(f"basis/{spe}-local_pseudo.dat", [charge, 0.3])
    structure().write("geoms.xyz")
    charge_integrals = {(spe, l, n): 1.0 + rng.random() for spe, l in NMAX for n in range(NMAX[spe, l])}
    dipole_integrals = {key: 1.0 + rng.random() for key in charge_integrals}

    def run(gradient=False, zeta=1.0, ncut=20, average=True, qmcode="cp2k", lcut=3, seed=2, atoms=None, rep2={}, **prediction):
        rng = np.random.default_rng(seed)
        rep = {"rcut": 4.0, "nrad": NRAD, "nang": NANG, "neighspe": ["O", "H"]}
        periodic = {"periodic": "3D", "dfmetric": "coulomb"} if qmcode == "cp2k" else {}
        inp = {
            "salted": {"saltedname": "test", "saltedpath": "./", "verbose": False},
            "system": {"filename": "./geoms.xyz", "species": list(LMAX), "average": average, "average_scope": "all"},
            "qm": {"path2qm": "./", "qmcode": qmcode, "dfbasis": "random", **periodic},
            "descriptor": {"rep1": {"type": "rho", "sig": 0.5, **rep}, "rep2": {"type": "V", "sig": 1.0, **rep, **rep2},
                           "sparsify": {"ncut": ncut}},
            "gpr": {"z": zeta, "Menv": 5, "Ntrain": 1},
            **({"prediction": prediction} if prediction else {}),
        }
        (tmp_path / "inp.yaml").write_text(yaml.safe_dump(inp))
        Mspe, Vmat, power_env_sparse, vfps, nweights = {"O": 4, "H": 3}, {}, {}, {}, 0
        for lam in range(max(LMAX.values()) + 1):
            featsize = (2 * NRAD)**2 * sph_utils.get_angular_indexes_symmetric(lam, NANG, NANG)[0]
            vfps[lam] = rng.permutation(featsize)[:ncut]
            for spe in LMAX:
                if lam <= LMAX[spe]:
                    nenv = Mspe[spe] * (2 * lam + 1)
                    ncol = nenv - 1  # fewer columns than environments, as after removing small eigenvalues
                    Vmat[lam, spe] = rng.standard_normal((nenv, ncol))
                    # init_pred stores the projected features if zeta = 1
                    power_env_sparse[lam, spe] = rng.standard_normal((ncol if zeta == 1 else nenv, ncut or featsize))
                    nweights += NMAX[spe, lam] * ncol
        return salted_prediction.build(LMAX, NMAX, max(LMAX.values()), rng.standard_normal(nweights), power_env_sparse,
                                       Mspe, Vmat, vfps, charge_integrals, dipole_integrals, None, 1, 0, lcut, gradient,
                                       structure() if atoms is None else atoms)

    return run


@pytest.mark.parametrize("settings", [{}, dict(ncut=0), dict(lcut=1), dict(average=False), dict(qmcode="aims")])
def test_linear_model(predict, settings):
    """the coefficients, charge and dipole of the short way and of the general code"""
    new, ref = predict(**settings), predict(gradient=True, **settings)
    del ref[1]  # gradient of the coefficients
    assert len(new) == len(ref) == (1 if settings.get("qmcode") == "aims" else 3)
    ncoefs = {3: 3 * (4 + 9 + 10 + 7) + 6 * (2 + 9), 1: 3 * (4 + 9) + 6 * (2 + 9)}[settings.get("lcut", 3)]
    assert new[0].shape == ref[0].shape == (ncoefs,) and np.abs(ref[0]).min() > 0
    np.testing.assert_allclose(new[0], ref[0], rtol=0, atol=1e-12 * np.abs(ref[0]).max())
    if len(new) == 3:
        np.testing.assert_allclose(new[1], ref[1], rtol=1e-12)
        np.testing.assert_allclose([new[2][x] for x in "xyz"], [ref[2][x] for x in "xyz"], rtol=1e-10)


def test_another_model_in_the_same_process(predict):
    """what is kept between calls belongs to one model"""
    first, second = predict(seed=2)[0], predict(seed=3)[0]
    assert np.abs(first - second).max() > 1e-3
    np.testing.assert_array_equal(predict(seed=2)[0], first)


@pytest.mark.parametrize("rep2", [{}, {"type": "rho", "sig": 0.8}])
def test_steps_with_own_expansions(predict, rep2):
    """salted.soap and salted.lode write into arrays kept between the calls: every step of a trajectory must give the
    coefficients of featomic's expansions, also after a change of the number of atoms, and with two SOAP descriptors"""
    frames = [structure() for i in range(4)]
    for i, atoms in enumerate(frames):
        atoms.rattle(0.2, seed=i)
    del frames[2][:4]
    ref = [predict(atoms=atoms.copy(), rep2=rep2)[0] for atoms in frames]
    new = [predict(atoms=atoms.copy(), rep2=rep2, soap="salted", lode="salted")[0] for atoms in frames]
    assert len(salted_prediction._inputs["omega"]) == 2  # they were kept, one for each descriptor
    assert np.abs(ref[0] - ref[1]).max() > 1e-3
    for a, b in zip(new, ref):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())


def test_project_features():
    rng = np.random.default_rng(0)
    p, folded, atoms = rng.standard_normal((7, 5, 30)), rng.standard_normal((4, 30)), np.array([5, 0, 3])
    ref = np.einsum("imf,nf->inm", p[atoms], folded)
    np.testing.assert_allclose(sph_utils.project_features(p, atoms, folded), ref, rtol=0, atol=1e-13)
    assert sph_utils.project_features(p, atoms[:0], folded).shape == (0, 4, 5)
    p[3, 2, 1] = np.nan  # as equicombsparse_numba gives for an atom with an infinite expansion
    bad = np.isnan(sph_utils.project_features(p, atoms, folded))
    assert bad[2, :, 2].all() and bad.sum() == 4


def test_reorder_omega():
    rng = np.random.default_rng(0)
    omega = rng.standard_normal((4, 5, 7, 6)) + 1j * rng.standard_normal((4, 5, 7, 6))
    new = sph_utils.reorder_omega(omega)
    np.testing.assert_array_equal(new, np.transpose(omega, (1, 3, 0, 2)))
    assert new.flags.c_contiguous
