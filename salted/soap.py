"""SOAP expansion (descriptor of type "rho") as a sum over pairs of atoms, on all the cores.

Same numbers as featomic's SphericalExpansion with the hyperparameters of sys_utils.build_featomic_hyper_params,
for a single structure and without gradients. The Gaussian density of the atoms of species a, expanded around
atom i, is a sum over the neighbours j of that species within the cutoff:

    omega[i,a,nlm] = sum_(j in a) f(r_ij) R_nl(r_ij) Y_lm(r_ij)

    f(r)     smooth cutoff: 1 up to rcut-width, then a cosine that reaches 0 at rcut
    R_nl(r)  radial integral of a Gaussian at distance r with the radial function n, splined as in featomic

The atom i itself is the pair with r = 0. The splines depend only on the descriptor (see get_table). The
neighbours are found in the same loop, with the atoms sorted into boxes, so no list of pairs is stored.
"""

import math

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from numba import prange
from scipy.special import gamma, hyp1f1

from salted.lode import gto_basis
from salted.sph_utils import _njit_cached, complex_to_real_transformation

# Splines of the last descriptor settings, kept between calls (see get_table)
_table = {}


def radial_integral(r, l, sig, width, ortho):
    """Exact radial integral of every orthogonalised GTO and its derivative in r, shape (nr,nrad) each"""
    n = np.arange(len(width))
    a = 0.5*(n+l+3)
    b = l+1.5
    c = 0.5/sig**2
    d = 0.5/width**2
    r = np.asarray(r,float)[:,None]
    x = c*r
    z = x*x/(c+d)
    pref = (np.pi/sig**2)**0.75*gamma(a)/gamma(b)*(c+d)**(-a)*np.exp(-r*x)
    with np.errstate(over="ignore", invalid="ignore"):      # checked below
        F = hyp1f1(a,b,z)
        dF = a/b*hyp1f1(a+1,b+1,z)*2*c*x/(c+d)
        val = pref*x**l*F
        der = pref*x**l*(dF-2*x*F)
        if l > 0:
            der = der + pref*l*c*x**(l-1)*F
        val, der = val @ ortho.T, der @ ortho.T
    if not (np.isfinite(val).all() and np.isfinite(der).all()):
        raise ValueError(f"the radial integral of the SOAP expansion overflows: {sig=} is too small for this cutoff")
    return val, der


def hermite_coefficients(h, val, der):
    """Cubic Hermite splines on intervals of length h, as coefficients of 1, t, t^2, t^3 with 0 <= t <= 1.

    Shape (intervals,4,nrad).
    """
    v0, v1, d0, d1 = val[:-1], val[1:], h*der[:-1], h*der[1:]
    return np.stack([v0, d0, 3*(v1-v0)-2*d0-d1, 2*(v0-v1)+d0+d1],1)


def splined_radial_integral(l, sig, width, ortho, rcut, accuracy):
    """Radial integral as featomic evaluates it: a spline refined until its mean error is below accuracy.

    A trained model contains the error of this spline (about 1e-6 of the largest coefficient of an l in a
    gold-water cell), so it is reproduced and not improved. Every refinement halves all the intervals.
    """
    knots = np.append(np.arange(10)*(rcut/10), rcut)
    val, der = radial_integral(knots,l,sig,width,ortho)
    while True:
        nint = len(knots)-1
        coef = hermite_coefficients(rcut/nint,val,der)
        middle = 0.5*(knots[1:]+knots[:-1])
        val_middle, der_middle = radial_integral(middle,l,sig,width,ortho)
        error = np.abs(coef[:,0] + coef[:,1]/2 + coef[:,2]/4 + coef[:,3]/8 - val_middle)
        with np.errstate(divide="ignore", invalid="ignore"):
            if error.mean() < accuracy or (error/np.abs(val_middle)).mean() < accuracy:
                return coef
        if len(knots) + len(middle) > 10000:
            raise ValueError(f"the spline of the SOAP radial integral does not reach {accuracy=}")
        order = np.argsort(np.concatenate([knots,middle]))
        knots = np.concatenate([knots,middle])[order]
        val = np.concatenate([val,val_middle])[order]
        der = np.concatenate([der,der_middle])[order]


def build_table(rcut, sig, nrad, nang, accuracy):
    """Splines of all l on the same intervals, shape (intervals,4,(nang+1)*nrad)"""
    width, ortho = gto_basis(nrad,rcut)
    coefs = [splined_radial_integral(l,sig,width,ortho,rcut,accuracy) for l in range(nang+1)]
    nint = max(len(c) for c in coefs)
    for l in range(nang+1):
        while len(coefs[l]) < nint:
            # the same cubics, written on the two halves of every interval
            c0, c1, c2, c3 = np.moveaxis(coefs[l],1,0)
            left = np.stack([c0, c1/2, c2/4, c3/8],1)
            right = np.stack([c0+c1/2+c2/4+c3/8, c1/2+c2/2+3*c3/8, c2/4+3*c3/8, c3/8],1)
            coefs[l] = np.stack([left,right],1).reshape(-1,4,nrad)
    return np.ascontiguousarray(np.concatenate(coefs,axis=2))


def get_table(rcut, sig, nrad, nang, accuracy):
    """build_table, computed again only if the settings change"""
    key = (rcut,sig,nrad,nang,accuracy)
    if _table.get("key") != key:
        _table.update(value=build_table(rcut,sig,nrad,nang,accuracy),key=key)
    return _table["value"]


def harmonics_recursion(nang):
    """Coefficients of the recursion of add_pair for featomic's real spherical harmonics.

    Y_lm = q_lm(z) Re (x+iy)^m and Y_l-m = q_lm(z) Im (x+iy)^m, for a unit vector (x,y,z), with
    q_mm = start[m] and q_lm = up[l,m] z q_l-1,m + down[l,m] q_l-2,m.
    """
    start = np.zeros(nang+1)
    up, down = np.zeros((nang+1,nang+1)), np.zeros((nang+1,nang+1))
    start[0] = math.sqrt(1/(4*math.pi))
    for m in range(1,nang+1):
        start[m] = start[m-1]*math.sqrt((2*m+1)/(2*m))*(math.sqrt(2) if m == 1 else 1)
    for l in range(1,nang+1):
        for m in range(l):
            up[l,m] = math.sqrt((4*l*l-1)/(l*l-m*m))
            if m < l-1:
                down[l,m] = -up[l,m]*math.sqrt(((l-1)**2-m*m)/(4*(l-1)**2-1))
    return start, up, down


@_njit_cached(fastmath=True)
def add_pair(out, x, y, z, r, rcut, smooth, table, start, up, down, radial, Y):
    """out[lm,n] += f(r) R_nl(r) Y_lm(x,y,z) for a neighbour at distance r in the direction (x,y,z)"""
    nang = len(start)-1
    nrad = out.shape[1]

    t = r/rcut*table.shape[0]
    k = min(int(t),table.shape[0]-1)
    t -= k
    f = 1.0
    if r > rcut-smooth:
        f = 0.5*(1.0+math.cos(math.pi*(r-rcut+smooth)/smooth))
    for ln in range(table.shape[2]):
        radial[ln] = f*(table[k,0,ln] + t*(table[k,1,ln] + t*(table[k,2,ln] + t*table[k,3,ln])))

    re, im = 1.0, 0.0       # (x+iy)^m
    for m in range(nang+1):
        q, qold = start[m], 0.0
        for l in range(m,nang+1):
            if l > m:
                q, qold = up[l,m]*z*q + down[l,m]*qold, q
            Y[l*l+l+m] = q*re
            if m > 0:
                Y[l*l+l-m] = q*im
        re, im = re*x-im*y, re*y+im*x

    for l in range(nang+1):
        for lm in range(l*l,(l+1)*(l+1)):
            for n in range(nrad):
                out[lm,n] += Y[lm]*radial[l*nrad+n]


@_njit_cached(parallel=True, fastmath=True)
def expand(omega, centres, positions, box, sorted_positions, sorted_channel, first, nbox, nsearch, cell, periodic,
           rcut, smooth, table, start, up, down, r2c):
    """Fill omega[l,i,m,(species,n)], the expansion around the atoms centres[i].

    The boxes around the one of the centre are searched for neighbours, nsearch in every direction. In a periodic
    cell a box can come up several times, each time shifted by other cell vectors (cells smaller than the cutoff).
    r2c[l] turns the real spherical components into SALTED's complex ones.
    """
    nang = omega.shape[0]-1
    nrad = table.shape[2]//(nang+1)
    nspe = omega.shape[3]//nrad
    for i in prange(len(centres)):
        iat = centres[i]
        out = np.zeros((nspe,(nang+1)**2,nrad))
        radial, Y = np.empty(table.shape[2]), np.empty((nang+1)**2)

        for b0 in range(box[iat,0]-nsearch[0],box[iat,0]+nsearch[0]+1):
            s0, w0 = divmod(b0,nbox[0])
            for b1 in range(box[iat,1]-nsearch[1],box[iat,1]+nsearch[1]+1):
                s1, w1 = divmod(b1,nbox[1])
                for b2 in range(box[iat,2]-nsearch[2],box[iat,2]+nsearch[2]+1):
                    s2, w2 = divmod(b2,nbox[2])
                    if not periodic and (s0 != 0 or s1 != 0 or s2 != 0):
                        continue
                    # from the centre to the origin of this image of the cell
                    dx = s0*cell[0,0] + s1*cell[1,0] + s2*cell[2,0] - positions[iat,0]
                    dy = s0*cell[0,1] + s1*cell[1,1] + s2*cell[2,1] - positions[iat,1]
                    dz = s0*cell[0,2] + s1*cell[1,2] + s2*cell[2,2] - positions[iat,2]
                    ibox = (w0*nbox[1]+w1)*nbox[2]+w2
                    for j in range(first[ibox],first[ibox+1]):
                        x, y, z = sorted_positions[j,0]+dx, sorted_positions[j,1]+dy, sorted_positions[j,2]+dz
                        r2 = x*x+y*y+z*z
                        # a pair could be left out here, e.g. if neither atom has moved since the last call
                        if r2 >= rcut*rcut or sorted_channel[j] < 0:
                            continue
                        r = math.sqrt(r2)
                        if r < 1e-6:        # the centre itself: any direction, only l = 0 is not zero
                            x, y, z = 0.0, 0.0, 1.0
                        else:
                            x, y, z = x/r, y/r, z/r
                        add_pair(out[sorted_channel[j]],x,y,z,r,rcut,smooth,table,start,up,down,radial,Y)

        omega[:,i] = 0
        for l in range(nang+1):
            for m in range(2*l+1):
                for mr in range(2*l+1):
                    c = r2c[l,m,mr]
                    if c == 0:
                        continue
                    for ispe in range(nspe):
                        for n in range(nrad):
                            omega[l,i,m,ispe*nrad+n] += c*out[ispe,l*l+mr,n]


def sort_into_boxes(structure, rcut):
    """Sort the atoms into boxes at least as wide as the cutoff.

    Returns:
        positions: inside the cell, shape (natoms,3)
        cell: cell vectors, or the edges of a box around the atoms if the structure is not periodic
        box: indices of the box of every atom, shape (natoms,3)
        order: the atoms, box after box
        first: position in order of the first atom of every box, and the end of the last box
        nbox: number of boxes along every cell vector
        nsearch: how many boxes to search on each side of the one of the centre
    """
    if np.all(structure.pbc):
        cell = structure.cell.array
        if structure.cell.volume == 0.0:
            raise ValueError("the structure is periodic but has no cell")
        frac = structure.positions @ np.linalg.inv(cell)
        images = np.floor(frac)
        positions = structure.positions - images @ cell
        frac = frac - images
    elif not np.any(structure.pbc):
        low = structure.positions.min(axis=0)
        cell = np.diag(structure.positions.max(axis=0) - low + 1e-3)
        positions = structure.positions - low
        frac = positions/np.diag(cell)
    else:
        raise ValueError("the SOAP expansion needs a cell that is periodic in three directions or in none")

    height = 1.0/np.linalg.norm(np.linalg.inv(cell),axis=0)     # between opposite faces of the cell
    nbox = np.maximum(1,(height/rcut).astype(int))
    while np.prod(nbox.astype(float)) > max(1000,8*len(structure)):    # mostly empty space: larger boxes
        nbox = np.maximum(1,nbox//2)
    nsearch = np.ceil(rcut*nbox/height).astype(int)
    if not np.any(structure.pbc):
        nsearch = np.minimum(nsearch,nbox-1)    # nothing beyond the last box

    box = np.clip((frac*nbox).astype(int),0,nbox-1)
    ibox = (box[:,0]*nbox[1]+box[:,1])*nbox[2]+box[:,2]
    order = np.argsort(ibox,kind="stable")
    first = np.searchsorted(ibox[order],np.arange(np.prod(nbox)+1))
    return positions, cell, box, order, first, nbox, nsearch


def get_representation_coeffs_atomrange(
    structure: Atoms, rep: str, hyper_params: dict,
    rank: int, neighspe: list[str], species: list[str],
    nang: int, nrad: int, atoms_range: np.ndarray, out: np.ndarray | None = None,
) -> np.ndarray:
    """SOAP expansion around the atoms in atoms_range.

    Same arguments and output as sph_utils.get_representation_coeffs_atomrange for rep="rho". rank and species are
    not used. Atoms outside atoms_range and species that are only in neighspe contribute as neighbours.
    out: array returned by an earlier call. If it has the right shape it is overwritten and returned, which saves
    setting up the memory of a new one.
    """
    if rep != "rho":
        raise ValueError(f"salted.soap computes representation 'rho' only, not {rep!r}")

    rcut = hyper_params["cutoff"]["radius"]
    smooth = hyper_params["cutoff"]["smoothing"]["width"]
    sig = hyper_params["density"]["width"]
    accuracy = hyper_params["basis"]["spline_accuracy"]

    table = get_table(rcut,sig,nrad,nang,accuracy)
    positions, cell, box, order, first, nbox, nsearch = sort_into_boxes(structure,rcut)

    # position of each atom's species in neighspe, -1 if it is not there
    channel = np.full(len(structure),-1)
    for ispe,spe in enumerate(neighspe):
        channel[structure.numbers == atomic_numbers[spe]] = ispe

    r2c = np.zeros((nang+1,2*nang+1,2*nang+1),complex)
    for l in range(nang+1):
        r2c[l,:2*l+1,:2*l+1] = np.conj(complex_to_real_transformation([2*l+1])[0].T)
    shape = (nang+1,len(atoms_range),2*nang+1,len(neighspe)*nrad)
    omega = out if out is not None and out.shape == shape else np.empty(shape,complex)
    expand(omega,np.asarray(atoms_range,int),positions,box,positions[order],channel[order],first,nbox,nsearch,
           np.ascontiguousarray(cell),bool(np.all(structure.pbc)),float(rcut),float(smooth),table,
           *harmonics_recursion(nang),r2c)

    return omega
