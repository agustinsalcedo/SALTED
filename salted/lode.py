"""LODE expansion (descriptor of type "V") as a matrix product.

Same numbers as featomic's LodeSphericalExpansion with the hyperparameters of
sys_utils.build_featomic_hyper_params, for a single structure and without gradients. The potential
of the smeared atoms of species a, expanded around atom i, is a sum over reciprocal-space vectors:

    omega[i,a,nlm] = 4pi/V sum_k i^l v(k) exp(ik.r_i) conj(S_a(k)) R_nl(k) Y_lm(k)

    v(k)    = 4pi/k^2 exp(-k^2 sig^2/2)      potential of one smeared atom
    S_a(k)  = sum_(j in a) exp(ik.r_j)       structure factor of species a
    R_nl(k) = int r^2 R_nl(r) j_l(kr) dr     radial integral, splined as in featomic

k and -k are summed together, which leaves a real matrix product: (centres and species) x k, times
k x (nlm). The second matrix depends only on the cell and on the descriptor (see get_table).

In a rectangular cell the k-vectors (+-kx,+-ky,+-kz) are summed together, which leaves an eighth of them and one
product for each of the 8 parities of Y_lm in x, y and z (see build_mirror_table).
"""

import math

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from numba import get_num_threads, prange
from scipy.special import gamma, hyp1f1

from salted.sph_utils import _njit_cached, complex_to_real_transformation

# Blocks of the matrix product: k-vectors (a multiple of 4) and centres computed together, small
# enough for each core to work in its own cache
KBLOCK = 64
CENTRE_BLOCK = 64
# k-vectors summed together in the structure factors
SF_BLOCK = 512

# Table of the last cell and descriptor settings, kept between calls (see get_table)
_table = {}


def _det(m):
    """Determinant, with featomic's order of operations"""
    return (m[0,0]*(m[1,1]*m[2,2] - m[2,1]*m[1,2])
          - m[0,1]*(m[1,0]*m[2,2] - m[1,2]*m[2,0])
          + m[0,2]*(m[1,0]*m[2,1] - m[1,1]*m[2,0]))


def k_vectors(cell, kcut):
    """Half of the reciprocal-space vectors with 0 < |k| < kcut (k and -k are counted once).

    Same arithmetic as featomic, so that a shell lying exactly on the cutoff is kept or dropped as there.

    Returns:
        gvec: integer components, shape (nk,3)
        khat: unit vectors, shape (nk,3)
        knorm: norms, shape (nk,)
        nmax: largest integer component along each reciprocal vector
    """
    a = cell.T
    idet = 1.0/_det(a)
    inverse = idet * np.array([
        [a[1,1]*a[2,2] - a[2,1]*a[1,2], a[0,2]*a[2,1] - a[0,1]*a[2,2], a[0,1]*a[1,2] - a[0,2]*a[1,1]],
        [a[1,2]*a[2,0] - a[1,0]*a[2,2], a[0,0]*a[2,2] - a[0,2]*a[2,0], a[1,0]*a[0,2] - a[0,0]*a[1,2]],
        [a[1,0]*a[2,1] - a[2,0]*a[1,1], a[2,0]*a[0,1] - a[0,0]*a[2,1], a[0,0]*a[1,1] - a[1,0]*a[0,1]],
    ])
    b = 2.0*np.pi*inverse
    m = np.array([[sum(b[i,q]*b[j,q] for q in range(3)) for j in range(3)] for i in range(3)])
    kvol = abs(_det(b))
    n1 = int(math.sqrt(m[1,1]*m[2,2] - m[1,2]*m[1,2])/kvol*kcut)
    n2 = int(math.sqrt(m[2,2]*m[0,0] - m[2,0]*m[2,0])/kvol*kcut)
    n3 = int(math.sqrt(m[0,0]*m[1,1] - m[0,1]*m[0,1])/kvol*kcut)

    grid = np.meshgrid(np.arange(n1+1), np.arange(-n2,n2+1), np.arange(-n3,n3+1), indexing="ij")
    gvec = np.stack(grid,-1).reshape(-1,3)
    half = (gvec[:,0] > 0) | ((gvec[:,0] == 0) & ((gvec[:,1] > 0) | ((gvec[:,1] == 0) & (gvec[:,2] > 0))))
    gvec = gvec[half]
    k = gvec[:,0:1]*b[0] + gvec[:,1:2]*b[1] + gvec[:,2:3]*b[2]
    k2 = k[:,0]*k[:,0] + k[:,1]*k[:,1] + k[:,2]*k[:,2]
    keep = k2 < kcut*kcut
    knorm = np.sqrt(k2[keep])
    return gvec[keep].astype(np.int32), k[keep]/knorm[:,None], knorm, np.array([n1,n2,n3])


def gto_basis(nrad, rcut):
    """Widths of featomic's radial GTOs, and the matrix that normalises and orthogonalises them (S^-1/2)"""
    n = np.arange(nrad)
    width = rcut*np.maximum(np.sqrt(n),1.0)/nrad
    n1, n2 = np.meshgrid(n,n)
    w1, w2 = width[n1], width[n2]
    e = 0.5*(3+n1+n2)
    overlap = ((0.5/w1**2 + 0.5/w2**2)**(-e) / (w1**n1*w2**n2)
               * gamma(e) / ((w1*w2)**1.5 * np.sqrt(gamma(n1+1.5)*gamma(n2+1.5))))
    norm = np.sqrt(2.0/(width**(2*n+3)*gamma(n+1.5)))
    eva, eve = np.linalg.eigh(overlap)
    return width, (eve/np.sqrt(eva)) @ eve.T @ np.diag(norm)


def radial_integral(k, l, width, ortho):
    """Exact radial integral of every orthogonalised GTO and its derivative in k, shape (nk,nrad) each"""
    n = np.arange(len(width))
    a = 0.5*(n+l+3)
    b = l+1.5
    k = np.asarray(k)[:,None]
    pref = np.sqrt(np.pi/2)*width**(n+3)*2.0**(0.5*n)*gamma(a)/gamma(b)*(width/np.sqrt(2))**l
    z = -0.5*(k*width)**2
    val = pref*hyp1f1(a,b,z)
    der = pref*a/b*hyp1f1(a+1,b+1,z)*(-k*width*width)*k**l
    if l > 0:
        der = der + l*k**(l-1)*val
    return (val*k**l) @ ortho.T, der @ ortho.T


def hermite(x, knots, val, der):
    """Cubic Hermite spline at the points x"""
    i = np.clip(np.searchsorted(knots,x,side="right")-1, 0, len(knots)-2)
    h = knots[i+1] - knots[i]
    t = ((x-knots[i])/h)[:,None]
    h = h[:,None]
    t2 = t*t
    t3 = t2*t
    return ((2*t3-3*t2+1)*val[i] + (t3-2*t2+t)*h*der[i]
            + (-2*t3+3*t2)*val[i+1] + (t3-t2)*h*der[i+1])


def splined_radial_integral(k, l, width, ortho, kcut, accuracy):
    """Radial integral as featomic evaluates it: a spline refined until its mean error is below accuracy.

    A trained model contains the error of this spline (up to 5e-5 of the largest coefficient of an l in a gold-water
    cell), so it is reproduced and not improved.
    """
    knots = np.append(np.arange(10)*(kcut/10), kcut)
    val, der = radial_integral(knots,l,width,ortho)
    while True:
        middle = 0.5*(knots[1:]+knots[:-1])
        val_middle, der_middle = radial_integral(middle,l,width,ortho)
        error = np.abs(hermite(middle,knots,val,der) - val_middle)
        with np.errstate(divide="ignore", invalid="ignore"):
            if error.mean() < accuracy or (error/np.abs(val_middle)).mean() < accuracy:
                return hermite(k,knots,val,der)
        if len(knots) + len(middle) > 10000:
            raise ValueError(f"the spline of the LODE radial integral does not reach {accuracy=}")
        knots = np.concatenate([knots,middle])
        order = np.argsort(knots)
        knots = knots[order]
        val = np.concatenate([val,val_middle])[order]
        der = np.concatenate([der,der_middle])[order]


def spherical_harmonics(nang, khat):
    """featomic's real spherical harmonics, shape (nk,(nang+1)**2), with lm = l*l+l+m"""
    nk = len(khat)
    cost = khat[:,2]
    sint = np.hypot(khat[:,0],khat[:,1])
    off_axis = sint > np.finfo(float).eps
    cosp = np.where(off_axis, khat[:,0]/np.where(off_axis,sint,1.0), 1.0)
    sinp = np.where(off_axis, khat[:,1]/np.where(off_axis,sint,1.0), 0.0)

    # normalised associated Legendre polynomials
    P = {(0,0): np.full(nk,1.0/np.sqrt(2*np.pi))}
    for l in range(1,nang+1):
        for m in range(l-1):
            A = np.sqrt((4*l*l-1)/(l*l-m*m))
            B = -np.sqrt(((l-1)**2-m*m)/(4*(l-1)**2-1))
            P[l,m] = A*(cost*P[l-1,m] + B*P[l-2,m])
        P[l,l-1] = cost*np.sqrt(2*l+1)*P[l-1,l-1]
        P[l,l] = -np.sqrt(1+0.5/l)*sint*P[l-1,l-1]

    Y = np.zeros((nk,(nang+1)**2))
    expm = np.ones(nk,complex)  # exp(i m phi)
    for m in range(nang+1):
        for l in range(m,nang+1):
            if m == 0:
                Y[:,l*l+l] = P[l,0]/np.sqrt(2)
            else:
                Y[:,l*l+l+m] = (-1)**m*P[l,m]*expm.real
                Y[:,l*l+l-m] = (-1)**m*P[l,m]*expm.imag
        expm = expm*(cosp + 1j*sinp)
    return Y


@_njit_cached(parallel=True)
def _fill_table(table, pref, radial, Y, lvec):
    """table[k,(lm,n)] = pref[k] radial[l,k,n] Y[k,lm] for the lm = lvec[:,1] with l = lvec[:,0].

    Written in parallel, so that its memory is spread over the whole node.
    """
    nk = len(pref)
    nrad = radial.shape[2]
    for k in prange(table.shape[0]):
        for i in range(len(lvec)):
            for n in range(nrad):
                table[k,i*nrad+n] = pref[k]*radial[lvec[i,0],k,n]*Y[k,lvec[i,1]] if k < nk else 0.0


@_njit_cached(parallel=True)
def _fill_mirror_table(table, pref, radial, Y, lvec):
    """Same values as _fill_table, in the order in which mirror_project reads them: table[k//4,(lm,n),k%4]"""
    nk = len(pref)
    nrad = radial.shape[2]
    for q in prange(table.shape[0]):
        table[q] = 0
        for i in range(len(lvec)):
            for n in range(nrad):
                for k in range(4*q,min(nk,4*q+4)):
                    table[q,i*nrad+n,k-4*q] = pref[k]*radial[lvec[i,0],k,n]*Y[k,lvec[i,1]]


def table_factors(cell, khat, knorm, sig, rcut, nrad, nang, accuracy):
    """The factors 4pi/V v(k), shape (nk,), R_nl(k), shape (nang+1,nk,nrad), and Y_lm(k), shape (nk,(nang+1)**2)"""
    kcut = 1.2*np.pi/sig
    width, ortho = gto_basis(nrad,rcut)
    radial = np.stack([splined_radial_integral(knorm,l,width,ortho,kcut,accuracy) for l in range(nang+1)])
    Y = spherical_harmonics(nang,khat)
    pref = 4*np.pi/abs(np.linalg.det(cell)) * 4*np.pi*np.exp(-0.5*knorm*knorm*sig*sig)/(knorm*knorm)
    return pref, radial, Y


def build_table(cell, sig, rcut, nrad, nang, accuracy):
    """Everything that depends only on the cell and on the descriptor settings.

    Returns:
        gvec, nmax: k-vectors, see k_vectors
        table_even, table_odd: 4pi/V i^l v(k) R_nl(k) Y_lm(k) for even and for odd l, with i^l replaced by its
            sign (see project). One row per k-vector, plus rows of zeros up to a multiple of 4
    """
    kcut = 1.2*np.pi/sig  # featomic's default
    gvec, khat, knorm, nmax = k_vectors(cell,kcut)
    nk = len(gvec)
    if nk == 0:
        raise ValueError(f"no k-vectors for the LODE expansion: the cell is too small for {sig=}")
    pref, radial, Y = table_factors(cell,khat,knorm,sig,rcut,nrad,nang,accuracy)
    for l in range(nang+1):
        radial[l] *= (-1.0)**((l+1)//2)
    tables = []
    for parity in range(2):
        lvec = np.array([[l,l*l+i] for l in range(parity,nang+1,2) for i in range(2*l+1)],int).reshape(-1,2)
        table = np.empty((nk+(-nk)%4,len(lvec)*nrad))
        _fill_table(table,pref,radial,Y,lvec)
        tables.append(table)
    return gvec, nmax, tables[0], tables[1]


def is_rectangular(cell):
    """Are the cell vectors along x, y and z?"""
    return np.count_nonzero(cell) == 3 and np.all(np.diag(cell) > 0)


def build_mirror_table(cell, sig, rcut, nrad, nang, accuracy):
    """Counterpart of build_table for a rectangular cell, with the k-vectors that have no negative component.

    The others are their mirror images. With x = r_i-r_j, the sum of i^l exp(ik.x) Y_lm(k) over the images of k is

        2^p i^l i^q Y_lm(k) t(kx x) t(ky y) t(kz z)

    where p is the number of components of k that are not zero, t the cosine for the directions in which Y_lm is even
    and the sine for the q directions in which it is odd. l+q is even, so the result is real.

    Returns:
        runs: k-vectors that differ only in gz, which increases by 1: first and last+1 k-vector, gx, gy and first gz.
            No run extends over a multiple of KBLOCK
        nmax: largest integer component along each direction
        tables: for each parity (4*odd in x + 2*odd in y + odd in z), 4pi/V v(k) 2^p i^(l+q) R_nl(k) Y_lm(k), stored
            as table[k//4,(lm,n),k%4]. Zeros fill it up to a multiple of 4 k-vectors and of 4 (lm,n)
        place: parity and position in the table of every lm
    """
    kcut = 1.2*np.pi/sig  # featomic's default
    gvec, khat, knorm, nmax = k_vectors(cell,kcut)
    keep = np.all(gvec >= 0,axis=1)
    gvec, khat, knorm = gvec[keep], khat[keep], knorm[keep]
    nk = len(gvec)
    if nk == 0:
        raise ValueError(f"no k-vectors for the LODE expansion: the cell is too small for {sig=}")
    pref, radial, Y = table_factors(cell,khat,knorm,sig,rcut,nrad,nang,accuracy)
    pref = pref * 2.0**np.count_nonzero(gvec,axis=1)

    lvecs = [[] for parity in range(8)]
    place = np.zeros(((nang+1)**2,2),int)
    for l in range(nang+1):
        for m in range(-l,l+1):
            # Y_lm is a polynomial in z times Re (x+iy)^m or, for negative m, Im (x+iy)^|m|
            odd = [(abs(m)+(m < 0))%2, int(m < 0), (l+m)%2]
            parity = 4*odd[0] + 2*odd[1] + odd[2]
            Y[:,l*l+l+m] *= (-1.0)**((l+sum(odd))//2)
            place[l*l+l+m] = parity, len(lvecs[parity])
            lvecs[parity].append([l,l*l+l+m])
    tables = []
    for lvec in lvecs:
        ncol = len(lvec)*nrad
        table = np.empty((math.ceil(nk/4),ncol+(-ncol)%4,4))
        _fill_mirror_table(table,pref,radial,Y,np.array(lvec,int).reshape(-1,2))
        tables.append(table)

    new_run = np.any(np.diff(gvec[:,:2],axis=0,prepend=-1) != 0,axis=1) | (np.arange(nk)%KBLOCK == 0)
    start = np.where(new_run)[0]
    runs = np.column_stack([start,np.append(start[1:],nk),gvec[start]])
    return runs, nmax, tuple(tables), place


def get_table(cell, sig, rcut, nrad, nang, accuracy):
    """build_table or, for a rectangular cell, build_mirror_table. Computed again only if the cell or the settings
    change (MD at fixed cell)"""
    key = (cell.tobytes(),sig,rcut,nrad,nang,accuracy)
    if _table.get("key") != key:
        _table.clear()  # frees the old table before the new one is built
        build = build_mirror_table if is_rectangular(cell) else build_table
        _table.update(value=build(cell,sig,rcut,nrad,nang,accuracy),key=key)
    return _table["value"]


def _edges(n, block):
    """Limits of blocks of at most block elements, as many for every thread"""
    nthreads = get_num_threads()
    nblocks = min(n,nthreads*math.ceil(n/(nthreads*block)))
    return np.linspace(0,n,nblocks+1).astype(int)


@_njit_cached(parallel=True, fastmath=True)
def structure_factors(phase1, phase2, phase3, gvec, nmax, channel, nspe, edges):
    """Real and imaginary part of the structure factor of each species, shape (nspe,2,nk)"""
    sf = np.zeros((nspe,2,len(gvec)))
    for ib in prange(len(edges)-1):
        k0, k1 = edges[ib], edges[ib+1]
        block = np.zeros((nspe,2,k1-k0))
        for j in range(len(channel)):
            ispe = channel[j]
            if ispe < 0:  # species that is not in neighspe
                continue
            for k in range(k0,k1):
                z = phase1[j,gvec[k,0]+nmax[0]]*phase2[j,gvec[k,1]+nmax[1]]*phase3[j,gvec[k,2]+nmax[2]]
                block[ispe,0,k-k0] += z.real
                block[ispe,1,k-k0] += z.imag
        sf[:,:,k0:k1] = block
    return sf


@_njit_cached(fastmath=True)
def _add_product(out, A, table, k0, nk):
    """out += A[:,:nk] @ table[k0:k0+nk], on 4 rows of A and 4 k-vectors at a time (both are multiples of 4)"""
    nrow, ncol = out.shape
    for q in range(0,nk,4):
        for r in range(0,nrow,4):
            a00, a01, a02, a03 = A[r,q], A[r,q+1], A[r,q+2], A[r,q+3]
            a10, a11, a12, a13 = A[r+1,q], A[r+1,q+1], A[r+1,q+2], A[r+1,q+3]
            a20, a21, a22, a23 = A[r+2,q], A[r+2,q+1], A[r+2,q+2], A[r+2,q+3]
            a30, a31, a32, a33 = A[r+3,q], A[r+3,q+1], A[r+3,q+2], A[r+3,q+3]
            for c in range(ncol):
                t0, t1, t2, t3 = table[k0+q,c], table[k0+q+1,c], table[k0+q+2,c], table[k0+q+3,c]
                out[r,c] += a00*t0 + a01*t1 + a02*t2 + a03*t3
                out[r+1,c] += a10*t0 + a11*t1 + a12*t2 + a13*t3
                out[r+2,c] += a20*t0 + a21*t1 + a22*t2 + a23*t3
                out[r+3,c] += a30*t0 + a31*t1 + a32*t2 + a33*t3


@_njit_cached(parallel=True, fastmath=True)
def project(omega, phase1, phase2, phase3, gvec, nmax, sf, table_even, table_odd, r2c, nrad, centres, edges):
    """Fill omega[l,i,m,(species,n)], the expansion around the atoms centres[i].

    Every thread takes blocks of centres and runs over all the k-vectors, KBLOCK at a time. With
    z = exp(ik.r_i) conj(S_a(k)), adding k and -k leaves 2 Re(z) for even l and 2 Im(z) for odd l.
    r2c[l] turns the real spherical components into SALTED's complex ones.
    """
    nk = len(gvec)
    nspe = sf.shape[0]
    nang = omega.shape[0]-1
    for ib in prange(len(edges)-1):
        i0, i1 = edges[ib], edges[ib+1]
        nrow = (i1-i0)*nspe
        nrow += (-nrow)%4
        even, odd = np.zeros((nrow,KBLOCK)), np.zeros((nrow,KBLOCK))
        out_even, out_odd = np.zeros((nrow,table_even.shape[1])), np.zeros((nrow,table_odd.shape[1]))

        for k0 in range(0,nk,KBLOCK):
            k1 = min(nk,k0+KBLOCK)
            for i in range(i0,i1):
                iat = centres[i]
                for k in range(k0,k1):
                    z = phase1[iat,gvec[k,0]+nmax[0]]*phase2[iat,gvec[k,1]+nmax[1]]*phase3[iat,gvec[k,2]+nmax[2]]
                    c, s = 2*z.real, 2*z.imag
                    for ispe in range(nspe):
                        r = (i-i0)*nspe+ispe
                        even[r,k-k0] = c*sf[ispe,0,k] + s*sf[ispe,1,k]
                        odd[r,k-k0] = s*sf[ispe,0,k] - c*sf[ispe,1,k]
            # k1 rounded up to a multiple of 4: those rows of the tables are zero
            n = k1-k0 + (k0-k1)%4
            _add_product(out_even,even,table_even,k0,n)
            _add_product(out_odd,odd,table_odd,k0,n)

        offset = [0,0]
        for l in range(nang+1):
            out = out_even if l%2 == 0 else out_odd
            for i in range(i0,i1):
                omega[l,i] = 0
                for m in range(2*l+1):
                    for mr in range(2*l+1):
                        x = r2c[l,m,mr]
                        if x == 0:
                            continue
                        for ispe in range(nspe):
                            for n in range(nrad):
                                omega[l,i,m,ispe*nrad+n] += x*out[(i-i0)*nspe+ispe,offset[l%2]+mr*nrad+n]
            offset[l%2] += (2*l+1)*nrad


@_njit_cached(parallel=True)
def cos_sin(x, n):
    """cos(2pi g x_j) and sin(2pi g x_j) of every atom j for g = 0 ... n, shape (natoms,n+1) each"""
    cos, sin = np.empty((len(x),n+1)), np.empty((len(x),n+1))
    for j in prange(len(x)):
        for g in range(n+1):
            phase = 2*np.pi*x[j]*g
            cos[j,g], sin[j,g] = math.cos(phase), math.sin(phase)
    return cos, sin


@_njit_cached(parallel=True, fastmath=True)
def mirror_structure_factors(cos1, sin1, cos2, sin2, cos3, sin3, runs, channel, nspe, edges):
    """Counterpart of structure_factors for a rectangular cell, shape (nspe,8,nk).

    sf[a,4*sx+2*sy+sz,k] = sum_(j in a) t(kx x_j) t(ky y_j) t(kz z_j), with t the sine in the directions where s = 1
    and the cosine in the others.
    """
    sf = np.zeros((nspe,8,runs[-1,1]))
    for ib in prange(len(edges)-1):
        k0, k1 = runs[edges[ib],0], runs[edges[ib+1]-1,1]
        block = np.zeros((nspe,8,k1-k0))
        for j in range(len(channel)):
            ispe = channel[j]
            if ispe < 0:  # species that is not in neighspe
                continue
            for irun in range(edges[ib],edges[ib+1]):
                g1, g2 = runs[irun,2], runs[irun,3]
                cc, cs = cos1[j,g1]*cos2[j,g2], cos1[j,g1]*sin2[j,g2]
                sc, ss = sin1[j,g1]*cos2[j,g2], sin1[j,g1]*sin2[j,g2]
                first, g3 = runs[irun,0]-k0, runs[irun,4]
                for k in range(runs[irun,1]-runs[irun,0]):
                    c, s = cos3[j,g3+k], sin3[j,g3+k]
                    block[ispe,0,first+k] += cc*c
                    block[ispe,1,first+k] += cc*s
                    block[ispe,2,first+k] += cs*c
                    block[ispe,3,first+k] += cs*s
                    block[ispe,4,first+k] += sc*c
                    block[ispe,5,first+k] += sc*s
                    block[ispe,6,first+k] += ss*c
                    block[ispe,7,first+k] += ss*s
        sf[:,:,k0:k1] = block
    return sf


@_njit_cached(fastmath=True)
def _mirror_phases(A, r, sf, k, cos1, sin1, cos2, sin2, cos3, sin3):
    """A[parity,k%KBLOCK,r+i] = sum_j t(kx (x_i-x_j)) t(ky (y_i-y_j)) t(kz (z_i-z_j)) for one k-vector and the centres i.

    One direction after the other: cos(a-b) = cos a cos b + sin a sin b, sin(a-b) = sin a cos b - cos a sin b.
    The loop over the centres is written so that the compiler vectorises it: contiguous arrays, indexed with i only.
    """
    kb, r1 = k%KBLOCK, r+len(cos1)
    for z in range(2):
        out0, out1, out2, out3 = A[z,kb,r:r1], A[2+z,kb,r:r1], A[4+z,kb,r:r1], A[6+z,kb,r:r1]
        b0, b1, b2, b3, b4, b5, b6, b7 = sf[0,k], sf[1,k], sf[2,k], sf[3,k], sf[4,k], sf[5,k], sf[6,k], sf[7,k]
        if z == 1:      # odd in z: sin(a-b) = cos a (-sin b) + sin a cos b
            b0, b1, b2, b3, b4, b5, b6, b7 = -b1, b0, -b3, b2, -b5, b4, -b7, b6
        for i in range(len(cos1)):
            c1, s1, c2, s2, c3, s3 = cos1[i], sin1[i], cos2[i], sin2[i], cos3[i], sin3[i]
            t0, t1, t2, t3 = c3*b0+s3*b1, c3*b2+s3*b3, c3*b4+s3*b5, c3*b6+s3*b7
            t0, t1, t2, t3 = c2*t0+s2*t1, s2*t0-c2*t1, c2*t2+s2*t3, s2*t2-c2*t3
            out0[i], out1[i], out2[i], out3[i] = c1*t0+s1*t2, c1*t1+s1*t3, s1*t0-c1*t2, s1*t1-c1*t3


@_njit_cached(parallel=True, fastmath=True)
def mirror_project(omega, cos1, sin1, cos2, sin2, cos3, sin3, runs, sf, tables, place, r2c, nrad, centres, edges):
    """Counterpart of project for a rectangular cell: one matrix product for each parity.

    The tables have only 18 to 60 columns (lm,n), too few for the innermost loop of _add_product. The product is
    therefore done with its factors transposed, and the innermost loop runs over the centres and species.
    """
    nk = sf.shape[2]
    nspe = sf.shape[0]
    nang = omega.shape[0]-1
    for ib in prange(len(edges)-1):
        i0, i1 = edges[ib], edges[ib+1]
        ncentres = i1-i0
        nrow = ncentres*nspe
        nrow += (-nrow)%4
        A = np.zeros((8,KBLOCK,nrow))
        out = [np.zeros((table.shape[1],nrow)) for table in tables]
        # phases of the centres of this block, with the centre as the last index
        c1, s1 = cos1[centres[i0:i1]].T.copy(), sin1[centres[i0:i1]].T.copy()
        c2, s2 = cos2[centres[i0:i1]].T.copy(), sin2[centres[i0:i1]].T.copy()
        c3, s3 = cos3[centres[i0:i1]].T.copy(), sin3[centres[i0:i1]].T.copy()

        run0 = 0
        for k0 in range(0,nk,KBLOCK):
            k1 = min(nk,k0+KBLOCK)
            run1 = run0
            while run1 < len(runs) and runs[run1,0] < k1:
                run1 += 1
            for irun in range(run0,run1):
                g1, g2 = runs[irun,2], runs[irun,3]
                for k in range(runs[irun,0],runs[irun,1]):
                    g3 = runs[irun,4]+k-runs[irun,0]
                    for ispe in range(nspe):
                        _mirror_phases(A,ispe*ncentres,sf[ispe],k,c1[g1],s1[g1],c2[g2],s2[g2],c3[g3],s3[g3])
            run0 = run1
            for parity in range(8):
                for k in range(k0,k1,4):
                    _add_product(out[parity],tables[parity][k//4],A[parity],k-k0,4)

        for l in range(nang+1):
            for i in range(i0,i1):
                omega[l,i] = 0
                for m in range(2*l+1):
                    for mr in range(2*l+1):
                        x = r2c[l,m,mr]
                        if x == 0:
                            continue
                        parity, col = place[l*l+mr,0], place[l*l+mr,1]
                        for ispe in range(nspe):
                            for n in range(nrad):
                                omega[l,i,m,ispe*nrad+n] += x*out[parity][col*nrad+n,ispe*ncentres+i-i0]


def get_representation_coeffs_atomrange(
    structure: Atoms, rep: str, hyper_params: dict,
    rank: int, neighspe: list[str], species: list[str],
    nang: int, nrad: int, atoms_range: np.ndarray, out: np.ndarray | None = None,
) -> np.ndarray:
    """LODE expansion around the atoms in atoms_range.

    Same arguments and output as sph_utils.get_representation_coeffs_atomrange for rep="V". rank and species are
    not used. Atoms outside atoms_range and species that are only in neighspe contribute as neighbours.
    out: array returned by an earlier call. If it has the right shape it is overwritten and returned, which saves
    setting up the memory of a new one.
    """
    if rep != "V":
        raise ValueError(f"salted.lode computes representation 'V' only, not {rep!r}")
    if not np.all(structure.pbc) or structure.cell.volume == 0.0:
        raise ValueError("the LODE expansion needs a cell that is periodic in the three directions")

    sig = hyper_params["density"]["smearing"]
    rcut = hyper_params["basis"]["radial"]["radius"]
    accuracy = hyper_params["basis"]["spline_accuracy"]
    cell = structure.cell.array
    centres = np.asarray(atoms_range,int)
    natoms_range = len(centres)
    nspe = len(neighspe)

    table = get_table(cell,sig,rcut,nrad,nang,accuracy)
    frac = structure.positions @ np.linalg.inv(cell)

    # position of each atom's species in neighspe, -1 if it is not there
    channel = np.full(len(structure),-1)
    for ispe,spe in enumerate(neighspe):
        channel[structure.numbers == atomic_numbers[spe]] = ispe

    r2c = np.zeros((nang+1,2*nang+1,2*nang+1),complex)
    for l in range(nang+1):
        r2c[l,:2*l+1,:2*l+1] = np.conj(complex_to_real_transformation([2*l+1])[0].T)
    shape = (nang+1,natoms_range,2*nang+1,nspe*nrad)
    omega = out if out is not None and out.shape == shape else np.empty(shape,complex)

    # exp(ik.r) of every atom is the product of three factors, one per reciprocal vector
    if is_rectangular(cell):
        runs, nmax, tables, place = table
        phases = [phase for i in range(3) for phase in cos_sin(frac[:,i],nmax[i])]
        runs_per_block = math.ceil(SF_BLOCK*len(runs)/runs[-1,1])
        sf = mirror_structure_factors(*phases,runs,channel,nspe,_edges(len(runs),runs_per_block))
        mirror_project(omega,*phases,runs,sf,tables,place,r2c,nrad,centres,_edges(natoms_range,CENTRE_BLOCK))
    else:
        gvec, nmax, table_even, table_odd = table
        phases = [np.exp(2j*np.pi*frac[:,i:i+1]*np.arange(-nmax[i],nmax[i]+1)) for i in range(3)]
        sf = structure_factors(*phases,gvec,nmax,channel,nspe,_edges(len(gvec),SF_BLOCK))
        project(omega,*phases,gvec,nmax,sf,table_even,table_odd,r2c,nrad,centres,_edges(natoms_range,CENTRE_BLOCK))

    return omega
