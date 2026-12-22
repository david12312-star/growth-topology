"""SIMP minimum-compliance topology optimization (MBB half beam).

Python port of the 88-line code by Andreassen et al. (2011),
doi:10.1007/s00158-010-0594-7.

Usage:
    python top88.py [nelx] [nely] [volfrac] [rmin] [ft]
    ft = 1: sensitivity filter, ft = 2: density filter
Example:
    python top88.py 150 50 0.5 6 2
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PENAL, EMIN = 3.0, 1e-9
OUT = Path(__file__).resolve().parent / "results"


def element_stiffness(nu=0.3):
    """Q4 plane-stress stiffness matrix, unit modulus and thickness."""
    a, b = np.array([[-1, 1, 1, -1], [-1, -1, 1, 1]])
    D = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
    k = np.zeros((8, 8))
    g = 1 / np.sqrt(3)
    for s in (-g, g):
        for t in (-g, g):
            B = np.zeros((3, 8))
            B[0, ::2] = B[2, 1::2] = a * (1 + b * t) / 2
            B[1, 1::2] = B[2, ::2] = b * (1 + a * s) / 2
            k += B.T @ D @ B / 4
    return k


def top88(nelx=60, nely=20, volfrac=0.5, rmin=2.4, ft=2, max_iter=500, tol=0.01):
    n = nelx * nely
    nodes = np.arange((nelx + 1) * (nely + 1)).reshape(nelx + 1, nely + 1)
    ndof = 2 * nodes.size
    edof = 2 * nodes[:-1, :-1].reshape(-1, 1) + [2, 3, 2 * nely + 4, 2 * nely + 5,
                                                   2 * nely + 2, 2 * nely + 3, 0, 1]
    iK = np.repeat(edof, 8, axis=1).ravel()
    jK = np.tile(edof, (1, 8)).ravel()
    KE = element_stiffness()

    # MBB half beam: load at top-left, symmetry on left edge, roller at bottom-right
    F = np.zeros(ndof)
    F[1] = -1
    fixed = np.r_[2 * nodes[0], ndof - 1]
    free = np.setdiff1d(np.arange(ndof), fixed)

    # filter matrix
    tree = cKDTree(np.indices((nelx, nely)).reshape(2, n).T)
    H = tree.sparse_distance_matrix(tree, rmin, output_type="coo_matrix")
    H.data = rmin - H.data
    H = diags(1 / np.asarray(H.sum(axis=1)).ravel()) @ H.tocsr()
    physical = (lambda x: H @ x) if ft == 2 else (lambda x: x)
    dv = H.T @ np.ones(n) if ft == 2 else np.ones(n)

    x = np.full(n, volfrac)
    history = []
    for it in range(1, max_iter + 1):
        rho = physical(x)
        E = EMIN + (1 - EMIN) * rho**PENAL
        K = coo_matrix(((E[:, None] * KE.reshape(1, 64)).ravel(), (iK, jK)),
                       shape=(ndof, ndof)).tocsc()
        U = np.zeros(ndof)
        U[free] = splu(K[free][:, free].tocsc()).solve(F[free])
        ce = np.einsum("ei,ij,ej->e", U[edof], KE, U[edof])
        c = float(E @ ce)
        dc = -PENAL * (1 - EMIN) * rho**(PENAL - 1) * ce
        dc = H.T @ dc if ft == 2 else (H @ (x * dc)) / np.maximum(1e-3, x)

        # optimality criteria update with bisection on the Lagrange multiplier
        lo, hi = 0.0, 1e9
        while (hi - lo) / (hi + lo) > 1e-3:
            lam = 0.5 * (lo + hi)
            xn = np.clip(x * np.sqrt(-dc / dv / lam), np.maximum(0, x - 0.2), np.minimum(1, x + 0.2))
            lo, hi = (lam, hi) if physical(xn).mean() > volfrac else (lo, lam)
        change = float(np.abs(xn - x).max())
        x = xn
        history.append((it, c, rho.mean(), change))
        print(f"it {it:3d}  c {c:10.4f}  vol {rho.mean():.3f}  change {change:.4f}", flush=True)
        if change <= tol:
            break
    return physical(x).reshape(nelx, nely).T, np.array(history)


if __name__ == "__main__":
    args = sys.argv[1:]
    nelx, nely = (int(a) for a in (args + ["60", "20"])[:2])
    volfrac, rmin = (float(a) for a in (args[2:] + ["0.5", "2.4"])[:2])
    ft = int(args[4]) if len(args) > 4 else 2
    rho, hist = top88(nelx, nely, volfrac, rmin, ft)
    OUT.mkdir(exist_ok=True)
    name = f"mbb_{nelx}x{nely}_ft{ft}"
    np.save(OUT / f"{name}.npy", rho)
    np.savetxt(OUT / f"{name}.csv", hist, delimiter=",", header="iter,compliance,volume,change")
    plt.imsave(OUT / f"{name}.png", np.hstack([rho[:, ::-1], rho]), cmap="gray_r", vmin=0, vmax=1)
    print("saved to", OUT)
