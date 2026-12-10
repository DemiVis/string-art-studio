"""L1 MILP at reduced resolution on the linearised density model (HiGHS)."""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from gl import *


def reduced_A(G, cand, P):
    """Block-averaged density matrix (P*P, len(cand)) and block-mean target density."""
    S = G.S
    blk = S // P
    pix = np.arange(S * S)
    bid = ((pix // S) // blk) * P + ((pix % S) // blk)
    bid = np.where(((pix // S) < P * blk) & ((pix % S) < P * blk), bid, -1)
    rows, cols, vals = [], [], []
    for j, e in enumerate(cand):
        sl = slice(G.off[e], G.off[e + 1])
        b = bid[G.idx[sl]]
        ok = b >= 0
        r = np.bincount(b[ok], weights=G.beta[sl][ok], minlength=P * P) / (blk * blk)
        nz = np.nonzero(r)[0]
        rows.append(nz); cols.append(np.full(len(nz), j)); vals.append(r[nz])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(P * P, len(cand)))
    Rt = physics.srgb_to_linear(np.asarray(G.lp.target_srgb, np.float64).reshape(-1))
    Tt = np.clip((Rt - G.thread) / (G.board - G.thread), np.exp(-3.0), 1.0)
    Dt = -np.log(Tt)
    Dm = np.bincount(bid[bid >= 0], weights=Dt[bid >= 0], minlength=P * P) / (blk * blk)
    wm = np.bincount(bid[bid >= 0], weights=G.w[bid >= 0], minlength=P * P) / (blk * blk)
    return A, Dm, wm


def solve_milp(G, B, ncand=4000, P=50, tlim=100, relax_only=False, x_rel=None):
    if x_rel is None:
        x_rel = relax_x(G, B, iters=60)
    cand = np.argsort(-x_rel)[:ncand]
    A, Dt, wm = reduced_A(G, cand, P)
    keep = wm > 0.5
    A, Dt = A[keep], Dt[keep]
    m, n = A.shape
    # variables: x (n), s (m) >= |A x - Dt|
    c = np.concatenate([np.zeros(n), np.ones(m)])
    I = sp.identity(m, format='csr')
    cons = [LinearConstraint(sp.hstack([A, -I]), -np.inf, Dt),         # Ax - s <= Dt
            LinearConstraint(sp.hstack([-A, -I]), -np.inf, -Dt),       # -Ax - s <= -Dt
            LinearConstraint(sp.hstack([sp.csr_matrix(np.ones((1, n))), sp.csr_matrix((1, m))]), 0, B)]
    integrality = np.concatenate([np.zeros(n) if relax_only else np.ones(n), np.zeros(m)])
    t = time.time()
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(0, np.concatenate([np.ones(n), np.full(m, np.inf)])),
               options={'time_limit': tlim, 'disp': False})
    x = np.zeros(G.E)
    if res.x is not None:
        x[cand] = res.x[:n]
    return x, res, time.time() - t, (m, n, A.nnz)
