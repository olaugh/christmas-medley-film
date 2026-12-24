"""sleeve_uv.py - an even check on a bent sleeve. base.cyl_uv() measures v along the nearest bone: on the outside of the elbow every point is nearest to the joint itself, so v stands
still there (one stripe fills the whole wedge), and on the inside it jumps. Here v and u of the sleeve below `start` metres from the shoulder are solved again, as evenly as the cloth allows
(least squares: grad v = along the limb, grad u = around it, both of length 1), on the mean of the given shapes of the mesh; above it they stay as they are."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl


def solve(faces, uv, P, axes, per, start, inner=()):
    """faces: lists of points; uv: per corner (n, 2); P: [(points, weight)] shapes of the same mesh; axes: for each shape (elbow, shoulder, wrist) of this arm. inner: faces of the turned-in hem, which only follow. -> new uv, moved corners"""
    k = np.r_[0, np.cumsum([len(f) for f in faces])]; n = max(map(max, faces)) + 1; v0 = np.full(n, np.nan)
    for i, f in enumerate(faces): v0[f] = uv[k[i]:k[i + 1], 1]
    pts = np.unique(np.concatenate([np.array(f) for f in faces])); u0 = np.zeros(n); u0[np.concatenate([np.array(f) for f in faces])] = uv[:, 0]
    rows, bu, bv, w = [], [], [], []; inner = set(inner)
    for (X, wt), (E, S, H) in zip(P, axes):
        a1, a2 = E - S, H - E; a1, a2 = a1 / np.linalg.norm(a1), a2 / np.linalg.norm(a2); mid = a1 + a2; mid /= np.linalg.norm(mid)
        for i, f in enumerate(faces):
            q = X[f]; c = q.mean(0); N = np.zeros(3)
            for a in range(len(f)): N += np.cross(q[a - 1] - c, q[a] - c)
            if np.linalg.norm(N) < 1e-12: continue
            N /= np.linalg.norm(N); s = np.clip(((c - E) @ mid) / .035, -1, 1); s = .5 + .5 * np.sin(s * np.pi / 2); d = a1 * (1 - s) + a2 * s; d = d - N * (d @ N)
            if np.linalg.norm(d) < 1e-6: continue
            d /= np.linalg.norm(d); g = np.cross(N, d)
            for a in range(len(f)): e = q[a] - q[a - 1]; rows.append((f[a - 1], f[a])); bv.append(e @ d); bu.append(e @ g); w.append((1e-3 if i in inner else 1.) * wt / max(np.linalg.norm(e), 1e-4) ** .5)
    rows = np.array(rows); bu, bv, w = map(np.array, (bu, bv, w)); m = len(rows)
    old = u0[rows[:, 1]] - u0[rows[:, 0]]; old -= per * np.round(old / per); up = v0[rows].max(1) < start
    if (old[up] * bu[up]).sum() < 0: bu = -bu                                   # which way round u runs
    G = sp.csr_matrix((np.r_[-w, w], (np.tile(np.arange(m), 2), np.r_[rows[:, 0], rows[:, 1]])), (m, n))
    fixed = np.zeros(n, bool); fixed[pts] = v0[pts] <= start; free = np.setdiff1d(pts, np.flatnonzero(fixed)); fx = np.flatnonzero(fixed)
    lsq = lambda b, x0: sl.spsolve((G[:, free].T @ G[:, free]).tocsc(), G[:, free].T @ (w * b - G[:, fx] @ x0[fx]))
    v = v0.copy(); v[free] = lsq(bv, v0)
    # u goes round: solved as the difference to the old u, whose steps are known modulo one turn
    du = np.zeros(n); r = bu - old; du[free] = lsq(r, du); u = u0 + du
    out = uv.copy(); moved = np.zeros(len(uv), bool); isfree = np.zeros(n, bool); isfree[free] = True
    for i, f in enumerate(faces):
        if not isfree[f].any(): continue
        a = u[f]; b = a - per * np.round((a - a[0]) / per); out[k[i]:k[i + 1]] = np.stack([b, v[f]], 1); moved[k[i]:k[i + 1]] = True
    return out, moved
