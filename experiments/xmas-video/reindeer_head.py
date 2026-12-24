"""The reindeer's own sculpture: head with muzzle, mouth, lids, ears, nose, teeth, antlers, hooves and tail, made from distance
fields (smooth unions of ellipsoids and tapered capsules) and turned into quads by surface nets. All numpy, no bpy.

Head space: metres for a head of size 1, origin in the middle of the skull, x = the animal's left, -y forward, z up.
"""
import math
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree
import base as B
ss = B.smoothstep

# ------------------------------------------------------------- distance fields

def smin(a, b, k):
    h = np.clip(k - np.abs(a - b), 0, None) / k; return np.minimum(a, b) - h * h * k * .25


def smax(a, b, k): return -smin(-a, -b, k)


def rot(rx=0, ry=0, rz=0):
    a, b, c = np.radians([rx, ry, rz]); X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]); Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]); Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]); return Z @ Y @ X


def ell(P, c, r, R=None):
    q = P - np.array(c, float); q = q if R is None else q @ R; r = np.array(r, float); a = np.linalg.norm(q / r, axis=-1); b = np.linalg.norm(q / r ** 2, axis=-1); return a * (a - 1) / np.maximum(b, 1e-9)


def cap(P, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float); d = b - a; t = np.clip(((P - a) @ d) / (d @ d), 0, 1); return np.linalg.norm(P - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def nets(f, lo, hi, h, project=2):
    """surface nets: f(points) on a grid of step h -> points, quads facing outwards. Far cells are skipped by a coarse pass"""
    lo, hi = np.array(lo, float), np.array(hi, float); n = np.ceil((hi - lo) / h).astype(int) + 1; ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]; m = 6
    cg = np.meshgrid(*[a[::m] for a in ax], indexing='ij'); d = f(np.stack(cg, -1).reshape(-1, 3)).reshape(cg[0].shape); near = np.abs(d) < h * m * 2.4; near = near.repeat(m, 0).repeat(m, 1).repeat(m, 2)[:n[0], :n[1], :n[2]]
    if near.shape != tuple(n): near = np.pad(near, [(0, n[i] - near.shape[i]) for i in range(3)], mode='edge')
    D = d.repeat(m, 0).repeat(m, 1).repeat(m, 2)[:n[0], :n[1], :n[2]]; D = np.pad(D, [(0, n[i] - D.shape[i]) for i in range(3)], mode='edge').copy(); i = np.nonzero(near); D[i] = f(np.stack([ax[k][i[k]] for k in range(3)], 1))
    s = D < 0; c = np.zeros(n - 1, int); C = [D[a:n[0] - 1 + a, b:n[1] - 1 + b, e:n[2] - 1 + e] for a in (0, 1) for b in (0, 1) for e in (0, 1)]; k = sum((q < 0).astype(int) for q in C); act = np.nonzero((k > 0) & (k < 8)); idx = np.full(n - 1, -1); idx[act] = np.arange(len(act[0]))
    V = np.zeros((len(act[0]), 3)); cnt = np.zeros(len(V)); cor = [(a, b, e) for a in (0, 1) for b in (0, 1) for e in (0, 1)]; val = [q[act] for q in C]
    for i0 in range(8):
        for j in range(3):
            if cor[i0][j]: continue
            q = list(cor[i0]); q[j] = 1; i1 = cor.index(tuple(q)); a, b = val[i0], val[i1]; x = (a < 0) != (b < 0); t = a[x] / (a[x] - b[x]); p = np.tile(np.array(cor[i0], float), (x.sum(), 1)); p[:, j] = t; V[x] += p; cnt[x] += 1
    V = V / cnt[:, None]; V = lo + h * (np.stack(act, 1) + V); F = []
    for a in range(3):
        b, e = (a + 1) % 3, (a + 2) % 3; sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3; sl0[a], sl1[a] = slice(0, -1), slice(1, None); x = s[tuple(sl0)] != s[tuple(sl1)]; g = np.array(np.nonzero(x)); ok = (g[b] > 0) & (g[e] > 0) & (g[b] < n[b] - 1) & (g[e] < n[e] - 1); g = g[:, ok]; q = []
        for db, de in ((1, 1), (0, 1), (0, 0), (1, 0)): w = g.copy(); w[b] -= db; w[e] -= de; q.append(idx[tuple(w)])
        q = np.stack(q, 1); inside = s[tuple(g)]; q[~inside] = q[~inside][:, ::-1]; F.append(q)
    F = np.concatenate(F); F = F[(F >= 0).all(1)]
    for _ in range(project):                       # on to the surface itself, with a little even spacing
        e = 1e-4; G = np.stack([f(V + e * np.eye(3)[k]) - f(V - e * np.eye(3)[k]) for k in range(3)], 1); g2 = np.maximum((G ** 2).sum(1), 1e-12); dv = f(V); V = V - np.clip(dv, -h, h)[:, None] * G / np.sqrt(g2)[:, None]
    A = B._smoother(B._adj(_edges4(F), len(V))); V = V + .5 * (A @ V - V); dv = f(V); G = np.stack([f(V + e * np.eye(3)[k]) - f(V - e * np.eye(3)[k]) for k in range(3)], 1); V = V - np.clip(dv, -h, h)[:, None] * G / np.linalg.norm(G, axis=1)[:, None].clip(1e-9)
    return V, F


def _edges4(F): e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); e = np.sort(e, 1); return np.unique(e, axis=0)

# ------------------------------------------------------------- the head

HEAD = dict(cran_w=1., cran_h=1., cran_d=1., cheeks=1., cheek_low=0., fluff=1., muz_w=.050, muz_h=.036, muz_out=.040, muz_z=-.050, lobes=1., chin=1., mouth=.041, smile=1., nose_z=.0285, nose_bed=1.,
            eye_r=.0395, eye_x=.0585, eye_y=-.066, eye_z=-.004, eye_out=9., lid=49., lid_low=-43., lid_tilt=4., corner=30., jaw_open=10.)
# The mouth of a snout, for every reindeer; shares of the closed smile's half width (x) and of its corners' height (z). Ours, judged by eye on renders. The study's estimates (motion-3.json, audit-rfast: oo .55, oh .65, ah .80,
# eh .75, ee .82 of the closed width) still read as a cut across the snout at film size, so the line is shorter here
MOUTH = dict(purse=(.58, .34), round=(.30, -.15), oval=.0036, part=.66, arch=.0040, pout=.0060, tuck=.0070, reach=.062)


class Head:
    """a soft toy's head: a big round skull, full cheeks low down, a short button of a muzzle, large eyes below the middle"""
    def __init__(s, neck=(), **k):
        """neck: points (3 each) and radii from the skull down, in head space: [(p, r), ...]"""
        bad = set(k) - set(HEAD); assert not bad, bad; s.k = {**HEAD, **k}; s.neck = neck; q = s.k
        s.eye = {'L': np.array([q['eye_x'], q['eye_y'], q['eye_z']]), 'R': np.array([-q['eye_x'], q['eye_y'], q['eye_z']])}; s.er = q['eye_r']
        s.mc = np.array([0, -.104, q['muz_z']]); s.mr = np.array([q['muz_w'], q['muz_out'] + .012, q['muz_h']]); s.tip = np.array([0, s.mc[1] - s.mr[1], q['muz_z']])
        s.mz0 = q['muz_z'] - .46 * q['muz_h']; s.yf = s.tip[1] + .006; s.yc = s.mc[1]; s.nosep = s.tip + [0, .0118, q['nose_z']]; s.hinge = np.array([0, -.014, q['muz_z'] - .004])
        ys = np.linspace(s.yf + .004, -.070, 60); xs = np.linspace(0, .11, 221); G = np.stack(np.meshgrid(ys, xs, indexing='ij'), -1).reshape(-1, 2); d = s.sdf(np.c_[G[:, 1], G[:, 0], np.full(len(G), s.mz0 + .008 * q['smile'])]).reshape(60, 221) > 0; hw = xs[np.argmax(d, 1)]; s.yc = float(ys[np.argmax(hw > q['mouth'])])      # the corners: where the face is that wide

    def mouth_z(s, y, x=0.):
        """height of the mouth line, rising to the corners"""
        t = np.clip((y - s.yf) / (s.yc - s.yf), 0, 1.4); return s.mz0 - .0025 * np.sin(np.pi * np.clip(t, 0, 1)) + s.k['smile'] * (.0110 * t ** 1.8 + .0125 * np.minimum(1.2, np.abs(x) / s.k['muz_w']) ** 2.)

    def skull(s, X):
        """the big soft form without muzzle and neck; X has x >= 0"""
        q = s.k; d = ell(X, (0, .006, .034), (.121 * q['cran_w'], .113 * q['cran_d'], .104 * q['cran_h']))
        d = smin(d, ell(X, (.050, -.022, -.040 - .012 * q['cheek_low']), (.073 * q['cheeks'], .078, .060)), .055)
        if q['fluff']:                              # three rounded points of cheek fur
            f = q['fluff']; w = .050 + .073 * q['cheeks']
            for dz, dx, l, r in ((-.014, -.006, .046, .030), (-.046, -.006, .050, .030), (-.074, -.022, .042, .026)): a = np.array([w - .040 + dx, -.032, dz]); d = smin(d, cap(X, a, a + np.array([l * f, .034, -.012 * f]), r, .0085), .022)
        return d

    def sdf(s, P, lips=True):
        """lips=False: without the groove of the mouth and the split under the nose"""
        q = s.k; X = np.concatenate([np.abs(P[:, :1]), P[:, 1:]], 1); er = s.er; d = s.skull(X)
        for (a, ra), (b, rb) in zip(s.neck[:-1], s.neck[1:]): d = smin(d, cap(X, a, b, ra, rb), .04)
        d = smin(d, ell(X, s.eye['L'] + [0, .010, .0], (er * 1.22, er * 1.20, er * 1.22)), .030)      # the face wraps the eye
        d = smin(d, ell(X, s.mc, s.mr), .026)      # the muzzle
        d = smin(d, ell(X, [.40 * q['muz_w'], s.tip[1] + .024, q['muz_z'] - .002], (.52 * q['muz_w'], .026, .72 * q['muz_h'])), .012) if q['lobes'] else d      # the two soft halves of the upper lip
        d = smin(d, ell(X, s.nosep + [0, .010, -.003], (.0235 * q['nose_bed'], .0150, .0190 * q['nose_bed'])), .014)      # a cushion the nose sinks into
        d = smin(d, ell(X, (0, s.tip[1] + .036, s.mz0 - .0125 * q['chin']), (.60 * q['muz_w'], .030, .0165 * q['chin'])), .014)      # chin
        f = X[:, 2] - s.mouth_z(X[:, 1], X[:, 0]); fr = ss(s.yc + .008, s.yc - .008, X[:, 1]); d = d + .0038 * np.exp(-(f / .0034) ** 2) * fr * lips      # lip line, and the split under the nose
        d = d + lips * .0030 * np.exp(-(X[:, 0] / .0030) ** 2) * ss(s.nosep[2], s.nosep[2] - .008, X[:, 2]) * ss(-.003, .003, f) * ss(s.tip[1] + .020, s.tip[1] + .008, X[:, 1])
        v = X - s.eye['L']; a, fw, u = s.axis('L'); c = smax(np.linalg.norm(v, axis=1) - 1.145 * er, .40 * er - v @ fw, .006); d = smax(d, -c, .008)      # the opening, only in front: skin covers the eyeball everywhere else
        return d

    def build(s, h=.0030):
        k = s.k; zl = min([a[0][2] - a[1] for a in s.neck] + [-.2]) - .02; yb = max([a[0][1] + a[1] for a in s.neck] + [.12]) + .03
        V, F = nets(s.sdf, (-.19, s.yf - .03, zl), (.19, yb, .19), h); s.cut_mouth(V, F); s.weights(); return s

    def cut_mouth(s, V, F):
        f = V[:, 2] - s.mouth_z(V[:, 1], V[:, 0]); sg = f >= 0; P = [tuple(v) for v in V]; n = len(V); new = {}
        cr = np.stack([sg[F[:, i]] != sg[F[:, (i + 1) % 4]] for i in range(4)], 1); spl = cr.any(1) & (V[F][:, :, 1].mean(1) < s.yc) & (V[F][:, :, 2].mean(1) > s.mz0 - .012)
        ex = []
        def cut(a, b):
            q = (min(a, b), max(a, b))
            if q not in new: t = f[q[0]] / (f[q[0]] - f[q[1]]); new[q] = n + len(ex); ex.append(V[q[0]] + t * (V[q[1]] - V[q[0]]))
            return new[q]
        for q, c in zip(F[spl], cr[spl]):
            for i in range(4):
                if c[i]: cut(int(q[i]), int(q[(i + 1) % 4]))
        out, seg, low = [], [], []
        for q, sp_ in zip(F, spl):
            l = []
            for i in range(4):
                a, b = int(q[i]), int(q[(i + 1) % 4]); l.append(a); e = (min(a, b), max(a, b))
                if e in new: l.append(new[e])
            if not sp_: out.append(l); low.append(False); continue
            cs = [i for i, v in enumerate(l) if v >= n]
            if len(cs) != 2: out.append(l); low.append(False); continue
            i, j = cs; a, b = l[i:j + 1], l[j:] + l[:i + 1]; ua = sg[a[1]]
            for g, u in ((a, ua), (b, not ua)): out.append(g); low.append(not u)
            seg.append((l[i], l[j]))
        nb = {}
        for a, b in seg: nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
        seen, best = set(), []                       # the longest line is the mouth; stray cuts beside it only add points
        for v0 in nb:
            if v0 in seen: continue
            st, comp = [v0], []; seen.add(v0)
            while st:
                v = st.pop(); comp.append(v)
                for w_ in nb[v]:
                    if w_ not in seen: seen.add(w_); st.append(w_)
            if len(comp) > len(best): best = comp
        ends = [v for v in best if len(nb[v]) == 1]; assert len(ends) == 2, f'mouth seam has {len(ends)} ends'
        VV = np.concatenate([V, np.array(ex)]); st = max(ends, key=lambda v: VV[v, 0]); path = [st]; prev = None
        while True:
            nx = [v for v in nb[path[-1]] if v != prev]
            if not nx: break
            prev = path[-1]; path.append(nx[0])
        path = np.array(path); m = len(path); dup = np.arange(m - 2) + len(VV); mp = dict(zip(path[1:-1].tolist(), dup.tolist())); lowp = np.r_[path[0], dup, path[-1]]
        out = [[mp.get(v, v) for v in q] if l else q for q, l in zip(out, low)]; VV = np.concatenate([VV, VV[path[1:-1]]])
        # the seam curve, evened out (it is what one sees as the mouth line)
        c = VV[path].copy()
        for _ in range(6): c[1:-1] = .5 * c[1:-1] + .25 * (c[2:] + c[:-2])
        VV[path] = c; VV[lowp] = c
        # the bag: from each lip inwards, over the palate or the floor, to the back
        S = np.array([.03, .07, .14, .25, .42, .62, .82, 1.]); back = np.stack([c[:, 0] * .35, np.full(m, s.yc + .034), np.full(m, s.mouth_z(np.array([s.yc]))[0] - .008)], 1); rows = []
        ed = np.minimum(1, np.minimum(np.arange(m), np.arange(m)[::-1]) / (m * .22))[:, None] ** 1.3
        for sgn, hz, start in ((1, .44 * s.k['muz_h'], path), (-1, .009 * min(1, s.k['chin']), lowp)):
            prof = np.array([.10, .26, .55, .85, 1., .95, .6, 0.]); prv = start
            for t, z in zip(S, prof):
                p = c + (back - c) * t; p[:, 2] += (sgn * hz * z * ed[:, 0]); i = np.arange(m) + len(VV); VV = np.concatenate([VV, p]); rows.append(i)
                for a in range(m - 1): g = [int(prv[a]), int(prv[a + 1]), int(i[a + 1]), int(i[a])]; out.append(g if sgn > 0 else g[::-1])
                prv = i
        s.P, s.F, s.seam, s.bagT = VV, out, (path, lowp), S; s.bag0 = rows[0][0]; s.bagrows = rows; s.m = m; s.curve = c
        N = B.normals(VV, out); mid = path[m // 2]; k0 = rows[2][m // 2]                    # palate looks down
        if B.normals(VV, out[-(m - 1) * 16:-(m - 1) * 8])[k0][2] > 0: out[-(m - 1) * 16:] = [g[::-1] for g in out[-(m - 1) * 16:]]

    def weights(s):
        """w = share of the jaw at every point, spread over the cheeks as evenly as the skin allows"""
        V = s.P; n = len(V); e = B._edges(s.F); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.curve, axis=0), axis=1))]; i0 = int(np.argmin(np.abs(s.curve[:, 0]))); s.u = np.where(d <= d[i0], 1 - d / d[i0], (d[i0] - d) / (d[-1] - d[i0]))      # along the lips: 1 the animal's left corner, 0 the middle, -1 the right one
        a = np.abs(s.u); s.w = s._share(e, np.clip(1 - (a / MOUTH['part']) ** 2.2, 0, 1) ** .6); s.w_laugh = s._share(e, np.clip(1 - a ** 2.3, 0, 1) ** .75)      # singing opens the middle of the line only, a laugh all of it
        out = np.arange(n) < s.bag0; f = V[:, 2] - s.mouth_z(V[:, 1], V[:, 0]); path, lowp = s.seam; s.low = np.zeros(n, bool); s.low[out] = (f < 0)[out]; s.low[lowp] = True; s.low[path[:]] = False; s.bag = ~out
        for r, i in enumerate(s.bagrows): s.low[i] = r >= len(s.bagT)
        s._sing(e)

    def _share(s, e, lip):
        V = s.P; n = len(V); w = np.full(n, np.nan); f = V[:, 2] - s.mouth_z(V[:, 1], V[:, 0]); out = np.arange(n) < s.bag0; path, lowp = s.seam
        low = f < 0; w[out & ~low & (V[:, 1] < s.yc - .004)] = 0; w[out & low & (V[:, 1] < s.yc - .002) & (f > -.030) & (f < -.006) & (np.abs(V[:, 0]) < .42 * np.abs(s.curve[0, 0]))] = 1; w[out & ((V[:, 2] > s.mz0 + .030) | (V[:, 1] > -.045) | (V[:, 2] < s.mz0 - .052) | (np.abs(V[:, 0]) > .082))] = 0
        w[path] = 0; w[lowp] = lip; w[path[[0, -1]]] = 0      # the open mouth is round, not a box
        W_ = 1 / (np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + .0004); A = sp.csr_matrix((np.r_[W_, W_], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)); L = sp.diags(np.asarray(A.sum(1)).ravel()) - A; fr = np.isnan(w) & out; kn = ~np.isnan(w) & out; I, K = np.nonzero(fr)[0], np.nonzero(kn)[0]
        w[I] = factorized(L[I][:, I].tocsc())(-L[I][:, K] @ w[K]); M = len(s.bagT)
        for r, i in enumerate(s.bagrows): t = s.bagT[r % M]; w[i] = w[path if r < M else lowp] * (1 - t ** 3)
        return w

    def _sing(s, e):
        """the keys of the open mouth, each as a displacement of the whole mesh (s.D) and of both lips (s.lipD: upper, lower). They hang on the lip line: it goes to its new place on the muzzle, the skin follows evenly and slides
        over the form without changing it, nose and eyes stay. part = the line shorter and at rest, as in singing; round = shorter still and pushed forward; upper = the upper lip gives a little; press = the opening reaches the corners (laughs)"""
        V, c, (path, lowp), M = s.P, s.curve, s.seam, MOUTH; n = len(V); a = np.abs(s.u); X = np.abs(c[[0, -1], 0]).mean(); i0 = int(np.argmin(a)); zc = c[i0, 2]; rise = c[[0, -1], 2].mean() - zc; soft = lambda P: s.sdf(P, 0.); d0 = soft(c)
        def lay(x, z):                               # on the muzzle, as deep in it as before, seen from the front
            y = np.linspace(s.tip[1] - .02, -.05, 260); q = np.stack([np.repeat(x, 260), np.tile(y, len(x)), np.repeat(z, 260)], 1); v = soft(q).reshape(len(x), 260) - d0[:, None]; k = np.argmax(v < 0, 1).clip(1); r = np.arange(len(x)); g = v[r, k - 1] / (v[r, k - 1] - v[r, k]); return np.stack([x, y[k - 1] + g * (y[1] - y[0]), z], 1)
        out = np.arange(n) < s.bag0; dc = cKDTree(c).query(V)[0]; eye = np.min([np.linalg.norm(V - s.eye[q], axis=1) for q in 'LR'], 0); free = out & (dc < M['reach']) & (eye > 1.45 * s.er) & (np.linalg.norm(V - s.nosep, axis=1) > .029) & (V[:, 1] < -.030); lip = np.r_[path, lowp[1:-1]]; free[lip] = False
        e = e[out[e].all(1)]; W_ = 1 / (np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + .0004); A = sp.csr_matrix((np.r_[W_, W_], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)); g = np.asarray(A.sum(1)).ravel(); L = sp.diags(g) - A; Q = (L @ sp.diags(1 / np.maximum(g, 1e-9)) @ L + .03 * L).tocsr(); I = np.nonzero(free)[0]; fac = factorized(Q[I][:, I].tocsc()); QK = Q[I][:, lip]
        def spread(up, lw, slide=True):
            D = np.zeros((n, up.shape[1])); D[path] = up; D[lowp[1:-1]] = lw[1:-1]; D[I] = -np.stack([fac(b) for b in (QK @ D[lip]).T], 1)
            if slide:
                q = V[I]; r = soft(q); p = q + D[I]
                for _ in range(3): G = np.stack([soft(p + 1e-4 * v) - soft(p - 1e-4 * v) for v in np.eye(3)], 1); G /= np.linalg.norm(G, axis=1)[:, None].clip(1e-9); p = p - np.clip(soft(p) - r, -.004, .004)[:, None] * G
                D[I] = p - q
            return D
        def bag(D):
            for r, i in enumerate(s.bagrows): D[i] = D[path if r < len(s.bagT) else lowp] * (1 - s.bagT[r % len(s.bagT)] ** 2)
            return D
        line = lambda w, h: lay(X * w * s.u, zc + rise * h * a ** 2.) - c; s.D = {}
        d = line(*M['purse']); p = M['tuck'] * a[:, None] ** 1.6; s.D['part'] = bag(spread(d, d) + spread(p, p, False) * [0, 1, 0])      # its corners lie a little deeper, so that the opening shows from the side
        d = line(*M['round']); p = M['pout'] * (1 - .35 * a ** 2)[:, None]; o = M['oval'] * np.sqrt(np.clip(1 - a ** 2, 0, 1))[:, None] * [0, 0, 1]; s.D['round'] = bag(spread(d + o, d - o) + spread(p, p, False) * [0, -1, 0])
        arch = np.clip(1 - (a / (M['part'] + .06)) ** 2., 0, 1)[:, None] ** .75; up = np.zeros((len(c), 3)); up[:, 2] = M['arch'] * arch[:, 0]; s.D['upper'] = bag(spread(up, 0 * up))
        s.D['press'] = (s.w_laugh - s.w)[:, None] * (s.jaw(V) - V); s.lipD = {k: (v[path], v[lowp]) for k, v in s.D.items()}

    def jaw(s, P, open=1.):
        """points as the jaw carries them, open = 1 at its widest"""
        t = math.radians(s.k['jaw_open'] * open); q = P - s.hinge; return s.hinge + np.stack([q[:, 0], q[:, 1] * math.cos(t) - q[:, 2] * math.sin(t), q[:, 1] * math.sin(t) + q[:, 2] * math.cos(t)], 1)

    # -- expressions: displacement of any point near the face, by key
    def key(s, name, P, low=None):
        if name in s.D: return s.D[name] if P is s.P else np.zeros_like(P)      # the open mouth: made for the skin and the drawn line (line_key); the nose keeps still
        D = np.zeros_like(P); x = np.abs(P[:, 0]); sx = np.sign(P[:, 0]); c = s.curve[0].copy(); c[0] = abs(c[0]); g = lambda q, r: np.exp(-(((np.stack([x, P[:, 1], P[:, 2]], 1) - q) / r) ** 2).sum(1)); e = s.eye['L']
        cor = g(c, .021); chk = g([e[0] + .012, -.085, e[2] - .052], .030); vis = ss(.03, -.03, P[:, 1]); far = ss(1.06 * s.er, 1.5 * s.er, np.min([np.linalg.norm(P - s.eye[q], axis=1) for q in 'LR'], 0))
        if name == 'smile': D[:, 2] = .0115 * cor + .010 * chk * far; D[:, 0] = sx * (.0070 * cor + .004 * chk * far); D[:, 1] = .006 * cor - .004 * chk * far
        elif name == 'wide': D[:, 0] = sx * .010 * cor; D[:, 1] = .006 * cor; D[:, 2] = .003 * cor
        elif name == 'sad': D[:, 2] = -.011 * cor; D[:, 1] = -.003 * cor
        elif name == 'nose_up': D[:, 2] = .005 * np.exp(-(np.linalg.norm(P - s.nosep, axis=1) / .028) ** 2)
        elif name[:4] == 'brow':
            sd = 1 if name[4] == 'L' else -1; m = ss(-.006, .008, P[:, 0] * sd); q = P * [sd, 1, 1]; rim = .15 + .85 * ss(1.14, 1.50, np.linalg.norm(q - e, axis=1) / s.er); br = lambda cx, rx: rim * np.exp(-((q[:, 0] - cx) / rx) ** 2 - ((q[:, 2] - e[2] - 1.62 * s.er) / .034) ** 2) * m * ss(.03, -.02, P[:, 1])
            if name.endswith('_up'): a = br(e[0], .05); D[:, 2] = .017 * a; D[:, 1] = .004 * a
            elif name.endswith('_in'): a = br(.026, .030); D[:, 2] = .014 * a; D[:, 0] = -sd * .003 * a; b = br(.090, .03); D[:, 2] -= .007 * b
            else: a, b = br(.028, .034), br(e[0], .05); D[:, 2] = -.011 * a - .003 * b; D[:, 0] = -sd * .004 * a; D[:, 1] = -.004 * a
        elif name[:6] == 'squint': sd = 1 if name[6] == 'L' else -1; D[:, 2] = .008 * chk * (P[:, 0] * sd > 0) * far
        return D * vis[:, None]

    # -- eyes and lids
    def axis(s, x):
        """the line the lids of eye x turn about (outer corner a little higher), and forward and up at right angles to it"""
        sg = 1 if x == 'L' else -1; t, o = math.radians(s.k['lid_tilt']), math.radians(s.k['eye_out']) * sg; f = np.array([math.sin(o), -math.cos(o), 0]); a = np.array([math.cos(o) * math.cos(t), math.sin(o) * math.cos(t), sg * math.sin(t)]); a -= f * (a @ f); a /= np.linalg.norm(a); u = np.cross(f, a) if np.cross(f, a)[2] > 0 else np.cross(a, f); return a, f, u

    def lid(s, x, upper=True, na=56, nr=18, r0=1.030, r1=1.095):
        """a shell on the eyeball from its edge backwards under the skin, with a thick rounded edge; upper and lower meet at the corners. Points, faces,
        edge flag (0..1), edge row, and for shut(): angle along the edge, angle behind it"""
        a, f, u = s.axis(x); c, R = s.eye[x], s.er; sg = 1 if upper else -1; r1 = r1 - (0 if upper else .010); al = np.radians(np.linspace(1, 179, na)); ad = np.degrees(al); co = s.k['corner']; g = np.minimum(ss(co - 4, co + 34, ad), ss(co - 4, co + 34, 180 - ad)) ** .55
        meet = math.radians(s.k['lid_low'] + .30 * (s.k['lid'] - s.k['lid_low'])); e0 = meet + (math.radians(s.k['lid'] if upper else s.k['lid_low']) - meet) * g; mid = (r0 + r1) / 2; th = (r1 - r0) / 2; prof = []
        for q in np.linspace(-90, 90, 7): prof.append((mid + th * math.sin(math.radians(q)), -.055 * math.cos(math.radians(q)), 1.))      # edge, inside to outside
        full = [(r0, .9, 0.), (r0, .4, .2)] + prof + [(r1, v, max(0, 1 - v / (.09 if upper else .07))) for v in np.linspace(.04, 1.9, nr)]; P, ed, Al, Ph = [], [], [], []
        for r, ph, m in full: p = e0 + sg * ph; P.append(c + R * r * (np.cos(al)[:, None] * a + np.sin(al)[:, None] * (np.cos(p)[:, None] * f + np.sin(p)[:, None] * u))); ed += [m] * na; Al.append(al); Ph.append(np.full(na, ph))
        P = np.concatenate(P); k = len(full); F = [[i * na + j, i * na + j + 1, (i + 1) * na + j + 1, (i + 1) * na + j] for i in range(k - 1) for j in range(na - 1)]; N = B.normals(P, F); i = (k - 8) * na + na // 2
        if N[i] @ (P[i] - c) < 0: F = [q[::-1] for q in F]
        return P, F, np.array(ed), np.arange(na) + 6 * na, np.concatenate(Al), np.concatenate(Ph)

    def shut(s, x, q, part, happy=False, r1=1.095):
        """where points q of eye x (relative to its centre) are when the eye is closed, in the pose after the lid bones have turned. part: ('upper' | 'lower', al, ph) of lid points, 'ball',
        or None for points already in place. The closed lid is a flat cushion level with the face round it, half as high as the eyeball; its edge is one soft line: hanging (asleep) or, happy, an arc upwards"""
        a, f, u = s.axis(x); R = s.er; E = lambda al: 50. * np.sin(al) ** 1.1 - 6. if happy else 3. - 38. * np.sin(al)
        if part == 'ball': X = q @ np.stack([a, f, u]).T; g = np.clip(X[:, 1], 0, None); X[:, 1] -= .58 * g; return X @ np.stack([a, f, u])
        kind, al, ph = part; r = np.linalg.norm(q, axis=1); p = np.radians(E(al)) + (ph if kind == 'upper' else -ph - .10); X = np.stack([r * np.cos(al), r * np.sin(al) * np.cos(p), r * np.sin(al) * np.sin(p)], 1) / R
        t = (r / R - 1.030) / (r1 - 1.030); w = np.hypot(X[:, 0], X[:, 2]); o = .80 * np.sqrt(np.clip(1 - (w / 1.62) ** 2, 0, 1)) - (.022 if kind == 'lower' else 0); X[:, 1] += (o - .11 + .11 * t - X[:, 1]) * ss(-.12, .22, X[:, 1]); return X * R @ np.stack([a, f, u])

    def cover(s, x, P):
        """displacement of the face's skin when eye x is shut: the rim of the opening draws together and comes forward, just under the edge of the closed lids, so that no groove round a disc is left. Points of the head"""
        a, f, u = s.axis(x); q = (P - s.eye[x]) / s.er; A, F, U = q @ a, q @ f, q @ u; r = np.hypot(A, U); t = np.clip((r - 1.145) / .37, 0, 1); k = np.where(r < 1.145, 1.015 / 1.145, 1 - .13 * (1 - t) ** 1.5 / np.maximum(r, .1)); W = .80 * np.sqrt(np.clip(1 - (r * k / 1.62) ** 2, 0, 1)) - .07
        m = (F > 0) * (r < 1.80) * ss(2.3, 1.9, np.linalg.norm(q, axis=1)) * ss(.0, .010, ell(np.c_[np.abs(P[:, 0]), P[:, 1:]], s.mc, s.mr)); return (((k - 1) * m)[:, None] * (A[:, None] * a + U[:, None] * u) + (np.where(W < F, np.maximum(-.42, W - F) * (1 - ss(1.145, 1.80, r)), (W - F) * (1 - ss(0, 1, t))) * m)[:, None] * f) * s.er

    def lash_line(s, x, r=.0025, flick=0.):
        """a soft dark line along the edge of the upper lid, thickest over the outer half. Points, faces, the line's middle at every point and the angle along the edge"""
        P, _, _, row, *_ = s.lid(x); c, n = s.eye[x], len(row); C = P[row]; o = 1 if x == 'L' else -1; k = np.linspace(.13, .87, 30) * (n - 1); C = np.stack([np.interp(k, np.arange(n), C[:, i]) for i in range(3)], 1); D = C - c; D /= np.linalg.norm(D, axis=1)[:, None]; C = c + D * s.er * 1.120
        u = np.linspace(0, 1, 30); u = u if (C[-1, 0] - C[0, 0]) * o > 0 else 1 - u; R = r * (.35 + .65 * np.sin(np.pi * u) ** .6 + .25 * np.sin(np.pi * u) * u); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; U = np.cross(D, T); m = 8; a = np.linspace(0, 2 * math.pi, m, endpoint=False)
        Q = np.stack([C + R[:, None] * (.75 * math.cos(v) * D + math.sin(v) * U) for v in a], 1).reshape(-1, 3); F = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(29) for j in range(m)] + [list(range(m))[::-1], list(range(29 * m, 30 * m))]; F = fix_out(Q, F); M, al = np.repeat(C, m, 0), np.repeat(np.radians(1 + k / (n - 1) * 178), m)
        for uu, l in ((.80, .75), (.91, 1.), (1., .85)) if flick else ():      # two or three soft lashes at the outer end
            q = int(np.argmin(np.abs(u - uu))); out = s.axis(x)[0] * o; d = .55 * D[q] + .75 * out + .45 * s.axis(x)[2]; d /= np.linalg.norm(d); e1 = np.cross(d, D[q]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1); t = np.linspace(0, 1, 6)
            c1 = C[q] + (t * flick * l)[:, None] * d + (.35 * flick * l * t ** 2)[:, None] * s.axis(x)[2]; rr = r * .85 * np.sqrt(np.clip(1 - t ** 1.6, .02, 1)); P1 = np.stack([c1 + rr[:, None] * (math.cos(v) * e1 + math.sin(v) * e2) for v in a], 1).reshape(-1, 3); f1 = fix_out(P1, [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(5) for j in range(m)] + [list(range(5 * m, 6 * m))]); F = F + [[v + len(Q) for v in f_] for f_ in f1]; Q = np.r_[Q, P1]; M = np.r_[M, np.tile(C[q], (len(P1), 1))]; al = np.r_[al, np.full(len(P1), al[q * m])]
        return Q, F, M, al

    def smile_line(s, k=1., move=0.):
        """two flat cords along the seam of the lips, first the upper (skull), then the lower (jaw), 1.5 % of the head's width at k = 1 and a little more at the corners,
        with round ends. Points, faces; line_w = the jaw's share for the lower half's points. move: displacement of the seam's points"""
        c = s.curve; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; c = c + move; n, m = 61, 10; u = np.linspace(0, 1, n); C = np.stack([np.interp(u * d[-1], d, c[:, i]) for i in range(3)], 1); r0 = .0075 * 2 * np.abs(s.P[:, 0]).max(); o = np.array([0, s.yc + .030, 0]); N = (C - o) * [1, 1, 0]; N /= np.linalg.norm(N, axis=1)[:, None]
        T = np.gradient(C, axis=0); T -= N * (T * N).sum(1)[:, None]; T /= np.linalg.norm(T, axis=1)[:, None]; S = np.cross(T, N); w = r0 * (1 + .35 * np.abs(2 * u - 1) ** 5); e = 4; R = w.copy(); C = C + N * .0012
        cap_ = np.sqrt(np.clip(1 - (1 - np.arange(e) / e) ** 2, 0, 1)); ext = [C[0] - T[0] * w[0] * (1 - i / e) for i in range(e)], [C[-1] + T[-1] * w[-1] * ((i + 1) / e) for i in range(e)]; C = np.r_[ext[0], C, ext[1]]; N = np.r_[[N[0]] * e, N, [N[-1]] * e]; S = np.r_[[S[0]] * e, S, [S[-1]] * e]; R = np.r_[w[0] * np.maximum(.05, cap_), w, w[-1] * np.maximum(.05, cap_[::-1])] * k; n = len(C); a = np.linspace(0, 2 * math.pi, m, endpoint=False)
        P = np.stack([C + R[:, None] * (math.cos(v) * S + .50 * math.sin(v) * N) for v in a], 1).reshape(-1, 3); F = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(n - 1) for j in range(m)] + [list(range(m))[::-1], list(range((n - 1) * m, n * m))]; F = fix_out(P, F) if k else F
        path, low = s.seam; lw = np.interp(u * d[-1], d, s.w[low]); s.line_w = np.repeat(np.r_[np.zeros(e), lw, np.zeros(e)], m); return np.r_[P, P], F + [[v + len(P) for v in f] for f in F]

    def line_key(s, name):
        """displacement of the drawn line's points: it is laid anew along the lips, so that it keeps its thickness and its round ends"""
        P = s.smile_line()[0]; h = len(P) // 2; a, b = s.lipD[name]; return np.r_[s.smile_line(1., a)[0][:h], s.smile_line(1., b)[0][h:]] - P

    def nose(s, w=.020, h=.017, d=.017, tri=0.):
        """a small round button; tri > 0 narrows it downwards"""
        c = s.nosep
        def f(P): X = P - c; X = np.concatenate([np.abs(X[:, :1]) * (1 + tri * ss(.3, -1., X[:, 2:] / h)), X[:, 1:]], 1); return ell(X, (0, 0, 0), (w, d, h))
        r = max(w, h, d) + .008; return nets(f, c - r, c + r, .0018)

    def teeth(s, n=2, size=1., gap=.0):
        """a few small rounded upper teeth in the middle: [(points, faces, on the jaw?)]"""
        out = []; a = np.linspace(0, 2 * math.pi, 14, endpoint=False); wd = .0098 * size; y0 = s.curve[len(s.curve) // 2][1] + .0095; e = 2 / 3.2
        for i in range(n):
            t = i - (n - 1) / 2; o = np.array([t * (wd * 1.03 + gap), y0 + .0016 * t * t, s.mz0 + .0035]); rows = []
            for z, r in ((1, .75), (.3, .98), (-.40, 1.), (-.78, .88), (-1., .58)): rows.append(o + np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e * wd / 2 * r, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e * .0030 * r, np.full(14, z * .0088 * size)], 1))
            P = np.concatenate(rows + [rows[-1].mean(0)[None]]); F = [[r * 14 + j, r * 14 + (j + 1) % 14, (r + 1) * 14 + (j + 1) % 14, (r + 1) * 14 + j] for r in range(4) for j in range(14)] + [[70, 56 + j, 56 + (j + 1) % 14] for j in range(14)]; out.append((P, fix_out(P, F), 0))
        return out

    def tongue(s):
        y0, y1 = s.yc + .020, s.yf + .009; z0, z1 = s.mouth_z(np.array([s.yc]))[0] - .011, s.mz0 - .0060; n, m = 16, 16; P = []; a = np.linspace(0, 2 * math.pi, m, endpoint=False); W = .46 * s.k['muz_w']
        for t in np.linspace(0, 1, n): r = W * math.sqrt(max(.002, 1 - max(0, (t - .5) / .5) ** 2.2)); P.append(np.stack([r * np.cos(a), np.full(m, y0 + (y1 - y0) * t), z0 + (z1 - z0) * t + .32 * r * np.sin(a) - .0016 * np.exp(-(np.cos(a) / .22) ** 2) * (np.sin(a) > 0) * (t > .12)], 1))
        P = np.concatenate(P); F = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(n - 1) for j in range(m)] + [list(range((n - 1) * m, n * m))]; return P, fix_out(P, F)


def clumps(curves, k=.005, h=.0026):
    """thick rounded locks: curves = [(control points, radius at the root, at the tip, flatness)], joined softly. Points, faces, and the curves' samples and tangents"""
    from scipy.interpolate import CubicSpline
    seg, X, T = [], [], []
    for c, r0, r1, *leaf in curves:
        c = np.array(c, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; q = CubicSpline(d / d[-1], c) if len(c) > 2 else (lambda t, c=c: c[0] + (c[1] - c[0]) * np.asarray(t)[..., None]); t = np.linspace(0, 1, 11); p = q(t); r = r1 + (r0 - r1) * np.cos(t * math.pi / 2) ** .8 if r1 < r0 else np.full(11, r0); r = np.maximum(r, r1); r = r1 + (r0 - r1) * np.interp(t, [0, .18, .40, .62, .82, 1], [.62, .86, 1., .78, .40, 0]) if leaf else r; seg.append([(p[i], p[i + 1], r[i], r[i + 1]) for i in range(10)]); X.append(p); g = np.gradient(p, axis=0); T.append(g / np.linalg.norm(g, axis=1)[:, None])
    def f(P):
        d = np.full(len(P), 9.)
        for s_ in seg:
            e = np.full(len(P), 9.)
            for x in s_: e = np.minimum(e, cap(P, *x))
            d = smin(d, e, k)
        return d
    A = np.concatenate(X); m = max(max(q[1:3]) for q in curves) + .008; V, F = nets(f, A.min(0) - m, A.max(0) + m, h); return V, F, A, np.concatenate(T)


def fix_out(P, F):
    N = B.normals(P, F); u = np.unique(np.concatenate([np.array(f) for f in F])); return [f[::-1] for f in F] if ((P[u] - P[u].mean(0)) * N[u]).sum() < 0 else [list(f) for f in F]


def ear(side, length=.13, width=.042, base=(.092, .022, .072), out=1., up=.30, back=.15, droop=.25, cup=1., tip=1.):
    """a leaf-shaped cupped ear: points, faces, inside (0..1), position along it (0..1)"""
    sg = 1 if side == 'L' else -1; n, m = 26, 22; t = np.linspace(0, 1, n); d = np.array([out, back, up]); d /= np.linalg.norm(d); C = np.array(base) + (d[None] * (t * length)[:, None]) + np.array([0, .10, -1.]) * (droop * length * t ** 2)[:, None]
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; f = np.array([.25, -1, .12]); W = np.cross(T, f); W /= np.linalg.norm(W, axis=1)[:, None]; Fr = np.cross(W, T)                    # Fr: the way the cup opens
    Fr *= np.sign(Fr @ f)[:, None]; w = width * (np.sin(np.pi * np.clip(t * .86 + .14, 0, 1) ** (.80 * tip)) ** .85 * 1.02 + .0) ; w[0] = width * .50; w[-1] = width * .03; a = np.linspace(0, 2 * math.pi, m, endpoint=False); P, ins = [], []
    for i in range(n):
        x = np.cos(a); y = np.sin(a); front = y > 0; dep = cup * w[i] * .55; bow = dep * (1 - x ** 2); th = .0038 + .20 * w[i] * (1 - t[i]) * .5; off = np.where(front, -bow, -bow - th * 2 * np.sqrt(np.maximum(0, 1 - x ** 2)) - .001); P.append(C[i] + (x * w[i])[:, None] * W[i] + (off + dep * .5)[:, None] * Fr[i]); ins.append(front * np.sqrt(np.maximum(0, 1 - x ** 2)))
    P = np.concatenate(P); F = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(n - 1) for j in range(m)] + [list(range((n - 1) * m, n * m))[::-1]]; P = P * [sg, 1, 1]
    N = B.normals(P, F); i = 12 * m + m * 3 // 4                # the back of the ear faces backwards
    if (N[i] * (Fr[12] * [sg, 1, 1])).sum() > 0: F = [g[::-1] for g in F]
    return P, F, np.concatenate(ins), np.repeat(t, m)


def antler(beam, tines, r0=.0150, r1=.0105, k=.014, h=.0030, palm=(), rough=.0, seed=0, sg=1, burr=1.):
    """beam: control points (smooth curve); tines: (place on the beam 0..1, [points relative to that place], r0, r1); palm: extra flat ellipsoids
    (centre on the beam 0..1, offset, radii, rotation in degrees). Head space, for the left side; sg = -1 mirrors. Points, faces, height 0..1"""
    from scipy.interpolate import CubicSpline
    def curve(c, n): c = np.array(c, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; q = CubicSpline(d / d[-1], c) if len(c) > 2 else (lambda t: c[0] + (c[1] - c[0]) * np.asarray(t)[..., None]); return q(np.linspace(0, 1, n)), q
    C, q = curve(beam, 15); rb = lambda t: r1 + (r0 - r1) * (1 - t) ** 1.1; seg = [(C[i], C[i + 1], rb(i / 14), rb((i + 1) / 14)) for i in range(14)]; g = []
    for t, pts, a, b in tines:
        p = q(t); D, _ = curve([p] + [p + np.array(v, float) for v in pts], 8); g.append([(D[i], D[i + 1], a + (b - a) * i / 7, a + (b - a) * (i + 1) / 7) for i in range(7)])
    pl = [(q(t) + np.array(o, float), r, rot(*R)) for t, o, r, R in palm]; allp = np.array([p for s_ in [seg] + g for x in s_ for p in x[:2]] + [c + v for c, r, _ in pl for v in (np.ones(3) * max(r), -np.ones(3) * max(r))]); rng = np.random.RandomState(seed); ph = rng.rand(6) * 6
    def f(P):
        d = np.full(len(P), 9.)
        for x in seg: d = np.minimum(d, cap(P, *x))
        for s_ in g:
            e = np.full(len(P), 9.)
            for x in s_: e = np.minimum(e, cap(P, *x))
            d = smin(d, e, k)
        for c, r, R in pl: d = smin(d, ell(P, c, r, R), k * 1.6)
        d = smin(d, ell(P, C[0] + (C[1] - C[0]) * .25, np.array([1.45, 1.45, .8]) * r0 * burr), .006)
        return d + rough * (np.sin(P[:, 0] * 420 + ph[0] + 2 * np.sin(P[:, 2] * 90 + ph[1])) * np.sin(P[:, 1] * 380 + ph[2] + 2 * np.sin(P[:, 2] * 70)))
    m = max(r0, .02) + .012; V, F = nets(f, allp.min(0) - m, allp.max(0) + m, h); z = (V[:, 2] - V[:, 2].min()) / np.ptp(V[:, 2])
    if sg < 0: V = V * [-1, 1, 1]; F = F[:, ::-1]
    return V, F, z
