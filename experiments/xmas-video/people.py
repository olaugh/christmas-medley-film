"""Santa, Mrs. Claus and the elves, made with base.py.

    c = build('santa' | 'mrs_claus' | 'pip' | ...)   -> base.Character in the current scene
    build_all(names=None)                            -> saves build/xmas-anim/assets/<name>.blend for everybody (scene is emptied for each)
    elf(variant)                                     -> the elf with that number in cast.json

Names are only file names: nothing on the clothes or in the picture spells them.
"""
import math, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import bpy
import base as B
from base import smoothstep
import cute as K


# ---------------------------------------------------------------- faces: what the shape words can't do

def _lap(P, S, m, n, k=.5):
    for _ in range(n): P = P + (S @ P - P) * (k * m)[:, None]
    return P


def appeal(cheek=1.02, apple=.06, ear=(0, 0, 0), lips=1., eye_smile=0.):
    """a sculpt() for make_body: fills the groove under the lower lids so that lid and cheek are one surface, closes the lips, and draws the ears
    out into points. ear: (sideways, back, up) in head sizes; apple: extra roundness of the cheeks (eye radii)"""
    def f(P, info):
        b = B.base(); nb = b.nbody; D = info['deform']; H = D.p['head']; R = D.eye_r0 * D.p['eyes']; X = P[:nb].copy(); S = B._smoother(b.A[:nb, :nb]); hw = info['W'][:nb][:, D.headi].sum(1); F = [b.F[i] for i in b.faces['body']]
        for x, sg in (('L', 1), ('R', -1)):
            c = D.H[b.idx['eye.' + x]]; N = B.normals(X, F); q = (X - c) / R; q[:, 0] *= sg; r = np.linalg.norm(q, axis=1); el = np.degrees(np.arctan2(q[:, 2], -q[:, 1])); rh = np.hypot(q[:, 0], q[:, 1]); out = -N[:, 1] * -q[:, 1] * -1 + N[:, 0] * sg * q[:, 0] * 0
            ok = (hw > .6) & (b.mouth_in[:nb] < .5) & (q[:, 1] < -.05) & (N[:, 1] < .25) & (r > 1.0)
            w = smoothstep(-.47, -.62, q[:, 2]) * smoothstep(-2.7, -1.5, q[:, 2]) * smoothstep(1.25, .75, np.abs(q[:, 0])) * ok      # below the lid, above the mouth, beside the nose
            tgt = cheek + apple * np.exp(-((q[:, 2] + 1.45) / .6) ** 2 - ((q[:, 0] - .25) / .7) ** 2); add = np.maximum(0, tgt - rh) * w; u = X - c; u[:, 2] = 0; u /= np.maximum(1e-9, np.linalg.norm(u, axis=1))[:, None]; X += u * (add * R)[:, None]
            m = smoothstep(-.48, -.62, q[:, 2]) * smoothstep(-3.0, -2., q[:, 2]) * smoothstep(1.7, 1.2, np.abs(q[:, 0])) * ok; X = _lap(X, S, m, 14, .5); q = (X - c) / R; r = np.linalg.norm(q, axis=1); k = m * smoothstep(-.50, -.62, q[:, 2]) * (r < 1.6); X += (X - c) * (k * np.maximum(0, 1.11 - r) / np.maximum(r, .5))[:, None]
        X = D.outside(X)
        ax = np.abs(b.V[:nb, 0]); m = smoothstep(.045, .058, ax) * smoothstep(.0765, .073, ax) * (hw > .9) * (np.abs(X[:, 2] - D.H[b.idx['eye.L']][2]) < .16 * H); X = _lap(X, S, m, 16, .5)      # the crease in front of the ears
        if lips:                                   # the lower lip comes up to the upper one
            low = info['W'][:nb][:, [b.idx[n] for n in b.order if n in ('oris01', 'oris02', 'oris06.L', 'oris06.R', 'oris07.L', 'oris07.R')]].sum(1); mz = D.T[b.idx['oris05']][2]; q = (X[:, 2] - mz) / H; X[:, 2] += .0016 * H * lips * smoothstep(.1, .5, low) * smoothstep(-.020, -.008, q) * (hw > .5)
        if any(ear):
            for x, sg in (('l', 1), ('r', -1)):
                i = np.unique(B.target(f'ears/{x}-ear-scale-incr')[0]); i = i[i < nb]; e = X[i]; ear_ = np.abs(b.V[i, 0]) > .08; z0, z1 = e[ear_, 2].min(), e[ear_, 2].max(); z0 += .25 * (z1 - z0); t = np.clip((e[:, 2] - z0) / (z1 - z0), 0, 1); o = smoothstep(.0735, .083, np.abs(b.V[i, 0])); g = (t ** 1.8 * o)[:, None]
                X[i] = e + g * np.array([sg * ear[0], ear[1], ear[2]]) * H
        P = P.copy(); P[:nb] = X; return P
    return f


def lashes(c, mat, length=.30, count=13, thick=.030, wing=.6):
    """separate curved lashes on the upper lids, longer towards the outside; lengths in eye radii"""
    b = B.base(); r = c.eye_r; Q, BB = [], []
    for x, sg in (('l', 1), ('r', -1)):
        e = c.j('eye.' + x.upper()); u = np.unique(np.concatenate([b.F[i] for i in b.faces[f'helper-{x}-eyelashes-2']])); d = (c.P[u] - e) / r; d[:, 0] *= sg; k = np.linalg.norm(d, axis=1) < 1.145; k &= ~((d[:, 0] < -.6) & (np.linalg.norm(d, axis=1) > 1.09)); u, d = u[k], d[k]; o = np.argsort(d[:, 0]); u, d = u[o], d[o]
        for i in range(count):
            s = (i + .5) / count; xx = -.62 + 1.56 * s ** .92; j = np.abs(d[:, 0] - xx).argsort()[:4]; w = 1 / (np.abs(d[j, 0] - xx) + .02); w /= w.sum(); p = (c.P[u[j]] * w[:, None]).sum(0); n = (p - e) / np.linalg.norm(p - e); L = length * r * (.42 + .75 * s ** 1.4); out = np.array([sg * (.15 + wing * s ** 1.5 * 1.1 - .2 * (1 - s)), -.75, .25]); t = np.linspace(0, 1, 6)[:, None]
            D = .55 * n + out; D /= np.linalg.norm(D); Q.append(p + n * .012 * r + D * L * t + np.array([0, 0, 1.]) * L * .55 * t ** 2); BB.append((u[j], w))
    B_ = sp.lil_matrix((len(Q), len(c.P)))
    for i, (j, w) in enumerate(BB): B_[i, j] = w
    return B.locks(c, 'lashes', np.array(Q), thick * r, 2.5, .6, mat=mat, B=B_.tocsr(), sides=5)


def lid_line(c, mat, width=.055):
    """the dark edge of the upper lid (a very thin line for everybody: it gives the eyes their drawing)"""
    b = B.base(); r = c.eye_r; Q, rows = [], []
    for x, sg in (('l', 1), ('r', -1)):
        e = c.j('eye.' + x.upper()); u = np.unique(np.concatenate([b.F[i] for i in b.faces[f'helper-{x}-eyelashes-2']])); d = (c.P[u] - e) / r; d[:, 0] *= sg; q = np.linalg.norm(d, axis=1); k = (q < 1.145) & ~((d[:, 0] < -.6) & (q > 1.09)); u, d = u[k], d[k]; s = np.linspace(-.70, .97, 22); L = []
        for xx in s: w = np.exp(-((d[:, 0] - xx) / .13) ** 2) + 1e-9; w /= w.sum(); w[w < .02] = 0; w /= w.sum(); p = (c.P[u] * w[:, None]).sum(0); n = (p - e) / np.linalg.norm(p - e); L.append(p + n * .015 * r); rows.append((u, w))
        Q.append(L)
    B_ = sp.lil_matrix((len(rows), len(c.P)))
    for i, (j, w) in enumerate(rows): B_[i, j] = w
    Q = np.array(Q); n = Q.shape[1]; rad = np.full(2, width * r); s = np.linspace(0, 1, n); return B.locks(c, 'lidline', Q, rad, 6., .6, mat=mat, B=B_.tocsr(), sides=6)


# ---------------------------------------------------------------- small solid parts: buttons, buckles, glasses, bells

class Kit:
    """collects little solid pieces and makes one mesh per material: kit.add(P, F, material, bone='head') or B= / like= (weights of the nearest skin)"""
    def __init__(s, c, name): s.c, s.name, s.parts = c, name, {}
    def add(s, P, F, mat, bone=None, rows=None, over=None):
        c, b = s.c, B.base(); P = np.asarray(P, float); W = np.zeros((len(P), len(b.order)), np.float32); BB = None
        if bone: W[:, b.idx[bone]] = 1
        elif over is not None:                     # rigid piece riding on one spot of a garment
            i = cKDTree(over.P).query(P.mean(0)[None], k=6)[1][0]; w = getattr(over, 'W', None); W[:] = (np.asarray(over.B[i] @ c.W) if w is None else w[i]).mean(0)
        else: W[:] = np.asarray((B.nearest_B(c, P, 6) if rows is None else rows) @ c.W)
        s.parts.setdefault(mat.name, (mat, []))[1].append((P, F, W, None if over is None or getattr(over, 'sit', None) is None else (over.sit - over.P)[i].mean(0))); return P
    def done(s):
        out = []
        for k, (mat, l) in s.parts.items():
            n = 0; F = []
            for P, f, _, _ in l: F += [[int(v) + n for v in q] for q in f]; n += len(P)
            P = np.concatenate([q[0] for q in l]); o = B.make_object(s.c, f'{s.name}_{k}', P, F, W=np.concatenate([q[2] for q in l]), mat=mat); out.append(o)
            if any(q[3] is not None for q in l): B._sit_key(o, P, np.concatenate([q[0] + (0 if q[3] is None else q[3]) for q in l]))
        return out


def frame(z, x=None):
    """a rotation whose Z is along z (and X near x)"""
    z = np.array(z, float) / np.linalg.norm(z); x = np.array([1., 0, 0] if x is None else x, float); x = x - z * (x @ z)
    if np.linalg.norm(x) < 1e-3: x = np.array([0, 1., 0]) - z * z[1]
    x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z], 1)


def lathe(profile, n=20, M=None, at=(0, 0, 0), squash=(1, 1, 1)):
    """(radius, height) points turned round Z -> P, F, closed at both ends"""
    pr = np.array(profile, float); a = np.linspace(0, 2 * math.pi, n, endpoint=False); P = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1) for r, z in pr]) * squash; k = len(pr)
    F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(k - 1) for j in range(n)] + [list(range(n))[::-1], [(k - 1) * n + j for j in range(n)]]
    return (P if M is None else P @ np.array(M).T) + at, F


def ball(at, r, n=18, squash=(1, 1, 1), M=None): t = np.linspace(.02, math.pi - .02, max(6, n // 2 + 1)); return lathe([(r * math.sin(q), -r * math.cos(q)) for q in t], n, M, at, squash)


def tube(pts, r, n=8, closed=False, flat=1., up=None):
    """a pipe along points; r a number or one per point"""
    Q = np.array(pts, float); m = len(Q); r = np.broadcast_to(r, (m,)); T = (np.roll(Q, -1, 0) - np.roll(Q, 1, 0)) if closed else np.gradient(Q, axis=0); T /= np.maximum(1e-12, np.linalg.norm(T, axis=1))[:, None]; u = np.array([.13, .21, .97] if up is None else up, float); U = []
    for t in T: u = u - t * (u @ t); u = u / np.linalg.norm(u); U.append(u)
    U = np.array(U); V = np.cross(T, U); a = np.linspace(0, 2 * math.pi, n, endpoint=False); P = (Q[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * V[:, None] + flat * np.sin(a)[None, :, None] * U[:, None])).reshape(-1, 3)
    F = [[i * n + j, i * n + (j + 1) % n, ((i + 1) % m) * n + (j + 1) % n, ((i + 1) % m) * n + j] for i in range(m if closed else m - 1) for j in range(n)]
    if not closed: F += [list(range(n))[::-1], [(m - 1) * n + j for j in range(n)]]
    return P, F


def spline(pts, n):
    """a smooth curve through a few points"""
    P = np.array(pts, float); P = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]); t = np.linspace(0, len(P) - 3 - 1e-9, n); i = t.astype(int); f = (t - i)[:, None]; a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
    return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - 3 * c + d - a) * f ** 3)


def hsz(c): return c.p['head'] * c.scale


def bell(k, at, r, mat, dark, bone='head', M=None, **kw):
    """a round jingle bell with its slot"""
    P, F = ball(at, r, 16, M=M); k.add(P, F, mat, bone, **kw); P, F = lathe([(r * 1.02, -.09 * r), (r * 1.10, -.05 * r), (r * 1.10, .05 * r), (r * 1.02, .09 * r)], 16, M, at); k.add(P, F, mat, bone, **kw)
    P, F = tube([np.array(at) + (np.eye(3) if M is None else M) @ np.array([0, r * .99 * math.sin(a), -r * .99 * math.cos(a)]) for a in np.linspace(-.9, .9, 7)], r * .10, 6); k.add(P, F, dark, bone, **kw)


# ---------------------------------------------------------------- heads: skull, hats

class Skull:
    """the head without ears as radii seen from its middle, so that hats and hair caps fit"""
    def __init__(s, c):
        b = B.base(); s.c = c; s.H = hsz(c); k = (c.bone_w('head')[:b.nbody] > .8) & (np.abs(b.V[:b.nbody, 0]) < .0755) & (b.mouth_in[:b.nbody] < .5); s.P = c.P[:b.nbody][k]; s.eye = c.j('eye.L'); s.top = s.P[:, 2].max(); up = s.P[s.P[:, 2] > s.eye[2]]
        s.ctr = np.array([0, (up[:, 1].min() + up[:, 1].max()) / 2, s.eye[2] + .02 * s.H]); s.front, s.back = up[:, 1].min(), up[:, 1].max(); s.half = np.abs(up[:, 0]).max(); d = s.P - s.ctr; r = np.linalg.norm(d, axis=1); s.t = cKDTree(d / r[:, None]); s.r = r
    def radius(s, u): d, i = s.t.query(u, k=5); w = 1 / (d + .02); return (s.r[i] * w).sum(-1) / w.sum(-1)
    def out(s, P, gap):
        """points no closer than gap to the skull"""
        d = P - s.ctr; r = np.linalg.norm(d, axis=1); u = d / np.maximum(r, 1e-9)[:, None]; R = s.radius(u) + gap; return np.where((r < R)[:, None], s.ctr + u * R[:, None], P)
    def outline(s, n, tilt, z, gap):
        """the closed line where a tilted plane (degrees, + = higher in front) through height z meets the skull, gap outside"""
        a = np.linspace(0, 2 * math.pi, n, endpoint=False); h = np.stack([np.sin(a), -np.cos(a), np.zeros(n)], 1); t = math.tan(math.radians(tilt)); lo, hi = np.zeros(n), np.full(n, .5 * s.H)
        for _ in range(30):
            m = (lo + hi) / 2; p = np.array([0, s.ctr[1], z]) + h * m[:, None]; p[:, 2] += -(p[:, 1] - s.ctr[1]) * t; d = p - s.ctr; r = np.linalg.norm(d, axis=1); ins = r < s.radius(d / r[:, None]) + gap; lo, hi = np.where(ins, m, lo), np.where(ins, hi, m)
        p = np.array([0, s.ctr[1], z]) + h * hi[:, None]; p[:, 2] += -(p[:, 1] - s.ctr[1]) * t; return p


class Hat(B.Shell):
    pass


def _head_shell(c, P, F):
    b = B.base(); s = Hat(P, F, sp.csr_matrix((len(P), len(c.P)))); s.W = np.zeros((len(P), len(b.order)), np.float32); s.W[:, b.idx['head']] = 1; return s


def hat(c, sk, mat, tilt=14, z=.055, gap=.014, length=.26, bend=(.55, .35, .1), fold=.0, tip=.006, flop=0., rings=34, n=56, crown=.35, wrinkle=.0, stripes=None, name='hat', seed=0, belly=0.):
    """a hat from the brim up. z: brim height over the eyes, gap over the skull (head sizes); length of the cone above the crown; bend: which way the
    point falls (x, y back, droop 0..2); crown: how round it stays before it narrows; returns the Shell, .brim (Loop), .tip (point, direction)"""
    H = sk.H; br = sk.outline(n, tilt, sk.eye[2] + z * H, gap * H); ctr0 = br.mean(0); up = np.cross(br[n // 4] - ctr0, br[n // 2] - ctr0); up = np.array([0, math.sin(math.radians(tilt)) * .9, math.cos(math.radians(tilt))]); up /= np.linalg.norm(up); top = (sk.top - ctr0[2]) + gap * H
    r0 = np.linalg.norm(br - ctr0, axis=1); dirs = (br - ctr0) / r0[:, None]; R = r0.mean(); bx, by, dr = bend; h1 = top * (.55 + .45 * crown); L = length * H; s = np.linspace(0, 1, rings); C, T = [ctr0], [up]; tot = h1 + L; d = up.copy(); side = np.array([bx, by, 0.]); p = ctr0.copy(); rad = [1.]
    for i in range(1, rings):
        ds = tot / (rings - 1); q = s[i] * tot; g = np.clip((q - h1 * .8) / (tot - h1 * .8), 0, 1); d = up + side * g ** .8 * 2.2 + np.array([0, 0, -1.]) * dr * g ** 1.2 * 2.2; d /= np.linalg.norm(d); p = p + d * ds; C.append(p.copy()); T.append(d); dome = math.sqrt(max(0, 1 - (min(q, top * 1.02) / (top * 1.02)) ** 2.4)); cone = 1 - np.clip(q / tot, 0, 1) ** (1.05 + crown); rad.append(max(cone * (1 + belly * math.sin(math.pi * min(1, q / tot * 1.3))), .0))
    P = []; rng = np.random.RandomState(seed); ph = rng.rand(4) * 6.3; e = np.array([1., 0, 0]); a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    for i in range(rings):
        t = T[i]; X = e - t * (e @ t); X /= np.linalg.norm(X); Y = np.cross(t, X); v = np.stack([np.sin(a), -np.cos(a)], 1); circ = v[:, :1] * X + v[:, 1:] * Y * (1 if Y[1] > 0 else -1); m = smoothstep(0, .55, s[i]); shape = dirs * r0[:, None] * (1 - m) + circ * R * m; w = 1 + wrinkle * np.sin(s[i] * 34 + ph[0] + 1.2 * np.sin(a + ph[1])) * smoothstep(.25, .6, s[i]) * (1 - .3 * s[i]); P.append(C[i] + shape * np.maximum(rad[i] * w, tip * H / R * math.sqrt(max(.05, 1 - s[i] ** 8)))[:, None])
    P = np.concatenate(P); low = np.arange(len(P)) < n; P = np.where(low[:, None], P, sk.out(P, gap * H)); F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(rings - 1) for j in range(n)] + [[(rings - 1) * n + j for j in range(n)]]
    sh = _head_shell(c, P, F); sh.smooth(3, .4, pin_edges=True)
    if np.einsum('ij,ij->', sh.normals(), P - P.mean(0)) < 0: sh.F = [f[::-1] for f in sh.F]
    N = sh.normals(); per = max(1, round(2 * math.pi * R / .044)) * .044; vv = np.repeat(np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(C), axis=0), axis=1))], n); uv = []
    for f in sh.F: j = np.array(f) % n; u = j / n * per; u = np.where((j == 0) & (max(j) == n - 1), per, u); uv.append(np.stack([u, vv[f]], 1))
    inner = P[:n] - (P[:n] - ctr0) * .06 + up * .03 * H; k = len(P); P2 = np.concatenate([sh.P, inner]); F2 = sh.F + [[j, k + j, k + (j + 1) % n, (j + 1) % n] for j in range(n)]; uv2 = np.concatenate(uv + [np.zeros((4 * n, 2))]); W = np.concatenate([sh.W, sh.W[:n]])
    sh.obj = B.make_object(c, name, P2, F2, W=W, mat=mat, uv=uv2); sh.brim = B.Loop(sh.P[:n], N[:n], sh.B[:n], sh.W[:n]); sh.tip = (sh.P[-n:].mean(0), T[-1]); sh.line = (ctr0, up); return sh


def under_hat(sk, sh, gap=.0):
    """field: > 0 below the brim's plane (hair may only grow there)"""
    c0, up = sh.line; return lambda P: -((P - c0) @ up) - gap * sk.H


def pompom(c, at, r, mat, name='pompom', density=190000, bone='head', seed=0):
    P, F = ball(at, r * .70, 14); s = _head_shell(c, P, F) if bone == 'head' else None; B.make_object(c, name + '_core', P, F, W=s.W, mat=mat); return B.fur(c, name, s, density * (.02 / r) ** 1.2, r * .42, r * .045, flow=(.1, .1, .1), lift=.95, curl=.55, vary=.25, mat=mat, seed=seed, clump=.1, soft=.55)


# ---------------------------------------------------------------- hair

def hairline(c, sk, line):
    """field over points: > 0 where hair grows. line: {azimuth in degrees (0 in front, 90 over the ear, 180 behind): height over the eyes in head sizes}"""
    a0, z0 = np.array(sorted(line.items()), float).T; H = sk.H
    def f(P): a = np.degrees(np.arctan2(np.abs(P[:, 0]), -(P[:, 1] - sk.ctr[1]))); return P[:, 2] - sk.eye[2] - np.interp(a, a0, z0) * H
    return f


LINE = {0: .078, 25: .074, 45: .058, 62: .030, 74: -.012, 84: -.020, 92: .010, 108: .006, 122: -.040, 150: -.072, 180: -.080}


def roots(c, sk, fld, count, seed=0, also=None):
    """evenly spread hair roots where fld > 0, never on the ears"""
    b = B.base(); ear = smoothstep(.0745, .076, np.abs(b.V[:, 0])); s = B.base_shell(c, 'body'); hw = np.asarray(s.B @ (c.bone_w('head') - ear * 2)).ravel(); s.clip(hw - .5); s.clip(fld(s.P))
    if also is not None: s.clip(also(s.P))
    return B.sample(s, count, seed) + (s,)


def strands(c, name, X, N, BB, flow, length, radius, mat, n=10, lift=.6, gravity=.5, stiff=.55, clear=None, layer=0., rank=None, avoid=(), taper=1.8, flat=.5, curl=0., turns=2., seed=0, hang=(), sides=6, jitter=.12, vary=.2, gap=.006, relax=0):
    """locks grown along flow(P, X0, s) (vectors) from roots X. They stay outside the skin and the garments in `avoid`; later layers (rank 0..1 times
    `layer` metres) lie on earlier ones. hang: [(point on the body, share at the tips, power)] lets long hair and beards rest on the chest"""
    rng = np.random.RandomState(seed); m = len(X); b = B.base(); L = np.broadcast_to(length, (m,)) * (1 - vary + 2 * vary * rng.rand(m)); r = np.broadcast_to(radius, (m,)); base_c = (np.broadcast_to(clear, (m,)) if clear is not None else .45 * r) + (0 if rank is None else rank * layer)
    trees = [(cKDTree(c.P[:b.nbody]), c.P[:b.nbody], c.N[:b.nbody], base_c, .05)] + [(cKDTree(g.P), g.P, g.normals(), .5 * r + gap, .10) for g in avoid]; jit = rng.randn(m, 3) * jitter; P = X - N * .3 * r[:, None]; d = N * lift + .2 * flow(X, X, 0.); d /= np.linalg.norm(d, axis=1)[:, None]; Q = [P.copy()]
    for i in range(1, n):
        s = i / (n - 1); D = flow(P, X, s) + jit + N * lift * (1 - s) ** 3 + np.array([0, 0, -gravity * (.35 + s)]); D /= np.maximum(1e-9, np.linalg.norm(D, axis=1))[:, None]; d = stiff * d + (1 - stiff) * D; d /= np.maximum(1e-9, np.linalg.norm(d, axis=1))[:, None]; P = P + d * (L / (n - 1))[:, None]
        for t, V, VN, cl, reach in trees:
            for _ in range(2): dist, j = t.query(P, k=3); q = V[j].mean(1); nn = VN[j].mean(1); nn /= np.maximum(1e-9, np.linalg.norm(nn, axis=1))[:, None]; h = ((P - q) * nn).sum(1); want = cl * (min(1., .4 + 2. * s) if t is trees[0][0] else 1.); k = (h < want) & (dist[:, 0] < reach); P[k] += nn[k] * (want - h)[k][:, None]
        Q.append(P.copy())
    Q = np.stack(Q, 1)
    for _ in range(relax): Q[:, 1:-1] = .5 * Q[:, 1:-1] + .25 * (Q[:, 2:] + Q[:, :-2])
    BP = B_mix(c, BB, m, n, hang); return B.locks(c, name, Q, r, taper, flat, curl, turns, mat, seed, BP, sides), Q


def B_mix(c, BB, m, n, hang):
    """one row per lock point: the root's skin, handed over to the given body points towards the tip"""
    BB = sp.csr_matrix(BB)
    if not hang: return BB
    s = np.linspace(0, 1, n); w = [h[1] * s ** h[2] for h in hang]; own = 1 - sum(w); k = np.repeat(np.arange(m), n); R = sp.diags(np.tile(own, m)) @ BB[k]
    for h, q in zip(hang, w): row = B.nearest_B(c, np.array(h[0], float)[None], 8); R = R + sp.diags(np.tile(q, m)) @ row[np.zeros(m * n, int)]
    return R.tocsr()


def hair_colour(name, col, tip=None, spec=.18, rough=.5, strands_=46.):
    m = B.hair_mat(name, col, tip or tuple(min(1, v * 1.5 + .012) for v in col), strands_, rough); p = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); p.inputs['Specular IOR Level'].default_value = spec; p.inputs['Anisotropic'].default_value = .3; return m


def cap(c, sk, fld, mat, gap=.006, also=None, name='haircap', bump=0.):
    """a skin-tight layer of hair under the locks, so that no scalp shows"""
    b = B.base(); ear = smoothstep(.0745, .076, np.abs(b.V[:, 0])); s = B.base_shell(c, 'body'); hw = np.asarray(s.B @ (c.bone_w('head') - ear * 2)).ravel(); s.clip(hw - .5); s.clip(fld(s.P) - .004 * sk.H)
    if also is not None: s.clip(also(s.P))
    s.subdivide(); e = np.zeros(len(s.P), bool)
    for l in s.boundary(): e[l] = True
    d = np.where(e, -.002, gap) * sk.H; N = s.normals(); s.P = s.P + N * d[:, None]; s.smooth(2, .4, pin_edges=True); q = s.P - sk.ctr; uv = np.stack([np.arctan2(q[:, 0], -q[:, 1]) * 1.2, q[:, 2] / sk.H * 6], 1); B.make_object(c, name, s.P, s.F, s.B, mat=mat, uv=np.concatenate([uv[f] for f in s.F]), attrs={'tip': np.full(len(s.P), .05), 'rnd': np.full(len(s.P), .3)}); return s


def braid(c, name, pts, r, mat, band=None, turns=None, hang=(), root=None, n=70, tuft=.05, end=.55):
    """a three-strand plait along a curve (list of points), thinner towards the end; band = material of the ribbon"""
    C = spline(pts, n); L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); turns = turns or L / (r * 5.2); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; ctr = c.j('head'); U = C - ctr; U[:, 2] *= .3; U -= T * (U * T).sum(1)[:, None]; U /= np.linalg.norm(U, axis=1)[:, None]; S = np.cross(T, U); s = np.linspace(0, 1, n); w = r * (1 - (1 - end) * s); Q = []
    for k in range(3): a = 2 * math.pi * (k / 3 + turns * s); Q.append(C + (w * .62 * np.sin(a))[:, None] * S + (w * .38 * np.sin(2 * a))[:, None] * U)
    BB = B.nearest_B(c, np.array(root if root is not None else pts[0], float)[None], 6); one = B_mix(c, BB, 1, n, hang); rows = sp.vstack([one] * 3).tocsr(); B.locks(c, name, np.array(Q), r * .74, 14., .85, mat=mat, B=rows, sides=8, seed=1)
    e, t = C[-1], T[-1]; rng = np.random.RandomState(4); m = 12; o = rng.randn(m, 3) * .35; o -= t * (o @ t)[:, None]; q = np.linspace(0, 1, 6)[None, :, None]; tq = e - t * r * .3 + (t + o * .8)[:, None] * q * tuft + o[:, None] * .5 * r * (1 - q) ; lastB = one[-1]; B.locks(c, name + '_tuft', tq, r * .38, 1.6, .7, mat=mat, B=sp.vstack([lastB] * m).tocsr(), seed=2)
    if band is not None: P, F = tube([e - t * r * .5 - t * 0, e - t * r * .2, e + t * r * .1, e + t * r * .4], [r * .50, r * .62, r * .62, r * .5], 14); k = Kit(c, name); k.add(P, F, band, rows=lastB[np.zeros(len(P), int)]); k.done()
    return C


def puff(c, name, at, r, mat, count=260, length=.5, seed=0, squash=(1, 1, 1), curl=.16, bone='head', rad=.17):
    """a ball of curls (r in metres)"""
    P, F = ball(at, r * .72, 20, squash); s = _head_shell(c, P, F); B.make_object(c, name + '_core', P, F, W=s.W, mat=mat, uv=np.zeros((sum(map(len, F)), 2)), attrs={'tip': np.zeros(len(P)), 'rnd': np.full(len(P), .2)}); i = np.arange(count) + .5; ph = np.arccos(1 - 2 * i / count); th = math.pi * (1 + 5 ** .5) * i; u = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); X = np.array(at) + u * r * .66 * squash
    rng = np.random.RandomState(seed); t = np.linspace(0, 1, 9)[None, :, None]; e1 = np.cross(u, [.3, .2, .93]); e1 /= np.linalg.norm(e1, axis=1)[:, None]; e2 = np.cross(u, e1); a = rng.rand(count)[:, None, None] * 6.3 + t * 6.3 * 1.15; Q = X[:, None] + u[:, None] * t * r * length * (.8 + .4 * rng.rand(count))[:, None, None] + (np.cos(a) * e1[:, None] + np.sin(a) * e2[:, None]) * r * curl * np.minimum(1, t * 3)
    row = B.nearest_B(c, np.array([[0, c.j('head')[1], c.P[:13380, 2].max()]]), 4); return B.locks(c, name, Q, r * rad, 5., .8, mat=mat, B=row[np.zeros(count, int)], seed=seed)


# ---------------------------------------------------------------- outfits

def pattern_knit(name, rows, colours, v0=0., scale=1., sheen=.35):
    """a knit with a drawn pattern: rows of characters, top row first, one character a stitch (width 8 joins without a seam); colours {char: rgb}.
    The bottom row lies at v0 metres (height on the body, distance from the shoulder on sleeves); the drawing repeats"""
    w, h = len(rows[0]), len(rows); im = bpy.data.images.new(name + '_pattern', w, h, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; px = np.array([[(*colours[ch], 1.) for ch in r] for r in rows[::-1]], np.float32); im.pixels.foreach_set(px.ravel()); im.pack()
    m, nt, p = B._mat(name); g = B.G(nt); uv = g('ShaderNodeUVMap', uv_map='UVMap'); t = nt.nodes.new('ShaderNodeTexImage'); t.image = B.knit_image('knit'); s = 1 / (.044 * scale); nt.links.new(g('ShaderNodeVectorMath', uv, (s, s, s), operation='MULTIPLY'), t.inputs[0]); q = nt.nodes.new('ShaderNodeTexImage'); q.image = im; q.interpolation = 'Closest'; st = .0055 * scale
    nt.links.new(g('ShaderNodeVectorMath', g('ShaderNodeVectorMath', uv, (0, v0, 0), operation='SUBTRACT'), (1 / (st * w), 1 / (st * h), 1), operation='MULTIPLY'), q.inputs[0]); c = q.outputs[0]; k = t.outputs[0]; dark = g.mix(1., c, (.30, .28, .30), 'MULTIPLY'); col = g.mix(g('ShaderNodeMapRange', k, .05, .75, 0., 1.), dark, c)
    g.set(p, Base_Color=col, Roughness=.9, Sheen_Weight=sheen, Sheen_Roughness=.4, Normal=g.bump(k, .0035 * scale, 1.), Specular_IOR_Level=.2); return m


def plaid(name, a, b_, line, size=.06):
    """a brushed-cotton check"""
    m, nt, p = B._mat(name); g = B.G(nt); uv = g('ShaderNodeSeparateXYZ', g('ShaderNodeUVMap', uv_map='UVMap')).node.outputs
    band = lambda v, w, o=0.: g.m('LESS_THAN', g.m('FRACT', g.m('ADD', g.m('DIVIDE', v, size), o)), w)
    f = g.m('MULTIPLY', g.m('ADD', band(uv[0], .5), band(uv[1], .5)), .5); col = g.mix(f, a, b_); l = g.m('MULTIPLY', g.m('MAXIMUM', band(uv[0], .05, .27), band(uv[1], .05, .27)), .7); col = g.mix(l, col, line); n = g.noise(g.attr('rest'), 420., 3., .7); g.set(p, Base_Color=g.mix(g.m('MULTIPLY', n, .35), col, tuple(v * .4 for v in a)), Roughness=.9, Sheen_Weight=.4, Sheen_Roughness=.5, Specular_IOR_Level=.2, Normal=g.bump(n, .0008, .7)); return m


class Front:
    """rays onto a garment from the front (or back): where something sewn on lies"""
    def __init__(s, *shells):
        from mathutils.bvhtree import BVHTree
        s.sh = shells; s.t = [BVHTree.FromPolygons(q.P.tolist(), [list(f) for f in q.F]) for q in shells]
    def at(s, x, z, back=False):
        best = None
        for q, t in zip(s.sh, s.t):
            p, n, _, _ = t.ray_cast((x, 3. if back else -3., z), (0, -1 if back else 1, 0))
            if p is not None and (best is None or (p.y > best[0][1] if back else p.y < best[0][1])): n = np.array(n); n *= -1 if (n[1] > 0) != back else 1; best = (np.array(p), n, q)
        return best


def rows_of(c, P, *shells):
    """weights (and the seated displacement) of the nearest garment points"""
    X = np.concatenate([s.P for s in shells]); W = np.concatenate([s.W if getattr(s, 'W', None) is not None else np.asarray(s.B @ c.W) for s in shells]); Z = np.concatenate([(s.sit - s.P) if getattr(s, 'sit', None) is not None else np.zeros((len(s.P), 3)) for s in shells]); d, i = cKDTree(X).query(P, k=5); w = 1 / (d + 1e-3); w /= w.sum(1, keepdims=True); return (W[i] * w[..., None]).sum(1), (Z[i] * w[..., None]).sum(1)


def sewn(c, name, P, F, mat, shells, uv=None, **kw):
    W, Z = rows_of(c, P, *shells); o = B.make_object(c, name, P, F, W=W, mat=mat, uv=uv, **kw)
    if np.abs(Z).max() > 1e-4: B._sit_key(o, P, P + Z)
    s = B.Shell(P, F, sp.csr_matrix((len(P), len(c.P)))); s.W = W; s.obj = o
    if np.abs(Z).max() > 1e-4: s.sit = P + Z
    return s


def patch(c, name, x0, x1, z0, z1, mat, shells, thick=.004, lift=.002, shape=None, nx=22, nz=22, back=False, round_=.25):
    """a piece of cloth laid on the front of garments between x0..x1 and z0..z1; shape(u, v) -> width factor at height v (0 bottom .. 1 top)"""
    fr = Front(*shells); u, v = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, nz)); k = np.maximum(np.abs(u), np.abs(v)); e = 2 / max(.05, round_ * 2) if round_ else 99; q = np.where(k > 0, k / np.maximum(1e-9, (np.abs(u) ** (2 + e) + np.abs(v) ** (2 + e)) ** (1 / (2 + e))), 1); u, v = u * q, v * q
    vv = (v + 1) / 2; f = np.ones_like(u) if shape is None else shape(u, vv); x = (x0 + x1) / 2 + u * f * (x1 - x0) / 2; z = z0 + (z1 - z0) * vv; P, N = [], []; last = None
    for a, b_ in zip(x.ravel(), z.ravel()):
        h = fr.at(a, b_, back) or last; last = h; P.append([a, h[0][1], b_]); N.append(h[1])
    P, N = np.array(P), np.array(N); N /= np.linalg.norm(N, axis=1)[:, None]; S = B._smoother(B._grid_adj(nz, nx) * 0 + _grid(nz, nx)); y = P[:, 1]; sg = 1 if back else -1
    for _ in range(3): y2 = S @ y; y = np.maximum(y, y2) if back else np.minimum(y, y2)
    P[:, 1] = y; edge = k.ravel() > .97; top = P + N * lift + N * np.where(edge, thick * .25, thick)[:, None]; bot = P - N * .002; I = np.arange(nx * nz).reshape(nz, nx); F = [[I[i, j], I[i, j + 1], I[i + 1, j + 1], I[i + 1, j]] for i in range(nz - 1) for j in range(nx - 1)]
    if back: F = [f_[::-1] for f_ in F]
    rim = np.r_[I[0, :], I[1:, -1], I[-1, -2::-1], I[-2:0:-1, 0]]; n0 = len(P); F2 = [[int(v_) for v_ in f_] for f_ in F] + [[int(rim[i]), int(rim[i] + n0), int(rim[(i + 1) % len(rim)] + n0), int(rim[(i + 1) % len(rim)])][::1 if not back else -1] for i in range(len(rim))]; X = np.concatenate([top, bot]); uv = np.concatenate([X[f_][:, [0, 2]] for f_ in F2]); return sewn(c, name, X, F2, mat, shells, uv)


def _grid(nz, nx):
    i = np.arange(nz * nx).reshape(nz, nx); return B._adj(np.concatenate([np.stack([i[:, :-1].ravel(), i[:, 1:].ravel()], 1), np.stack([i[:-1].ravel(), i[1:].ravel()], 1)]), nz * nx)


def ribbon(c, name, pts, width, mat, shells, thick=.0035, lift=.0015, n=48, fit=True):
    """a strap lying on garments along a few points (they are pulled onto the cloth); width a number or one per point of the curve"""
    C = spline(pts, n); X = np.concatenate([s.P for s in shells]); N = np.concatenate([s.normals() for s in shells]); t = cKDTree(X)
    def surf(Q): d, i = t.query(Q, k=6); w = 1 / (d + 2e-3); w /= w.sum(1, keepdims=True); m = (N[i] * w[..., None]).sum(1); return (X[i] * w[..., None]).sum(1), m / np.linalg.norm(m, axis=1)[:, None]
    for _ in range(4):
        q, m = surf(C); h = ((C - q) * m).sum(1); C = C - m * (h - lift)[:, None] if fit else C + m * np.maximum(0, lift - h)[:, None]; C[1:-1] = .5 * C[1:-1] + .25 * (C[2:] + C[:-2])
    q, m = surf(C); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; S = np.cross(m, T); S /= np.linalg.norm(S, axis=1)[:, None]; w = np.broadcast_to(width, (n,)) if np.ndim(width) == 0 else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(width)), width); rows = []
    for a, h in ((-1, 0), (-.95, .8), (-.4, 1), (.4, 1), (.95, .8), (1, 0)):
        L = C + S * (w * a / 2)[:, None]; q, mm = surf(L); hh = ((L - q) * mm).sum(1); L = L + mm * np.maximum(0, lift - hh)[:, None]; rows.append(L + m * (thick * h))
    k = len(rows); P = np.concatenate(rows); F = [[j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i] for j in range(k - 1) for i in range(n - 1)] + [[j * n for j in range(k)], [j * n + n - 1 for j in range(k)][::-1]]; s = B.Shell(P, F, sp.csr_matrix((len(P), 1)))
    if np.einsum('ij,ij->', s.normals()[2 * n:4 * n], np.concatenate([m, m])) < 0: F = [f[::-1] for f in F]
    al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; UV = np.stack([np.concatenate([np.full(n, a * .5) for a in (-1, -.95, -.4, .4, .95, 1)]) * np.tile(w, k), np.tile(al, k)], 1); return sewn(c, name, P, F, mat, shells, np.concatenate([UV[f] for f in F]))


def points_collar(c, name, loop, mat, over, length=.07, n=8, drop=.55, zig=1., thick=.004, lift=.006, m=128, rows=9, start=-.004, bells=None, phase=0.):
    """the elf's collar: a ring of cloth lying on the shoulders, cut into n points (zig 0 = a plain round cape collar). Returns the points' ends"""
    l = loop.resample(m); ctr = l.P.mean(0); a = np.arctan2(l.P[:, 0] - ctr[0], -(l.P[:, 1] - ctr[1])); o = l.P - ctr; o[:, 2] = 0; o /= np.linalg.norm(o, axis=1)[:, None]; X = np.concatenate([s.P for s in over]); N = np.concatenate([s.normals() for s in over]); t = cKDTree(X); q = (a / (2 * math.pi) * n + phase) % 1; saw = 1 - np.abs(2 * q - 1); L = length * ((1 - zig) + zig * (.38 + .62 * (1 - saw) ** 1.0)); G_ = [l.P + o * start + [0, 0, .004]]; d = o * .8 + [0, 0, .1]; P = G_[0].copy()
    for i in range(1, rows):
        st = L / (rows - 1); g = o * (1 - drop * .5) + np.array([0, 0, -1.]) * (drop * i / rows + .25); g /= np.linalg.norm(g, axis=1)[:, None]; P = P + g * st[:, None]
        for _ in range(2): dd, j = t.query(P, k=6); w = 1 / (dd + 2e-3); w /= w.sum(1, keepdims=True); s_ = (X[j] * w[..., None]).sum(1); nn = (N[j] * w[..., None]).sum(1); nn /= np.linalg.norm(nn, axis=1)[:, None]; h = ((P - s_) * nn).sum(1); P = P + nn * np.maximum(0, lift - h)[:, None]
        G_.append(P.copy())
    G_ = np.array(G_); C = B._smoother(B._grid_adj(rows, m)); Y = G_.reshape(-1, 3); keep = np.repeat((np.arange(rows) == 0) | (np.arange(rows) == rows - 1), m)
    for _ in range(3): Y = np.where(keep[:, None], Y, .5 * Y + .5 * (C @ Y))
    F = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(rows - 1) for j in range(m)]; s = B.Shell(Y, F, sp.csr_matrix((len(Y), 1))); N1 = s.normals()
    if (N1[:, 2].mean() < 0): F = [f[::-1] for f in F]; N1 = -N1
    P2 = np.concatenate([Y + N1 * thick * .5, Y - N1 * thick * .5]); k = len(Y); e = [(rows - 1) * m + j for j in range(m)]; top = list(range(m)); F2 = F + [[v + k for v in f[::-1]] for f in F]
    for ring_ in (e, top): F2 += [[ring_[j], ring_[(j + 1) % m], ring_[(j + 1) % m] + k, ring_[j] + k][::-1 if (ring_ is e) == (F[0][1] == 1) else 1] for j in range(m)]
    uv = np.stack([np.tile(a / 6.283 * .6, 2 * rows), np.tile(np.repeat(np.linspace(0, length, rows), m), 2)], 1); sh = sewn(c, name, P2, F2, mat, over, np.concatenate([uv[f] for f in F2])); ends = [e[j] for j in range(m) if L[j] >= L[(j + 1) % m] and L[j] > L[j - 1]]; sh.ends = [Y[j] for j in ends]
    if bells:
        kt = Kit(c, name + '_bells')
        for p in sh.ends: bell(kt, p + [0, 0, -bells * .6], bells, GOLD(), INK(), None, over=sh)
        kt.done()
    return sh


def buttons(c, name, zs, shells, mat, r=.008, x=0., holes=True):
    fr = Front(*shells); k = Kit(c, name); dk = INK()
    for i, z in enumerate(zs):
        h = fr.at(x if np.ndim(x) == 0 else x[i], z)
        if h is None: continue
        M = frame(h[1]); P, F = lathe([(r * .7, -r * .2), (r, 0), (r, r * .28), (r * .82, r * .42), (r * .62, r * .30), (0.01 * r, r * .28)], 18, M, h[0] + h[1] * .001); k.add(P, F, mat, over=h[2])
        if holes:
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)): P, F = lathe([(r * .1, 0), (r * .1, r * .03)], 8, M, h[0] + h[1] * (.001 + r * .30) + M @ [sx * r * .24, sy * r * .24, 0]); k.add(P, F, dk, over=h[2])
    return k.done()


def buckle(c, name, x, z, w, h, t, shells, mat, prong=True):
    f = Front(*shells).at(x, z); M = frame(f[1]); k = Kit(c, name); a = np.linspace(0, 2 * math.pi, 28, endpoint=False); e = .35; q = np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e * w / 2, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e * h / 2, np.full(28, t * .9)], 1); P, F = tube(q @ M.T + f[0], t, 8, True, .7, up=f[1]); k.add(P, F, mat, over=f[2])
    if prong: P, F = tube(np.array([[-w * .5, 0, t * 1.3], [0, 0, t * 1.6], [w * .5, 0, t * 1.2]]) @ M.T + f[0], t * .6, 8); k.add(P, F, mat, over=f[2])
    k.done()


_M = {}
def _once(key, f):
    """one material per file and name"""
    m = _M.get(key)
    try: ok = m is not None and m.name in bpy.data.materials
    except ReferenceError: ok = False
    if not ok: m = _M[key] = f()
    return m
def GOLD(): return _once('gold', lambda: B.simple('gold', (.80, .46, .10), .24, metal=1.))
def SILVER(): return _once('silver', lambda: B.simple('silver', (.75, .76, .80), .22, metal=1.))
def INK(): return _once('ink', lambda: B.simple('ink', (.012, .008, .007), .55))
def LEATHER(col=(.10, .045, .02), name='leather'): return _once(name, lambda: B.leather(name, col))
def WHITEFUR(): return _once('whitefur', lambda: B.fur_mat('whitefur', (.74, .72, .70), (.93, .92, .90)))


def fur_trim(c, name, loop, w, thick, mat=None, density=120000, length=.013, wide=.0015, **kw):
    """a roll of white fur round a loop"""
    mat = mat or WHITEFUR(); q = B.trim(c, name, loop, w, thick, mat, 'tube', **kw); B.fur(c, name + '_fur', q, density, length, wide, lift=.75, mat=mat, curl=.6); return q


def glasses(c, name, mat, shape='round', size=1., low=0., tilt=8., wire=.0022, lens=True, forward=0.):
    """spectacles: 'round', 'half' (half-moon), 'cat', 'square'. size in eye radii, low = how far down the nose (eye radii); they sit on the nose and ears"""
    r = c.eye_r; k = Kit(c, name); H = hsz(c); b = B.base(); s = c.scale; e = {x: c.j('eye.' + x) for x in 'LR'}; w = wire * H; R = size * r; V = c.P[:b.nbody][c.bone_w('head')[:b.nbody] > .5]; a = np.linspace(0, 2 * math.pi, 40, endpoint=False); inner = {}; outer = {}
    dx = max(e['L'][0], R * .90 + .010 * H); zc = e['L'][2] - low * r; sel = (np.abs(np.abs(V[:, 0]) - dx) < R * 1.0) & (np.abs(V[:, 2] - zc) < R * .95) & (V[:, 1] < c.j('head')[1]); yf = min(V[sel][:, 1].min(), e['L'][1] - 1.06 * r) - .008 * H - forward * r; t = math.radians(tilt); wrap = .20
    for x, sg in (('L', 1), ('R', -1)):
        u, v = np.cos(a) * R, np.sin(a) * R
        if shape == 'half': v = np.where(v > .22 * R, .22 * R, v * .95); u = u * 1.06
        if shape == 'cat': u = u * 1.08; v = np.sign(v) * np.abs(v) * .80; g = np.clip((np.cos(a) * 1. + np.sin(a)) - .75, 0, 1); v += g * .85 * R; u += g * .60 * R
        if shape == 'square': u, v = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .55 * R * 1.02, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .55 * R * .80
        o = lambda u, v: np.stack([sg * (dx + u), yf + .35 * wrap * np.maximum(0, u) ** 2 / R + v * math.sin(t), zc + v * math.cos(t)], 1); L = o(u, v); P, F = tube(L, w * (1.35 if shape in ('cat', 'square') else 1.), 8, True); k.add(P, F, mat, 'head')
        if lens: P = np.concatenate([L, L.mean(0)[None] + [0, -.04 * R, 0]]); F = [[i, (i + 1) % 40, 40] if sg < 0 else [(i + 1) % 40, i, 40] for i in range(40)]; k.add(P, F, _once('lens', lens_mat), 'head')
        inner[x] = L[np.argmin(sg * L[:, 0] - .25 * L[:, 2])]; i = np.argmax(sg * L[:, 0] + .4 * L[:, 2]); outer[x] = L[i]; ear = np.abs(b.V[:b.nbody, 0]) > .078; q = c.P[:b.nbody][ear & (c.P[:b.nbody, 0] * sg > 0)]; er = q[np.argsort(q[:, 1])[:12]].mean(0); sk_ = V[(V[:, 0] * sg > 0) & (np.abs(V[:, 2] - outer[x][2]) < .25 * r)]
        ys = np.linspace(outer[x][1] + .004 * H, c.j('head')[1] + .012 * H, 8); T = [outer[x]]
        for y in ys: wd = np.abs(sk_[np.abs(sk_[:, 1] - y) < .012 * H, 0]); wd = wd.max() if len(wd) else 0; T.append([sg * max(wd + .003 * H, (abs(outer[x][0]) if y < e['L'][1] + r else 0)), y, outer[x][2]])
        P, F = tube(spline(T, 24), w * .9, 6); k.add(P, F, mat, 'head')
    mid = (inner['L'] + inner['R']) / 2; nose = V[(np.abs(V[:, 0]) < .006 * H) & (np.abs(V[:, 2] - mid[2]) < .012 * H)][:, 1].min(); P, F = tube(spline([inner['L'], mid + [0, min(0, nose - .006 * H - mid[1]), .10 * r], inner['R']], 14), w, 6); k.add(P, F, mat, 'head'); return k.done()


def lens_mat():
    m, nt, p = B._mat('lens'); g = B.G(nt); o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); f = g('ShaderNodeLayerWeight', .25, out=0); tr = g('ShaderNodeBsdfTransparent', (.97, .98, 1., 1)); gl = g('ShaderNodeBsdfGlossy', (1, 1, 1, 1), .08); mx = nt.nodes.new('ShaderNodeMixShader'); nt.links.new(g.m('MULTIPLY_ADD', f, .30, .035), mx.inputs[0]); nt.links.new(tr, mx.inputs[1]); nt.links.new(gl, mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0]); m.surface_render_method = 'BLENDED'; m.use_transparent_shadow = True; return m


# ---------------------------------------------------------------- the cast: common parts

TONE = {   # skin, blush, blush amount, lips
    'porcelain': ((.90, .50, .35), (.85, .16, .11), .45, (.62, .17, .14)), 'fair': ((.88, .40, .225), (.80, .10, .06), .50, (.58, .15, .12)), 'peach': ((.82, .37, .20), (.72, .10, .055), .32, (.52, .13, .10)),
    'olive': ((.62, .30, .145), (.52, .08, .04), .45, (.42, .11, .08)), 'tan': ((.52, .225, .10), (.45, .06, .03), .45, (.36, .085, .06)), 'brown': ((.30, .115, .047), (.30, .035, .018), .45, (.22, .045, .035)),
    'umber': ((.165, .058, .025), (.20, .020, .012), .45, (.13, .026, .022)), 'deep': ((.092, .032, .015), (.13, .013, .009), .45, (.085, .018, .016))}
IRIS = {'blue': (.06, .17, .38), 'green': (.045, .19, .07), 'brown': (.10, .035, .010), 'dark': (.040, .015, .006), 'hazel': (.15, .085, .020), 'grey': (.12, .17, .20), 'amber': (.28, .12, .015), 'teal': (.02, .20, .20), 'violet': (.13, .07, .30)}
RED, CRIMSON, WINE, GREEN, PINE, MOSS, CREAM, GOLDY, MUSTARD, PLUM, LILAC, TEAL, ICE, NAVY, ORANGE, RUST, COCOA, BLACK, GREY, PINK = (.52, .022, .022), (.36, .010, .020), (.16, .010, .025), (.030, .22, .060), (.010, .085, .035), (.14, .20, .035), (.78, .68, .50), (.72, .40, .06), (.60, .30, .025), (.16, .020, .13), (.36, .22, .52), (.012, .16, .17), (.36, .58, .72), (.016, .035, .12), (.72, .20, .025), (.42, .095, .022), (.10, .040, .018), (.014, .012, .016), (.22, .23, .25), (.75, .22, .28)
ELF_SHAPE = dict(flat_chest=True, gender=.5, age=.3, cheeks=.7, cheeks_up=.5, ear_pointed=1., ear_height=.4, ear_size=.6, ear_wing=.5, nose_tip_up=.5, nose_length=-.4, nose_volume=.4, nose_tip_width=.4, eye_open=.8, eye_bags=-1., mouth_width=.4, mouth_smile=1.3, mouth_up=.4, smooth={'face': 3})
ELF_PROP = dict(height=1.15, head=2., head_w=1.06, head_h=.96, head_taper=.10, hand=1.5, foot=1.4, leg_len=.88, arm_len=1.12, arm_thick=1.05, neck_thick=.95, neck_len=.9, eyes=1.62, eye_space=-.12, finger_thick=1.08, shoulder_w=.92)


def person(name, shape, prop, tone='fair', iris='blue', hair=(.2, .1, .04), spots=0., defaults=None, sculpt=None, nail=None, **skin_kw):
    sh, pr = defaults or (ELF_SHAPE, ELF_PROP); sh = {**sh, **shape}; sh['smooth'] = {**sh.get('smooth', {}), **shape.get('smooth', {})}; sh['sculpt'] = appeal(**(sculpt or {})); a, bl, ba, li = TONE[tone]
    c = B.make_body(name, sh, {**pr, **prop}, style='draft', skin=B.skin(a, bl, skin_kw.pop('blush', ba), li, skin_kw.pop('lip', .55), spots=spots, scalp=tuple(v * .7 for v in hair), **skin_kw), eyes=dict(iris=IRIS[iris], size=.41, pupil=.46), nails=B.simple('nail', nail or tuple(min(1, v * 1.15 + .03) for v in a), .3, coat=.35)); c.sk = Skull(c); c.hz = float(c.j('upperleg01.L')[2]); c.waist = c.hz + .085 * c.scale; return c


# ---------------------------------------------------------------- the cute cast (heads and bodies of cute.py)

CTONE = {   # skin, blush, blush amount, lips, smile line
    'milk': ((.98, .505, .265), (.92, .13, .075), .66, (.66, .18, .15), (.165, .026, .019)), 'rosy': ((.96, .445, .225), (.90, .095, .055), .68, (.62, .15, .12), (.150, .023, .016)), 'honey': ((.77, .36, .165), (.74, .095, .045), .62, (.48, .12, .08), (.095, .015, .010)),
    'caramel': ((.50, .215, .092), (.54, .062, .032), .64, (.32, .075, .05), (.042, .007, .005)), 'cocoa': ((.295, .116, .052), (.42, .046, .027), .62, (.20, .042, .030), (.021, .0048, .0036)), 'espresso': ((.170, .064, .031), (.30, .027, .017), .70, (.12, .024, .019), (.011, .0028, .0024))}
CIRIS = {'blue': (.05, .17, .42), 'sky': (.10, .30, .55), 'green': (.045, .21, .07), 'brown': (.19, .070, .016), 'dark': (.055, .022, .010), 'hazel': (.17, .10, .022), 'grey': (.12, .18, .22), 'amber': (.32, .14, .016), 'teal': (.02, .22, .22), 'violet': (.15, .08, .34)}
CLASH = lambda: _once('lash', lambda: B.simple('lash', (.022, .012, .010), .50))


def kid(name, prop=None, face=None, tone='rosy', iris='blue', eyes=None, scalp=None, **kw):
    """an elf (about 2.5 heads); prop: words of cute.BODY, face: words of cute.FACE"""
    a, bl, ba, li, ln = CTONE[tone]; c = B.make_body(name, {}, prop, skin=B.skin(a, bl, ba, li, .75, rough=.60, name='skin', pale=tuple(min(.98, v * (1 + .55 * (1 - a[0]))) for v in a), fuzz=.18, scalp=scalp), eyes={**dict(iris=CIRIS[iris]), **(eyes or {})}, face=face, line=B.simple('smileline', ln, .55), **kw); c.sk = Skull(c); c.hz = float(c.j('upperleg01.L')[2]); c.waist = c.hz + .085 * c.scale; return c


def scalp_shade(c, line, soft=5.):
    """for Character.paint(): the scalp's colour under a hair_shell with this hairline, fading out `soft` degrees beyond it, so that hair begins softly. kid(scalp=colour) turns it on"""
    q = {**line, **({-k: v for k, v in line.items()} if min(line) >= 0 else {})}; x, y = np.array(sorted(q.items()), float).T
    def f(P):
        u = (P - c.D.C) / c.k; r = np.linalg.norm(u, axis=1); az = np.degrees(np.arctan2(u[:, 0], -u[:, 1])); el = np.degrees(np.arcsin(np.clip(u[:, 2] / np.maximum(r, 1e-6), -1, 1))); return smoothstep(-soft, soft * .3, el - np.interp(az, x, y)) * (r < .56) * (r > .3)
    return f


def head_piece(c, name, P, F, mat, keys=False):
    W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; return B.make_object(c, name, P, F, W=W, mat=mat)


def face_lines(c, brow, lash=1., brow_kw=None, ink=None):
    ink = ink or INK(); H = hsz(c); lid_line(c, ink, .045 if lash < .5 else .058)
    if lash > .5: lashes(c, ink, .30 * lash)
    B.eyebrows(c, brow, **{**dict(thick=.0032 * H, length=.013 * H, count=30, height=1.52), **{k: v * (H if k in ('thick', 'length') else 1) for k, v in (brow_kw or {}).items()}})


def paint_scalp(c, f, also=None, level=1.):
    """hair colour on the skin where f > 0 (not on the ears)"""
    b = B.base(); ear = np.abs(b.V[:b.nbody, 0]) > .0745; hw = c.bone_w('head')[:b.nbody] > .5; X = c.P[:b.nbody]; v = smoothstep(-.004, .006, f(X)) * ~ear * hw * level; t = cKDTree(X); a = c.body.data.attributes['tint']; q = np.zeros(4 * len(a.data), np.float32); a.data.foreach_get('color', q); q = q.reshape(-1, 4); i = c._skin_id; q[:, 2] = np.maximum(q[:, 2] if getattr(c, '_painted', False) else 0, v[i]); a.data.foreach_set('color', q.ravel()); c._painted = True


def crop(c, mat, line=None, count=420, length=.05, radius=.0085, flow=None, seed=0, layer=.012, also=None, capgap=.006, **kw):
    """a head of hair in locks with a cap below; lengths in head sizes. flow(P, X, s)"""
    sk, H = c.sk, c.sk.H; f = hairline(c, sk, line or LINE); paint_scalp(c, f, also); cap(c, sk, f, mat, capgap, also); X, N, BB, _ = roots(c, sk, f, count, seed, also); rank = np.clip((X[:, 2] - X[:, 2].min()) / np.ptp(X[:, 2]), 0, 1)
    if callable(length): length = length(X)
    if 'hang' in kw: kw['hang'] = [(p, w, q) for p, w, q in kw['hang']]
    return strands(c, 'hair', X, N, BB, flow, np.asarray(length) * H, radius * H, mat, layer=layer * H, rank=rank, seed=seed, **kw)


def away(c, point, up=0.):
    """flow over the skull away from a point (crown, parting); point = (x, y, z) in head sizes from the middle of the skull"""
    q = c.sk.ctr + np.array(point) * c.sk.H
    def f(P, X, s): d = P - q; n = (P - c.sk.ctr); n /= np.maximum(1e-9, np.linalg.norm(n, axis=1))[:, None]; d -= n * (d * n).sum(1)[:, None]; return d / np.maximum(.02 * c.sk.H, np.linalg.norm(d, axis=1))[:, None] + [0, 0, up]
    return f


def curtain(c, part=.02, width=.074, back=.25, inward=.0):
    """hair that falls from a parting to both sides of the face: sideways over the forehead, down beside it; inward turns the ends"""
    H = c.sk.H; y0 = c.sk.ctr[1]
    def f(P, X, s):
        sg = np.where(X[:, 0] > part * H, 1., -1.); front = smoothstep(y0 + .02 * H, y0 - .03 * H, P[:, 1]); side = smoothstep(width * H, (width - .022) * H, np.abs(P[:, 0])) * front; high = smoothstep(c.sk.eye[2] + .055 * H, c.sk.eye[2] + .09 * H, P[:, 2]); k = np.clip(side + high * .55, 0, 1)
        return np.stack([sg * (k * 1.1 + .12 - inward * s ** 2), back * (1 - s) * (.4 + side), -1.1 + k * 1.0], 1)
    return f


def toward(c, point):
    q = c.sk.ctr + np.array(point) * c.sk.H
    def f(P, X, s): d = q - P; return d / np.maximum(.01 * c.sk.H, np.linalg.norm(d, axis=1))[:, None]
    return f


def legs(c, mat, to='ankle', d=-.02, up=.06, offset=.008, name='trousers', **kw):
    if 'push' not in kw: kw['push'] = puffed(c, 'leg', .007, .75, .45, .003)
    return B.garment(c, name, [('waist', up), (to, d)], offset, mat, **{**dict(loosen=9, folds=.002), **kw})


def tights(c, mat, name='tights', top=('waist', .02)): return B.garment(c, name, [top, ('ankle', .02)], .0035, mat, loosen=2)


def tuck(inner, *outer, margin=.016):
    """drop the parts of a garment that lie well under other garments (they could only poke through)"""
    import bmesh
    f = np.max([np.asarray(inner.B @ o.field).ravel() for o in outer if o.field is not None], axis=0); me = inner.obj.data; bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[q for q in bm.faces if all(v.index < len(f) and f[v.index] > margin for v in q.verts)], context='FACES'); bm.to_mesh(me); bm.free()


def finish(c, *layers):
    """layers from the outside in: what lies underneath is cut away"""
    layers = [g for g in layers if g is not None]
    for i, g in enumerate(layers):
        if i and g.field is not None: tuck(g, *layers[:i])
    c.hide_covered(*layers); return c


def puffed(c, kind='arm', amount=.012, at=.8, wide=.35, ease=.004):
    """push() for garment(): sleeves or breeches that billow at the share `at` of the limb"""
    b = B.base(); t = cKDTree(c.P[:b.nbody]); v = np.zeros(b.nbody)
    for x in 'LR': s, mem, L = B._along(c, kind, x); L = L[2]; v += np.where(mem, amount * np.exp(-((s / L - at) / wide) ** 2) + ease * smoothstep(0, .2, s / L), 0)[:b.nbody]
    return lambda P, N: v[t.query(P)[1]]


def ribs(c, g, mat, w=.012, thick=.005, which=('wrist.L', 'wrist.R', 'neck'), profile='band', along=.66):
    for l in which:
        if l in g.loops: B.trim(c, 'rib_' + l, g.loops[l], w, thick, mat, profile, along=w * along)


def placket(c, g, mat, z0, z1, w=.004):
    """the opening down the front of a waistcoat or coat"""
    return patch(c, 'placket', -w / 2, w / 2, z0, z1, mat, (g,), .0015, .0006, nx=4, nz=24, round_=0)


def scarf(c, over, mat, thick=.022, ends=(.13, .10), x=.03, width=.045, loops=None):
    l = over[0].loops['neck']; r = B.trim(c, 'scarf', l, thick * 1.05, thick * .75, mat, 'tube', along=.004, lift=.004, wobble=.10); f = l.P[np.argmin(l.P[:, 1])]; out = [r]
    for i, (sg, L) in enumerate(((1, ends[0]), (-1, ends[1]))):
        p = [f + [sg * x * .3, -.012, .010], f + [sg * x * .7, -.02, -.03], f + [sg * x, -.02, -.03 - L * .6], f + [sg * x * 1.15, -.02, -.03 - L]]; out.append(ribbon(c, f'scarf_end{i}', p, width, mat, over, .006, .004 + .005 * i, n=30))
        e = out[-1].P.reshape(6, 30, 3)[:, -1]; k = Kit(c, f'fringe{i}'); [k.add(*tube([e[0] + (e[-1] - e[0]) * q, e[0] + (e[-1] - e[0]) * q + [0, -.002, -.016]], [.0022, .0014], 5), mat, over=over[0]) for q in np.linspace(.05, .95, 8)]; k.done()
    return out


def holly(k, at, n, size, bone='head', over=None, spin=0.):
    """a sprig: three spiny leaves and three berries"""
    M = frame(n); lf = _once('leaf', lambda: B.simple('leaf', (.012, .12, .030), .28, coat=.6)); be = _once('berry', lambda: B.simple('berry', (.60, .012, .015), .18, coat=1.)); kw = dict(over=over) if over is not None else {}; bone = None if over is not None else bone
    for a in (spin + .4, spin + math.pi - .4, spin + math.pi / 2):
        t = np.linspace(0, 1, 13); w = .30 * np.sin(np.pi * np.minimum(1, t * 1.02)) ** .7 * (1 - .32 * (np.arange(13) % 2)); d = np.array([math.cos(a), math.sin(a), .0]); s = np.array([-d[1], d[0], 0]); mid = np.stack([d * q + [0, 0, .10 + .18 * math.sin(q * 2.6)] for q in t]); P = np.concatenate([mid + s * w[:, None] - [0, 0, .10], mid, mid - s * w[:, None] - [0, 0, .10]]) * size; F = [[i, i + 1, 14 + i, 13 + i] for i in range(12)] + [[13 + i, 14 + i, 27 + i, 26 + i] for i in range(12)]
        k.add(np.array(at) + P @ M.T, [f[::-1] for f in F], lf, bone, **kw)
    for i in range(3): a = spin + i * 2.1; P, F = ball(np.array(at) + M @ (np.array([.13 * math.cos(a), .13 * math.sin(a), .20]) * size), .125 * size, 12); k.add(P, F, be, bone, **kw)


def earmuffs(c, mat, band):
    H = hsz(c); sk = c.sk; hd = c.j('head'); k = Kit(c, 'muffband'); a = np.linspace(-1.75, 1.75, 40); u = np.stack([np.sin(a), 0 * a - .02, np.cos(a)], 1); q = sk.ctr + u * (sk.radius(u) + .012 * H)[:, None]; P, F = tube(q, .0055 * H, 8, flat=1.8); k.add(P, F, band, 'head'); k.done()
    for x, sg in (('L', 1), ('R', -1)): e = ear_point(c, x, .30); at = np.array([sg * (sk.half + .024 * H), e[1] - .008 * H, sk.eye[2] - .012 * H]); pompom(c, at, .036 * H, mat, 'muff' + x, seed=sg + 1)


class _Trunk:
    def __init__(s, c, g): b = B.base(); w = np.asarray(g.B @ (c.bone_w('upperarm01.L') + c.bone_w('upperarm01.R'))).ravel(); s.P = g.P[w < .15]


def skirt(c, name, top, bottom, flare, offset, over=None, **kw): return B.skirt(c, name, top, bottom, flare, offset, over=None if over is None else _Trunk(c, over), **kw)


def dress(c, mat, top=.013, hem=.16, flare=.30, waves=.008, wrist=-.012, offset=.010, neck=.010, folds=.002, name='dress', push=None, waist=None, sleeve='wrist', loosen=8):
    """a frock: bodice with sleeves and a skirt that ends `hem` metres under the hip joint -> bodice, skirt"""
    w = waist or c.waist; t = B.garment(c, name, [(sleeve, wrist), ('hem', w - c.hz - .02), ('neck', neck)], offset, mat, loosen=loosen, folds=folds, push=push); return t, skirt(c, name + '_skirt', w, c.hz - hem, flare, offset + .003, waves=waves, mat=mat, over=t)


# ---------------------------------------------------------------- the elves

def pip():
    """the leader: ginger curls and freckles under a big red pointed hat with a bell, green waistcoat, striped socks, curly shoes"""
    hc = (.56, .150, .022); c = kid('pip', dict(height=1.13, hip=.252), dict(w=1.03, cheek=.262, cheek_z=-.180, chin=.205, eye_r=.156, eye_x=.205, nose=.052, ear_len=.35, ear_up=12., brow_z=.196, gap=.42, teeth=1.35), 'milk', 'green', scalp=hc); H = c.HH; m = K.soft_hair('hair', hc, (.80, .28, .050), lines=5, rough=.68, spec=.14, sheen=.35); hz = c.hz; cream = B.cloth('shirt', CREAM, 'knit', scale=.8)
    t = B.garment(c, 'shirt', [('wrist', -.012), ('hem', .0), ('neck', .004)], .010, cream, loosen=6, folds=.003, push=puffed(c, 'arm', .012, .80, .22)); tr = legs(c, B.cloth('breeches', COCOA, 'corduroy'), 'knee', .012, offset=.012, up=.055, push=puffed(c, 'leg', .010, .35, .22)); v = B.garment(c, 'waistcoat', [('shoulder', -.010), ('hem', .040), ('vneck', (.115, .050))], .014, B.cloth('waist', GREEN, 'felt'), loosen=8, over=[t, tr]); so = B.garment(c, 'socks', [('waist', -.045), ('ankle', .02)], .005, B.cloth('socks', RED, 'knit', CREAM, stripes=.013), loosen=2); odd(so, B.cloth('oddsock', MUSTARD, 'knit', (.030, .22, .060), stripes=.022))
    for x in 'LR': B.trim(c, 'cuff_' + x, t.loops['wrist.' + x], .013, .007, cream, 'band', along=.008); l = tr.loops['knee.' + x]; l.W = np.zeros((len(l.P), len(B.base().order)), np.float32); l.W[:, B.base().idx['lowerleg01.' + x]] = 1; B.trim(c, 'knee_' + x, l, .011, .006, B.cloth('kneeband', GOLDY, 'felt'), 'band', along=.006)
    edge = B.cloth('edge', PINE, 'felt'); B.trim(c, 'vhem', v.loops['hem'], .009, .005, edge, 'band', along=.006); B.trim(c, 'vneck', v.loops['neck'], .008, .005, edge, 'band', along=.005); B.trim(c, 'collar', t.loops['neck'], .017, .009, cream, 'band', along=.005); buttons(c, 'buttons', np.linspace(hz + .072, hz + .180, 3), (v,), GOLD(), .0145, holes=False); placket(c, v, edge, hz + .045, hz + .24, .005); armholes(c, v, edge, .0075, .0055); bow_tie(c, t, RED, 1.35, z=t.loops['neck'].P[:, 2].min() - .016); elbow_patch(c, t, B.cloth('patch', MUSTARD, 'corduroy'), B.cloth('stitch', (.30, .13, .02), 'felt'))
    sh = K.boots(c, 'shoes', B.cloth('shoe', (.012, .13, .050), 'felt'), LEATHER(), shaft=.022, curl=1., toe=.92); k = Kit(c, 'bits'); [bell(k, sh.tips[x] + [0, -.004, .010], .0135, GOLD(), INK(), 'foot.' + x) for x in 'LR']; k.done(); [B.trim(c, 'shoetop' + x, sh.loops['ankle.' + x], .010, .007, edge, 'band', along=-.004) for x in 'LR']
    h = K.soft_hat(c, c.sk, B.cloth('hat', RED, 'felt', scale=1.3), [(0, .03, .50, .44), (.03, .05, .68, .285), (.13, .06, .84, .17), (.27, .06, .905, .105), (.40, .04, .86, .062), (.47, .02, .765, .030)], z=.285, tilt=17, gap=.062); B.trim(c, 'brim', h.brim, .027, .019, B.cloth('brim', GREEN, 'felt'), 'tube', along=.012); k = Kit(c, 'hatbell'); bell(k, h.tip[0] + h.tip[1] * .022, .029, GOLD(), INK()); k.done()
    line = {0: 40, 25: 38, 45: 30, 62: 14, 76: 0, 88: 2, 98: -14, 112: -34, 135: -44, 180: -46}; K.hair_shell(c, 'hair', line, m, .045, grooves=15, depth=.40, centre=(0, 80), scallop=5, edge=5.); c.paint(scalp_shade(c, line))
    S = lambda *q: K.spot(c, *np.array([(a, e, l) for a, e, l in q], float).T); L = [S((24, 47, .0), (9, 43, .040), (-10, 38, .058), (-30, 33, .030)), S((28, 47, .0), (37, 40, .040), (47, 32, .048), (57, 25, .022)), S((-32, 46, .0), (-42, 38, .036), (-52, 29, .042), (-60, 23, .020)), S((10, 47, .01), (17, 41, .055), (26, 36, .054), (34, 34, .028))]; R = [.094, .086, .080, .058]
    for sg in (1, -1): L += [S((sg * 62, 34, .02), (sg * 68, 16, .048), (sg * 71, 0, .048), (sg * 65, -13, .022)), S((sg * 98, 16, .0), (sg * 108, -6, .042), (sg * 110, -26, .052), (sg * 98, -40, .036))]; R += [.078, .118]
    L += [S((a, 14, -.01), (a + e * .3, -14, .030), (a + e * .7, -36, .046), (a + e, -50, .052)) for a, e in ((143, -12), (-168, 12), (172, 14), (-143, 12))]; R += [.150, .150, .140, .145]; K.clumps(c, 'locks', L, np.array(R) * H, m, flat=[.50] * 8 + [.38] * 4, root=.75, tip=1.8)
    K.brows(c, K.soft_hair('brow', tuple(v * .72 for v in hc), hc, lines=4, rough=.7, spec=.12), .031, .098, tilt=9., arch=.024, flat=.62); K.lash_line(c, CLASH(), .060); K.freckles(c, B.simple('freckle', (.62, .185, .075), .6), 8, x=(.17, .34), z=(-.262, -.205)); return finish(c, v, tr, t, sh, so)


def odd(g, mat):
    """the character's right leg (or sleeve) gets another material"""
    me = g.obj.data; me.materials.append(mat); v = np.zeros(3 * len(me.vertices), np.float32); me.vertices.foreach_get('co', v); x = v[::3]
    for q in me.polygons:
        if x[list(q.vertices)].mean() < 0: q.material_index = len(me.materials) - 1


def elbow_patch(c, over, mat, edge, x='L', size=.032):
    """a sewn-on patch at the back of the elbow"""
    e, a, w = c.j('lowerarm01.' + x), c.j('upperarm01.' + x), c.j('wrist.' + x); y = K.unit(w - a); n = e - (a + w) / 2; n = n - y * (n @ y); n = K.unit(n) if np.linalg.norm(n) > 1e-4 else np.array([0, 1., 0]); s = np.cross(y, n); q = np.linspace(-1, 1, 15); U, V = np.meshgrid(q, q, indexing='ij'); u = U * np.sqrt(1 - V ** 2 / 2); v = V * np.sqrt(1 - U ** 2 / 2); t = cKDTree(over.P); N = over.normals()
    for k, (sz, m, lift) in enumerate(((1.16, edge, .0022), (1., mat, .0040))):
        P = (e + n * .034 + (u[..., None] * y * 1.15 + v[..., None] * s) * size * sz).reshape(-1, 3)
        for _ in range(4): d, i = t.query(P, k=6); wt = 1 / (d + 1e-4); wt /= wt.sum(1, keepdims=True); c0, n0 = (over.P[i] * wt[..., None]).sum(1), K.unit((N[i] * wt[..., None]).sum(1)); P = P - n0 * ((P - c0) * n0).sum(1)[:, None]
        r = np.maximum(np.abs(U), np.abs(V)).ravel(); P = P + n0 * (lift * np.sqrt(np.clip(1.02 - r ** 8, 0, 1)) - .001 * (r > .98))[:, None]; F = [[i * 15 + j, (i + 1) * 15 + j, (i + 1) * 15 + j + 1, i * 15 + j + 1] for i in range(14) for j in range(14)]; Nn = B.normals(P, F); F = F if (Nn * n0).sum() > 0 else [f[::-1] for f in F]; d, i = t.query(P, k=4); wt = 1 / (d + 1e-4); wt /= wt.sum(1, keepdims=True)
        M = sp.csr_matrix((wt.ravel(), (np.repeat(np.arange(len(P)), 4), i.ravel())), (len(P), len(over.P))); B.make_object(c, f'patch{x}{k}', P, F, M @ over.B[:len(over.P)], mat=m, uv=np.stack([(U * size).ravel(), (V * size).ravel()], 1)[np.concatenate(F)])


def armholes(c, g, mat, w=.008, thick=.006):
    """a rolled edge round the armholes of a waistcoat, which hides how the cloth ends when the arms go up"""
    for x in 'LR':
        l = g.loops.get('shoulder.' + x)
        if l is not None: B.trim(c, 'armhole' + x, l.resample(56, 14), w, thick, mat, 'tube', along=w * .4)


def bow_tie(c, over, col, size=1., kind='velvet', z=None):
    """a bow at the throat, riding on the garment"""
    n = c.j('neck01'); f = Front(over); l = over.loops['neck'].P; z = l[np.argmin(l[:, 1]), 2] - .012 if z is None else z; h = f.at(0, z); s = .030 * size; k = Kit(c, 'bow'); m = B.cloth('bowtie', col, kind); at = h[0] + [0, -.007, 0]
    for sg in (1, -1):
        t = np.linspace(0, 1, 9); P, F = tube([at + [sg * q * s * 1.25, -.004 * math.sin(q * 3.1), 0] for q in t], s * (.24 + .42 * np.sin(np.minimum(1, t * 1.15) * math.pi / 1.7)) * np.where(t > .97, .85, 1), 12, flat=.38, up=(0, -1, 0)); k.add(P, F, m, over=over)
    P, F = ball(at, s * .30, 14, (1., .8, 1.1)); k.add(P, F, m, over=over); return k.done()


def juniper():
    """dark skin, two big puffs with red ties, dungarees over a striped jersey, red boots"""
    c = kid('juniper', dict(height=1.10), dict(cheek=.285, eye_r=.162), 'cocoa', 'brown', scalp=(.026, .013, .009)); H = c.HH; hc = (.026, .014, .010); m = K.soft_hair('hair', hc, (.066, .034, .021), lines=7, rough=.66, spec=.22, sheen=.12); cu = K.soft_hair('curls', (.032, .016, .011), (.085, .046, .030), rough=.8, curly=1., sheen=.4)
    t = B.garment(c, 'jersey', [('wrist', -.012), ('hem', .02), ('neck', .004)], .010, B.cloth('jersey', MUSTARD, 'knit', CREAM, stripes=.021), loosen=8, folds=.0015); den = B.cloth('denim', TEAL, 'corduroy', scale=.8); tr = legs(c, den, 'ankle', -.036, up=.105, offset=.015, folds=.0025); w = c.hz + .102
    bib = patch(c, 'bib', -.092, .092, w - .014, w + .142, den, (t, tr), .006, .004, lambda u, v: 1 - .16 * v, round_=.32); g = (t, tr, bib); fr = Front(*g); patch(c, 'pocket', -.046, .046, w + .028, w + .098, B.cloth('pocket', (.018, .21, .22), 'corduroy', scale=.8), (bib,), .004, .001, round_=.35)
    for sg in (1, -1):
        sz = c.j('upperarm01.L')[2]; yb = c.meta['back']; a = fr.at(sg * .062, w + .128)[0]; ribbon(c, f'strap{sg}', [a, a + [sg * .006, .01, .03], [sg * .070, c.j('neck01')[1] - .01, sz + .05], [sg * .058, yb, sz - .03], [sg * .03, yb, w + .05], [sg * .024, yb, w - .02]], .030, den, (t, tr), thick=.005)
    buttons(c, 'studs', [w + .120] * 2, (bib,), GOLD(), .013, x=[.062, -.062], holes=False); B.trim(c, 'band', B.ring(c, tr, z=w - .008), .014, .006, den, 'band', lift=.002)
    bt = K.boots(c, 'boots', B.leather('boot', (.50, .030, .020), .30), B.leather('sole', CREAM), shaft=.030); rib = B.cloth('rib', MUSTARD, 'rib')
    for l in ('wrist.L', 'wrist.R'): B.trim(c, 'rib_' + l, t.loops[l], .013, .007, rib, 'band', along=.008)
    B.trim(c, 'rib_neck', t.loops['neck'], .018, .010, rib, 'band', along=.006)
    for x in 'LR': B.trim(c, 'turnup' + x, tr.loops['ankle.' + x], .017, .008, B.cloth('turnup', (.05, .34, .34), 'corduroy', scale=.8), 'band', along=.010)
    # hair: drawn back from a centre parting into two ties
    ties = [(84, 43), (-84, 43)]; line = {0: 47, 18: 44, 38: 35, 55: 22, 70: 13, 90: 13, 106: -6, 128: -32, 155: -42, 180: -44}; K.hair_shell(c, 'hair', line, m, .040, grooves=22, depth=.52, centre=ties, part=0, scallop=1., edge=3.); c.paint(scalp_shade(c, line, 5.))
    k = Kit(c, 'ties'); red = B.cloth('tie', RED, 'velvet'); dm = B.fur_mat('curldown', (.030, .015, .010), (.060, .031, .020), 1.); p_ = next(n for n in dm.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); p_.inputs['Sheen Weight'].default_value = 0; p_.inputs['Specular IOR Level'].default_value = .05; dn = dict(mat=dm, count=9000, length=.0105, width=.0017, curl=1.2, lift=.6)
    for x, (az, el) in zip('LR', ties):
        u = K.ball_dir(az, el); q = K.spot(c, az, el, .024); a = np.linspace(0, 6.2832, 28, endpoint=False); M = frame(u); P, F = tube((np.stack([np.cos(a), np.sin(a), 0 * a], 1) * (.084 + .007 * np.sin(5 * a))[:, None] * H) @ M.T + q, .032 * H, 12, True); k.add(P, F, red, 'head'); K.cloud(c, 'puff' + x, q + u * .162 * H + [0, 0, -.010 * H], .205 * H, cu, lumps=30, size=.50, depth=.40, seed=3 + (az > 0), uneven=.22, squash=(1.04, 1.08, .97), down=dn)
    k.done(); K.clumps(c, 'babyhair', [K.spot(c, sg * np.array([4, 10, 16, 19, 17]), np.array([48, 42, 39, 42, 45]), .007) for sg in (1, -1)], .013 * H, m, flat=.45, root=.8, sides=12)
    K.brows(c, m, .021, .085, tilt=8., arch=.020); K.lash_line(c, CLASH(), .070, flicks=2); return finish(c, tr, t, bt)


def bramble():
    """the rocker: dark quiff with shaved sides, stubble, studded leather waistcoat, checked shirt, boots"""
    hc = (.020, .012, .012); c = person('bramble', dict(gender=1, age=.45, cheeks=.2, cheekbones=.5, nose_volume=.5, nose_length=.1, nose_tip_up=.1, nose_hump=.4, chin_width=.5, chin_height=.3, chin_point=.4, mouth_smile=1., brow_ridge=.4, eye_open=.4), dict(height=1.22, arm_len=1.2, head=1.88, head_taper=.02, shoulder_w=1.02, eyes=1.5), 'olive', 'hazel', hc, sculpt=dict(ear=(.028, .03, .010), apple=.02)); H = hsz(c); m = hair_colour('hair', hc, (.09, .012, .020), .25)
    t = B.garment(c, 'shirt', [('elbow', .035), ('hem', .03), ('vneck', (.055, .028))], .010, plaid('check', CRIMSON, BLACK, GOLDY, .044), loosen=9, folds=.0035); v = B.garment(c, 'vest', [('shoulder', -.014), ('hem', .0), ('vneck', (.13, .050))], .012, B.leather('vest', (.020, .016, .018), .40), loosen=8, over=t); tr = legs(c, B.cloth('jeans', (.030, .036, .055), 'cotton', rough=.9), 'ankle', -.04, offset=.007, folds=.003, up=.05)
    for x in 'LR': B.trim(c, 'roll' + x, t.loops['elbow.' + x], .016, .008, plaid('check2', CRIMSON, BLACK, GOLDY, .044), 'band', along=.010)
    bt = B.shoes(c, 'boots', B.leather('boot', (.022, .017, .015)), B.leather('sole', (.05, .03, .02)), toe=1.2, shaft=.075); f = Front(v); k = Kit(c, 'studs')
    for sg in (1, -1):
        for i in range(6): z = c.hz + .035 + i * .019; h = f.at(sg * (.012 + .004 * i), z); P, F = lathe([(.0045, 0), (.0040, .002), (.0005, .0048)], 10, frame(h[1]), h[0]); k.add(P, F, SILVER(), over=v)
        for i in range(5): h = f.at(sg * (.052 + .006 * i), c.j('upperarm01.L')[2] - .012 - .006 * i); P, F = lathe([(.0052, 0), (.0046, .002), (.0005, .0056)], 10, frame(h[1]), h[0]); k.add(P, F, SILVER(), over=v)
    k.done(); 
    side = {**LINE, 0: .070, 25: .068, 45: .062, 62: .034}; f0 = hairline(c, c.sk, side); top = lambda P: P[:, 2] - c.sk.eye[2] - (.082 + .06 * np.clip((P[:, 1] - c.sk.ctr[1]) / (.1 * H), 0, 1)) * H + np.maximum(0, .045 - np.abs(P[:, 0]) / H) * .5 * H
    sm = B.fur_mat('shaved', tuple(v * .8 for v in hc), tuple(v * 1.6 for v in hc)); stubble(c, sm, lambda P: np.minimum(f0(P), .004 - top(P)), .010, flow=(0, .8, -.5), name='sides')
    crop(c, m, side, 300, length=lambda X: .085 + .055 * smoothstep(.02, -.09, (X[:, 1] - c.sk.ctr[1]) / H), radius=.0095, flow=lambda P, X, s: np.concatenate([X[:, :1] / H * 2 + .25, 1.1 + 0 * X[:, :1], (1.2 - 2.0 * s) * smoothstep(.04, -.08, (X[:, 1:2] - c.sk.ctr[1]) / H)], 1), gravity=.1, lift=.9, also=top, layer=.012, stiff=.5)
    stubble(c, sm, beard_field(c, .012), .009, name='beard', shade=.6); stubble(c, sm, moust_field(c), .008, name='moustache', flow=(0, -.2, -1), shade=.5); face_lines(c, m, .3, dict(thick=.0046, height=1.45)); k = Kit(c, 'ring'); e = ear_point(c, 'L', .62); P, F = tube(e + np.stack([np.cos(a := np.linspace(0, 6.283, 18, endpoint=False)) * .006 * H, 0 * a, np.sin(a) * .006 * H], 1), .0012 * H, 6, True); k.add(P, F, GOLD(), 'head'); k.done(); placket(c, v, INK(), c.hz + .004, c.hz + .135); return finish(c, v, tr, t, bt)


def ear_point(c, x, t):
    """a point on the outer rim of an ear, t 0 the lobe .. 1 the tip"""
    b = B.base(); sg = 1 if x == 'L' else -1; q = c.P[:b.nbody][(np.abs(b.V[:b.nbody, 0]) > .078) & (c.P[:b.nbody, 0] * sg > 0)]; z = q[:, 2].min() + t * np.ptp(q[:, 2]); k = np.abs(q[:, 2] - z) < .008 * hsz(c); q = q[k]; return q[np.argmax(q[:, 0] * sg)]


def beard_field(c, top=.0, chin=0., lip=.026, side=.050, sideburn=.03, low=-.10):
    """where a beard grows: jaw, chin and cheeks, not the lips. top raises it on the cheeks (head sizes)"""
    H = hsz(c); m = c.j('oris05', True); e = c.j('eye.L'); hd = c.j('head')
    def f(P):
        x = np.abs(P[:, 0]) / H; z = (P[:, 2] - m[2]) / H; y = (P[:, 1] - m[1]) / H; cheek = -.006 + top + np.maximum(0, x - .03) * 1.25; return H * np.minimum.reduce([cheek - z, np.hypot(x * .72, z * 1.25 + .006) - lip * .82, side - y + .02, z - low])
    return f


def crop_beard(c, mat, length=.06, count=420, short=False, top=0., name='beard', flow=None, radius=None, hang=None, avoid=(), seed=3, moustache=.0, curl=0., **kw):
    """a beard (lengths in head sizes); hang: share the tips take from the chest"""
    H = hsz(c); m = c.j('oris05', True); X, N, BB, _ = roots(c, c.sk, beard_field(c, top, **{k: kw.pop(k) for k in ('lip', 'side', 'low') if k in kw}), count, seed); fl = flow or (lambda P, X, s: np.stack([P[:, 0] / H * (3. if short else 1.5), np.full(len(P), -.35), np.full(len(P), -1.)], 1)); L = length(X) if callable(length) else length
    ch = c.j('spine01') * [0, 1, 1]; ch[1] = c.P[:13380][(np.abs(c.P[:13380, 0]) < .03) & (np.abs(c.P[:13380, 2] - ch[2]) < .02)][:, 1].min(); r = radius or (.0032 if short else .0100)
    strands(c, name, X, N, BB, fl, np.asarray(L) * H, r * H, mat, n=4 if short else 11, lift=.35, gravity=.3 if short else .5, sides=4 if short else 6, rank=np.clip((X[:, 2] - X[:, 2].min()) / max(1e-6, np.ptp(X[:, 2])), 0, 1), layer=0 if short else .010 * H, hang=[(ch, hang, 1.3)] if hang else (), avoid=avoid, seed=seed, curl=curl * H, **kw)
    if moustache: moust(c, mat, moustache or .020, short=short)


def stubble(c, mat, fld, length=.007, density=260000, flow=(0, -.2, -1), name='stubble', shade=.75, wide=.0011):
    """very short hair (shaved sides, trimmed beards): the skin is tinted and fine blades grow on it; length in head sizes"""
    H = hsz(c); paint_scalp(c, fld, level=shade); b = B.base(); ear = smoothstep(.0745, .076, np.abs(b.V[:, 0])); s = B.base_shell(c, 'body'); hw = np.asarray(s.B @ (c.bone_w('head') - ear * 2)).ravel(); s.clip(hw - .5); s.clip(fld(s.P)); return B.fur(c, name, s, density / hsz(c) ** 1.5, length * H, wide * H, flow=flow, lift=.35, curl=.25, mat=mat, mask=lambda P: smoothstep(-.001, .010 * H, fld(P)), clump=.1, soft=.8)


def moust_field(c):
    H = hsz(c); m = c.j('oris05', True); return lambda P: H * np.minimum.reduce([.034 - np.abs(P[:, 0]) / H, (P[:, 2] - m[2]) / H - .0085 + .10 * np.maximum(0, np.abs(P[:, 0]) / H - .012), .0195 - (P[:, 2] - m[2]) / H - .3 * np.maximum(0, np.abs(P[:, 0]) / H - .014), (.03 - (P[:, 1] - m[1]) / H)])


def moust(c, mat, length=.05, count=None, droop=.55, radius=None, short=False, flare=.35, seed=5, upturn=0.):
    """a moustache from under the nose outwards, clear of the mouth"""
    H = hsz(c); m = c.j('oris05', True); n = count or (90 if short else 60); f = lambda P: H * np.minimum.reduce([.030 - np.abs(P[:, 0]) / H, (P[:, 2] - m[2]) / H - .0085, .0215 + .10 * np.maximum(0, .02 - np.abs(P[:, 0]) / H) * 0 - (P[:, 2] - m[2]) / H, (.03 - (P[:, 1] - m[1]) / H)]); X, N, BB, _ = roots(c, c.sk, f, n, seed); sg = np.sign(X[:, :1] + 1e-9)
    strands(c, 'moustache', X, N, BB, lambda P, X, s: np.concatenate([sg * 1., np.full((len(P), 1), -.30 * (1 - s)), np.full((len(P), 1), (flare - droop * 1.6 * s + upturn * s * s * 3))], 1), length * H * (1 if short else .65 + .6 * np.abs(X[:, 0]) / (.03 * H)), (radius or (.0030 if short else .0075)) * H, mat, n=4 if short else 9, lift=.55, gravity=0, layer=.004 * H, rank=np.clip((X[:, 2] - m[2]) / (.02 * H), 0, 1), clear=.004 * H, sides=4 if short else 6, jitter=.05, seed=seed)


def birch():
    """the oldest elf: tall and thin, white beard to the belt, tall pointed hat, spectacles, long coat"""
    hc = (.72, .70, .66); c = person('birch', dict(gender=1, age=.95, weight=-.5, cheeks=.3, cheekbones=.6, nose_volume=.9, nose_length=.5, nose_tip_up=-.2, nose_tip_width=.8, eye_open=.5, ear_size=1., ear_lobe=.6, head_oval=.4), dict(height=1.25, head=1.78, head_taper=.05, torso_w=.92, leg_len=.98, eyes=1.45, neck_len=1.1), 'fair', 'grey', hc, sculpt=dict(ear=(.04, .02, -.004), apple=.07)); H = hsz(c); m = hair_colour('hair', hc, (.90, .88, .85), .2, .6)
    coat = B.cloth('coat', PINE, 'wool'); t = B.garment(c, 'coat', [('wrist', -.02), ('hem', .02), ('neck', .012)], .013, coat, loosen=10, folds=.003); tr = legs(c, B.cloth('trousers', GREY, 'corduroy'), offset=.007); sk = skirt(c, 'coattails', c.waist, c.hz - .20, .26, .016, waves=.006, mat=coat, over=t); st = B.shoes(c, 'shoes', B.leather('shoe', (.14, .05, .02)), LEATHER((.05, .025, .012), 'sole2'), toe=1.4, curl=.8); gd = B.cloth('trim', GOLDY, 'velvet')
    B.trim(c, 'hemtrim', sk.loops['hem'], .010, .004, gd, 'band', along=.012)
    for l in ('wrist.L', 'wrist.R'): B.trim(c, 'cuff_' + l, t.loops[l], .020, .007, B.cloth('cuff', RED, 'velvet'), 'band', along=.016)
    B.trim(c, 'belt', B.ring(c, sk, z=c.waist - .02), .013, .006, LEATHER(), 'band', lift=.002); buckle(c, 'buckle', 0, c.waist - .02, .036, .034, .003, (sk,), GOLD())
    h = hat(c, c.sk, B.cloth('hat', RED, 'felt', scale=1.4), tilt=12, z=.066, length=.36, bend=(-.10, .22, .12), wrinkle=.10, crown=.1); B.trim(c, 'brim', h.brim, .013 * H, .010 * H, WHITEFUR(), 'tube'); fur_trim(c, 'brimfur', h.brim, .012 * H, .010 * H, length=.011); u = under_hat(c.sk, h, .002)
    crop(c, m, length=.075, count=300, flow=lambda P, X, s: away(c, (0, 0, .11))(P, X, s) + [0, .4, -.5], also=u, curl=.002 * H); crop_beard(c, m, lambda X: .11 + .16 * np.exp(-(X[:, 0] / (.040 * H)) ** 2), 460, hang=.62, avoid=(t, sk), curl=.0030, moustache=.055, radius=.0125, flow=lambda P, X, s: np.stack([P[:, 0] / H * (1.6 - 2.4 * s), np.full(len(P), -.14 + .34 * s), np.full(len(P), -1.)], 1)); glasses(c, 'glasses', GOLD(), 'round', .86, .50, wire=.0018); face_lines(c, m, .3, dict(thick=.0052, length=.020)); return finish(c, t, tr, st)



def tinsel():
    """silver bob with a parting, star headband, ice-blue velvet and silver"""
    hc = (.55, .56, .62); c = person('tinsel', dict(gender=0., age=.6, cheekbones=.5, cheeks=.4, nose_volume=-.1, nose_tip_up=.3, chin_point=.3, eye_outer_up=.5, lip_lower=.2), dict(height=1.14, arm_len=1.2, head=1.95, eyes=1.6), 'porcelain', 'violet', hc, sculpt=dict(ear=(.030, .03, .016)), lip=.8); H = hsz(c); m = hair_colour('hair', hc, (.80, .82, .90), .25, .4)
    t, sk = dress(c, B.cloth('velvet', ICE, 'velvet'), hem=.15, flare=.34, waves=.010, push=puffed(c, 'arm', .010, .12, .14, 0)); ti = tights(c, B.cloth('tights', (.70, .72, .78), 'knit', scale=.6)); sil = _once('lame', lambda: B.cloth('lame', (.62, .64, .70), 'velvet')); ribs(c, t, sil, .010, .004); B.trim(c, 'hemband', sk.loops['hem'], .010, .004, sil, 'band', along=.014); fur_trim(c, 'hemfur', sk.loops['hem'], .010, .010, length=.010); B.trim(c, 'sash', B.ring(c, sk, z=c.waist - .014), .012, .005, sil, 'band', lift=.001); bt = B.shoes(c, 'shoes', B.cloth('shoe', (.20, .36, .50), 'velvet'), LEATHER(), toe=1.35, curl=.6)
    cut = lambda X: (X[:, 2] - (c.sk.eye[2] - .080 * H)) / H + .040 * smoothstep(.0, -.05, (X[:, 1] - c.sk.ctr[1]) / H); crop(c, m, {**LINE, 0: .088, 25: .082}, 440, length=cut, radius=.0105, flow=curtain(c, .030, .078, inward=1.1), gravity=.25, lift=.18, layer=.016, jitter=.03, vary=.05, avoid=(t,), taper=5., n=13, relax=2, stiff=.35)
    k = Kit(c, 'band'); a = np.linspace(-1.45, 1.45, 40); u = np.stack([np.sin(a), 0 * a - .30, np.cos(a)], 1); u /= np.linalg.norm(u, axis=1)[:, None]; P, F = tube(c.sk.ctr + u * (c.sk.radius(u) + (.019 + .010 * np.abs(np.sin(a))) * H)[:, None], .0040 * H, 8, flat=1.6, up=(0, 1, .2)); k.add(P, F, SILVER(), 'head'); i = 29; star(k, c.sk.ctr + u[i] * (c.sk.radius(u[i:i + 1])[0] + .034 * H), u[i] + [0, -.8, 0], .022 * H, SILVER()); k.done(); face_lines(c, hair_colour('brow', (.30, .29, .32)), 1.1, dict(thick=.0024)); return finish(c, t, bt, ti)


def star(k, at, n, r, mat, bone='head', **kw):
    a = np.arange(10) * math.pi / 5 + math.pi / 2; q = np.where(np.arange(10) % 2 == 0, r, r * .45); M = frame(n); P = np.concatenate([np.stack([q * np.cos(a), q * np.sin(a), 0 * a], 1), [[0, 0, r * .30], [0, 0, -r * .15]]]) @ M.T + at; k.add(P, [[i, (i + 1) % 10, 10] for i in range(10)] + [[(i + 1) % 10, i, 11] for i in range(10)], mat, bone, **kw)


def clove():
    """black bob with a straight fringe, red beret, round spectacles, plum cardigan, mustard skirt"""
    hc = (.010, .008, .010); c = person('clove', dict(gender=0., age=.5, ethnic={'asian': 1}, cheeks=.9, nose_volume=.1, nose_width=.2, nose_tip_up=.3, head_round=.6, mouth_width=.5, eye_open=.9), dict(height=1.09, arm_len=1.2, head=2.02, eyes=1.66, belly=.15), 'peach', 'dark', hc, sculpt=dict(ear=(.026, .02, .006)), lip=.75); H = hsz(c); m = hair_colour('hair', hc, (.030, .028, .045), .3, .42)
    t, sk = dress(c, B.cloth('dress', MUSTARD, 'corduroy'), hem=.17, flare=.30, waves=.006); cd = B.garment(c, 'cardigan', [('wrist', -.016), ('hem', .035), ('vneck', (.085, .036))], .011, B.cloth('cardi', PLUM, 'knit'), loosen=8, over=t, folds=.002); pr = B.cloth('cardirib', (.22, .030, .18), 'rib'); ribs(c, cd, pr, .013, .005, ('wrist.L', 'wrist.R', 'hem')); placket(c, cd, pr, c.hz + .035, c.hz + .165, .016); buttons(c, 'buttons', np.linspace(c.hz + .050, c.hz + .145, 4), (cd,), B.simple('btn', (.75, .55, .22), .3, coat=.6), .0065); ribs(c, t, B.cloth('coll', CREAM, 'cotton'), .013, .005, ('neck',))
    ti = tights(c, B.cloth('tights', RUST, 'rib', scale=.7)); bt = B.shoes(c, 'boots', B.leather('boot', (.12, .022, .012)), B.leather('sole', (.05, .03, .02)), toe=1.15, shaft=.06)
    h = beret(c, B.cloth('beret', RED, 'wool')); u = lambda P: h.brimz(P); ang = lambda X: np.abs(np.degrees(np.arctan2(X[:, 0], -(X[:, 1] - c.sk.ctr[1])))); cut = lambda X: np.where(ang(X) < 50, np.maximum(.020, (X[:, 2] - c.sk.eye[2]) / H - .038), np.maximum(.03, (X[:, 2] - c.sk.eye[2]) / H + .070))
    crop(c, m, {**LINE, 0: .070, 25: .068, 45: .060}, 520, length=cut, radius=.0095, flow=lambda P, X, s: away(c, (0, .02, .11))(P, X, s) * (1 - .6 * s) + np.concatenate([-X[:, :1] / H * 2.2 * s, 0 * X[:, :1], -.9 + 0 * X[:, :1]], 1), gravity=.8, lift=.12, layer=.014, jitter=.02, vary=.03, avoid=(t,), taper=6., also=u, relax=1)
    glasses(c, 'glasses', B.simple('red', (.50, .02, .02), .25, coat=1.), 'round', 1.12, .10, wire=.0032); face_lines(c, m, .9, dict(thick=.0028, height=1.50)); return finish(c, cd, t, bt, ti)


def beret(c, mat, tilt=16, z=.092, lean=.016):
    sk = c.sk; H = sk.H; n, r = 56, 16; br = sk.outline(n, tilt, sk.eye[2] + z * H, .016 * H); c0 = br.mean(0); up = np.array([0, math.sin(math.radians(tilt)), math.cos(math.radians(tilt))]); d = br - c0; P = []; topz = sk.top - c0[2] + .02 * H
    for i in range(r): t = i / (r - 1); w = (1 + .34 * math.sin(min(1, t * 2.2) * math.pi / 2)) * math.sqrt(max(0, 1 - max(0, (t - .30) / .70) ** 2.6)) if i else 1.; P.append(c0 + d * w + up * topz * (.10 + .92 * t ** .8) * (1 if i else 0) + np.array([lean, .006, -.25 * lean]) * H * 2 * t * (1 - 0 * t) * (i > 0))
    P = np.concatenate(P + [P[-1].mean(0)[None]]); k = n * (r - 1); F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(r - 1) for j in range(n)]; P[n:] = sk.out(P[n:], .016 * H); s = _head_shell(c, P, F).compact() if False else _head_shell(c, P[:-1], F); s.smooth(4, .5, pin_edges=True)
    if np.einsum('ij,ij->', s.normals(), s.P - s.P.mean(0)) < 0: s.F = [f[::-1] for f in s.F]
    uv = np.concatenate([s.P[f][:, :2] for f in s.F]); s.obj = B.make_object(c, 'beret', s.P, s.F, W=s.W, mat=mat, uv=uv); l = B.Loop(br, s.normals()[:n], s.B[:n], s.W[:n]); B.trim(c, 'beretband', l, .006 * H, .005 * H, mat, 'band'); q = Kit(c, 'stalk'); top = s.P[-n:].mean(0); q.add(*tube([top - up * .004, top + up * .010 * H, top + up * .018 * H + [.004 * H, 0, 0]], [.004 * H, .003 * H, .0022 * H], 8), mat, 'head'); q.done(); s.brimz = lambda X: -((X - c0) @ up) - .002; return s


def marzipan():
    """a round baker with black curls and a grand moustache; checked plus-fours, wine waistcoat with a watch chain"""
    hc = (.016, .010, .008); c = person('marzipan', dict(gender=1, age=.6, weight=.6, cheeks=1., head_fat=.8, nose_volume=1., nose_width=.6, nose_tip_width=.7, double_chin=.4, mouth_smile=1.4, ethnic={'caucasian': .6, 'african': .4}), dict(height=1.14, arm_len=1.2, head=2., head_taper=-.10, belly=.85, torso_w=1.18, torso_d=1.12, arm_thick=1.25, leg_thick=1.12, neck_thick=1.2, eyes=1.5), 'tan', 'brown', hc, sculpt=dict(ear=(.028, .02, 0))); H = hsz(c); m = hair_colour('hair', hc, (.06, .035, .025), .3)
    tr = legs(c, plaid('checks', (.20, .13, .07), (.42, .29, .16), (.35, .03, .02), .050), 'knee', .01, up=.05, offset=.009, push=puffed(c, 'leg', .020, .50, .22), folds=.003); t = B.garment(c, 'rollneck', [('wrist', -.012), ('hem', .035), ('neck', .016)], .010, B.cloth('knit', CREAM, 'knit', scale=1.2), loosen=8, folds=.002); v = B.garment(c, 'waistcoat', [('shoulder', -.012), ('hem', .0), ('vneck', (.09, .045))], .013, B.cloth('waist', WINE, 'velvet'), loosen=9, over=[t, tr]); rib = B.cloth('rib', CREAM, 'rib', scale=1.2); ribs(c, t, rib, .015, .007, ('wrist.L', 'wrist.R')); ribs(c, t, rib, .017, .010, ('neck',))
    placket(c, v, B.cloth('edge', (.08, .005, .012), 'velvet'), c.hz + .01, c.hz + .165); buttons(c, 'buttons', np.linspace(c.hz + .035, c.hz + .15, 5), (v,), GOLD(), .0075, x=.010); chain(c, v, [(.012, c.hz + .092), (.035, c.hz + .070), (.070, c.hz + .088)], GOLD()); so = B.garment(c, 'socks', [('waist', -.12), ('ankle', .02)], .004, B.cloth('socks', CRIMSON, 'rib'), loosen=2); bt = B.shoes(c, 'shoes', B.leather('shoe', (.09, .035, .012)), LEATHER((.04, .02, .01), 'sole2'), toe=1.2)
    for x in 'LR': B.trim(c, 'knee' + x, tr.loops['knee.' + x], .010, .005, B.cloth('kneeband', (.16, .09, .05), 'cotton'), 'band', along=.006)
    crop(c, m, count=520, length=.046, radius=.0088, flow=lambda P, X, s: away(c, (0, -.01, .10), .3)(P, X, s), lift=1., gravity=.05, curl=.0105 * H, turns=1.5, layer=.008, jitter=.2, taper=5., n=12); moust(c, m, .046, 70, droop=.40, upturn=.62, radius=.0085); face_lines(c, m, .4, dict(thick=.0050, length=.016)); return finish(c, v, tr, t, bt, so)


def chain(c, over, pts, mat, r=.0016, sag=0):
    fr = Front(over); Q = spline([fr.at(x, z)[0] + [0, -.004, 0] for x, z in pts], 40); k = Kit(c, 'chain')
    for i in range(0, 39): a, b_ = Q[i], Q[i + 1]; d = b_ - a; P, F = tube(a + np.stack([np.cos(w := np.linspace(0, 6.283, 10, endpoint=False)) * .62, np.sin(w) * .36, 0 * w], 1) @ frame([0, -1, 0] if i % 2 else [0, -.3, 1], d).T * np.linalg.norm(d) * 1.1 + d * .5, r * .62, 5, True); k.add(P, F, mat, over=over)
    k.done()


def fern():
    """the pianist: a thick auburn plait, bottle-green velvet with a golden pointed collar, holly in her hair"""
    hc = (.20, .038, .012); c = person('fern', dict(gender=0., age=.42, cheeks=.6, nose_volume=.1, nose_tip_up=.7, lip_lower=.4, lip_upper=.2, chin_point=.2, eye_outer_up=.3), dict(height=1.17, arm_len=1.18, head=1.95, eyes=1.68, shoulder_w=.90), 'fair', 'hazel', hc, spots=.6, sculpt=dict(ear=(.036, .03, .010)), lip=.85); H = hsz(c); m = hair_colour('hair', hc, (.42, .11, .030), .25)
    t, sk = dress(c, B.cloth('velvet', PINE, 'velvet'), hem=.24, flare=.32, waves=.012, push=puffed(c, 'arm', .014, .10, .16, 0)); gd = B.cloth('gold', GOLDY, 'velvet'); points_collar(c, 'collar', t.loops['neck'], gd, (t,), .060, 8, bells=.0055); ribs(c, t, gd, .009, .005, ('neck',)); ribs(c, t, gd, .013, .004, ('wrist.L', 'wrist.R')); B.trim(c, 'hemband', sk.loops['hem'], .009, .004, gd, 'band', along=.016); B.trim(c, 'sash', B.ring(c, sk, z=c.waist - .012), .011, .005, gd, 'band', lift=.001); ti = tights(c, B.cloth('tights', CREAM, 'knit', scale=.6)); bt = B.shoes(c, 'shoes', B.leather('shoe', (.10, .03, .012)), LEATHER((.04, .02, .01), 'sole2'), toe=1.35, curl=.7)
    q = np.array([-.045, .100, -.035]); crop(c, m, {**LINE, 0: .086, 25: .080}, 380, length=lambda X: np.linalg.norm(X - c.sk.ctr - q * H, axis=1) / H * 1.18, radius=.0088, flow=lambda P, X, s: toward(c, q)(P, X, s) + away(c, (.035, -.06, .10))(P, X, s) * (1 - s) ** 3 * .9, gravity=.2, lift=.18, layer=.010, jitter=.03, vary=.04, relax=2)
    s0 = c.sk.ctr + q * H; sh = c.j('upperarm01.R'); back = c.meta['back']; ch = c.j('spine01'); braid(c, 'plait', [s0 + [0, -.01 * H, .015 * H], s0 + [-.004, .012, -.03 * H], [s0[0] * .9, back + .020, sh[2] + .015], [s0[0] * .7, back + .022, sh[2] - .06], [s0[0] * .6, back + .020, c.waist + .06]], .020 * H, m, B.cloth('ribbon', RED, 'velvet'), hang=[([0, back, ch[2]], .95, 1.1)], root=s0)
    k = Kit(c, 'holly'); u = np.array([.72, -.42, .62]); u /= np.linalg.norm(u); holly(k, c.sk.ctr + u * (c.sk.radius(u[None])[0] + .012 * H), u, .032 * H); k.done(); face_lines(c, m, 1.15, dict(thick=.0028)); return finish(c, t, bt, ti)


ISLE = ['cccccccc', 'aaaaaaaa', 'abababab', 'aaaaaaaa', 'bbbbbbbb', 'bbbcbbbb', 'bcbcbcbb', 'bbcccbbb', 'ccccccbb', 'bbcccbbb', 'bcbcbcbb', 'bbbcbbbb', 'bbbbbbbb', 'aaaaaaaa', 'babababa', 'aaaaaaaa', 'cccccccc', 'dddddddd', 'dcddcddd', 'cddcddcd', 'dddddddd', 'cccccccc', 'aaaaaaaa', 'aaabaaaa', 'aabbbaaa', 'abbbbbaa', 'aabbbaaa', 'aaabaaaa', 'aaaaaaaa']


def nutmeg():
    """small and round, brown skin and freckles, a pattern-knit jumper and a bobble hat"""
    hc = (.030, .014, .008); c = person('nutmeg', dict(gender=.1, age=.2, weight=.3, ethnic={'african': .7, 'asian': .3}, cheeks=1.2, nose_volume=.3, nose_width=.2, nose_tip_up=.8, head_round=.8, head_fat=.4, mouth_width=.5), dict(height=1.05, head=2.15, head_taper=.0, belly=.45, eyes=1.72, torso_w=1.08, leg_thick=1.1), 'brown', 'amber', hc, spots=.7, sculpt=dict(ear=(.030, .015, -.006), apple=.10)); H = hsz(c); m = hair_colour('hair', hc, (.09, .045, .025), .3)
    cl = dict(a=ORANGE, b=CREAM, c=(.36, .02, .02), d=TEAL); tr = legs(c, B.cloth('shorts', (.09, .040, .018), 'wool'), 'knee', -.05, up=.05, offset=.010, push=puffed(c, 'leg', .010, .30, .2)); t = B.garment(c, 'jumper', [('wrist', -.012), ('hem', .008), ('neck', .008)], .014, pattern_knit('isle', ISLE, cl, c.j('neck01')[2] - .165, 1.05), loosen=8, folds=.002, over=tr); rib = B.cloth('rib', ORANGE, 'rib'); ribs(c, t, rib, .015, .006); ribs(c, t, rib, .016, .006, ('hem',)); so = B.garment(c, 'socks', [('waist', -.09), ('ankle', .02)], .004, B.cloth('socks', TEAL, 'knit', CREAM, stripes=.026), loosen=2); bt = B.shoes(c, 'boots', B.leather('boot', (.30, .12, .035)), B.leather('sole', (.06, .03, .02)), toe=1.12, shaft=.035); fur_boots(c, bt)
    h = hat(c, c.sk, pattern_knit('hatisle', ISLE[4:17], cl, .010, 1.3), tilt=15, z=.062, length=.02, bend=(0, .1, 0), crown=1., gap=.022); B.trim(c, 'brim', h.brim, .017 * H, .010 * H, B.cloth('brim', (.36, .02, .02), 'rib', scale=1.4), 'band', along=.009 * H); pompom(c, h.tip[0] + [0, 0, .022 * H], .034 * H, B.fur_mat('pom', (.60, .52, .38), CREAM)); crop(c, m, count=460, length=.040, radius=.0055, flow=lambda P, X, s: away(c, (0, 0, .10))(P, X, s) + [0, 0, -.3], lift=.9, gravity=.1, curl=.007 * H, turns=1.6, layer=.006, jitter=.3, also=under_hat(c.sk, h, .002)); face_lines(c, m, 1.1, dict(thick=.0032)); return finish(c, t, tr, bt, so)


def fur_boots(c, bt):
    for x in 'LR': fur_trim(c, 'bootfur' + x, bt.loops['ankle.' + x], .011, .009, length=.010, along=-.004)


def holly_elf():
    """tall and strong, two copper-blonde plaits, green tunic with a red pointed collar and bells, striped stockings"""
    hc = (.52, .22, .045); c = person('holly', dict(gender=.2, age=.42, weight=.1, cheeks=.6, chin_width=.4, nose_volume=.5, nose_tip_up=.6, nose_width=.2, mouth_width=.7, cheekbones=.3), dict(height=1.24, head=1.88, arm_thick=1.22, shoulder_w=1.06, torso_w=1.08, leg_thick=1.08, eyes=1.58), 'peach', 'blue', hc, spots=.7, sculpt=dict(ear=(.034, .025, .012))); H = hsz(c); m = hair_colour('hair', hc, (.72, .40, .12), .25)
    gr = B.cloth('tunic', GREEN, 'felt'); rd = B.cloth('red', RED, 'felt'); t, sk = dress(c, gr, hem=.10, flare=.34, waves=.008); points_collar(c, 'collar', t.loops['neck'], rd, (t,), .075, 7, bells=.0065); ribs(c, t, rd, .010, .006, ('neck',)); ribs(c, t, rd, .018, .006, ('wrist.L', 'wrist.R')); B.trim(c, 'hemband', sk.loops['hem'], .012, .004, rd, 'band', along=.010); B.trim(c, 'belt', B.ring(c, sk, z=c.waist - .016), .015, .006, LEATHER((.03, .016, .012), 'belt'), 'band', lift=.002); buckle(c, 'buckle', 0, c.waist - .016, .042, .040, .0034, (sk,), GOLD()); ti = tights(c, B.cloth('tights', RED, 'knit', CREAM, stripes=.020)); bt = B.shoes(c, 'shoes', rd, LEATHER(), toe=1.45, curl=1.); k = Kit(c, 'toebells'); [bell(k, bt.tips[x] + [0, 0, .012], .012, GOLD(), INK(), None) for x in 'LR']; k.done()
    h = hat(c, c.sk, gr, tilt=15, z=.064, length=.20, bend=(-.40, .15, .30), wrinkle=.05); B.trim(c, 'brim', h.brim, .016 * H, .008 * H, rd, 'band', along=.008 * H); k = Kit(c, 'hatbits'); bell(k, h.tip[0] + h.tip[1] * .012, .014, GOLD(), INK()); q = h.brim.P[np.argmin(np.abs(np.degrees(np.arctan2(h.brim.P[:, 0], -(h.brim.P[:, 1] - c.sk.ctr[1]))) - 38))]; n = (q - c.sk.ctr) * [1, 1, .2]; holly(k, q + n / np.linalg.norm(n) * .012 * H + [0, 0, .010 * H], n, .034 * H); k.done()
    qs = {1: np.array([.082, .055, -.045]), -1: np.array([-.082, .055, -.045])}; crop(c, m, LINE, 360, length=lambda X: np.minimum(np.linalg.norm(X - c.sk.ctr - qs[1] * H, axis=1), np.linalg.norm(X - c.sk.ctr - qs[-1] * H, axis=1)) / H * 1.12, radius=.0080, flow=lambda P, X, s: np.where(X[:, :1] > 0, toward(c, qs[1])(P, X, s), toward(c, qs[-1])(P, X, s)), gravity=.1, lift=.3, layer=.006, jitter=.03, vary=.04, also=under_hat(c.sk, h, .002)); two_braids(c, qs, m, B.cloth('ribbon', RED, 'velvet'), .0195 * H, t); face_lines(c, m, 1., dict(thick=.0036)); return finish(c, t, bt, ti)


def two_braids(c, qs, m, band, r, over, front=True, low=.03):
    """plaits from behind the ears, over the shoulders and down the chest (front) or the back"""
    ch = c.j('spine01'); sz = c.j('upperarm01.L')[2]; fr = Front(over)
    for sg in (1, -1):
        s0 = c.sk.ctr + qs[sg] * hsz(c); x = sg * .072 * c.scale / .8
        if front: a = fr.at(x, sz - .035)[0]; b_ = fr.at(x * .95, sz - .10)[0]; e = fr.at(x * .85, c.waist + low)[0]; pts = [s0 + [-sg * .012, -.004, .012], s0 + [sg * .004, .004, -.022], [x * 1.05, a[1] * .35 + s0[1] * .65 * 0 - .0, sz + .040], a + [0, -r * 1.1, .005], b_ + [0, -r * 1.1, 0], e + [0, -r * 1., 0]]
        else: y = c.meta['back'] + r; pts = [s0 + [-sg * .012, -.004, .012], s0 + [sg * .002, .010, -.03], [x * .8, y, sz + .02], [x * .8, y, sz - .06], [x * .75, y, c.waist + low]]
        braid(c, f'plait{sg}', pts, r, m, band, hang=[([x * .8, pts[-1][1], ch[2]], .96, .75)], root=s0)


def thistle():
    """the smallest: spiky violet hair, big eyes, plum tunic with a moss-green pointed hem"""
    hc = (.16, .030, .26); c = person('thistle', dict(gender=.1, age=.12, cheeks=.8, nose_volume=.0, nose_tip_up=1., nose_length=-.7, chin_point=.4, head_triangle=.5, mouth_width=.6, eye_outer_up=.5), dict(height=1.05, head=2.12, head_taper=.26, eyes=1.80, neck_len=1., shoulder_w=.86), 'porcelain', 'teal', hc, sculpt=dict(ear=(.050, .025, .018))); H = hsz(c); m = hair_colour('hair', hc, (.50, .20, .62), .25)
    t, sk = dress(c, B.cloth('tunic', PLUM, 'wool'), hem=.09, flare=.40, waves=.010); mo = B.cloth('moss', MOSS, 'felt'); points_collar(c, 'collar', t.loops['neck'], mo, (t,), .070, 9); ribs(c, t, mo, .009, .005, ('neck',)); ribs(c, t, mo, .010, .005, ('wrist.L', 'wrist.R')); points_hem(c, sk, mo, 14, .055); ti = tights(c, B.cloth('tights', LILAC, 'knit', PLUM, stripes=.030)); bt = B.shoes(c, 'shoes', mo, LEATHER(), toe=1.5, curl=1.); B.trim(c, 'cord', B.ring(c, sk, z=c.waist - .010), .005, .005, B.cloth('cord', GOLDY, 'rib', scale=.6), 'tube', lift=.001)
    crop(c, m, {**LINE, 0: .080, 25: .074}, 250, length=lambda X: .055 + .045 * smoothstep(.02, .10, (X[:, 2] - c.sk.eye[2]) / H), radius=.0125, flow=lambda P, X, s: away(c, (0, .03, .0), 0)(P, X, s) * .3 + (X - c.sk.ctr) / (.1 * H) * [1.1, .6, .9] + np.where(X[:, 1:2] < c.sk.ctr[1] - .06 * H, [[.35, -.3, -.75]], [[0, .25, 0]]) * (.4 + s), lift=.7, gravity=.05, jitter=.28, layer=.006, stiff=.45, taper=1.3); face_lines(c, m, 1.2, dict(thick=.0030)); return finish(c, t, bt, ti)


def points_hem(c, sk, mat, n, length, thick=.004):
    """a second row of cloth points hanging over the hem of a skirt"""
    l = sk.loops['hem'].resample(128); a = np.arange(128) / 128 * n % 1; w = 1 - np.abs(2 * a - 1); X = sk.P; r = 6; G_ = []; o = l.P - l.P.mean(0); o[:, 2] = 0; o /= np.linalg.norm(o, axis=1)[:, None]; z0 = l.P + [0, 0, .035] - o * .008; ds = (.035 + length * (.15 + .85 * w)) / (r - 1)
    t = cKDTree(X); N = sk.normals()
    for i in range(r): P = z0 + (o * .30 + [0, 0, -1.]) * (ds * i)[:, None]; d, j = t.query(P); h = ((P - X[j]) * N[j]).sum(1); P = P + o * np.maximum(0, .004 - h)[:, None] * 1.1 * (d < .03)[:, None]; G_.append(P)
    P = np.concatenate(G_); F = [[i * 128 + j, i * 128 + (j + 1) % 128, (i + 1) * 128 + (j + 1) % 128, (i + 1) * 128 + j] for i in range(r - 1) for j in range(128)]; s = B.Shell(P, F, sp.csr_matrix((len(P), 1))); N1 = s.normals()
    if (N1 * np.tile(o, (r, 1))).sum() < 0: F = [f[::-1] for f in F]; N1 = -N1
    k = len(P); P = np.concatenate([P + N1 * thick / 2, P - N1 * thick / 2]); F = F + [[v + k for v in f[::-1]] for f in F] + [[(r - 1) * 128 + j, (r - 1) * 128 + (j + 1) % 128, (r - 1) * 128 + (j + 1) % 128 + k, (r - 1) * 128 + j + k] for j in range(128)]; return sewn(c, 'hempoints', P, F, mat, (sk,), np.concatenate([P[f][:, [0, 2]] for f in F]))


def cocoa():
    """long narrow plaits with gold beads, a cream cape with white fur over a cocoa dress"""
    hc = (.014, .009, .008); c = person('cocoa', dict(gender=0., age=.4, ethnic={'african': 1}, cheeks=.5, cheekbones=.6, nose_volume=.0, nose_tip_up=.3, lip_lower=.3, lip_upper=.2, chin_point=.3, mouth_width=.5), dict(height=1.19, head=1.95, head_taper=.12, eyes=1.62, neck_len=1.05), 'umber', 'dark', hc, sculpt=dict(ear=(.034, .03, .012)), lip=.9); H = hsz(c); m = hair_colour('hair', hc, (.05, .030, .022), .25, .5)
    t, sk = dress(c, B.cloth('dress', (.16, .045, .022), 'velvet'), hem=.26, flare=.28, waves=.012); gd = B.cloth('gold', GOLDY, 'velvet'); ribs(c, t, gd, .012, .004, ('wrist.L', 'wrist.R')); B.trim(c, 'hemband', sk.loops['hem'], .010, .004, gd, 'band', along=.014); B.trim(c, 'sash', B.ring(c, sk, z=c.waist - .012), .012, .005, gd, 'band', lift=.001); cape = points_collar(c, 'cape', t.loops['neck'], B.cloth('cape', CREAM, 'wool'), (t,), .165, 8, zig=0, drop=.85, lift=.012, thick=.005, rows=16); fur_trim(c, 'capefur', edge_loop(c, cape, 16), .010, .011, length=.011); fur_trim(c, 'neckfur', t.loops['neck'], .013, .014, length=.012, along=.004); k = Kit(c, 'clasp'); f = Front(cape).at(0, t.loops['neck'].P[:, 2].min() - .022); star(k, f[0] + f[1] * .005, f[1], .013, GOLD(), None, over=cape); k.done(); ti = tights(c, B.cloth('tights', CREAM, 'knit', scale=.6)); bt = B.shoes(c, 'boots', B.leather('boot', (.09, .030, .014)), B.leather('sole', (.05, .03, .02)), toe=1.15, shaft=.05)
    f = hairline(c, c.sk, {**LINE, 0: .084, 25: .078}); paint_scalp(c, f); cap(c, c.sk, f, m, .008); X, N, BB, _ = roots(c, c.sk, f, 120, 2); rank = np.clip((X[:, 2] - X[:, 2].min()) / np.ptp(X[:, 2]), 0, 1); L = (X[:, 2] - c.sk.eye[2]) / H + .165; back = c.meta['back']; ch = c.j('spine02'); o, Q = strands(c, 'plaits', X, N, BB, lambda P, X, s: away(c, (.02, -.05, .10))(P, X, s) * (1.1 - s) + np.concatenate([np.sign(X[:, :1]) * .12, np.where(X[:, 1:2] < c.sk.ctr[1] + .03 * H, 1.1, .1) * (1 - s), -.9 + 0 * X[:, :1]], 1), L * H, .0072 * H, m, n=26, relax=6, lift=.25, gravity=.8, layer=.020 * H, rank=rank, jitter=.03, vary=.10, taper=9., flat=.95, avoid=(cape, t), hang=[([0, back, ch[2]], .75, 1.6)], sides=7)
    kn = m; k = Kit(c, 'beads'); rows = B_mix(c, BB, len(X), 26, [([0, back, ch[2]], .75, 1.6)])
    for i in range(len(X)):
        d = Q[i, -1] - Q[i, -3]; d /= np.linalg.norm(d); e = Q[i, -1]; r = .0085 * H; P, F = lathe([(r * .6, -r), (r, -r * .5), (r, r * .5), (r * .6, r)], 10, frame(d), e); k.add(P, F, GOLD() if i % 2 else SILVER() if i % 5 == 0 else GOLD(), rows=rows[i * 26 + 25][np.zeros(len(P), int)])
    k.done(); face_lines(c, m, 1.2, dict(thick=.0026)); return finish(c, t, bt, ti)


def edge_loop(c, collar, rows, m=128):
    """the outer edge of points_collar() as a Loop for trim()"""
    i = np.arange((rows - 1) * m, rows * m); P = collar.P[i]; N = collar.normals()[i]; return B.Loop(P, N, sp.csr_matrix((m, len(c.P))), collar.W[i])


def maple():
    """a long black side plait, white earmuffs, a maple-red coat with a big knitted scarf"""
    hc = (.012, .008, .009); c = person('maple', dict(gender=0., age=.35, ethnic={'caucasian': .5, 'asian': .5}, cheeks=.7, nose_volume=.3, nose_length=-.1, nose_tip_up=.2, lip_lower=.4, head_oval=.4, eye_outer_up=.3), dict(height=1.13, head=1.98, eyes=1.70), 'tan', 'brown', hc, sculpt=dict(ear=(.034, .025, .006)), lip=.8); H = hsz(c); m = hair_colour('hair', hc, (.045, .028, .024), .3, .42)
    co = B.cloth('coat', (.50, .055, .014), 'wool'); t, sk = dress(c, co, hem=.17, flare=.30, waves=.005, offset=.013, wrist=-.016); fur_trim(c, 'hemfur', sk.loops['hem'], .012, .012, length=.011); [fur_trim(c, 'cuff' + x, t.loops['wrist.' + x], .011, .011, length=.010) for x in 'LR']; ti = tights(c, B.cloth('tights', NAVY, 'rib', scale=.7)); bt = B.shoes(c, 'boots', B.leather('boot', (.16, .06, .025)), B.leather('sole', CREAM), toe=1.12, shaft=.055); placket(c, t, B.cloth('edge', (.24, .022, .008), 'wool'), c.waist, c.hz + .165); buttons(c, 'toggles', np.linspace(c.waist + .015, c.hz + .15, 3), (t,), B.simple('horn', (.30, .15, .06), .3, coat=.6), .009, x=.012); B.trim(c, 'belt', B.ring(c, sk, z=c.waist - .010), .011, .005, B.cloth('beltc', (.30, .030, .010), 'wool'), 'band', lift=.001)
    q = np.array([.070, .070, -.050]); crop(c, m, {**LINE, 0: .086, 25: .080}, 380, length=lambda X: np.linalg.norm(X - c.sk.ctr - q * H, axis=1) / H * 1.15, radius=.0085, flow=lambda P, X, s: toward(c, q)(P, X, s) + away(c, (-.03, -.06, .10))(P, X, s) * (1 - s) ** 2, gravity=.2, lift=.3, layer=.010, jitter=.03, vary=.04)
    s0 = c.sk.ctr + q * H; fr = Front(t); sz = c.j('upperarm01.L')[2]; x = .066; a, b_, e = fr.at(x, sz - .045)[0], fr.at(x, sz - .10)[0], fr.at(x * .8, c.waist + .02)[0]; r = .020 * H; braid(c, 'plait', [s0 + [-.01, 0, .012], s0 + [.004, .0, -.028], [x * 1.1, s0[1] * .35 - .01, sz + .052], a + [0, -.052, .012], b_ + [0, -.035, 0], e + [0, -r, 0]], r, m, B.cloth('ribbon', GOLDY, 'velvet'), hang=[([x, e[1], c.j('spine01')[2]], .96, .75)], root=s0)
    scarf(c, (t, sk), B.cloth('scarf', CREAM, 'knit', MUSTARD, stripes=.018, scale=1.5), .021, (.15, .11), x=-.022); earmuffs(c, WHITEFUR(), GOLD()); face_lines(c, m, 1.2, dict(thick=.0032)); return finish(c, t, bt, ti)


def figgy():
    """a plump grandmother: grey curls, square spectacles, plum dress, lace collar, pearls and an apron"""
    hc = (.34, .32, .33); c = person('figgy', dict(gender=0., age=.92, weight=.8, cheeks=1.1, head_fat=.9, double_chin=.6, nose_volume=.6, nose_tip_up=.4, nose_width=.3, mouth_smile=1.5, laugh_lines=.3), dict(height=1.07, head=2.02, head_taper=-.10, belly=.55, belly_drop=.2, torso_w=1.16, torso_d=1.12, arm_thick=1.25, neck_thick=1.12, eyes=1.50), 'fair', 'blue', hc, sculpt=dict(ear=(.028, .02, -.004), apple=.12), blush=.6); H = hsz(c); m = hair_colour('hair', hc, (.62, .60, .62), .25, .5)
    t, sk = dress(c, B.cloth('dress', (.20, .022, .10), 'wool'), hem=.22, flare=.22, waves=.010, push=puffed(c, 'arm', .010, .80, .25)); lace = B.cloth('lace', (.80, .76, .68), 'cotton'); points_collar(c, 'collar', t.loops['neck'], lace, (t,), .046, 14, zig=.45); ribs(c, t, lace, .007, .004, ('neck',)); ribs(c, t, lace, .013, .005, ('wrist.L', 'wrist.R')); ap = patch(c, 'apron', -.095, .095, c.hz - .185, c.waist - .004, lace, (sk,), .003, .003, lambda u, v: 1 - .25 * v, round_=.22); B.trim(c, 'apronband', B.ring(c, sk, z=c.waist - .010), .011, .005, lace, 'band', lift=.003); patch(c, 'pocket', .020, .062, c.hz - .085, c.hz - .035, B.cloth('pk', (.52, .020, .030), 'cotton'), (ap,), .003, .001)
    pearls(c, t, .0055, 30); ti = tights(c, B.cloth('tights', (.55, .50, .42), 'rib', scale=.6)); bt = B.shoes(c, 'shoes', B.cloth('slipper', (.42, .03, .05), 'felt'), LEATHER(), toe=1.12); fur_boots(c, bt)
    crop(c, m, {**LINE, 0: .084, 25: .076, 122: -.02, 150: -.03, 180: -.035}, 420, length=.062, radius=.0085, flow=lambda P, X, s: away(c, (0, .0, .10), .1)(P, X, s), lift=.8, gravity=.05, curl=.0120 * H, turns=1.5, layer=.010, jitter=.15, taper=3.5); puff(c, 'bun', c.sk.ctr + np.array([0, .035, .118]) * H, .040 * H, m, 90, .45, curl=.24, rad=.24); glasses(c, 'glasses', B.simple('horn', (.16, .055, .02), .25, coat=1.), 'square', 1.08, .22, wire=.0030); face_lines(c, m, .7, dict(thick=.0032)); return finish(c, t, bt, ti)


def pearls(c, over, r, n):
    l = over.loops['neck'].resample(80); l = l.shift(.004, .010); i = np.linspace(0, 80, n, endpoint=False).astype(int); k = Kit(c, 'pearls'); m = B.simple('pearl', (.80, .74, .66), .18, coat=1.)
    for j in i: P, F = ball(l.P[j] + l.N[j] * r * .8 + [0, 0, -.004 - .012 * smoothstep(0, -.05, l.P[j][1])], r, 10); k.add(P, F, m, over=over)
    k.done()


def sorrel():
    """a sailor of an elf: trimmed chestnut beard, mustard beanie, navy pea coat, striped scarf"""
    hc = (.13, .040, .015); c = person('sorrel', dict(gender=1, age=.45, cheeks=.4, cheekbones=.3, nose_volume=.6, nose_length=.0, nose_tip_up=.3, chin_width=.4, mouth_width=.6, brow_ridge=.3, eye_open=.6), dict(height=1.21, head=1.88, head_taper=.02, shoulder_w=1.02, eyes=1.52), 'peach', 'grey', hc, sculpt=dict(ear=(.028, .02, .008), apple=.04)); H = hsz(c); m = hair_colour('hair', hc, (.28, .10, .035), .25)
    tr = legs(c, B.cloth('trousers', (.12, .085, .055), 'wool'), 'ankle', -.03, up=.05, offset=.009, folds=.003); co = B.cloth('coat', NAVY, 'wool'); t = B.garment(c, 'coat', [('wrist', -.014), ('hem', -.035), ('neck', .010)], .015, co, loosen=10, folds=.003, over=tr); z = np.linspace(c.hz + .015, c.hz + .125, 3); buttons(c, 'buttons', np.r_[z, z], (t,), GOLD(), .0085, x=[.026] * 3 + [-.026] * 3); placket(c, t, B.cloth('edge', (.007, .014, .05), 'wool'), c.hz - .030, c.hz + .155); ribs(c, t, co, .014, .006, ('wrist.L', 'wrist.R')); bt = B.shoes(c, 'boots', B.leather('boot', (.08, .035, .016)), B.leather('sole', (.03, .02, .015)), toe=1.15, shaft=.07)
    scarf(c, (t,), B.cloth('scarf', RED, 'knit', CREAM, stripes=.024, scale=1.4), .020, (.13, .09), x=.024); h = hat(c, c.sk, B.cloth('beanie', MUSTARD, 'rib', scale=1.5), tilt=17, z=.066, length=.035, bend=(0, .5, .2), crown=1.1, gap=.020); B.trim(c, 'brim', h.brim, .020 * H, .009 * H, B.cloth('brim', MUSTARD, 'rib', scale=1.5), 'band', along=.012 * H)
    u = under_hat(c.sk, h, .002); crop(c, m, length=.055, count=360, radius=.0085, flow=lambda P, X, s: away(c, (0, -.05, .10))(P, X, s) + [0, .5, -.4], lift=.4, gravity=.2, also=u); crop_beard(c, m, .032, 520, radius=.0062, flow=lambda P, X, s: np.stack([P[:, 0] / H * 3, np.full(len(P), -.2), np.full(len(P), -1.)], 1), top=.006, moustache=.036); face_lines(c, m, .4, dict(thick=.0044)); return finish(c, t, tr, bt)


def wren():
    """slight and boyish: floppy black hair, blue pattern-knit jumper, red braces"""
    hc = (.012, .010, .013); c = person('wren', dict(gender=.85, age=.32, weight=-.3, ethnic={'asian': 1}, cheeks=.3, nose_volume=.1, nose_tip_up=.3, head_oval=.3, mouth_width=.5, eye_open=.9), dict(height=1.15, head=2., head_taper=.16, eyes=1.68, torso_w=.94, neck_len=1.05), 'peach', 'dark', hc, sculpt=dict(ear=(.034, .025, .006))); H = hsz(c); m = hair_colour('hair', hc, (.05, .050, .075), .28, .45)
    cl = dict(a=(.022, .075, .20), b=ICE, c=(.70, .72, .74), d=(.010, .030, .10)); tr = legs(c, B.cloth('trousers', (.24, .24, .27), 'corduroy'), 'ankle', -.035, up=.055, offset=.009, folds=.003); t = B.garment(c, 'jumper', [('wrist', -.012), ('hem', .035), ('neck', .010)], .010, pattern_knit('isle', ISLE, cl, c.j('neck01')[2] - .160, 1.), loosen=8, folds=.002); rib = B.cloth('rib', (.022, .075, .20), 'rib'); ribs(c, t, rib, .014, .006); rd = B.leather('braces', (.40, .02, .02)); fr = Front(t, tr); yb = c.meta['back']; sz = c.j('upperarm01.L')[2]
    for sg in (1, -1): a = fr.at(sg * .046, c.waist - .045)[0]; ribbon(c, f'brace{sg}', [a, a + [0, 0, .09], [sg * .058, c.j('neck01')[1] - .01, sz + .05], [sg * .048, yb, sz - .04], [sg * .022, yb, c.waist], [sg * .020, yb, c.waist - .04]], .014, rd, (t, tr), thick=.003); buckle(c, f'clip{sg}', sg * .046, c.waist - .020, .018, .014, .0018, (t, tr), GOLD(), False)
    B.trim(c, 'waistband', tr.loops['waist'], .010, .004, B.cloth('wb', (.16, .16, .19), 'cotton'), 'band', along=.006); [B.trim(c, 'turnup' + x, tr.loops['ankle.' + x], .014, .006, B.cloth('turnup', (.17, .17, .20), 'corduroy'), 'band', along=.010) for x in 'LR']; bt = B.shoes(c, 'shoes', B.leather('shoe', (.16, .02, .018)), B.leather('sole', CREAM), toe=1.2, curl=.35)
    crop(c, m, {**LINE, 0: .084, 25: .080}, 380, length=lambda X: np.where(X[:, 1] < c.sk.ctr[1] - .02 * H, .100, .070) + .02 * (X[:, 2] > c.sk.eye[2] + .08 * H), radius=.0095, flow=lambda P, X, s: away(c, (-.040, .035, .11))(P, X, s) * [1.2, 1, .7] + np.where(X[:, 1:2] < c.sk.ctr[1] - .02 * H, [[.75, -.25, .25 - 1.1 * s]], [[0, .2, -.6]]), lift=.55, gravity=.3, layer=.018, jitter=.08, vary=.15); face_lines(c, m, .5, dict(thick=.0034, height=1.48)); return finish(c, tr, t, bt)


def alder():
    """the bass: a broad, bald smith with a black-and-grey beard, wine-red coat with a fur collar, wide belt"""
    hc = (.030, .024, .024); c = person('alder', dict(gender=1, age=.65, weight=.25, ethnic={'african': 1}, cheeks=.3, cheekbones=.4, nose_volume=.3, nose_width=.2, nose_tip_up=.0, chin_width=.8, brow_ridge=.8, eye_open=.3, mouth_width=.8, head_square=.4), dict(height=1.25, head=1.88, head_taper=-.12, belly=.35, shoulder_w=1.14, torso_w=1.18, torso_d=1.1, arm_thick=1.32, neck_thick=1.35, neck_len=.85, leg_thick=1.12, eyes=1.45), 'umber', 'amber', (.05, .02, .010), sculpt=dict(ear=(.026, .02, 0), apple=.0)); H = hsz(c); m = hair_colour('hair', hc, (.20, .19, .19), .25)
    tr = legs(c, B.cloth('trousers', (.045, .040, .042), 'corduroy'), 'ankle', -.06, up=.08, offset=.009, folds=.003); co = B.cloth('coat', WINE, 'wool'); t = B.garment(c, 'coat', [('wrist', -.020), ('hem', .03), ('neck', .004)], .014, co, loosen=10, folds=.003); sk = skirt(c, 'coattails', c.waist, c.hz - .085, .30, .017, waves=.005, mat=co, over=t); br = B.fur_mat('brownfur', (.055, .030, .018), (.24, .14, .08)); fur_trim(c, 'collar', t.loops['neck'], .024, .020, br, length=.017, along=.010, density=90000); [fur_trim(c, 'cuff' + x, t.loops['wrist.' + x], .015, .012, br, length=.013) for x in 'LR']; fur_trim(c, 'hem', sk.loops['hem'], .012, .011, br, length=.013); B.trim(c, 'belt', B.ring(c, sk, z=c.waist - .024), .022, .007, LEATHER((.035, .018, .012), 'belt'), 'band', lift=.002); buckle(c, 'buckle', 0, c.waist - .024, .056, .054, .0045, (sk,), GOLD()); bt = B.shoes(c, 'boots', B.leather('boot', (.045, .024, .015)), B.leather('sole', (.03, .02, .015)), toe=1.15, shaft=.10); placket(c, t, B.cloth('edge', (.07, .004, .010), 'wool'), c.waist, c.hz + .16)
    crop_beard(c, m, lambda X: .060 + .035 * np.exp(-(X[:, 0] / (.03 * H)) ** 2), 460, hang=.35, avoid=(t,), radius=.0085, curl=.0050, turns=2., moustache=.046, top=.004); k = Kit(c, 'ring'); e = ear_point(c, 'R', .15); P, F = tube(e + np.stack([np.cos(a := np.linspace(0, 6.283, 20, endpoint=False)) * .009 * H, 0 * a, np.sin(a) * .009 * H - .006 * H], 1), .0019 * H, 6, True); k.add(P, F, GOLD(), 'head'); k.done(); face_lines(c, m, .3, dict(thick=.0052, height=1.42)); return finish(c, t, tr, bt)



# ---------------------------------------------------------------- Santa and Mrs. Claus

ADULT_SHAPE = dict(smooth={'face': 3, 'torso': 10}, eye_bags=-1.)


def coil(c, name, at, r, mat, count=46, turns=1.15, axis=(0, .25, 1.), squash=.82, rad=.20, seed=0):
    """a bun: locks wound round a ball"""
    M = frame(axis); P, F = ball((0, 0, 0), r * .86, 20, (1, 1, squash)); P = P @ M.T + at; s = _head_shell(c, P, F); B.make_object(c, name + '_core', P, F, W=s.W, mat=mat, uv=np.zeros((sum(map(len, F)), 2)), attrs={'tip': np.zeros(len(P)), 'rnd': np.full(len(P), .3)}); rng = np.random.RandomState(seed); t = np.linspace(0, 1, 16)[None]; ph0 = np.arange(count) / count * 6.283 * 3 + rng.rand(count) * .2; lat0 = -1.15 + 2.3 * (np.arange(count) + .5) / count; a = ph0[:, None] + t * 6.283 * turns * .5; la = lat0[:, None] + (.55 * np.sin(t * 3.14) * np.sign(-lat0)[:, None] * .5 + .25 * (t - .5)); R = r * (.93 + .06 * rng.rand(count))[:, None]
    Q = np.stack([R * np.cos(la) * np.cos(a), R * np.cos(la) * np.sin(a), R * squash * np.sin(la)], 2) @ M.T + at; row = B.nearest_B(c, np.array([[0, c.j('head')[1], c.P[:13380, 2].max()]]), 4); return B.locks(c, name, Q, r * rad, 6., .8, mat=mat, B=row[np.zeros(count, int)], seed=seed)


def snowflake(k, at, n, r, w, mat, over):
    M = frame(n)
    for i in range(6):
        a = i * math.pi / 3; d = np.array([math.cos(a), math.sin(a), 0]); L = [[0 * d, d]] + [[d * q, d * q + .30 * np.array([math.cos(a + s_), math.sin(a + s_), 0])] for q in (.42, .68) for s_ in (.9, -.9)]
        for u, v in L: q = np.linspace(0, 1, 6)[:, None]; k.add(*tube((u + (v - u) * q) * r @ M.T + at, w, 6, flat=.6, up=n), mat, over=over)


SANTA_BEAN = ((-.34, .46), (-.20, .72), (-.06, .92), (.08, 1.01), (.24, 1.04), (.42, .98), (.60, .86), (.78, .73), (.90, .61), (1.0, .46), (1.12, .38), (1.5, .36))


def santa_beard(c, mat, length=1.):
    """a round cloud of a beard: a bib with eight fat overlapping locks whose tips turn in, open round the smile, closed from the sideburns to the nape; and a light moustache"""
    H = c.HH; mz = -.332; Q = []; rim = lambda az, el, l=0.: (K.spot(c, az, el, l) - c.D.C) / c.k; z = lambda v: -.30 + (v + .30) * length; C0, R0 = np.array([0, -.13, z(-.46)]), np.array([.555, .375, .335])
    def on(x, v, lift):                            # a point on the bib, `lift` outside it
        q = np.array([x, 0, z(v)]); a, b = (q[0] - C0[0]) / R0[0], (q[2] - C0[2]) / R0[2]; k = math.hypot(a, b); m = min(1., .97 / max(k, 1e-6)); n = np.array([a * m, -math.sqrt(max(0., 1 - (k * m) ** 2)), b * m]); p = C0 + n * R0; p[0], p[2] = (p[0], p[2]) if k <= .97 else (q[0], q[2]); n = n / R0; return p + n / np.linalg.norm(n) * lift
    for sg in (1, -1):
        d = .014 * (sg > 0)                        # not quite the same on both sides
        Q.append(([on(sg * x, v, l) for x, v, l in ((.075, -.44, -.055), (.150, -.545 - d, -.020), (.140, -.665 - d, -.010), (.040, -.775 - d, .010))], .085, .118, .050))
        Q.append(([on(sg * x, v, l) for x, v, l in ((.265, -.375, -.060), (.350, -.49, -.022), (.335, -.61 + d, -.012), (.205, -.715 + d, .010))], .080, .120, .050))
        Q.append(([on(sg * x, v, l) for x, v, l in ((.430, -.245, -.055), (.500, -.36, -.025), (.485, -.49 - d, -.012), (.370, -.600 - d, .012))], .075, .112, .048))
        Q.append(([(sg * .50, -.06, z(-.12)), (sg * .52, -.12, z(-.24)), (sg * .50, -.16, z(-.36))], .06, .085, .07)); Q.append(([(sg * .50, .00, z(-.16)), (sg * .555, .03, z(-.28)), (sg * .530, .02, z(-.41)), (sg * .43, -.06, z(-.50))], .085, .108, .05)); Q.append(([rim(sg * 88, 24, -.02), rim(sg * 81, 9, .015), rim(sg * 77, -7, .020), rim(sg * 79, -20, .015)], .045, .070, .06))
        Q.append(([(sg * .42, .24, z(-.20)), (sg * .45, .27, z(-.32)), (sg * .39, .26, z(-.44)), (sg * .28, .20, z(-.50))], .09, .115, .06))
    Q.append(([on(x, v, l) for x, v, l in ((-.030, -.455, -.050), (.050, -.565, .004), (.040, -.690, .012), (-.055, -.800, .020))], .070, .108, .046))
    K.sculpted(c, 'beard', Q, mat, blend=.052, blobs=[(C0 + [0, .012, 0], R0 * [.93, .96, .88]), ((0, .06, z(-.38)), (.46, .30, .20))], cut=[((0, -.66, mz + .028), (.225, .42, .125))], step=.0125)
    K.moustache(c, mat, ((-.004, -.249, .012), (.072, -.261, .037), (.152, -.275, .040), (.238, -.258, .035), (.306, -.200, .034)), .056)


def half_moons(c, mat, x=.196, z=-.152, r=.076, wire=.0070):
    """half-moon spectacles low on the nose, clear of the pupils"""
    H = c.HH; k = Kit(c, 'glasses'); f = c.head.f; a = np.linspace(0, 2 * math.pi, 44, endpoint=False); y = c.head.front(np.array([[x - r, z]]))[0][1] - .082; ends = {}
    for sg in (1, -1):
        u, v = r * 1.12 * np.cos(a), r * np.where(np.sin(a) > .15, .15, np.sin(a)); L = c.put(np.stack([sg * (x + u), y + .45 * np.maximum(0, u + r * .6) ** 2 / r * .55 + .10 * v, z + v], 1)); k.add(*tube(L, wire * H, 8, True), mat, 'head'); P = np.concatenate([L, L.mean(0)[None]]); k.add(P, [[i, (i + 1) % 44, 44] if sg < 0 else [(i + 1) % 44, i, 44] for i in range(44)], _once('lens', lens_mat), 'head'); ends[sg] = L[np.argmax(-np.abs(L[:, 0]) + .3 * L[:, 2])], L[np.argmax(np.abs(L[:, 0]) + .3 * L[:, 2])]
        side = [ends[sg][1], *(K.spot(c, sg * q, el, l) for q, el, l in ((44, -13, .040), (58, -9, .034), (72, -5, .030), (84, -2, .028), (97, 1, .010)))]; k.add(*tube(spline(side, 26), wire * .9 * H, 8), mat, 'head')
    p, q = ends[1][0], ends[-1][0]; n = c.head.front(np.array([[0., z + .035]]))[0]; k.add(*tube(spline([p, c.put(n + [0, -.022, 0]), q], 18), wire * H, 8), mat, 'head'); return k.done()


def santa():
    """the conductor: a round soft belly, a great beard with a smile in it, rosy cheeks and nose, half-moon spectacles, red velvet waistcoat with white fur, rolled sleeves"""
    c = kid('santa', dict(height=1.55, head=.335, hip=.258, belly_w=.212, belly_d=.192, belly_front=.014, chest=.80, bean=SANTA_BEAN, shoulder_x=.116, shoulder_drop=.050, hip_x=.070, arm=.365, arm_r=.045, wrist_r=.030, leg_r=.064, shin_r=.050, hand=.118, finger_r=.0105, ankle=.050),
            dict(w=1.10, cheek=.300, cheek_z=-.165, eye_r=.146, eye_x=.198, eye_z=.004, nose=.080, nose_z=-.128, nose_w=1.15, nose_out=.62, mouth_z=-.318, mouth_w=.112, mouth_curve=.072, line=.030, line_open=.018, tache=1, muzzle=.030, apple=.022, ear='round', ear_len=.13, ear_w=.17, ear_up=4, ear_z=-.07, brow_z=.226, brow_x=.195, open=.80, blush=1.15, lid=52.), 'rosy', 'sky'); H = c.HH; hz = c.hz
    wh = (.84, .81, .76); wd = lambda n, l=.009: dict(mat=WHITEFUR(), count=int(n * 1.2), length=l, width=.0020, curl=1., lift=.55); m = K.soft_hair('hair', wh, (.95, .93, .89), lines=6, rough=.78, spec=.10, sheen=.45); red = B.cloth('velvet', (.50, .010, .016), 'velvet'); shirt = B.cloth('shirt', (.86, .77, .60), 'cotton')
    tr = legs(c, B.cloth('trousers', (.34, .008, .014), 'velvet'), 'ankle', -.045, up=.10, offset=.016, folds=.003, push=puffed(c, 'leg', .010, .60, .25)); t = B.garment(c, 'shirt', [('elbow', .055), ('hem', .10), ('neck', .010)], .014, shirt, loosen=9, folds=.004, fold_size=.06, push=puffed(c, 'arm', .012, .40, .18)); v = B.garment(c, 'waistcoat', [('shoulder', -.014), ('hem', -.020), ('vneck', (.19, .085))], .017, red, loosen=10, over=[t, tr])
    for x in 'LR': B.trim(c, 'roll' + x, t.loops['elbow.' + x], .024, .012, shirt, 'tube', along=.012, wobble=.05)
    B.trim(c, 'collar', t.loops['neck'], .020, .011, shirt, 'band', along=.008); K.fluff(c, 'hem', v.loops['hem'], .034, along=.006, down=wd(7000)); K.fluff(c, 'vee', v.loops['neck'], .021); armholes(c, v, B.cloth('piping', (.40, .008, .013), 'velvet'), .013, .010); f = Front(v); zs = np.linspace(hz + .150, hz + .29, 3); buttons(c, 'buttons', zs, (v,), GOLD(), .020, holes=False)
    bz = hz + .050; belt = B.trim(c, 'belt', B.ring(c, v, z=bz), .033, .010, LEATHER((.022, .014, .011), 'belt'), 'band', lift=.003); buckle(c, 'buckle', 0, bz, .108, .092, .0085, (belt, v), GOLD()); k = Kit(c, 'back'); h = f.at(0, c.j('spine02')[2] - .02, True); snowflake(k, h[0] + h[1] * .003, h[1], .085, .0052, GOLD(), v); k.done()
    bt = K.boots(c, 'boots', B.leather('boot', (.022, .016, .014), .28), B.leather('sole', (.10, .06, .035)), shaft=.075, toe=1.02); [K.fluff(c, 'boottop' + x, bt.loops['ankle.' + x], .027, along=-.004, down=wd(2500)) for x in 'LR']
    ha = K.soft_hat(c, c.sk, red, [(-.02, .03, .50, .43), (-.09, .05, .67, .285), (-.22, .06, .77, .19), (-.37, .06, .74, .125), (-.48, .04, .63, .080), (-.54, .02, .50, .050)], z=.270, tilt=15, gap=.060); K.fluff(c, 'brim', ha.brim, .043, along=.018, down=wd(9000)); K.cloud(c, 'pompom', ha.tip[0] + ha.tip[1] * .035, .068, K.wool_mat(), lumps=44, size=.42, depth=.24, down=wd(5000, .015))
    K.hair_shell(c, 'hair', {0: 46, 40: 38, 58: 20, 74: 2, 90: -4, 108: -32, 135: -46, 180: -50}, m, .055, grooves=20, depth=.5, scallop=4); S = lambda *q: K.spot(c, *np.array(q, float).T); L = [S((a, 12, .0), (a + e * .3, -14, .045), (a + e * .7, -38, .075), (a + e, -54, .085)) for a, e in ((114, -8), (146, -10), (178, 12), (-146, 10), (-114, 8), (-172, 6))] + [*[S((sg * 78, 40, .02), (sg * 82, 26, .05), (sg * 82, 12, .05), (sg * 78, 2, .04)) for sg in (1, -1)]]; K.clumps(c, 'locks', L, np.array([.125, .145, .150, .145, .125, .120] + [.074, .074]) * H, m, flat=[.42] * 6 + [.60] * 2, root=.75, tip=1.8)
    santa_beard(c, m); K.brows(c, m, .040, .098, tilt=7., arch=.028, flat=.75); half_moons(c, GOLD()); K.lash_line(c, CLASH(), .050); return finish(c, v, tr, t, bt)


def bandana(c, mat, y=-.012, w=.013, gap=.022):
    """a folded kerchief round the head, knotted on top"""
    H = c.sk.H; sk = c.sk; a = np.linspace(-2.05, 2.05, 60); n = np.array([0, 1., -.25]); n /= np.linalg.norm(n); u = np.stack([np.sin(a), y / .1 * np.cos(a) * 0 - .10 + .26 * (1 - np.cos(a)), np.cos(a)], 1); u /= np.linalg.norm(u, axis=1)[:, None]; C = sk.ctr + u * (sk.radius(u) + gap * H * (1 - .35 * np.abs(a) / 2.05))[:, None]; pr = [(0, -1), (.55, -.9), (.8, -.3), (.6, .1), (.85, .5), (.5, .95), (0, 1), (-.4, 0)]; T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; S = np.cross(u, T); P = np.concatenate([C + u * (.007 * H * p) + S * (w * H * q) for p, q in pr]); m = 60; F = [[j * m + i, j * m + i + 1, ((j + 1) % 8) * m + i + 1, ((j + 1) % 8) * m + i] for j in range(8) for i in range(m - 1)]; s = _head_shell(c, P, F)
    if np.einsum('ij,ij->', s.normals(), P - np.tile(C, (8, 1))) < 0: F = [f[::-1] for f in F]
    k = Kit(c, 'bandana'); k.add(P, F, mat, 'head'); i = 27; top = C[i] + u[i] * .010 * H; P, F = ball(top, .0125 * H, 16, (1.25, 1., .85)); k.add(P, F, mat, 'head')
    for sg in (1, -1):
        d = np.array([sg * .75, -.25, .62]); d /= np.linalg.norm(d); t = np.linspace(0, 1, 9); L = .046 * H; pts = np.stack([top + d * L * q + np.array([sg * .25, -.10, -.55]) * L * q * q for q in t]); P, F = tube(pts, .0022 * H + .0135 * H * np.sin(np.pi * np.minimum(1, t * .92 + .06)) ** .8, 10, flat=.26, up=(0, -1, .3)); k.add(P, F, mat, 'head')
    k.done(); return under_hat


def dotted(name, a, b_, size=.012, r=.30):
    m, nt, p = B._mat(name); g = B.G(nt); v = g('ShaderNodeTexVoronoi', inp={'Vector': g.attr('rest'), 'Scale': 1 / size, 'Randomness': .15}); n = g.noise(g.attr('rest'), 500., 2.); g.set(p, Base_Color=g.mix(g('ShaderNodeMapRange', v, r - .03, r + .03, 1., 0.), a, b_), Roughness=.8, Sheen_Weight=.3, Specular_IOR_Level=.25, Normal=g.bump(n, .0006, .6)); return m


def mrs_claus():
    """the rhythm guitarist: silver hair piled up behind a red dotted kerchief, cat-eye spectacles, red velvet frock with rolled sleeves and white fur,
    a studded black leather waistcoat, striped stockings and buckled boots"""
    hc = (.50, .50, .54); c = person('mrs_claus', dict(gender=0, age=.70, weight=.30, cheeks=.7, cheeks_up=.6, cheekbones=.3, head_fat=.3, nose_volume=.1, nose_length=-.3, nose_tip_up=.6, eye_open=.8, eye_outer_up=.4, mouth_smile=1.4, lip_lower=.3, lip_upper=.2, mouth_width=.6, chin_point=.2, laugh_lines=.1, flat_chest=False), dict(height=1.62, head=1.50, head_w=1.05, head_h=.96, hand=1.25, belly=.30, belly_drop=.2, leg_len=.90, arm_len=1.05, arm_thick=1.08, eyes=1.62, eye_space=-.10, neck_thick=1.0, foot=1.12), 'fair', 'teal', hc, defaults=(ADULT_SHAPE, {}), sculpt=dict(apple=.09), lips=(.52, .012, .022), lip=.9, nail=(.50, .008, .016)); H = hsz(c); hz = c.hz; m = hair_colour('hair', hc, (.84, .84, .88), .28, .42)
    red = B.cloth('velvet', (.42, .010, .020), 'velvet'); w = hz + .135; t = B.garment(c, 'bodice', [('elbow', .045), ('hem', w - hz - .03), ('neck', -.004)], .014, red, loosen=16, folds=.003, push=puffed(c, 'arm', .018, .16, .16, .002)); pe = skirt(c, 'petticoat', hz + .02, hz - .330, .36, .010, waves=.018, n_waves=15, mat=B.cloth('petticoat', (.80, .77, .72), 'cotton')); sk = skirt(c, 'skirt', w, hz - .295, .40, .018, waves=.020, n_waves=11, mat=red, over=t); fur_trim(c, 'hemfur', sk.loops['hem'], .018, .016, length=.015, density=110000); [fur_trim(c, 'cuff' + x, t.loops['elbow.' + x], .017, .014, length=.013) for x in 'LR']
    le = B.leather('leather', (.018, .014, .017), .34); v = B.garment(c, 'vest', [('shoulder', -.012), ('hem', w - hz - .015), ('vneck', (.245, .105))], .011, le, loosen=14, over=t); B.trim(c, 'vesthem', v.loops['hem'], .010, .005, le, 'band', along=.007); B.trim(c, 'vestedge', v.loops['neck'], .009, .006, le, 'band', along=.006); f = Front(v); k = Kit(c, 'studs'); l = v.loops['neck'].resample(54).shift(.006, .026); sh = c.j('upperarm01.L')
    for i in range(54): P, F = lathe([(.0062, 0), (.0054, .0026), (.0006, .0070)], 10, frame(l.N[i]), l.P[i]); k.add(P, F, SILVER(), over=v)
    k.done(); k = Kit(c, 'pins'); h = f.at(.108, sh[2] - .085); holly(k, h[0] + h[1] * .006, h[1], .036, over=v); h = f.at(-.112, sh[2] - .080); star(k, h[0] + h[1] * .005, h[1], .019, GOLD(), None, over=v); h = f.at(-.098, sh[2] - .122); P, F = ball(h[0] + h[1] * .002, .0095, 14, (1, .5, 1)); k.add(P, F, B.simple('pinred', (.55, .01, .02), .2, coat=1.), over=v); k.done(); kb = Kit(c, 'emblem'); h = Front(v).at(0, c.j('spine01')[2] + .01, True); star(kb, h[0] + h[1] * .004, h[1], .075, SILVER(), None, over=v); kb.done()
    be = B.trim(c, 'belt', B.ring(c, sk, z=w - .022), .021, .007, LEATHER((.018, .012, .012), 'belt'), 'band', lift=.002); q = Front(be, sk).at(0, w - .022); k = Kit(c, 'starbuckle'); star(k, q[0] + q[1] * .004, q[1], .040, GOLD(), None, over=be); k.done(); ti = tights(c, B.cloth('tights', (.46, .010, .020), 'knit', (.78, .74, .68), stripes=.026)); bt = B.shoes(c, 'boots', B.leather('boot', (.020, .014, .015), .30), B.leather('sole', (.04, .03, .025)), toe=1.14, shaft=.125)
    for x in 'LR':
        for i, z in enumerate((.030, .075)): st = B.trim(c, f'bootstrap{x}{i}', B.ring(c, bt, z=c.j('foot.L')[2] + z) if False else shaft_ring(c, bt, x, c.j('foot.L')[2] + z), .010, .005, B.leather('strap', (.05, .010, .012), .3), 'band', lift=.002); q = Front(st).at(c.j('foot.' + x)[0] * 1.0, c.j('foot.L')[2] + z); kb = Kit(c, f'bb{x}{i}'); M = frame(q[1]); a = np.linspace(0, 6.283, 20, endpoint=False); P, F = tube(np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .4 * .012, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .4 * .013, 0 * a + .003], 1) @ M.T + q[0], .0024, 6, True); kb.add(P, F, SILVER(), over=st); kb.done()
    line = {**LINE, 0: .082, 25: .080, 45: .066, 62: .040}; q = np.array([0, .030, .135]); y0 = c.sk.ctr[1]
    fr_ = lambda X: smoothstep(y0 - .015 * H, y0 - .045 * H, X[:, 1:2]) * smoothstep(c.sk.eye[2] + .045 * H, c.sk.eye[2] + .070 * H, X[:, 2:3])
    crop(c, m, line, 420, length=lambda X: np.linalg.norm(X - c.sk.ctr - q * H, axis=1) / H * 1.16 + .02 * fr_(X)[:, 0], radius=.0090, flow=lambda P, X, s: toward(c, q)(P, X, s) * (.7 + s) + fr_(X) * np.array([0, .35, 1.7]) * (1 - s) ** 1.5, gravity=0, lift=.25, layer=.012, jitter=.03, vary=.04, relax=3, n=13, taper=4.); coil(c, 'bun', c.sk.ctr + np.array([0, .040, .150]) * H, .050 * H, m)
    f = hairline(c, c.sk, line); X, N, BB, _ = roots(c, c.sk, lambda P: np.minimum(f(P), .020 * H - f(P)) - .2 * np.abs(np.abs(np.degrees(np.arctan2(P[:, 0], -(P[:, 1] - c.sk.ctr[1])))) - 66) / 100, 14, 4); strands(c, 'wisps', X, N, BB, lambda P, X, s: np.concatenate([np.sign(X[:, :1]) * (.5 - .6 * s), -.15 + 0 * X[:, :1], -1 + 0 * X[:, :1]], 1), .055 * H, .0032 * H, m, curl=.006 * H, turns=1.6, lift=.5, seed=2)
    st_ = hair_colour('streak', (.40, .008, .020), (.62, .03, .05), .28, .42); X, N, BB, _ = roots(c, c.sk, lambda P: np.minimum(f(P), .016 * H - np.linalg.norm(P - (c.sk.ctr + np.array([.040, -.075, .072]) * H), axis=1)), 9, 1); strands(c, 'streak', X, N, BB, lambda P, X, s: toward(c, q)(P, X, s) * (.7 + s) + fr_(X) * np.array([0, .35, 1.7]) * (1 - s) ** 1.5, np.linalg.norm(X - c.sk.ctr - q * H, axis=1) * 1.12, .0085 * H, st_, n=13, gravity=0, lift=.3, clear=.018 * H, jitter=.02, vary=.03, relax=3, taper=4.)
    bandana(c, dotted('kerchief', (.52, .010, .018), (.85, .82, .78)), gap=.024); glasses(c, 'glasses', B.simple('frame', (.012, .010, .012), .2, coat=1.), 'cat', 1.02, .18, wire=.0028); k = Kit(c, 'earrings')
    for x in 'LR': e = ear_point(c, x, .06); P, F = tube([e, e + [0, 0, -.016]], .0009, 6); k.add(P, F, GOLD(), 'head'); star(k, e + [0, 0, -.030], (0, -1, 0), .015, GOLD())
    k.done(); face_lines(c, hair_colour('brow', (.26, .25, .27)), 1.25, dict(thick=.0030, length=.014, height=1.56, arch=.34)); return finish(c, v, t, bt, ti)


def shaft_ring(c, bt, x, z):
    """a loop round one boot's shaft"""
    P = bt.P; k = (P[:, 0] > 0) == (x == 'L'); q = P[k & (np.abs(P[:, 2] - z) < .02)]; an = c.j('foot.' + x); kn = c.j('lowerleg01.' + x); ctr = an + (kn - an) * (z - an[2]) / (kn[2] - an[2]); a = np.linspace(0, 6.283, 40, endpoint=False); d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); r = np.array([((q - ctr) @ e).max() for e in d]); L = ctr + d * r[:, None]; L[:, 2] = z; return B.Loop(L, d, B.nearest_B(c, L, 6))


CAST = dict(santa=santa, mrs_claus=mrs_claus, pip=pip, juniper=juniper, tinsel=tinsel, bramble=bramble, clove=clove, marzipan=marzipan, fern=fern, nutmeg=nutmeg, birch=birch, holly=holly_elf, thistle=thistle, cocoa=cocoa, maple=maple, figgy=figgy, sorrel=sorrel, wren=wren, alder=alder)


def make(name):
    """the character `name`: from the dictionary BUILD of people_a.py ... people_e.py (the cute cast) if one of them has it, else from CAST here"""
    import importlib; bad = None
    for g in 'abcde':
        if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'people_{g}.py')): continue
        try: d = importlib.import_module(f'people_{g}').BUILD
        except Exception as e: bad = e; print(f'people_{g}.py: {e!r}', file=sys.stderr); continue       # somebody is editing it: only matters if nobody else has the name
        if name in d: return d[name]()
    if bad: raise bad
    return CAST[name]()


build = make
