"""Hand postures: a whole hand (its place, its turn, twenty finger angles) fitted to what it touches, many postures at once.

    Field(objects, root, box)        signed distance to an instrument's drawn meshes, sampled on a grid (metres, in the root's space)
    fit(rig, side, goal, w, ...)     -> Fit(M (n,4,4) of the wrist in the instrument's space, Q (n,5,4) angles, err (n,5), depth (n,))
Contacts are given for the middle of the ball of the fingertip, so a finger may lean as it likes on its string, key or stick."""
import hashlib, os
import numpy as np
from scipy.ndimage import map_coordinates
from . import ik
from .ik import nrm, dot, mv, tr, rotvec, basis, mat
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../build/xmas-anim/motion')


def inside(V, F, ax):
    """which points of a grid (three axes) lie in a mesh of closed shells that may overlap (a neck set into a body, a fingerboard on it): how many shells are left going out along each axis, two of three axes decide"""
    T = np.array([(f[0], f[k], f[k + 1]) for f in F for k in range(1, len(f) - 1)]); P = V[T]; nr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); n = [len(a) for a in ax]; vote = np.zeros(n, 'i1')
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3; A, B, Z = (P[..., q] for q in (a, b, c)); ga, gb = ax[a] + 1.7e-6, ax[b] + 2.3e-6; i0, i1 = np.searchsorted(ga, A.min(1)), np.searchsorted(ga, A.max(1)); j0, j1 = np.searchsorted(gb, B.min(1)), np.searchsorted(gb, B.max(1)); m = (i1 - i0) * (j1 - j0); t = np.repeat(np.arange(len(T)), m); q = np.arange(len(t)) - np.repeat(np.cumsum(m) - m, m); w = (j1 - j0)[t]; i, j = i0[t] + q // np.maximum(w, 1), j0[t] + q % np.maximum(w, 1)
        x, y = ga[i], gb[j]; d = nr[t, c]; e = lambda k, l: (A[t, k] - x) * (B[t, l] - y) - (A[t, l] - x) * (B[t, k] - y); w0, w1, w2 = e(1, 2), e(2, 0), e(0, 1); hit = (np.abs(d) > 1e-16) & (((w0 >= 0) & (w1 >= 0) & (w2 >= 0)) | ((w0 <= 0) & (w1 <= 0) & (w2 <= 0))); i, j, t = i[hit], j[hit], t[hit]; ww = np.stack([w0, w1, w2], 1)[hit]; z = (ww * Z[t]).sum(1) / ww.sum(1)
        D = np.zeros((n[a], n[b], n[c] + 1), 'i4'); np.add.at(D, (i, j, np.searchsorted(ax[c], z)), np.sign(nr[t, c]).astype(int)); w = np.cumsum(D[..., ::-1], -1)[..., ::-1][..., 1:]; vote += np.moveaxis(np.abs(w) > .5, (0, 1, 2), (a, b, c))
    return vote >= 2


class Field:
    """a grid of signed distances, negative inside"""
    def __init__(s, lo, h, G): s.lo, s.h, s.G = np.asarray(lo), h, G
    def __call__(s, p):
        q = (p - s.lo) / s.h; sh = np.array(s.G.shape) - 1; c = np.clip(q, 0, sh); return map_coordinates(s.G, c.reshape(-1, 3).T, order=1, mode='nearest').reshape(p.shape[:-1]) + np.linalg.norm((q - c) * s.h, axis=-1)
    @staticmethod
    def of(I, lo, hi, h=.004, skip=('string', 'strap'), key=''):
        """from the drawn meshes of instrument I, in its root's space"""
        import bpy
        from mathutils import Vector, Matrix
        from mathutils.bvhtree import BVHTree
        bpy.context.view_layer.update(); W = I.root.matrix_world.inverted(); V, F, k = [], [], 0
        for o in I.objs:
            nm = o.name.split('.')[-1] if '.' in o.name else o.name
            if o.type != 'MESH' or any(nm.startswith(q) for q in skip): continue
            M = np.array(W @ o.matrix_world); n = len(o.data.vertices); a = np.empty(3 * n, 'f'); o.data.vertices.foreach_get('co', a); V.append(a.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]); F += [tuple(k + i for i in p.vertices) for p in o.data.polygons]; k += n
        V = np.vstack(V); lo, hi = np.asarray(lo, float), np.asarray(hi, float); sig = hashlib.sha1(V.astype('f').tobytes() + np.r_[lo, hi, h].tobytes() + b'4').hexdigest()[:16]; path = os.path.join(OUT, 'fields', sig + '.npy')
        if os.path.exists(path): return Field(lo, h, np.load(path))
        t = BVHTree.FromPolygons([Vector(v) for v in V], F); ax = [np.arange(a, b + h, h) for a, b in zip(lo, hi)]; G = np.empty([len(a) for a in ax], 'f'); near = t.find_nearest
        for i, x in enumerate(ax[0]):
            for j, y in enumerate(ax[1]):
                for l, z in enumerate(ax[2]): G[i, j, l] = near(Vector((x, y, z)))[3]
        inn = inside(V, F, ax); from scipy.ndimage import distance_transform_edt as edt; G = np.where(inn, -np.maximum(G, (edt(inn) - 1) * h), G).astype('f')      # seams between parts inside the wood are no surface: the depth counts from the outside
        os.makedirs(os.path.dirname(path), exist_ok=True); np.save(f'{path}.{os.getpid()}.npy', G); os.replace(f'{path}.{os.getpid()}.npy', path); return Field(lo, h, G)


class Fit:
    def __init__(s, M, Q, err, depth, bend): s.M, s.Q, s.err, s.depth, s.bend = M, Q, err, depth, bend


NAT = np.radians(np.array([[0, 5, 14, 20], [0, 32, 48, 28], [0, 36, 52, 30], [0, 38, 52, 30], [0, 34, 48, 28]], float))       # an easy half-closed hand


def points(rig, side, Q):
    """places on the hand, in the wrist's frame, and their radii: joints and middles of the fingers, the palm"""
    P, r = [], []
    for f in range(1, 6):
        J = ik.finger_frames(rig, side, f, Q[:, f - 1]); P += [J[j][1] + mv(J[j][0], np.broadcast_to(c, (len(Q), 3))) for j, c, _ in rig.flesh[side, f]]; r += [q for _, _, q in rig.flesh[side, f]]
    P += [np.broadcast_to(c, (len(Q), 3)) for c, _ in rig.pad[side]]; r += [q for _, q in rig.pad[side]]
    return np.stack(P, 1), np.array(r)


def fit(rig, side, goal, w, R0, t0, nat=None, field=None, out=None, outw=.25, shoulder=None, pole=None, bend=.35, pull=(.10, .10), prior=.10, iters=45, clear=None, ref=None, body=None, wfield=2.5, starts=8, apart=0., easy=None, fore=None):
    """goal (n,5,3): the ball of each fingertip in the instrument's space; w (n,5): 1 touching, .1-.3 hovering, 0 free. R0, t0: first guess of the palm's frame (Y fingers, Z out of the palm) there.
    out (n,5,3): the direction from which each finger comes (outward normal), weight outw. shoulder (n,3) with pole: keeps the wrist straight and in reach. pull: how firmly turn and place stay at the guess. ref: posture (M, Q) to stay near. apart: how firmly neighbouring fingers keep out of each other. easy: a wrist bent further than this (degrees) is reason to look for another posture. fore: (places from wrist to elbow (0-1), thickness there): the forearm keeps out of the field too"""
    n = len(goal); goal, w = np.asarray(goal, float), np.asarray(w, float); Lh = np.linalg.norm(rig.palm[side][:3, 3]) + sum(rig.meta['fingers'][side][2]); pm = np.linalg.inv(rig.palm[side]); G0 = mat(np.broadcast_to(R0, (n, 3, 3)), np.broadcast_to(t0, (n, 3))) @ pm; nat = np.broadcast_to(NAT if nat is None else nat, (n, 5, 4)); lo = np.concatenate([np.full(6, -3.), np.tile(LOH, 1)]) ; hi = np.concatenate([np.full(6, 3.), HIH]); q_ = rig.M[rig.i[f'wrist.{side}']][:3, :3]; fr = nrm(q_.T @ (rig.head(f'wrist.{side}') - rig.head(f'lowerarm01.{side}'))); a1, a2 = rig.meta['arm']
    if shoulder is not None: shoulder = np.broadcast_to(shoulder, (n, 3)); pole = np.broadcast_to(pole, (n, 3))
    wall = [wfield]; bent, kept = np.zeros(n), np.zeros(n)
    def unpack(x, i): R = G0[i, :3, :3] @ rotvec(x[:, :3]); return R, G0[i, :3, 3] + x[:, 3:6] * Lh, x[:, 6:].reshape(-1, 5, 4)
    def fun(x, i):
        R, t, Q = unpack(x, i); o = [x[:, :3] * pull[0], x[:, 3:6] * pull[1] * 3, ((Q - nat[i]) * prior * np.array([1.3, .8, .7, 1.])).reshape(len(x), -1), (Q[:, :, 3] - .62 * Q[:, :, 2])[:, 1:] * .08]
        for f in range(1, 6):
            X, R3 = ik.finger_fk(rig, side, f, Q[:, f - 1]); T = mv(R, X[:, 3]) + t; o.append((T - goal[i, f - 1]) * (w[i, f - 1] / Lh * 14)[:, None])
            if out is not None: y = mv(R @ R3, np.array([0, 1., 0])); o.append(np.maximum(0, dot(y, out[i, f - 1]) + (.35 if f > 1 else 0.)) * outw * np.minimum(1, w[i, f - 1])[:, None])
        sp = Q[:, 1:, 0] * np.array(rig.meta['spread_sign'][side])[1:]; o.append(np.minimum(0, sp[:, [0, 2, 3]] + .06) * .6)
        if field is not None:
            K, r = points(rig, side, Q); T = mv(R[:, None], K) + t[:, None]; s = field(T) if field is not None else 0; m = np.ones(K.shape[1])
            o.append(np.minimum(0, s - r * .96) / Lh * 14 * wall[0] * m)
        if apart:
            if field is None: K, r = points(rig, side, Q)
            for f in (1, 2, 3): i1, i2 = np.arange(6 * f + 2, 6 * f + 6), np.arange(6 * f + 8, 6 * f + 12); o.append(np.minimum(0, np.linalg.norm(K[:, i1, None] - K[:, None, i2], axis=-1) - .86 * (r[i1][:, None] + r[i2][None]) ).reshape(len(x), -1) / Lh * 14 * apart)
        if body is not None: K, r = points(rig, side, Q); T = mv(R[:, None], K) + t[:, None]; o.append(np.minimum(0, body(T, i) - r) / Lh * 14)
        if shoulder is not None:
            d = t - shoulder[i]; D = np.linalg.norm(d, axis=1); L = a1 + a2; u = d / D[:, None]; Dc = np.clip(D, .1 * L, .995 * L); ca = (a1 * a1 + Dc * Dc - a2 * a2) / (2 * a1 * Dc); pp = nrm(pole[i] - u * dot(pole[i], u)); E = shoulder[i] + u * (a1 * ca)[:, None] + pp * (a1 * np.sqrt(np.maximum(0, 1 - ca * ca)))[:, None]; v = mv(tr(R), nrm(t - E)); e = v - fr; bent[i] = np.degrees(2 * np.arcsin(np.minimum(1, .5 * np.linalg.norm(e, axis=1)))); o += [e * bend, np.maximum(0, D - .97 * L)[:, None] / Lh * 6]
            if fore is not None: o.append(np.minimum(0, field(t[:, None] + (E - t)[:, None] * fore[0][:, None]) - fore[1]) / Lh * 14 * wall[0] * .35)
        return np.concatenate(o, 1)
    best = np.full(n, np.inf); X_ = np.zeros((n, 26))
    def go(x, i, it): return ik.lm(lambda q, k: fun(q, i[k]), x, it, lo, hi, chunk=512)
    for start in range(starts):                                        # many local optima: begin from a few places, let the instrument's walls grow in, keep the best of each
        i = np.arange(n) if start < 2 else np.nonzero(bad)[0]
        if not len(i): break
        g = np.random.default_rng(start); x = np.zeros((len(i), 26)); x[:, 6:] = nat[i].reshape(len(i), -1) * (1 if start < 2 else 1 - .3 * g.random())
        if start: x[:, 3:6] = (np.array([[0, 0, .15], [.12, 0, .1], [0, .2, .1], [0, -.2, .1], [-.1, .1, .2], [-.1, -.1, 0]])[(start - 1) % 6])
        if start > 1: x[:, :3] = g.normal(0, .22, 3)
        full = wfield
        for f, it in ((.04, 14), (.3, 10), (1., iters)) if start else ((1., iters),): wall[0] = full * f; x = go(x, i, it)
        wall[0] = full; c = (fun(x, i) ** 2).sum(1); m = c < best[i]; kept[i[m]] = bent[i[m]]; X_[i[m]] = x[m]; best[i[m]] = c[m]; R, t, Q = unpack(X_, np.arange(n)); err = np.zeros((n, 5))
        for f in range(1, 6): Y, _ = ik.finger_fk(rig, side, f, Q[:, f - 1]); err[:, f - 1] = np.linalg.norm(ik.apply(mat(R, t), Y[:, 3]) - goal[:, f - 1], axis=1)
        bad = ((err > .0025) & (w > .8)).any(1) | ((err > .022) & (w > .05)).any(1)
        if easy: bad |= kept > easy
    x = X_; M = mat(R, t); depth = np.zeros(n)
    if field is not None: K, r = points(rig, side, Q); depth = np.maximum(0, r * .96 - field(mv(R[:, None], K) + t[:, None])).max(1)
    b = np.zeros(n)
    return Fit(M, Q, err, depth, b)
LOH = np.concatenate([ik.LO[1]] + [ik.LO[0]] * 4); HIH = np.concatenate([ik.HI[1]] + [ik.HI[0]] * 4)


def capsule(a, b, r):
    """distance field of a stick from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = d @ d
    def f(p): u = np.clip(((p - a) @ d) / L, 0, 1)[..., None]; return np.linalg.norm(p - a - u * d, axis=-1) - r
    return f
def half_space(normal, h): normal = np.asarray(normal, float); return lambda p: p @ normal - h
def union(*F): return lambda p: np.minimum.reduce([f(p) for f in F])
