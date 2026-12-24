"""The cute cast, group A: Mrs. Claus and marzipan. people.make(name) finds them through BUILD."""
import math
import numpy as np
import scipy.sparse as sp
import bpy
import base as B
import cute as K
import people as P_
from people import *          # materials, garments and small parts of the finished three
from base import smoothstep


# ---------------------------------------------------------------- small helpers

class Over:
    """the outside of a hair shell (or hat) seen from the middle of the head: where a ribbon on it lies"""
    def __init__(s, c, shell):
        from mathutils.bvhtree import BVHTree
        s.c = c; s.t = BVHTree.FromPolygons(np.asarray(shell.P).tolist(), [list(map(int, f)) for f in shell.F])
    def at(s, u, lift=0.):
        """points `lift` head heights outside it in the directions u"""
        u = K.unit(np.atleast_2d(u)); C = s.c.D.C; out = []
        for d in u:
            p, n, _, _ = s.t.ray_cast((C + d * 2 * s.c.k).tolist(), (-d).tolist()); r = np.linalg.norm(np.array(p) - C) if p is not None else 0.
            out.append(C + d * (max(r, s.c.head.radius(d[None])[0] * s.c.k) + lift * s.c.k))
        return np.array(out)


def grid_faces(n, m, closed=False): return [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(n - 1) for j in range(m if closed else m - 1)]


def outward(P, F, ctr):
    N = B.normals(P, F); return F if ((P - ctr) * N).sum() > 0 else [f[::-1] for f in F]


def soft_fluff(c, name, loop, r, count=7000, **kw):
    """K.fluff with a down that also sits down with a skirt"""
    s = K.fluff(c, name, loop, r, **kw)
    if s.W is None: s.W = np.asarray(s.B @ c.W)
    T = np.array([(f[0], f[i], f[i + 1]) for f in s.F for i in (1, 2)]); A = np.linalg.norm(np.cross(s.P[T[:, 1]] - s.P[T[:, 0]], s.P[T[:, 2]] - s.P[T[:, 0]]), axis=1).sum() / 2
    q = B.Shell(s.P, s.F, sp.csr_matrix((len(s.P), len(c.P)))); q.W = s.W
    if getattr(s, 'sit', None) is not None: q.sit = s.sit
    B.fur(c, name + '_down', q, count / A, .0095, .0020, flow=(.1, .1, -.3), lift=.55, curl=1., vary=.4, mat=WHITEFUR(), clump=.5, soft=.8); return s


def stud(k, p, n, r, mat, over, turn=0.): P, F = lathe([(r * 1.12, -.1 * r), (r * 1.06, r * .20), (.10 * r, r * .92)], 4, frame(n, turn if np.ndim(turn) else None), p); k.add(P, F, mat, over=over)          # a pyramid


def flat_chest(c, also=None, amount=.0042, x=.076, z=.453, r=.024):
    """push() for garment(): takes away the two small swellings the body mesh has on the chest (places in body heights)"""
    h = c.height; return lambda P, N: (0 if also is None else also(P, N)) - amount * sum(np.exp(-((P[:, 0] - sg * x * h) ** 2 + (P[:, 2] - z * h) ** 2) / (r * h) ** 2) for sg in (1, -1)) * (P[:, 1] < 0)


def set_groups(o, W):
    """replaces all bone weights of a finished object"""
    o.vertex_groups.clear(); B.set_weights(o, W, B.base().order)


def still(c, W):
    """the cloth round an armhole goes with the shoulder and no longer with the upper arm"""
    b = B.base(); W = np.array(W, np.float32)
    for x in 'LR': i = [k for k in B._desc(b, 'upperarm01.' + x)]; W[:, b.idx['shoulder01.' + x]] += W[:, i].sum(1); W[:, i] = 0
    return W


def doll_arms(c, t, v, mat, holes, R=.049, cut=.100, near=.035):
    """arms set in like a doll's: the sleeve of shirt t ends in a ball round the shoulder joint inside the armhole of waistcoat v, so it can turn anywhere and neither folds nor tears; round it the shirt closes
    the armhole. The waistcoat's edge (holes: its trims) stays with the shoulder. R: the ball, cut: where along the upper arm it begins (metres), near: how much shirt is kept round the neck"""
    b = B.base(); PP, FF, WW, UV, n0 = [], [], [], [], 0; set_groups(v.obj, still(c, np.asarray(v.B @ c.W))); [set_groups(h.obj, still(c, np.asarray(h.B @ c.W))) for h in holes]
    def add(P, F, W, uv): nonlocal n0; PP.append(P); FF.extend([[int(i) + n0 for i in f] for f in F]); WW.append(W); UV.append(uv); n0 += len(P)
    for x in 'LR':
        j, e = c.j('upperarm01.' + x), c.j('lowerarm01.' + x); ax = K.unit(e - j); up = [k for k in B._desc(b, 'upperarm01.' + x)]; q = B.Shell(t.P.copy(), t.F, t.B.copy()); q.clip((q.P - j) @ ax - cut)
        g = q.edges(); m = sp.csr_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), (len(q.P),) * 2); lab = sp.csgraph.connected_components(m, False)[1]; k = lab[np.argmin(np.linalg.norm(q.P - c.j('wrist.' + x), axis=1))]; q.F = [f for f in q.F if lab[f[0]] == k]; q.compact()
        W = np.asarray(q.B @ c.W); W[:, b.idx['upperarm01.' + x]] += 1 - W[:, up].sum(1); o = np.setdiff1d(np.arange(W.shape[1]), up); W[:, o] = 0; l = min(B.self_boundary(q.F), key=lambda l: abs(((q.P[l] - j) @ ax).mean() - cut)); l = np.array(l); m = len(l)
        r0 = q.P[l] - j - cut * ax; c0 = r0.mean(0); d0 = r0 - c0; h = np.r_[np.linspace(cut, 0, 13)[1:], -R * np.sin(np.linspace(0, math.pi / 2, 10)[1:-1])]; rings = []; u = K.unit(d0 - (d0 @ ax)[:, None] * ax)
        for z in h: a = smoothstep(cut, .012, z); rings.append(j + z * ax + c0 * (1 - a) + (d0 * (1 - a) + u * R * a if z >= 0 else u * math.sqrt(R * R - z * z)))
        n = len(q.P); X = np.concatenate([q.P, *rings, (j - R * ax)[None]]); I = np.r_[l[None], n + np.arange(len(h) * m).reshape(-1, m)]; F = [[int(I[i, k]), int(I[i, k - 1]), int(I[i + 1, k - 1]), int(I[i + 1, k])] for i in range(len(h)) for k in range(m)] + [[int(I[-1, k]), int(I[-1, k - 1]), len(X) - 1] for k in range(m)]
        Wr = np.zeros((len(X) - n, W.shape[1]), np.float32); a = np.r_[np.repeat(smoothstep(cut, .03, h), m), 1.][:, None]; Wr[:] = W[l][np.r_[np.tile(np.arange(m), len(h)), 0]] * (1 - a); Wr[:, b.idx['upperarm01.' + x]] += a[:, 0]
        top = np.argmax(np.asarray(t.B @ c.bone_w('upperarm01.' + x)).ravel()); s = B.Shell(X, q.F + F, sp.vstack([q.B] + [t.B[top]] * (len(X) - n))); add(s.P, s.F, np.concatenate([W, Wr]), B.cyl_uv(c, s))
        l = v.loops['shoulder.' + x].resample(64, 14); Wl = still(c, np.asarray(l.B @ c.W)); y = l.P.mean(0); out = K.unit(l.N.mean(0)); y = y + out * .012; a = np.linspace(0, 1, 9)[1:]          # the shirt inside the armhole
        rows = [l.shift(-.007, .010).P, l.shift(-.0055, .002).P] + [(l.P - l.N * .0055) * (1 - r) + y * r + out * .010 * math.sin(math.pi * r) for r in a[:-1]]; X = np.concatenate(rows + [y[None]]); k = len(rows); F = B_grid(k, 64) + [[(k - 1) * 64 + i, (k - 1) * 64 + (i + 1) % 64, len(X) - 1] for i in range(64)]
        F = F if (B.normals(X, F) @ out).sum() > 0 else [f[::-1] for f in F]; r = np.r_[0, 0, a[:-1]]; Wm = Wl.mean(0); add(X, F, np.concatenate([Wl * (1 - q_) + Wm * q_ for q_ in r] + [Wm[None]]), np.concatenate([X[f][:, 1:] for f in F]))
    d = np.minimum(cKDTree(v.loops['neck'].P).query(t.P)[0], cKDTree(t.loops['neck'].P).query(t.P)[0]); keep = (d < near) | (t.P[:, 2] > v.loops['neck'].P[:, 2].max()); keep &= np.asarray(t.B @ (c.bone_w('upperarm01.L') + c.bone_w('upperarm01.R'))).ravel() < .3
    k = np.cumsum([0] + [len(f) for f in t.F]); sel = [i for i, f in enumerate(t.F) if keep[f].any()]; s = B.Shell(t.P.copy(), [t.F[i] for i in sel], t.B.copy()); s.compact(); add(s.P, s.F, np.asarray(s.B @ c.W), np.concatenate([t.uv[k[i]:k[i + 1]] for i in sel]))
    old = t.obj; name = old.name; c.extras.remove(old); bpy.data.objects.remove(old); t.obj = B.make_object(c, t.name, np.concatenate(PP), FF, W=np.concatenate(WW), mat=mat, uv=np.concatenate(UV)); return t


def arm_edges(c, g, mat, w, thick): return [B.trim(c, 'armhole' + x, g.loops['shoulder.' + x].resample(64, 10), w, thick, mat, 'tube', lift=.0025, along=w * .3) for x in 'LR']


def B_grid(n, m): return [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(n - 1) for j in range(m)]


def dress_up(c, shirt, vest, *layers, sink=.006):
    """finish(), but the sleeves run 5 cm further under the waistcoat, so that no cut edge shows when an arm reaches forward, and lie a little deeper there, so that they don't push through it"""
    d = shirt.normals() * (sink * smoothstep(.004, .016, np.asarray(shirt.B @ vest.field).ravel()))[:, None]; me = shirt.obj.data
    for q in ([me.vertices] + [x.data for x in (me.shape_keys.key_blocks if me.shape_keys else [])]): f = np.zeros(3 * len(d), np.float32); q.foreach_get('co', f); q.foreach_set('co', (f - d.ravel()).astype(np.float32))
    me.update(); finish(c, vest, *layers); P_.tuck(shirt, vest, *layers[:1], margin=.050); c.hide_covered(shirt); return c


def lap(c, W):
    """matrices (n, 3, 3) and the hip point of base.sit_drape(): how points with the weights W turn when both thighs are lifted by 88 degrees"""
    b = B.base(); W = np.asarray(W) / np.asarray(W).sum(1, keepdims=True); w = W[:, sorted({i for x in 'LR' for i in B._desc(b, 'upperleg01.' + x)})].sum(1)[:, None, None]; t = math.radians(88); R = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    A = np.asarray(c.arm.data.bones['upperleg01.L'].matrix_local)[:3, :3]; return w * (A @ R @ A.T) + (1 - w) * np.eye(3), c.j('upperleg01.L') * [0, 1, 1]


class Sewn:
    """embroidery on a skirt: takes P_.snowflake's pieces and lets every point follow the cloth under it, also when the skirt sits"""
    def __init__(s, c, name, sk, lift=.0025): s.c, s.name, s.sk, s.lift, s.V, s.F, s.n = c, name, sk, lift, [], [], 0
    def add(s, P, F, mat, over=None): s.mat = mat; s.F += [[int(v) + s.n for v in q] for q in F]; s.V.append(np.asarray(P, float)); s.n += len(P)
    def done(s):
        sk = s.sk; P = np.concatenate(s.V); d, i = cKDTree(sk.P).query(P, k=4); w = 1 / (d + 1e-4) ** 2; w = (w / w.sum(1, keepdims=True))[..., None]; at = lambda A: (np.asarray(A)[i] * w).sum(1); M, h0 = lap(s.c, sk.W); Y = np.einsum('nij,nj->ni', M, sk.sit - h0) + h0; N, N1 = K.unit(at(sk.normals())), K.unit(at(B.normals(Y, sk.F))); h = ((P - at(sk.P)) * N).sum(1)[:, None]
        T = P - h * N - at(sk.P); W = at(sk.W).astype(np.float32); M1, _ = lap(s.c, W); Z = at(Y) + np.einsum('nij,nj->ni', M1, T) + (np.maximum(h, 0) + s.lift) * N1; o = B.make_object(s.c, s.name, P, s.F, W=W, mat=s.mat); B._sit_key(o, P, np.linalg.solve(M1, (Z - h0)[..., None])[..., 0] + h0); return o


# slim() and knees(): the same as in people_b.py
def slim(c, g, z, k=.55):
    """the legs of tights are drawn thinner above height z, where a skirt hides them: bent knees would push through the cloth"""
    P = g.P; t = smoothstep(z - .030, z + .010, P[:, 2]) * (1 - k); d = np.zeros_like(P); a, b, e = c.j('upperleg01.L'), c.j('lowerleg01.L'), c.j('foot.L')
    for sg in (1, -1):
        zz = [e[2], b[2], a[2]]; m = P[:, 0] * sg > 0; C = np.stack([sg * np.interp(P[:, 2], zz, [e[0], b[0], a[0]]), np.interp(P[:, 2], zz, [e[1], b[1], a[1]])], 1); d[m, :2] = ((C - P[:, :2]) * t[:, None])[m]
    g.P = P + d; me = g.obj.data
    for q in ([me.vertices] + [x.data for x in (me.shape_keys.key_blocks if me.shape_keys else [])]): f = np.zeros(3 * len(P), np.float32); q.foreach_get('co', f); q.foreach_set('co', (f + d.ravel()).astype(np.float32))
    me.update(); return g


def knees(c, s, r=.067, back=.016):
    """a seated skirt gets room for the knees, also when they point a little outwards, and its back edge lies on the seat instead of in the cushion (r, back: metres at a height of
    1.12). Works on the shape `sit` as it stands after skinning, thighs lifted by 88 degrees like in base.sit_drape()"""
    from scipy.spatial import cKDTree
    b = B.base(); u = c.height / 1.12; hip, kn = c.j('upperleg01.L'), c.j('lowerleg01.L'); W = s.W / s.W.sum(1, keepdims=True); w = W[:, sorted({i for x in 'LR' for i in B._desc(b, 'upperleg01.' + x)})].sum(1); t = math.radians(88); R = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]]); h = hip * [0, 1, 1]
    A = np.asarray(c.arm.data.bones['upperleg01.L'].matrix_local)[:3, :3]; R = A @ R @ A.T; K_ = w[:, None, None] * R + (1 - w)[:, None, None] * np.eye(3); Y = np.einsum('nij,nj->ni', K_, s.sit - h) + h
    v = R @ (kn - hip); kx = max(abs(kn[0]), abs(hip[0])) + .016 * u; t = np.clip(((Y - hip)[:, 1:] @ v[1:]) / (v[1:] @ v[1:]), .4, 1.); q = Y - np.stack([np.clip(Y[:, 0], -kx, kx), hip[1] + t * v[1], hip[2] + t * v[2]], 1); d = np.linalg.norm(q, axis=1)          # one soft lap from knee to knee
    Y = Y + q / np.maximum(d, 1e-6)[:, None] * (np.log1p(np.exp(np.clip((r * u - d) / .008, -30, 30))) * .008 * smoothstep(-1., -.2, q[:, 2] / (r * u)))[:, None]
    seat = np.percentile(Y[Y[:, 1] > hip[1] + .02, 2], 5); m = smoothstep(hip[1] - .02, hip[1] + .06, Y[:, 1]) * smoothstep(seat + .06, seat + .01, Y[:, 2]); Y[:, 2] += back * u * m
    Y = np.linalg.solve(K_, (Y - h)[..., None])[..., 0] + h; s.sit = Y; q = s.obj.data.shape_keys.key_blocks['sit']; q.data.foreach_set('co', Y.astype(np.float32).ravel()); t = cKDTree(s.P)
    for l in s.loops.values(): l.sit = (Y - s.P)[t.query(l.P)[1]]
    return s


# ---------------------------------------------------------------- Mrs. Claus

def swirl_bun(c, name, u, r, mat, lift=.60, strands=5, twist=2.6, squash=.84, depth=.17, lean=(0, .25, 0), n=(44, 96)):
    """a big soft twisted bun: fat strands that wind up to its tip. u: direction from the middle of the head, r and lift (of its middle, in r) in head heights"""
    u = K.unit(np.array(u, float)); at = c.D.C + u * (c.head.radius(u[None])[0] + lift * r) * c.k; M = frame(u + np.array(lean)); t, a = np.meshgrid(np.linspace(.015, math.pi - .015, n[0]), np.linspace(0, 2 * math.pi, n[1], endpoint=False), indexing='ij'); v = np.abs(np.cos(strands / 2 * a + twist * t)); g = v ** .62; q = smoothstep(.0, .45, t); g = g * q + (1 - q)
    R = r * c.k * (1 - depth * (1 - g)); X = np.stack([R * np.sin(t) * np.cos(a), R * np.sin(t) * np.sin(a), R * squash * np.cos(t) * np.where(np.cos(t) > 0, 1.06, 1)], -1).reshape(-1, 3) @ M.T + at; F = outward(X, grid_faces(n[0], n[1], True) + [list(range(n[1])), [(n[0] - 1) * n[1] + j for j in range(n[1])][::-1]], at)
    W = np.zeros((len(X), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; w = ((strands / 2 * a + twist * t) / math.pi + .5).ravel(); uv = np.stack([(w % 1), t.ravel() / 3.1416], 1); far = lambda q: np.stack([np.where(np.ptp(q[:, 0]) > .5, q[:, 0] + (q[:, 0] < .5), q[:, 0]), q[:, 1]], 1)
    B.make_object(c, name, X, F, W=W, mat=mat, uv=np.concatenate([far(uv[f]) for f in F]), attrs={'tip': (1 - t / math.pi).ravel() * .8, 'rnd': (np.floor(w) * .37) % 1, 'groove': (1 - g).ravel()}); return at, M


def kerchief(c, over, mat, top=62., back=.26, half=.105, knot=-13.):
    """a folded kerchief over the hair: from the nape behind the ears to a knot with two ears above the forehead. top: elevation of its middle in front"""
    H = c.k; t0 = K.ball_dir(0., top); x = np.array([1., 0, 0]); a = np.radians(np.linspace(-184, 184, 115)); u = np.cos(a)[:, None] * t0 + np.sin(a)[:, None] * x + back * (np.sin(a) ** 2)[:, None] * np.array([0, 1., 0]) + (1 - np.cos(a))[:, None] ** 2 * .10 * np.array([0, 1., .3]); u = K.unit(u); T = K.unit(np.gradient(u, axis=0)); S = K.unit(np.cross(u, T)); w = half * (.50 + .50 * smoothstep(1.75, .35, np.abs(a))); m = 15; v = np.linspace(-1, 1, m); G_ = []
    for i in range(len(a)):
        d = u[i] + S[i] * (np.tan(w[i] * 1.6) * v)[:, None]; fold = .010 * np.cos(v * 5.2 + .7 * np.sin(a[i] * 3)); l = np.where(np.abs(v) > .99, -.012, .016 * (1 - np.abs(v) ** 5) + .006 + fold * (1 - v ** 2)); G_.append(over.at(d, 0.) + K.unit(d) * (l * H)[:, None])
    X = np.array(G_); X = X.reshape(-1, 3); C = B._smoother(P_._grid(len(a), m)); keep = np.tile(np.abs(v) > .99, len(a))
    for _ in range(4): X = np.where(keep[:, None], X, .4 * X + .6 * (C @ X))
    F = outward(X, grid_faces(len(a), m), c.D.C); k = Kit(c, 'kerchief'); k.add(X, F, mat, 'head')
    j = np.argmin(np.abs(a - math.radians(knot))); at = over.at(u[j], .045)[0]; up = u[j]; Mx = frame(up, x); P, F = ball((0, 0, 0), .058 * H, 20, (1.20, 1.02, .92)); k.add(P @ Mx.T + at, F, mat, 'head')
    for sg, L, tw in ((1, .235, .10), (-1, .215, -.06)):
        q = np.linspace(0, 1, 15); d = K.unit(Mx @ np.array([sg * .80, -.10 + tw, .62])); side = Mx @ np.array([sg * .55, -.12, -.30]); pts = at + (d[None] * q[:, None] * L + side[None] * (q ** 2)[:, None] * L * .62) * H; r = (.022 + .066 * np.sin(np.pi * np.clip(q * .86 + .06, 0, 1)) ** .85) * H * np.where(q > .97, .55, 1); P, F = tube(pts, r, 14, flat=.34, up=Mx @ np.array([0, -1., .15])); k.add(P, F, mat, 'head')
    k.done(); return u, a


def cat_glasses(c, mat, gem=None, x=.205, z=-.040, rx=.166, rz=.160, wing=.030, wire=.0092, clear=.014, tilt=.05):
    """big cat-eye spectacles in front of the eyes: one gentle curve that touches neither lashes nor cheeks"""
    H = c.k; h = c.head; f = h.f; a = np.linspace(0, 2 * math.pi, 72, endpoint=False); ca, sa = np.cos(a), np.sin(a); g = np.exp(-((a - .66) / .56) ** 2); U = x + rx * np.sign(ca) * np.abs(ca) ** .92 + wing * g ** 1.4 * .9; V = z + rz * np.where(sa > 0, .94 * sa, sa) + wing * g ** 1.4 * .95
    q = np.concatenate([np.stack([x + (U - x) * s, z + (V - z) * s], 1) for s in (1.04, .9, .7, .45, .2)]); q = q[q[:, 0] > .02]; ys = h.front(q)[:, 1]; e, _, _, _ = h.eyes['L']; r = f['eye_r'] * 1.10; d2 = (q[:, 0] - e[0]) ** 2 + (q[:, 1] - e[2]) ** 2; ys = np.minimum(ys, np.where(d2 < r * r, e[1] - np.sqrt(np.maximum(r * r - d2, 0)), 9)); A = np.stack([np.ones(len(q)), q[:, 0] ** 2], 1); b = float(np.clip(np.linalg.lstsq(A, ys, rcond=None)[0][1], .15, .75)); y0 = (ys - b * q[:, 0] ** 2 + tilt * (q[:, 1] - z)).min() - clear; Y = lambda u, v: y0 + b * u ** 2 - tilt * (v - z)
    k = Kit(c, 'glasses'); ends = {}
    for sg in (1, -1):
        L = c.put(np.stack([sg * U, Y(U, V), V], 1)); w = wire * H * (1 + .35 * np.clip(sa, 0, 1) + .45 * g); k.add(*tube(L, w, 10, True, .75, up=(0, -1, 0)), mat, 'head'); m = len(L); i = np.argmax(U + .55 * V); j = np.argmin(U + .35 * np.abs(V - z - .05)); ends[sg] = L[i], L[j]
        if gem:
            for s, rr in ((0, .0105), (-3, .0080), (3, .0080)): o = L[(i + s) % m] + np.array([0, -wire * 1.05 * H, 0]); P, F = ball(o, rr * H, 12, (1, .7, 1)); k.add(P, F, gem, 'head')
        el = lambda az: 2 - (az - 60) * .16; side = [ends[sg][0] + [-sg * .004 * H, .004 * H, 0], *(K.spot(c, sg * q_, el(q_) + 3, l) for q_, l in ((50, .060), (62, .052), (76, .044), (90, .030), (101, .010)))]; k.add(*tube(spline(side, 30), wire * .85 * H, 8), mat, 'head')
    p, q = ends[1][1], ends[-1][1]; zb = (p[2] - c.D.C[2]) / H; n = h.front(np.array([[0., zb + .012]]))[0]; k.add(*tube(spline([p, c.put(np.array([0, min(n[1] - .020, Y(0, zb)), zb + .022])), q], 20), wire * 1.05 * H, 9), mat, 'head'); return k.done()


def candy_cane(c, at, d, L, r, name='cane'):
    """a striped stick through the bun; d: its direction, the crook at the upper end"""
    d = K.unit(np.array(d, float)); s = K.unit(np.cross(d, [0, 1., 0])); R = r * 3.4; q = np.linspace(0, math.pi * 1.08, 16)[1:]; top = at + d * L * .56; C = np.concatenate([at - d * L * .62 + d[None] * np.linspace(0, L * 1.18, 26)[:, None], top + s * R - s[None] * R * np.cos(q)[:, None] + d[None] * R * np.sin(q)[:, None]]); C = spline(C, 90)
    n, m = 90, 18; rr = r * np.sqrt(np.clip(1 - np.clip((np.abs(np.arange(n) - (n - 1) / 2) - (n - 1) / 2 + 2.2) / 2.3, 0, 1) ** 2, .05, 1)); X, F = tube(C, rr, m); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; W = np.zeros((len(X), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1
    m_, nt, p = B._mat('sugarstick'); g = B.G(nt); v = g('ShaderNodeSeparateXYZ', g('ShaderNodeUVMap', uv_map='UVMap'), out=1); f_ = g('ShaderNodeMapRange', g.m('ABSOLUTE', g.m('SUBTRACT', g.m('FRACT', v), .5)), .225, .245, 1., 0.); g.set(p, Base_Color=g.mix(f_, (.88, .85, .80), (.62, .012, .018)), Roughness=.25, Coat_Weight=.8)
    uv = [np.array([[0, l[q // m] / (r * 5.6) + (q % m) / m + (1 if (q % m == 0 and max(x % m for x in f) == m - 1) else 0)] for q in f]) if len(f) == 4 else np.zeros((len(f), 2)) for f in F]; return B.make_object(c, name, X, F, W=W, mat=m_, uv=np.concatenate(uv))


def dots(name, a, b_, size, r=.32):
    """printed dots in even rows (needs no UVs)"""
    m, nt, p = B._mat(name); g = B.G(nt); v = g('ShaderNodeTexVoronoi', inp={'Vector': g.attr('rest'), 'Scale': 1 / size, 'Randomness': .12}); n = g.noise(g.attr('rest'), 420., 2.); g.set(p, Base_Color=g.mix(g('ShaderNodeMapRange', v, r - .03, r + .03, 1., 0.), a, b_), Roughness=.8, Sheen_Weight=.35, Specular_IOR_Level=.25, Normal=g.bump(n, .0008, .6)); return m


CLAUS_BEAN = ((-.34, .56), (-.20, .80), (-.06, .96), (.08, 1.00), (.22, .93), (.38, .88), (.55, .85), (.70, .80), (.84, .70), (.94, .56), (1.02, .43), (1.12, .37), (1.5, .35))


def mrs_claus():
    """the guitarist: silver hair twisted into a big bun with a candy cane through it, a dotted kerchief with a knot, cat-eye spectacles, a red velvet frock with white fur,
    a studded black leather waistcoat, striped stockings and buckled boots; one raspberry-red lock"""
    hc = (.50, .50, .56); c = kid('mrs_claus', dict(height=1.47, head=.335, hip=.248, belly_w=.150, belly_d=.132, chest=.80, bean=CLAUS_BEAN, shoulder_x=.096, shoulder_drop=.046, hip_x=.060, arm=.368, arm_r=.0385, wrist_r=.0265, leg_r=.054, shin_r=.043, hand=.114, finger_r=.0098, ankle=.050),
        dict(w=1.05, skull=.96, cheek=.302, cheek_x=.232, cheek_z=-.208, chin=.205, eye_r=.150, eye_x=.202, eye_z=-.036, nose=.044, nose_z=-.152, mouth_z=-.302, mouth_w=.150, mouth_curve=.066, line=.020, ear='round', ear_len=.13, ear_w=.16, ear_up=4, ear_z=-.07, brow_z=.205, brow_x=.205, blush=1.10, apple=.018, lid=51.), 'rosy', 'teal', scalp=tuple(v * .8 for v in hc), nails=B.simple('varnish', (.55, .010, .022), .22, coat=1.)); H = c.HH; hz = c.hz; w = hz + .150
    m = K.soft_hair('hair', hc, (.78, .78, .83), lines=6, rough=.60, spec=.20, sheen=.30); red = B.cloth('velvet', (.47, .010, .018), 'velvet'); le = B.leather('leather', (.020, .016, .019), .34)
    # clothes
    t = B.garment(c, 'bodice', [('elbow', .030), ('hem', w - hz - .05), ('neck', .004)], .012, red, loosen=10, folds=.003, push=puffed(c, 'arm', .020, .20, .16, .003)); sk = P_.skirt(c, 'skirt', w, hz - .088, .54, .016, waves=.016, n_waves=11, mat=red, over=t); pe = P_.skirt(c, 'petticoat', hz + .02, hz - .106, .48, .008, waves=.014, n_waves=17, mat=B.cloth('petticoat', (.84, .79, .70), 'cotton')); knees(c, sk, .073); knees(c, pe, .064)
    soft_fluff(c, 'hemfur', sk.loops['hem'], .027, 9000); [soft_fluff(c, 'cuff' + x, t.loops['elbow.' + x], .022, 2500, along=.004) for x in 'LR']; B.trim(c, 'collar', t.loops['neck'], .012, .009, red, 'tube', along=.004)
    v = B.garment(c, 'vest', [('shoulder', -.012), ('hem', w - hz - .022), ('vneck', (c.j('neck01')[2] + .02 - w + .02, .080))], .012, le, loosen=10, over=t, push=flat_chest(c, x=.070, z=.50)); B.trim(c, 'vestedge', v.loops['neck'], .009, .007, le, 'tube', along=.004); armholes(c, v, le, .009, .007)
    k = Kit(c, 'studs'); l = v.loops['neck'].resample(34).shift(.004, .022); T_ = np.roll(l.P, -1, 0) - l.P; [stud(k, l.P[i], l.N[i], .0098, SILVER(), v, T_[i] + np.cross(l.N[i], T_[i])) for i in range(34)]; f = Front(v); fb = c.j('upperarm01.L')[2]
    q = f.at(.112, fb - .105); holly(k, q[0] + q[1] * .006, q[1], .050, over=v); q = f.at(-.114, fb - .100); star(k, q[0] + q[1] * .004, q[1], .027, GOLD(), None, over=v)
    zb = w + .60 * (fb - w); q = f.at(0, zb, True); star(k, q[0] + q[1] * .004, q[1], .078, SILVER(), None, over=v)
    for i in range(20): a = i * math.pi / 10; q = f.at(.108 * math.cos(a), zb + .108 * math.sin(a), True); stud(k, q[0], q[1], .0072, SILVER(), v)
    k.done(); be = B.trim(c, 'belt', B.ring(c, sk, z=w - .026), .023, .009, B.leather('belt', (.020, .015, .014), .30), 'band', lift=.003); fr = Front(be, sk); k = Kit(c, 'buckle'); q = fr.at(0, w - .026); star(k, q[0] + q[1] * .005, q[1], .056, GOLD(), None, over=be); k.done(); lb = B.ring(c, sk, z=w - .026).resample(30).shift(.012); k = Kit(c, 'beltstuds'); [stud(k, lb.P[i], lb.N[i], .0070, SILVER(), be) for i in range(30) if lb.P[i][1] > 0 or abs(lb.P[i][0]) > .06]; k.done()
    k = Sewn(c, 'embroidery', sk); thread = B.cloth('thread', (.86, .81, .72), 'cotton'); n_ = len(sk.P); a = np.arange(11) * 2 * math.pi / 11; N = sk.normals(); lo = sk.loops['hem'].P[:, 2].mean(); zs = lo + .098
    for i, q in enumerate(a):
        z = zs + (.012 if i % 2 else -.012); m_ = np.abs(sk.P[:, 2] - z) < .02; X = sk.P[m_]; j = np.argmax(X[:, 0] * math.sin(q) - X[:, 1] * math.cos(q) - 4 * np.abs(X[:, 2] - z) - .6 * np.abs(X[:, 0] * math.cos(q) + X[:, 1] * math.sin(q))); P_.snowflake(k, X[j] + N[m_][j] * .0015, N[m_][j], .036 if i % 2 else .027, .0026, thread, sk)
    k.done()
    ti = P_.tights(c, B.cloth('tights', (.50, .012, .020), 'knit', (.82, .77, .69), stripes=.021)); slim(c, ti, hz - .112, .6); bt = K.boots(c, 'boots', B.leather('boot', (.022, .016, .016), .28), B.leather('sole', (.42, .016, .020)), shaft=.040, toe=1.0, step=.0040)
    for x in 'LR':
        st = B.trim(c, 'strap' + x, bt.loops['ankle.' + x], .0105, .006, B.leather('strap', (.30, .010, .016), .3), 'band', along=-.016); q = Front(st).at(c.j('foot.' + x)[0], st.P[:, 2].mean()); k = Kit(c, 'bootbuckle' + x); a = np.linspace(0, 6.2832, 24, endpoint=False); e = lambda v: np.sign(v) * np.abs(v) ** .45; P, F = tube(np.stack([e(np.cos(a)) * .0165, e(np.sin(a)) * .0155, 0 * a + .004], 1) @ frame(q[1]).T + q[0], .0036, 8, True); k.add(P, F, GOLD(), over=st); k.done(); B.trim(c, 'boottop' + x, bt.loops['ankle.' + x], .008, .007, le, 'tube', along=-.002)
    # hair
    line = {0: 44, 20: 42, 40: 34, 58: 15, 70: 2, 88: 2, 100: -14, 114: -34, 135: -44, 180: -47}; bun = K.ball_dir(180, 66); hs = K.hair_shell(c, 'hair', line, m, .060, grooves=22, depth=.42, centre=(180, 66), scallop=1.5, edge=4.); c.paint(scalp_shade(c, {k: v + (6 if k > 90 else 0) for k, v in line.items()}, 3.)); ov = Over(c, hs); at, Mb = swirl_bun(c, 'bun', bun, .225, m)
    S = lambda *q: K.spot(c, *np.array(q, float).T); L = [S((-16, 58, .03), (2, 54, .085), (22, 45, .090), (41, 33, .060), (54, 20, .028)), S((-12, 64, .03), (12, 61, .080), (36, 52, .090), (56, 38, .070), (68, 22, .035)), S((-17, 57, .03), (-28, 51, .075), (-42, 40, .075), (-55, 27, .050), (-63, 16, .025)), S((-22, 63, .03), (-38, 57, .070), (-55, 44, .080), (-68, 28, .045))]; R = [.092, .088, .090, .080]; L += [S((-15, 56, .015), (0, 50, .040), (18, 43, .046), (36, 32, .034), (50, 20, .016)), S((-19, 55, .015), (-30, 47, .040), (-44, 34, .040), (-57, 19, .020))]; R += [.074, .072]
    for sg in (1, -1): L += [S((sg * 70, 36, .03), (sg * 73, 20, .046), (sg * 74, 4, .036), (sg * 70, -9, .026), (sg * 62, -13, .034)), S((sg * 80, 32, .02), (sg * 86, 17, .040), (sg * 86, 4, .034), (sg * 80, -5, .022))]; R += [.058, .060]
    K.clumps(c, 'fringe', L, np.array(R) * H, m, flat=[.60, .55, .60, .55, .55, .55, .62, .55, .62, .55], root=.60, tip=1.9); rs = K.soft_hair('streak', (.50, .012, .055), (.74, .05, .12), lines=6, rough=.6, spec=.2, sheen=.3); K.clumps(c, 'streak', [S((-14, 61, .05), (7, 58, .112), (29, 49, .118), (49, 36, .090), (62, 21, .050))], .050 * H, rs, flat=.60, root=.6, tip=1.9)
    kerchief(c, ov, dots('kerchief', (.56, .010, .018), (.90, .86, .80), .034)); candy_cane(c, at + np.array([0, -.02, .02]) * H, (.78, -.12, .60), .46 * H, .026 * H)
    # face
    K.brows(c, K.soft_hair('brow', (.36, .355, .39), (.52, .52, .56), lines=4, rough=.7, spec=.1), .024, .090, tilt=8., arch=.024, flat=.60); K.lash_line(c, CLASH(), .062, flicks=2); cat_glasses(c, B.simple('frame', (.34, .008, .030), .20, coat=1.), GOLD()); k = Kit(c, 'earrings')
    for x, sg in (('L', 1), ('R', -1)):          # a ball in the lobe, a small ring, a star
        E = c.hmesh.P[c.hmesh.ear[x][0]]; low = E[np.abs(np.abs(E[:, 0]) - .556) < .012]; q = low[np.argsort(low[:, 2])[:4]].mean(0); at = q + np.array([sg * .010, -.004, -.078]); n = np.array([sg * .5, -1, 0]) / 1.118; T_ = np.array([-n[1], n[0], 0]) * sg
        while c.head.sdf(at + np.array([-T_ * .046 + [0, 0, .015], 0 * T_, -T_ * .030 + [0, 0, -.04]])).min() < .006: at = at + [sg * .003, 0, 0]
        P, F = ball(c.put(q + [0, 0, .005]), .0165 * H, 14); k.add(P, F, GOLD(), 'head'); w = np.linspace(0, 2 * math.pi, 20, endpoint=False); up, lo = q - [0, 0, .008], at + [0, 0, .044]; P, F = tube(c.put((up + lo) / 2 + (up - lo) / 2 * np.cos(w)[:, None] + T_ * .011 * np.sin(w)[:, None]), .0040 * H, 8, True); k.add(P, F, GOLD(), 'head'); star(k, c.put(at), n, .050 * H, GOLD())
    k.done(); hd = c.hand; a, b = c.j('finger4-1.L'), c.j('finger4-2.L'); d = K.unit(b - a); q = np.linspace(0, 6.2832, 24, endpoint=False); k = Kit(c, 'ring'); P, F = tube((np.stack([np.cos(q), np.sin(q), 0 * q], 1) * hd.fr[3] * 1.05) @ frame(d).T + a + (b - a) * .55, .0026, 8, True); k.add(P, F, GOLD(), 'finger4-1.L'); k.done(); return dress_up(c, t, v, bt, ti)


# ---------------------------------------------------------------- marzipan

def curl_paths(c, spots, size=.052, turns=1.15, lift=.030, seed=0):
    """fat round curls lying on the head like snails: spots [(azimuth, elevation, size factor)]"""
    rng = np.random.RandomState(seed); Q = []
    for az, el, s in spots:
        u = K.ball_dir(az, el); p = K.spot(c, az, el); n = K.unit(p - c.D.C); e1 = K.unit(np.cross([0, 0, 1.], n)); e2 = np.cross(n, e1); sg = 1 if az >= 0 else -1; t = np.linspace(0, 1, 9); a = rng.rand() * 6.3 + sg * t * 2 * math.pi * turns; r = size * s * (1 - .62 * t) * c.k; Q.append(p + (np.cos(a) * r)[:, None] * e1 + (np.sin(a) * r)[:, None] * e2 + n * ((lift + .026 * np.sin(t * 2.6)) * s * c.k)[:, None])
    return Q


def baker_cap(c, mat, band, button, z=.262, tilt=14., gap=.066, puff=.20, high=.335, lean=(.05, .035), panels=8, peak=.185):
    """a big soft baker-boy cap: a band, a puffed crown of eight panels with a button, a short curved peak"""
    H = c.k; sk = c.sk; n, r = 128, 30; br = sk.outline(n, tilt, c.D.C[2] + z * H, gap * H); c0 = br.mean(0); up = np.array([0, math.sin(math.radians(tilt)), math.cos(math.radians(tilt))]); d = br - c0; a = np.arange(n) * 2 * math.pi / n; seam = np.abs(np.cos(panels / 2 * a)) ** .35; P = []
    for i in range(r):
        t = i / (r - 1); th = t * math.pi * .5; w = (1 + puff * math.sin(min(1, t * 2.9) * math.pi / 2)) if t < .345 else (1 + puff) * math.cos(min(1., (t - .345) / .655) * math.pi / 2) ** .62; h = high * (-.06 * math.sin(min(1, t * 5) * math.pi) + 1.04 * math.sin(max(0, (t - .06) / .94) * math.pi / 2) ** 1.15); s = 1 - .055 * (1 - seam) * smoothstep(.03, .3, t); P.append(c0 + d * (max(w, .012) * s)[:, None] + up * (h * H) + np.array([lean[0], lean[1], -.25 * abs(lean[0])]) * H * 2 * h / high * .8)
    P = np.concatenate(P); F = grid_faces(r, n, True); s = P_._head_shell(c, P, F); s.smooth(3, .4, pin_edges=True); s.P[n:] = sk.out(s.P[n:], (gap + .005) * H)
    if (s.normals() * (s.P - s.P.mean(0))).sum() < 0: s.F = [f[::-1] for f in s.F]
    per = .60; uv = []; vv = np.repeat(np.arange(r) / (r - 1) * .30, n)
    for f in s.F: j = np.array(f) % n; q = j / n * per; q = np.where((j == 0) & (max(j) == n - 1), per, q); uv.append(np.stack([q, vv[f]], 1))
    s.obj = B.make_object(c, 'cap', s.P, s.F, W=s.W, mat=mat, uv=np.concatenate(uv)); l = B.Loop(br, s.normals()[:n], s.B[:n], s.W[:n]); s.line = (c0, up); s.brim = l; B.trim(c, 'capband', l, .024 * H, .020 * H, band, 'band', along=.004 * H)
    k = Kit(c, 'capbits'); top = s.P[-n:].mean(0); k.add(*ball(top + up * .004 * H, .034 * H, 16, (1, 1, .62)), button, 'head')
    q = np.linspace(-1, 1, 33); v = np.linspace(0, 1, 12); az = q * math.radians(58); i = (az / (2 * math.pi) * n) % n; i0 = i.astype(int); g = (i - i0)[:, None]; e = br[i0] * (1 - g) + br[(i0 + 1) % n] * g; sg = 1 if br[n // 4][0] > 0 else -1; o = K.unit(e - c0); T_, L_ = [], []
    for t in v: ln = peak * H * (1 - np.abs(q) ** 2.6) ** .55 * t; p = e + (np.array([0, -1., 0]) * .75 + o * .35) * ln[:, None] + up * (.004 * H) - up * (.30 * ln * (.55 + .45 * t) * (1 + .5 * q ** 2))[:, None]; T_.append(p)
    T_ = np.array(T_); X = T_.reshape(-1, 3); Fp = grid_faces(12, 33); N = B.normals(X, Fp); N = N if N[:, 2].mean() > 0 else -N; ed = np.maximum(np.abs(np.tile(q, 12)), np.repeat(v, 33)); th = (.016 * H * np.sqrt(np.clip(1 - ed ** 10, 0, 1)) + .002 * H)[:, None]; A, B_ = X + N * th, X - N * th; m = len(X); F1 = outward(A, Fp, A.mean(0) - [0, 0, 1.]); I = np.arange(m).reshape(12, 33); rim = np.r_[I[0], I[1:, -1], I[-1, -2::-1], I[-2:0:-1, 0]]; F2 = F1 + [[x + m for x in f[::-1]] for f in F1] + [[int(rim[j]), int(rim[(j + 1) % len(rim)]), int(rim[(j + 1) % len(rim)]) + m, int(rim[j]) + m] for j in range(len(rim))]
    W = np.zeros((2 * m, len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; Z = np.concatenate([A, B_]); B.make_object(c, 'peak', Z, F2, W=W, mat=mat, uv=np.concatenate([Z[f][:, [0, 1]] for f in F2])); k.done(); return s


def big_moustache(c, mat, r=.058):
    """a grand moustache whose ends curl up on the cheeks; it lies over the mouth and the middle of the smile shows below it"""
    K.moustache(c, mat, ((-.010, -.246, .012), (.040, -.250, .032), (.095, -.262, .038), (.160, -.262, .038), (.232, -.245, .034), (.294, -.206, .032), (.310, -.172, .032), (.286, -.154, .036), (.267, -.172, .042)), r, root=.86, belly=.30, tip=1.0, n=44)


def marzipan():
    """the solo cellist, a round baker: black curls under a big checked cap, a grand moustache, wine waistcoat with a watch chain, checked plus-fours, red socks"""
    hc = (.030, .017, .012); c = kid('marzipan', dict(height=1.12, hip=.222, belly_w=.180, belly_d=.156, belly_front=.008, chest=.84, bean=P_.SANTA_BEAN, shoulder_x=.100, hip_x=.060, arm=.374, arm_r=.041, wrist_r=.0285, leg_r=.060, shin_r=.044, hand=.122, finger_r=.0104),
        dict(w=1.13, d=1., cheek=.305, cheek_x=.250, cheek_z=-.190, chin=.21, eye_x=.222, eye_r=.152, eye_z=-.022, nose=.066, nose_z=-.142, nose_w=1.25, nose_out=.72, mouth_z=-.317, mouth_w=.112, mouth_curve=.072, line=.030, line_open=.018, tache=1, open=.82, muzzle=.028, ear_len=.27, ear_up=8., ear_w=.18, brow_z=.186, brow_x=.222, blush=1.05), 'caramel', 'hazel', scalp=hc); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, (.075, .042, .030), lines=5, rough=.60, spec=.24, sheen=.12); ck = lambda n: plaid(n, (.23, .135, .065), (.46, .31, .16), (.42, .030, .020), .044); wine = B.cloth('waist', (.20, .010, .028), 'velvet'); knit = B.cloth('knit', CREAM, 'knit', scale=1.1); rib = B.cloth('rib', CREAM, 'rib', scale=1.1)
    tr = legs(c, ck('checks'), 'knee', .012, up=.07, offset=.013, push=puffed(c, 'leg', .014, .42, .22), folds=.003); t = B.garment(c, 'rollneck', [('wrist', -.012), ('hem', .03), ('neck', .008)], .011, knit, loosen=8, folds=.002, push=flat_chest(c, amount=.006)); v = B.garment(c, 'waistcoat', [('shoulder', -.010), ('hem', .012), ('vneck', (.105, .055))], .014, wine, loosen=9, over=[t, tr], push=flat_chest(c, amount=.006)); edge = B.cloth('edge', (.085, .006, .014), 'velvet')
    for x in 'LR': B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .016, .008, rib, 'band', along=.010); l = tr.loops['knee.' + x]; l.P = l.P.mean(0) + (l.P - l.P.mean(0)) * [.93, .93, 1]; l.W = np.zeros((len(l.P), len(B.base().order)), np.float32); l.W[:, B.base().idx['lowerleg01.' + x]] = 1; B.trim(c, 'knee' + x, l, .017, .010, B.cloth('kneeband', (.13, .070, .035), 'felt'), 'band', along=.006)
    B.trim(c, 'rollcollar', t.loops['neck'], .021, .013, rib, 'band', along=.006); holes = arm_edges(c, v, edge, .0092, .0070); B.trim(c, 'vhem', v.loops['hem'], .009, .006, edge, 'tube', along=.005); B.trim(c, 'vneck', v.loops['neck'], .008, .006, edge, 'tube', along=.004); placket(c, v, edge, hz + .018, hz + .262, .005); buttons(c, 'buttons', np.linspace(hz + .050, hz + .240, 5), (v,), GOLD(), .0125, holes=False); f = Front(v)
    Q = spline([f.at(x, z)[0] + f.at(x, z)[1] * .006 for x, z in ((.012, hz + .098), (.035, hz + .068), (.064, hz + .064), (.092, hz + .090))], 44); k = Kit(c, 'chain')
    for i in range(0, 43): a, b = Q[i], Q[i + 1]; d = b - a; q = np.linspace(0, 6.2832, 12, endpoint=False); P, F = tube(a + (np.stack([np.cos(q) * .75, np.sin(q) * .50, 0 * q], 1) * np.linalg.norm(d) * 1.05) @ frame([0, -1, 0] if i % 2 else [0, -.3, 1], d).T + d * .5, .0014, 6, True); k.add(P, F, GOLD(), over=v)
    k.done(); so = B.garment(c, 'socks', [('waist', -.055), ('ankle', .02)], .005, B.cloth('socks', (.46, .014, .024), 'rib'), loosen=2); bt = K.boots(c, 'shoes', B.leather('shoe', (.17, .065, .022), .30), B.leather('sole', (.045, .022, .012)), shaft=.026, toe=1., step=.0034); [B.trim(c, 'shoetop' + x, bt.loops['ankle.' + x], .009, .006, B.leather('shoeedge', (.09, .035, .014), .35), 'band', along=-.004) for x in 'LR']
    line = {0: 40, 25: 38, 45: 29, 58: 15, 68: 3, 78: -4, 88: -4, 97: -17, 106: -31, 116: -39, 135: -45, 180: -47}; K.hair_shell(c, 'hair', line, m, .045, grooves=17, depth=.3, centre=(0, 80), scallop=3, edge=5.); c.paint(scalp_shade(c, line)); sp_ = [(-33, 38, 1.0), (-15, 42, .92), (4, 40, 1.05), (22, 42, .9), (38, 35, 1.)]
    for sg in (1, -1): sp_ += [(sg * 54, 26, 1.05), (sg * 63, 11, .95), (sg * 71, -3, .85), (sg * 80, 9, .95), (sg * 100, 22, 1.1), (sg * 78, 26, 1.0), (sg * 96, 9, .9), (sg * 88, 18, .95), (sg * 70, 20, .9), (sg * 112, 4, 1.15), (sg * 109, -15, 1.05), (sg * 113, -33, .95), (sg * 128, 16, 1.1), (sg * 130, -8, 1.15), (sg * 129, -31, 1.05), (sg * 148, 6, 1.1), (sg * 148, -19, 1.15), (sg * 150, -40, 1.0), (sg * 170, 13, 1.1), (sg * 159, 5, .9), (sg * 138, 5, .9), (sg * 157, -13, .9), (sg * 120, -8, .9), (sg * 139, -20, .9), (sg * 80, -11, .82), (sg * 86, 0, .85), (sg * 91, -26, .78), (sg * 95, -15, .72), (sg * 103, -29, .88), (sg * 158, -30, .9), (sg * 167, -7, 1.1), (sg * 168, -29, 1.15), (sg * 172, -47, .9)]
    K.clumps(c, 'curls', curl_paths(c, sp_, .064), .050 * H, m, flat=.80, root=.72, belly=.35, tip=2.4, n=46, sides=14)
    baker_cap(c, ck('capcheck'), B.cloth('capband', (.15, .080, .040), 'felt'), wine); big_moustache(c, m); K.brows(c, m, .036, .098, tilt=5., arch=.030, flat=.66); K.lash_line(c, CLASH(), .056); finish(c, v, tr, bt, so); c.hide_covered(t); doll_arms(c, t, v, knit, holes); return c


BUILD = dict(mrs_claus=mrs_claus, marzipan=marzipan)
