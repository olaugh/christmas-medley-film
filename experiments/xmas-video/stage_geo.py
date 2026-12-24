"""Geometry helpers of stage.py: a numpy mesh accumulator, simple primitives, noise. No bpy at import time except in Geo.mesh()."""
import numpy as np

TAU = 2 * np.pi


# ---- noise (deterministic, vectorised)
def _hash(ix, iy, seed):
    n = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1274126177) & 0xffffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
    return ((n ^ (n >> 16)) & 0xffffff) / 0xffffff


def noise2(x, y, seed=0):
    """smooth value noise, -1..1"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    ix, iy = np.floor(x), np.floor(y); fx, fy = x - ix, y - iy
    u, v = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a, b, c, d = _hash(ix, iy, seed), _hash(ix + 1, iy, seed), _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return 2 * ((a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v) - 1


def fbm(x, y, octaves=4, seed=0, gain=.5, ridged=False):
    s, a, tot = 0, 1., 0.
    for o in range(octaves):
        n = noise2(x * 2**o + 17.3 * o, y * 2**o - 9.1 * o, seed + o)
        s = s + a * ((1 - 2 * np.abs(n)) if ridged else n); tot += a; a *= gain
    return s / tot


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


def unit(v):
    v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rotz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rotx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])


class Geo:
    """collects vertices, tris and quads; one mesh, several materials; per-vertex colour 'tint' and uv"""
    def __init__(self):
        self.v, self.c, self.f, self.n = [], [], [], 0

    def add(self, v, faces, mat=0, col=(1, 1, 1, 1), flat=False, uv=None, M=None, at=None):
        v = np.asarray(v, float).reshape(-1, 3)
        if M is not None: v = v @ np.asarray(M).T
        if at is not None: v = v + np.asarray(at)
        c = np.asarray(col, float)
        if c.shape[-1] == 3: c = np.concatenate([c, np.ones(c.shape[:-1] + (1,))], -1)
        self.v.append(v); self.c.append(np.broadcast_to(c, (len(v), 4)))
        if not isinstance(faces, (list, tuple)) or np.ndim(faces[0]) == 1: faces = [np.asarray(faces)]
        k = 0
        for f in faces:
            f = np.asarray(f, np.int64)
            if not len(f): continue
            m = np.broadcast_to(np.asarray(mat), (len(f),))
            u = None
            if uv is not None: u = np.asarray(uv[k] if isinstance(uv, list) else uv, float).reshape(len(f), f.shape[1], 2)
            self.f.append((f + self.n, m, flat, u)); k += 1
        self.n += len(v)
        return self

    def join(self, g, M=None, at=None, matmap=None, col=None):
        for_v = np.concatenate(g.v); 
        if M is not None: for_v = for_v @ np.asarray(M).T
        if at is not None: for_v = for_v + np.asarray(at)
        self.v.append(for_v); self.c.append(np.concatenate(g.c) if col is None else np.broadcast_to(np.asarray(col, float), (len(for_v), 4)))
        for f, m, fl, u in g.f: self.f.append((f + self.n, m if matmap is None else np.asarray(matmap)[m], fl, u))
        self.n += len(for_v); return self

    @property
    def tris(self): return sum(len(f) * (f.shape[1] - 2) for f, *_ in self.f)

    def mesh(self, name, mats):
        import bpy
        old = bpy.data.meshes.get(name)
        if old and not old.users: bpy.data.meshes.remove(old)
        me = bpy.data.meshes.new(name); V = np.concatenate(self.v)
        me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel())
        sizes = np.concatenate([np.full(len(f), f.shape[1]) for f, *_ in self.f])
        me.loops.add(int(sizes.sum())); me.loops.foreach_set('vertex_index', np.concatenate([f.ravel() for f, *_ in self.f]).astype(np.int32))
        me.polygons.add(len(sizes)); me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
        me.polygons.foreach_set('material_index', np.concatenate([m for _, m, *_ in self.f]).astype(np.int32))
        me.polygons.foreach_set('use_smooth', np.concatenate([np.full(len(f), not fl) for f, _, fl, _ in self.f]))
        a = me.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.concatenate(self.c).astype(np.float32).ravel())
        if any(u is not None for *_, u in self.f):
            uv = me.uv_layers.new(name='UVMap')
            uv.data.foreach_set('uv', np.concatenate([(np.zeros((f.size, 2)) if u is None else u.reshape(-1, 2)) for f, _, _, u in self.f]).astype(np.float32).ravel())
        for m in mats: me.materials.append(m)
        me.update(calc_edges=True); me.validate()
        return me


def grid_faces(nu, nv, closed_u=False, closed_v=False, flip=False):
    """quads of a (nu, nv) vertex grid, index = i * nv + j"""
    i = np.arange(nu if closed_u else nu - 1); j = np.arange(nv if closed_v else nv - 1)
    i, j = np.meshgrid(i, j, indexing='ij'); i, j = i.ravel(), j.ravel(); i1, j1 = (i + 1) % nu, (j + 1) % nv
    q = np.stack([i * nv + j, i1 * nv + j, i1 * nv + j1, i * nv + j1], 1)
    return q[:, ::-1] if flip else q


def lathe(profile, seg=24, z_axis=True):
    """profile [(r, z), ...] turned about Z"""
    p = np.asarray(profile, float); a = np.arange(seg) / seg * TAU
    v = np.stack([p[None, :, 0] * np.cos(a)[:, None], p[None, :, 0] * np.sin(a)[:, None], np.broadcast_to(p[None, :, 1], (seg, len(p)))], -1)
    return v.reshape(-1, 3), grid_faces(seg, len(p), closed_u=True)


def sphere(r=1., seg=16, rings=9, squash=1.):
    a = np.linspace(-np.pi / 2, np.pi / 2, rings); return lathe(np.stack([np.maximum(np.cos(a), 1e-4) * r, np.sin(a) * r * squash], 1), seg)


def cyl(r0, r1, h, seg=16, caps=True):
    p = [(r0, 0), (r1, h)]
    return lathe(([(1e-4, 0), (r0, 0)] if caps else []) + p + ([(r1, h), (1e-4, h)] if caps else []), seg)


_t = (1 + 5**.5) / 2
ICO_V = unit(np.array([[-1, _t, 0], [1, _t, 0], [-1, -_t, 0], [1, -_t, 0], [0, -1, _t], [0, 1, _t], [0, -1, -_t], [0, 1, -_t], [_t, 0, -1], [_t, 0, 1], [-_t, 0, -1], [-_t, 0, 1]]))
ICO_F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])


def many_ico(pos, r):
    pos = np.asarray(pos, float).reshape(-1, 3); n = len(pos); r = np.broadcast_to(np.asarray(r, float), (n,))
    return (pos[:, None] + ICO_V[None] * r[:, None, None]).reshape(-1, 3), (ICO_F[None] + 12 * np.arange(n)[:, None, None]).reshape(-1, 3)


def frames(P):
    """parallel transport frames of a polyline: tangents, normals, binormals"""
    P = np.asarray(P, float); T = unit(np.gradient(P, axis=0)); N = np.zeros_like(P)
    n = np.cross(T[0], [0, 0, 1.]); n = n if np.linalg.norm(n) > 1e-3 else np.array([1., 0, 0]); n = n / np.linalg.norm(n)
    for i in range(len(P)):
        n = n - T[i] * (n @ T[i]); n = n / np.linalg.norm(n); N[i] = n
    return T, N, np.cross(T, N)


def tube(P, r, seg=8, closed=False, caps=True):
    P = np.asarray(P, float); T, N, B = frames(P); r = np.broadcast_to(np.asarray(r, float), (len(P),))
    a = np.arange(seg) / seg * TAU
    v = P[:, None] + r[:, None, None] * (N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None])
    f = [grid_faces(len(P), seg, closed_u=closed, closed_v=True, flip=False)]
    v = v.reshape(-1, 3)
    if caps and not closed:
        n = len(v); v = np.concatenate([v, P[:1], P[-1:]]); j = np.arange(seg); k = (j + 1) % seg; e = (len(P) - 1) * seg
        f.append(np.concatenate([np.stack([np.full(seg, n), j, k], 1), np.stack([np.full(seg, n + 1), e + k, e + j], 1)]))
    return v, f


def bevel_box(sx, sy, sz, b=.01, uvscale=1.):
    """box centred in x and y, standing on z=0, with rounded-looking bevels and metric uv; returns v, quads, uv"""
    V, Q, U = [], [], []; h = np.array([sx, sy, sz]) / 2; b = min(b, h.min() * .5)
    for ax in range(3):
        for s in (-1, 1):
            o = [i for i in range(3) if i != ax]; k = len(V) * 4; q = []
            for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3); p[ax] = s * h[ax]; p[o[0]] = a * (h[o[0]] - b); p[o[1]] = c * (h[o[1]] - b); q.append(p)
            q = np.array(q); u = np.stack([q[:, o[0]], q[:, o[1]]], 1) / uvscale
            flip = (s > 0) == (ax == 1)
            V.append(q); idx = np.arange(4) + k; idx = idx[::-1] if flip else idx
            Q.append(idx); U.append(u[idx - k])
    V = np.concatenate(V); idx = {tuple(np.round(p, 6)): i for i, p in enumerate(V)}
    # edges and corners
    q2 = []; t2 = []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        for s0 in (-1, 1):
            for s1 in (-1, 1):
                def P(e, face):
                    p = np.zeros(3); p[ax] = e * (h[ax] - b)
                    for oo, ss in ((o[0], s0), (o[1], s1)): p[oo] = ss * (h[oo] if oo == face else h[oo] - b)
                    return idx[tuple(np.round(p, 6))]
                q = np.array([P(-1, o[0]), P(1, o[0]), P(1, o[1]), P(-1, o[1])])
                n = np.cross(V[q[1]] - V[q[0]], V[q[2]] - V[q[0]]); q2.append(q if n @ V[q].mean(0) > 0 else q[::-1])
    for sx_ in (-1, 1):
        for sy_ in (-1, 1):
            for sz_ in (-1, 1):
                s = np.array([sx_, sy_, sz_]); t = []
                for ax in range(3): p = s * (h - b); p[ax] = s[ax] * h[ax]; t.append(idx[tuple(np.round(p, 6))])
                t = np.array(t); n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]); t2.append(t if n @ V[t].mean(0) > 0 else t[::-1])
    uv2 = np.zeros((12, 4, 2)); uv3 = np.zeros((8, 3, 2))
    V = V + [0, 0, h[2]]
    return V, [np.concatenate([np.array(Q), np.array(q2)]), np.array(t2)], [np.concatenate([np.array(U), uv2]), uv3]


def ribbon_strip(P, W, width):
    """a flat strip along polyline P, width direction W (n,3)"""
    P = np.asarray(P, float); W = unit(np.broadcast_to(np.asarray(W, float), P.shape)); w = np.broadcast_to(np.asarray(width, float), (len(P),))[:, None] / 2
    return np.stack([P - W * w, P + W * w], 1).reshape(-1, 3), grid_faces(len(P), 2)


def needles(P, density, length, width, rng, droop=.0, spread=1.0):
    """fir needles round a polyline: single triangles. returns v, tris, t(0 base, 1 tip)"""
    P = np.asarray(P, float); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cs = np.concatenate([[0], np.cumsum(seg)]); n = max(3, int(cs[-1] * density))
    s = (np.arange(n) + rng.random(n)) / n * cs[-1]; p = np.stack([np.interp(s, cs, P[:, k]) for k in range(3)], 1)
    T, N, B = frames(P); i = np.clip(np.searchsorted(cs, s) - 1, 0, len(P) - 2)
    a = rng.random(n) * TAU; rad = N[i] * np.cos(a)[:, None] + B[i] * np.sin(a)[:, None] * spread
    d = unit(T[i] * .75 + rad + [0, 0, -droop]); side = unit(np.cross(d, rng.normal(size=(n, 3))))
    L = length * (.75 + .5 * rng.random(n))[:, None]
    v = np.stack([p - side * width / 2, p + side * width / 2, p + d * L], 1).reshape(-1, 3)
    return v, np.arange(3 * n).reshape(-1, 3), np.tile([0., 0., 1.], n)
