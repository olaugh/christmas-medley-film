"""Mesh and material helpers for instruments.py: numpy surfaces collected into few objects, procedural materials.
Every surface carries a corner attribute 'st' = (metres along, 0..1 around) for stripes. Nothing here is random: same call, same mesh."""
import math
import bpy, numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt
from scipy.interpolate import CubicSpline, LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import cKDTree

A = np.asarray
def unit(v): v = A(v, float); return v / max(1e-12, np.linalg.norm(v))
def T(x=0, y=0, z=0): return Matrix.Translation((x, y, z))
def R(deg, axis): return Matrix.Rotation(math.radians(deg), 4, axis)
def S(x, y=None, z=None): return Matrix.Diagonal((x, x if y is None else y, x if z is None else z, 1))
def frame(o, z, y):
    """matrix at o with this normal (z); y is squared up to it"""
    z = unit(z); y = A(y, float); y = unit(y - z * (y @ z)); x = np.cross(y, z)
    return Matrix([[x[i], y[i], z[i], float(o[i])] for i in range(3)] + [[0, 0, 0, 1]])

# ---------------------------------------------------------------- curves
def spline(pts, n=200, closed=False):
    """a smooth curve through the points, evenly spaced; closed: the first point is not repeated"""
    p = A(pts, float)
    if closed: p = np.vstack([p, p[:1]])
    d = np.linalg.norm(np.diff(p, axis=0), axis=1) ** .5; t = np.r_[0, np.cumsum(d)]
    c = CubicSpline(t, p, bc_type='periodic' if closed else 'natural'); q = c(np.linspace(0, t[-1], 12 * n + 1))
    return resample(q, n, closed)
def resample(q, n, closed=False):
    q = A(q, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n + 1)[:-1] if closed else np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, q[:, k]) for k in range(q.shape[1])], 1)
def ccw(o): o = A(o, float); x, y = o.T; return o if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0 else o[::-1]
def outnormals(o): d = np.roll(o, -1, 0) - np.roll(o, 1, 0); n = np.stack([d[:, 1], -d[:, 0]], 1); return n / np.maximum(1e-9, np.linalg.norm(n, axis=1))[:, None]
def rrect(w, h, r, k=8):
    r = min(r, w / 2 - 1e-6, h / 2 - 1e-6); o = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        o += [(cx + r * math.cos(math.radians(a0 + 90 * i / k)), cy + r * math.sin(math.radians(a0 + 90 * i / k))) for i in range(k + 1)]
    return A(o)
def circle(r, n=48, c=(0, 0)): a = np.arange(n) * 2 * math.pi / n; return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)

def branched(body, limbs, k=.02, n=420, step=.0025):
    """an outline with tapered limbs [(points, r at the root, r at the tip)] growing out of it in smooth fillets"""
    o = ccw(body); L = [(spline(p, 24), a, b) for p, a, b in limbs]; lo = np.min([o.min(0)] + [q.min(0) for q, *_ in L], 0) - .03; hi = np.max([o.max(0)] + [q.max(0) for q, *_ in L], 0) + .03
    gx, gy = np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step); X, Y = np.meshgrid(gx, gy, indexing='ij'); P = np.c_[X.ravel(), Y.ravel()]
    def seg(a, b): d = b - a; t = np.clip(((P - a) @ d) / max(1e-12, d @ d), 0, 1); return np.linalg.norm(P - a - t[:, None] * d, axis=1), t
    f = np.min([seg(a, b)[0] for a, b in zip(o, np.roll(o, -1, 0))], 0); f[inside(P, o)] *= -1
    for q, ra, rb in L:
        g = np.full(len(P), 9.); m = len(q) - 1
        for i in range(m): d, t = seg(q[i], q[i + 1]); g = np.minimum(g, d - ra - (rb - ra) * (i + t) / m)
        h = np.maximum(k - np.abs(f - g), 0) / k; f = np.minimum(f, g) - h * h * k / 4
    f = f.reshape(X.shape); f[f == 0] = 1e-9; nxt = {}                    # marching squares, chained
    def cut(i, j, a, b): t = f[i, j] / (f[i, j] - f[a, b]); return (gx[i] + (gx[a] - gx[i]) * t, gy[j] + (gy[b] - gy[j]) * t)
    for i, j in np.argwhere((f[:-1, :-1] < 0).astype(int) + (f[1:, :-1] < 0) + (f[1:, 1:] < 0) + (f[:-1, 1:] < 0) != 0):
        c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; s_ = [f[q] < 0 for q in c]
        if all(s_): continue
        outs = [e for e in range(4) if s_[e] and not s_[(e + 1) % 4]]; ins_ = [e for e in range(4) if not s_[e] and s_[(e + 1) % 4]]; key = lambda e: tuple(sorted((tuple(map(int, c[e])), tuple(map(int, c[(e + 1) % 4])))))
        for a, b in zip(outs, ins_): nxt[key(a)] = key(b)
    st = max(nxt, key=lambda e: e[0][0]); loop, e = [], st
    while True:
        loop.append(cut(*e[0], *e[1])); e = nxt[e]
        if e == st: break
    q = resample(np.vstack([loop, loop[:1]]), 3 * n, True)
    for _ in range(6): q = (np.roll(q, 1, 0) + 2 * q + np.roll(q, -1, 0)) / 4
    return ccw(resample(np.vstack([q, q[:1]]), n, True))
# ---------------------------------------------------------------- mesh collector
class Geo:
    def __init__(s, M=None): s.v, s.faces, s.n, s.mats, s.M = [], [], 0, [], M or Matrix()
    def _mi(s, m):
        if m not in s.mats: s.mats.append(m)
        return s.mats.index(m)
    def add(s, V, polys, mat, M=None, st=None):
        """polys: a (k,3|4) array or a list of lists; st: per corner, same shape + (2,)"""
        V = A(V, float); m = np.array(s.M @ M if M else s.M); V = V @ m[:3, :3].T + m[:3, 3]; flip = np.linalg.det(m[:3, :3]) < 0; i = s._mi(mat)
        if isinstance(polys, np.ndarray): groups = [(polys, st)]
        else: groups = [(np.array([p]), None) for p in polys]
        for F, c in groups:
            if not len(F): continue
            if flip: F = F[:, ::-1]; c = c[:, ::-1] if c is not None else None
            s.faces.append((F + s.n, i, c if c is not None else np.zeros(F.shape + (2,))))
        s.v.append(V); s.n += len(V); return s
    def grid(s, P, mat, wrap=False, cap0=None, cap1=None, M=None, flip=False, U=None):
        """a surface through P[i, j]; j runs around (wrap) with the outside on the left of i x j; caps are single faces on the end rings"""
        P = A(P, float); a, b = P.shape[:2]; bb = b if wrap else b - 1
        i, j = np.meshgrid(np.arange(a - 1), np.arange(bb), indexing='ij'); i, j = i.ravel(), j.ravel(); j2 = (j + 1) % b
        if U is None: U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P.mean(1), axis=0), axis=1))]
        F = np.stack([i * b + j, i * b + j2, (i + 1) * b + j2, (i + 1) * b + j], 1)
        c = np.stack([np.stack([U[i], j / bb], 1), np.stack([U[i], (j + 1) / bb], 1), np.stack([U[i + 1], (j + 1) / bb], 1), np.stack([U[i + 1], j / bb], 1)], 1)
        if flip: F = F[:, ::-1]; c = c[:, ::-1]
        o = s.n; s.add(P.reshape(-1, 3), F, mat, M, c); f2 = flip != (np.linalg.det(np.array(s.M @ M if M else s.M)[:3, :3]) < 0)
        for mt, ring, rev in ((cap0, np.arange(b), True), (cap1, np.arange(b) + (a - 1) * b, False)):
            if mt is not None: r = ring[::-1] if rev != f2 else ring; s.faces.append((r[None] + o, s._mi(mt), np.zeros((1, b, 2))))
        return s
    def lathe(s, prof, mat, seg=32, M=None, cap0=False, cap1=False):
        """profile [(r, z)] turned about z, listed so that the outside is on the right of its direction (going up the outside)"""
        p = A(prof, float); a = np.arange(seg) * 2 * math.pi / seg
        P = np.stack([p[:, :1] * np.cos(a), p[:, :1] * np.sin(a), np.repeat(p[:, 1:], seg, 1)], 2)
        return s.grid(P, mat, True, mat if cap0 else None, mat if cap1 else None, M, U=np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    def cyl(s, r, h, mat, seg=32, bev=None, M=None, r1=None, k=3):
        """a cylinder from z = 0 to h with rounded rims"""
        r1 = r if r1 is None else r1; b = min(r, r1, h / 2) * .25 if bev is None else min(bev, h / 2 - 1e-6, r - 1e-6, r1 - 1e-6); q = [math.pi / 2 * i / k for i in range(k + 1)]
        p = [(max(1e-5, (r - b) * .6), 0)] + [(r - b + b * math.sin(t), b - b * math.cos(t)) for t in q] + [(r1 - b + b * math.cos(t), h - b + b * math.sin(t)) for t in q] + [(max(1e-5, (r1 - b) * .6), h)]
        return s.lathe(p, mat, seg, M, True, True)
    def ball(s, r, mat, M=None, seg=24, rows=14):
        q = np.linspace(-math.pi / 2, math.pi / 2, rows); return s.lathe([(max(1e-6, r * math.cos(t)), r * math.sin(t)) for t in q], mat, seg, M)
    def tube(s, path, r, mat, seg=10, closed=False, caps=True, M=None, up=None, squash=1., twist=0.):
        """a round (or, squashed, oval) rope along the path; r may vary; the frame is carried along without twisting"""
        p = A(path, float); n = len(p); r = np.broadcast_to(A(r, float), (n,)); t = np.roll(p, -1, 0) - np.roll(p, 1, 0) if closed else np.gradient(p, axis=0)
        t /= np.maximum(1e-12, np.linalg.norm(t, axis=1))[:, None]; u = A(up if up is not None else ((0, 0, 1) if abs(t[0][2]) < .9 else (1, 0, 0)), float); a = np.arange(seg) * 2 * math.pi / seg; P = np.zeros((n, seg, 3))
        for i in range(n):
            u = unit(u - t[i] * (u @ t[i])); w = np.cross(t[i], u); b = a + twist * i / n
            P[i] = p[i] + r[i] * (np.cos(b)[:, None] * u * squash + np.sin(b)[:, None] * w)
        U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if closed: U = np.r_[U, U[-1] + np.linalg.norm(p[0] - p[-1])]; P = np.concatenate([P, P[:1]])
        return s.grid(P, mat, True, None if closed or not caps else mat, None if closed or not caps else mat, M, U=U)
    def loft(s, rings, mat, caps=True, M=None):
        """rings of equally many points, joined; each ring counter-clockwise seen from the end of the loft"""
        return s.grid(np.stack([A(r, float) for r in rings]), mat, True, mat if caps else None, mat if caps else None, M)
    def slab(s, outline, z0, z1, mat, bt=.002, bb=None, k=4, M=None, top=None, bot=None, side=None):
        """an outline in xy, from z0 to z1, with rounded edges (bt at the top, bb at the bottom)"""
        o = ccw(outline); nn = outnormals(o); bb = bt if bb is None else bb; rings = []; q = [math.pi / 2 * i / k for i in range(k + 1)]
        def ring(ins, z): p = o - nn * ins; rings.append(np.c_[p, np.full(len(p), z)])
        if bb: ring(bb + .0004, z0); [ring(bb * (1 - math.sin(t)), z0 + bb * (1 - math.cos(t))) for t in q]
        else: ring(0, z0)
        if bt: [ring(bt * (1 - math.cos(t)), z1 - bt * (1 - math.sin(t))) for t in q]; ring(bt + .0004, z1)
        else: ring(0, z1)
        if side is None: return s.grid(np.stack(rings), mat, True, bot or mat, top or mat, M)
        e = len(q) if bb else 0; P = np.stack(rings); return s.grid(P[:e + 1], bot or mat, True, bot or mat, None, M).grid(P[e:e + 2], side, True, None, None, M).grid(P[e + 1:], top or mat, True, None, top or mat, M)
    def box(s, w, d, h, mat, r=.003, M=None, c=None, **kw):
        """a rounded box, w x d x h, centred (or centred on c)"""
        m = (M or Matrix()) @ T(*(c or (0, 0, 0))); return s.slab(rrect(w, d, max(r * 1.3, 1e-4), 5), -h / 2, h / 2, mat, min(r, h / 2 - 1e-5), M=m, **kw)
    def sheet(s, outline, zf, mat, holes=(), step=.006, M=None, flip=False, wall=0, wallmat=None):
        """a triangulated plate: zf(x, y, d, hill) gives the height, d = distance from the edge, hill = 0 at the rim rising smoothly to 1.
        Holes are cut out, with walls of this depth. Returns height(x, y) of the finished surface."""
        o = ccw(outline); hs = [ccw(h) for h in holes]; B = np.vstack([o] + hs); lo, hi = o.min(0), o.max(0); dense = np.vstack([o, resample(np.vstack([o, o[:1]]), max(600, 6 * len(o)))]); tree = cKDTree(dense)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step * .87)); gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * step / 2; g = np.c_[gx.ravel(), gy.ravel()]
        g = g[inside(g, o)]; g = g[cKDTree(B).query(g)[0] > step * .55]
        for h in hs: g = g[~inside(g, h)]
        # rings close to the edge give a clean rim
        pts = [Vector(p) for p in np.vstack([B, g])]; f = []; k = 0
        for h in [o] + hs: f.append(list(range(k, k + len(h)))); k += len(h)
        V, _, F, *_ = delaunay_2d_cdt(pts, [], f[:1], 1, 1e-7) if not hs else delaunay_2d_cdt(pts, [(q[i], q[(i + 1) % len(q)]) for q in f for i in range(len(q))], [], 0, 1e-7)
        V = A([tuple(p) for p in V]); F = A([list(t) for t in F]); c = V[F].mean(1); keep = inside(c, o)
        for h in hs: keep &= ~inside(c, h)
        F = F[keep]; a, b, d_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; e_, f_ = b - a, d_ - a; neg = e_[:, 0] * f_[:, 1] - e_[:, 1] * f_[:, 0] < 0; F[neg] = F[neg][:, ::-1]
        d = tree.query(V)[0]; rim = cKDTree(o).query(V)[0] < 1e-6; d[rim] = 0; phi = dome(V, F, rim); z = np.broadcast_to(A(zf(V[:, 0], V[:, 1], d, phi), float), (len(V),)); s.add(np.c_[V, z], F[:, ::-1] if flip else F, mat, M)
        if wall:
            for h in hs: zh = z[cKDTree(V).query(h)[1]]; s.grid(np.stack([np.c_[h, zh], np.c_[h, zh - wall]]), wallmat or mat, True, None, None, M)
        li, nn_ = LinearNDInterpolator(V, z), NearestNDInterpolator(V, z)
        def height(x, y): q = np.c_[np.atleast_1d(x).ravel(), np.atleast_1d(y).ravel()]; a = li(q); m = np.isnan(a); a[m] = nn_(q[m]); return a
        return height
    def strip(s, path, width, normal, mat, M=None, lift=0., thick=0.):
        """a flat band along the path (an inlay, a ribbon), lying across the normals; thick > 0 gives it edges"""
        p = A(path, float); n = np.broadcast_to(A(normal, float), p.shape); t = np.gradient(p, axis=0); w = np.cross(t, n); w /= np.maximum(1e-12, np.linalg.norm(w, axis=1))[:, None]; h = np.broadcast_to(A(width, float), (len(p),))[:, None] / 2; q = p + n * lift
        U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if not thick: return s.grid(np.stack([q + w * h, q - w * h], 1), mat, False, None, None, M, U=U, flip=True)
        b = min(thick * .4, .002); e = n * thick; k = lambda a, c: q + w * (h - a) * c
        return s.grid(np.stack([k(b, 1), k(0, 1) + n * b, k(0, 1) + e - n * b, k(b, 1) + e, k(b, -1) + e, k(0, -1) + e - n * b, k(0, -1) + n * b, k(b, -1)], 1), mat, True, mat, mat, M, U=U, flip=True)
    def mesh(s, name, sharp=38):
        V = np.vstack(s.v) if s.v else np.zeros((0, 3)); me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype('f').ravel())
        idx = np.concatenate([f.ravel() for f, *_ in s.faces]); tot = np.concatenate([np.full(len(f), f.shape[1]) for f, *_ in s.faces]); mi = np.concatenate([np.full(len(f), i) for f, i, _ in s.faces]); st = np.concatenate([c.reshape(-1, 2) for *_, c in s.faces])
        me.loops.add(len(idx)); me.loops.foreach_set('vertex_index', idx.astype('i')); me.polygons.add(len(tot)); me.polygons.foreach_set('loop_start', np.r_[0, np.cumsum(tot)[:-1]].astype('i')); me.polygons.foreach_set('material_index', mi.astype('i'))
        a = me.attributes.new('st', 'FLOAT_VECTOR', 'CORNER'); a.data.foreach_set('vector', np.c_[st, np.zeros(len(st))].astype('f').ravel())
        for m in s.mats: me.materials.append(mat(m) if isinstance(m, str) else m)
        me.update(calc_edges=True); me.validate(clean_customdata=False); me.shade_smooth(); _sharp(me, sharp); return me
    def obj(s, name, parent=None, coll=None, sharp=38, origin=None):
        """origin: the mesh is moved so that this matrix (in parent space) becomes the object's own frame"""
        me = s.mesh(name, sharp); o = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(o)
        if origin is not None: me.transform(origin.inverted()); o.matrix_basis = origin
        if parent: o.parent = parent
        return o

def _sharp(me, deg):
    n = len(me.edges); nl = len(me.loops); e = np.zeros(nl, 'i'); me.loops.foreach_get('edge_index', e); lt = np.zeros(len(me.polygons), 'i'); me.polygons.foreach_get('loop_total', lt); no = np.zeros(3 * len(lt), 'f'); me.polygons.foreach_get('normal', no); no = no.reshape(-1, 3)
    f = np.repeat(np.arange(len(lt)), lt); o = np.argsort(e, kind='stable'); es, fs = e[o], f[o]; two = np.flatnonzero(es[1:] == es[:-1]); flag = np.zeros(n, bool); flag[es[two]] = np.einsum('ij,ij->i', no[fs[two]], no[fs[two + 1]]) < math.cos(math.radians(deg))
    a = me.attributes.get('sharp_edge') or me.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE'); a.data.foreach_set('value', flag)

def inside(p, poly):
    p = A(p, float); a = A(poly, float); r = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(a, np.roll(a, -1, 0)):
        if y0 != y1: c = (y0 > p[:, 1]) != (y1 > p[:, 1]); r ^= c & (p[:, 0] < (x1 - x0) * (p[:, 1] - y0) / (y1 - y0) + x0)
    return r

def dome(V, F, rim):
    """a smooth hill over a triangulated outline: Poisson's equation, 0 on the rim, 1 at the top"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    I, J, W = [], [], []; b = np.zeros(len(V))
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]; u, w = V[i] - V[o], V[j] - V[o]; ar = np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]); c = (u * w).sum(1) / np.maximum(1e-14, ar) / 2
        I += [i, j, i, j]; J += [j, i, i, j]; W += [-c, -c, c, c]; np.add.at(b, o, ar / 6)
    K = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(len(V),) * 2).tocsr(); free = ~rim; free[np.setdiff1d(np.arange(len(V)), F.ravel())] = False; x = np.zeros(len(V)); x[free] = spsolve(K[free][:, free], b[free]); return x / max(1e-30, x.max())

# ---------------------------------------------------------------- materials
def rgb(h):
    """'#rrggbb' (sRGB) or a linear triple -> linear rgba"""
    if isinstance(h, str): h = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]; h = [c / 12.92 if c < .04045 else ((c + .055) / 1.055) ** 2.4 for c in h]
    return tuple(h[:3]) + (1,)
MATS = {}
def define(name, color='#808080', rough=.4, metal=0., **kw): MATS[name] = dict(color=color, rough=rough, metal=metal, **kw); return name
def mat(name):
    """the Blender material of this name, made on first use"""
    m = bpy.data.materials.get('inst.' + name)
    if m: return m
    d = dict(MATS[name]); m = bpy.data.materials.new('inst.' + name); m.use_nodes = True; nt = m.node_tree; N, L = nt.nodes, nt.links; B = N['Principled BSDF']
    def nd(t, loc=(0, 0), **p):
        n = N.new('ShaderNode' + t)
        for k, v in p.items(): setattr(n, k, v)
        return n
    def sock(n, k): return n.outputs[k]
    def math_(op, a, b=None, c=None):
        n = nd('Math', operation=op)
        for i, x in enumerate((a, b, c)):
            if x is None: continue
            if hasattr(x, 'is_output'): L.new(x, n.inputs[i])
            else: n.inputs[i].default_value = x
        return n.outputs[0]
    def mix(f, a, b):
        n = nd('Mix', data_type='RGBA'); 
        for i, x in ((0, f), (6, a), (7, b)):
            if hasattr(x, 'is_output'): L.new(x, n.inputs[i])
            else: n.inputs[i].default_value = x
        return n.outputs[2]
    def ramp(f, stops):
        n = nd('ValToRGB'); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for q, (p, c) in zip(e, stops): q.position = p; q.color = rgb(c)
        L.new(f, n.inputs[0]); return n.outputs[0]
    tc = nd('TexCoord'); obj = tc.outputs['Object']
    def mapped(scale):
        n = nd('Mapping'); n.inputs['Scale'].default_value = scale; L.new(obj, n.inputs[0]); return n.outputs[0]
    def noise(vec, sc, detail=3, rough_=.55, dist=0.):
        n = nd('TexNoise'); L.new(vec, n.inputs['Vector']); n.inputs['Scale'].default_value = sc; n.inputs['Detail'].default_value = detail; n.inputs['Roughness'].default_value = rough_; n.inputs['Distortion'].default_value = dist; return n.outputs[0]
    col = rgb(d['color']); bump = None; rough = d['rough']; pat = d.get('pattern')
    if pat in ('wood', 'flame'):                                  # stretched noise = grain along an axis; flame adds the shimmering cross bands of maple
        ax = 'xyz'.index(d.get('axis', 'y')); g = d.get('grain', 90.); sc = [g] * 3; sc[ax] = g * .035; v = mapped(sc)
        f = noise(v, 1, 4, .6, .6); col = ramp(f, ((.28, d['dark']), (.5, d['color']), (.74, d.get('light', d['color'])))); bump = (f, d.get('bump', .04))
        if pat == 'flame':
            sc = [d.get('fl', 9.)] * 3; sc[ax] = d.get('flk', 75.); w = noise(mapped(sc), 1, 1, .4, .3); w = math_('SMOOTHSTEP' if False else 'POWER', w, 2.2); col = mix(math_('MULTIPLY', w, d.get('fla', 1.6)), col, rgb(d.get('light', d['color'])))
    elif pat == 'burst':                                          # lighter in the middle: distance from (cx, cy), as an ellipse, in object space
        s = nd('SeparateXYZ'); L.new(obj, s.inputs[0]); cx, cy, rx, ry = d['ell']; q = lambda k, c, r: math_('POWER', math_('ABSOLUTE', math_('DIVIDE', math_('SUBTRACT', s.outputs[k], c), r)), 2.4)
        col = ramp(math_('POWER', math_('ADD', q(0, cx, rx), q(1, cy, ry)), .5), d['stops'])
    elif pat == 'candy':                                          # diagonal stripes from the 'st' attribute
        a = nd('Attribute', attribute_name='st'); s = nd('SeparateXYZ'); L.new(a.outputs['Vector'], s.inputs[0]); f = math_('FRACT', math_('ADD', math_('DIVIDE', s.outputs[0], d.get('pitch', .03)), math_('MULTIPLY', s.outputs[1], d.get('turn', 1.))))
        col = ramp(f, ((0, d['color']), (d.get('duty', .5) - .02, d['color']), (d.get('duty', .5) + .02, d['light']), (.97, d['light']), (1, d['color'])))
    elif pat == 'noise': col = ramp(noise(mapped([d.get('size', 20)] * 3), 1, 4), ((.35, d['dark']), (.65, d['color'])))
    elif pat == 'rings':                                          # lathe grooves: cymbals, turned metal
        s = nd('SeparateXYZ'); L.new(obj, s.inputs[0]); r = math_('SQRT', math_('ADD', math_('MULTIPLY', s.outputs[0], s.outputs[0]), math_('MULTIPLY', s.outputs[1], s.outputs[1])))
        n = nd('TexNoise', noise_dimensions='1D'); L.new(r, n.inputs['W']); n.inputs['Scale'].default_value = d.get('size', 700.); n.inputs['Detail'].default_value = 3; bump = (n.outputs[0], d.get('bump', .06)); col = mix(math_('MULTIPLY', n.outputs[0], .55), rgb(d['color']), rgb(d.get('dark', d['color'])))
    if d.get('flake'):                                            # metal flakes under the lacquer: each cell tilts its own way
        v = nd('TexVoronoi'); L.new(obj, v.inputs['Vector']); v.inputs['Scale'].default_value = d.get('fsize', 900.); a = nd('VectorMath', operation='SUBTRACT'); L.new(v.outputs['Color'], a.inputs[0]); a.inputs[1].default_value = (.5, .5, .5)
        b = nd('VectorMath', operation='SCALE'); L.new(a.outputs[0], b.inputs[0]); b.inputs['Scale'].default_value = d['flake']; g = nd('NewGeometry'); c = nd('VectorMath', operation='ADD'); L.new(b.outputs[0], c.inputs[0]); L.new(g.outputs['Normal'], c.inputs[1]); e = nd('VectorMath', operation='NORMALIZE'); L.new(c.outputs[0], e.inputs[0]); L.new(e.outputs[0], B.inputs['Normal'])
        if d.get('glitter'): s = nd('SeparateColor'); L.new(v.outputs['Color'], s.inputs[0]); col = mix(math_('MULTIPLY', math_('GREATER_THAN', s.outputs[0], d.get('gcut', .9)), .8), col, rgb(d['glitter']))
    if d.get('fuzz'):                                             # felt, plush, snow: fine lumps
        bump = (noise(mapped([d.get('size', 300.)] * 3), 1, 4, .65), d['fuzz'])
    if d.get('weave'):                                            # grille cloth, straps
        a = nd('TexWave', wave_type='BANDS', bands_direction='X'); b = nd('TexWave', wave_type='BANDS', bands_direction=d.get('wdir', 'Z'))
        for w in (a, b): L.new(obj, w.inputs[0]); w.inputs['Scale'].default_value = d['weave']
        f = math_('MULTIPLY', a.outputs[1], b.outputs[1]); bump = (f, .3); col = mix(f, rgb(d['dark']), rgb(d['color']))
    if d.get('wear'): n = noise(mapped([14] * 3), 1, 5, .7); rough = math_('ADD', d['rough'] - .1, math_('MULTIPLY', n, .2))
    if hasattr(col, 'is_output'): L.new(col, B.inputs['Base Color'])
    else: B.inputs['Base Color'].default_value = col
    if hasattr(rough, 'is_output'): L.new(rough, B.inputs['Roughness'])
    else: B.inputs['Roughness'].default_value = rough
    B.inputs['Metallic'].default_value = d['metal']; B.inputs['Coat Weight'].default_value = d.get('coat', 0); B.inputs['Coat Roughness'].default_value = d.get('crough', .06)
    if d.get('sheen'): B.inputs['Sheen Weight'].default_value = d['sheen']; B.inputs['Sheen Roughness'].default_value = .4
    if d.get('sss'): B.inputs['Subsurface Weight'].default_value = d['sss']; B.inputs['Subsurface Scale'].default_value = d.get('sscale', .02); B.inputs['Subsurface Radius'].default_value = (.6, .8, 1)
    if d.get('alpha') is not None: B.inputs['Alpha'].default_value = d['alpha']; m.surface_render_method = 'BLENDED' if d.get('blend') else 'DITHERED'
    if d.get('glow'): B.inputs['Emission Color'].default_value = rgb(d.get('ecol', d['color'])); B.inputs['Emission Strength'].default_value = d['glow']
    if d.get('flash') is not None:                                # emission = rest glow + the object's alpha colour (Instrument.flash)
        i = nd('ObjectInfo'); L.new(math_('ADD', d.get('glow', 0.), math_('MULTIPLY', math_('SUBTRACT', i.outputs['Alpha'], 1), d['flash'])), B.inputs['Emission Strength']); B.inputs['Emission Color'].default_value = rgb(d.get('ecol', d['color']))
    if bump and not d.get('flake'): b = nd('Bump'); L.new(bump[0], b.inputs['Height']); b.inputs['Strength'].default_value = bump[1] if bump[1] <= 1 else 1; b.inputs['Distance'].default_value = d.get('bdist', .0006); L.new(b.outputs[0], B.inputs['Normal'])
    m.diffuse_color = rgb(d['color']); return m
