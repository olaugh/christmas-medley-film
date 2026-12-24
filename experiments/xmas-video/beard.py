"""Beards that rest ON the chest and the sleeves:   b = Beard(ch);  b.rest()   after every pose (director.Film.frame does it)
A beard hangs on the head and used to turn with it right through vest and sleeves. Here a lattice in the head's space, behind the beard's armature modifier, lifts its lower part as far as the clothes ask for, and the mass between
follows softly like a cushion. Every picture is solved by itself from the pose alone, so frames can be rendered in any order. The mouth, the chin and everything above stay exactly where they are: the lattice is still there."""
import math
import numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
import bpy
from mathutils import Matrix
N = (9, 7, 11); HAIR = ('beard',)          # points of the lattice; the meshes it carries
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Skin:
    """some vertices of a rigged mesh, posed by hand (the drawn mesh is only made by the render)"""
    def __init__(s, o, bones, pick=None):
        me = o.data; n = len(me.vertices); a = np.empty(3 * n, 'f'); me.vertices.foreach_get('co', a); X = a.reshape(-1, 3).astype(float); me.vertices.foreach_get('normal', a); Q = a.reshape(-1, 3).astype(float); idx = {b: i for i, b in enumerate(bones)}; name = [g.name for g in o.vertex_groups]; W = np.zeros((n, len(bones)))
        for i, v in enumerate(me.vertices):
            for g in v.groups:
                if name[g.group] in idx: W[i, idx[name[g.group]]] += g.weight
        s.o, s.all = o, W / np.maximum(W.sum(1, keepdims=True), 1e-9); s.pick = np.arange(n) if pick is None else pick(X, Q, s.all); s.X, s.N, W = X[s.pick], Q[s.pick], s.all[s.pick]; s.use = np.nonzero(W.any(0))[0]; s.W = W[:, s.use]; s.keys = []
        if me.shape_keys:
            for k in me.shape_keys.key_blocks[1:]:
                k.data.foreach_get('co', a); D = a.reshape(-1, 3)[s.pick] - s.X
                if len(D) and np.abs(D).max() > 1e-4: s.keys.append((k, D.astype(float)))
    def pose(s, M):
        """places and normals in the armature's space; M: what each bone does to the rest pose (n,4,4)"""
        X = s.X
        for k, D in s.keys:
            if abs(k.value) > 1e-3: X = X + D * k.value
        T = np.einsum('ij,jkl->ikl', s.W, M[s.use]); return np.einsum('ijk,ik->ij', T[:, :3, :3], X) + T[:, :3, 3], np.einsum('ijk,ik->ij', T[:, :3, :3], s.N)


def basis(t, n):
    """Blender's B-spline weights of a lattice along one axis: (m,n) for places t = 0..n-1"""
    i = np.clip(np.floor(t).astype(int), 0, n - 2); f = t - i; w = np.stack([-f ** 3 / 6 + f * f / 2 - f / 2 + 1 / 6, f ** 3 / 2 - f * f + 2 / 3, -f ** 3 / 2 + f * f / 2 + f / 2 + 1 / 6, f ** 3 / 6], 1); B = np.zeros((len(t), n))
    for k in range(4): np.add.at(B, (np.arange(len(t)), np.clip(i + k - 1, 0, n - 1)), w[:, k])
    return B


class Beard:
    def __init__(s, ch, belly=.036, soft=.009):
        """belly: how far (share of the head's height) the middle of a lock stays outside the clothes"""
        s.ch, a = ch, ch.arm; s.bones = [b.name for b in a.data.bones]; s.pb = [a.pose.bones[b] for b in s.bones]; s.inv = np.array([np.array(b.matrix_local.inverted()) for b in a.data.bones]); s.head = s.bones.index('head'); s.soft = soft
        named = lambda q: [o for o in ch.extras if o and o.type == 'MESH' and o.name.split('.')[0].endswith('_' + q)]; s.hair = [o for q in HAIR for o in named(q)]; b = s.hair[0]; m = named('mouthline')[0]
        q = np.array([v.co for v in m.data.vertices]); s.mouth = q.mean(0); V = np.array([v.co for v in b.data.vertices]); s.H = H = float(np.ptp(V[:, 0])) / 1.05; s.r = belly * H; lo, hi = V.min(0), V.max(0)
        # the lattice: a box round the beard with room on every side
        pad = .10 * H; lo = lo - pad; hi = hi + pad; s.lo, s.step = lo, (hi - lo) / (np.array(N) - 1); la = bpy.data.lattices.new('beardrest'); la.points_u, la.points_v, la.points_w = N; [setattr(la, 'interpolation_type_' + x, 'KEY_BSPLINE') for x in 'uvw']; s.lat = L = bpy.data.objects.new(ch.name + '_beardrest', la); a.users_collection[0].objects.link(L); L.parent = a; L.hide_render = True
        s.box = Matrix.Translation((lo + hi) / 2) @ Matrix.Diagonal((*s.step, 1.)); s.co = np.empty(3 * len(la.points), 'f'); la.points.foreach_get('co', s.co); g = s.co.reshape(-1, 3) * s.step + (lo + hi) / 2          # points in the head's rest space, in the order of the lattice
        s.free = smooth(.15 * H, .33 * H, s.mouth[2] - g[:, 2])[:, None]; s.on = np.nonzero(s.free[:, 0] > 0)[0]
        k = np.arange(len(g)); K = [sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], (n - 1, n)) for n in N]; I = [sp.identity(n) for n in N]; D = [sp.kron(I[2], sp.kron(I[1], K[0])), sp.kron(I[2], sp.kron(K[1], I[0])), sp.kron(K[2], sp.kron(I[1], I[0]))]; G = sum(q.T @ q for q in D); s.R = (.02 * G + .25 * (G @ G) + .002 * sp.identity(len(g))).toarray(); s.R = s.R[np.ix_(s.on, s.on)]
        for o in s.hair: q = o.modifiers.new('rest', 'LATTICE'); q.object = L
        # what lies on what
        g = np.random.default_rng(5); front = lambda X, Q, W: np.array(sorted({tuple(v): i for i, v in zip(p, np.floor(X[p] / (.045 * H)).astype(int))}.values())) if len(p := g.permutation(np.nonzero(X[:, 2] < s.mouth[2])[0])) else p
        s.pts = [Skin(o, s.bones, front) for o in s.hair]; arm = [i for i, q in enumerate(s.bones) if q.startswith(('upperarm', 'lowerarm', 'wrist', 'finger', 'metacarpal'))]; ix = s.bones.index
        cloth = [o for q in ('waistcoat', 'coat', 'rollneck', 'scarf') for o in named(q)]; low = s.lo[2] - .4 * H; s.chest = [z for o in cloth if len((z := Skin(o, s.bones, lambda X, Q, W: np.nonzero((W[:, arm].sum(1) < .5) & (X[:, 2] > low))[0])).pick)]
        s.arms = []; sleeve = [Skin(o, s.bones) for q in ('shirt', 'coat', 'rollneck', 'rollL', 'rollR') for o in named(q)]; X = np.vstack([z.X for z in sleeve]); W = np.vstack([z.all for z in sleeve]); J = np.array([b.head_local for b in a.data.bones])
        for x in 'LR':
            for p, q in (('upperarm01.' + x, 'lowerarm01.' + x), ('lowerarm01.' + x, 'wrist.' + x)):          # each half of an arm: its line at rest and how thick the sleeve is along it
                A, E = J[ix(p)], J[ix(q)]; u = (E - A) / np.linalg.norm(E - A); m = W[:, [i for i in arm if s.bones[i].endswith(x)]].sum(1) > .6; v = X[m] - A; t = v @ u / np.linalg.norm(E - A); d = np.linalg.norm(v - np.outer(v @ u, u), axis=1); st = np.linspace(0, 1, 7); r = np.array([np.percentile(d[np.abs(t - k) < .1], 70) if (np.abs(t - k) < .1).sum() > 8 else np.nan for k in st]); k = np.nonzero(~np.isnan(r))[0]
                if len(k): st = st[k]; s.arms.append((ix(p), A + np.outer(st, E - A), r[k]))
        s.rest()
    @staticmethod
    def dist(S, p, k=12):
        """how far p is outside a surface given as points with normals (inside: negative), and the way out: a smooth mean over the nearest points"""
        T, X, Q = S; d, j = T.query(p, k); h = np.maximum(.012, .35 * d[:, :1]); w = np.exp(-((d - d[:, :1]) / h) ** 2) * (1.0001 - d / d[:, -1:]) ** 2; w /= w.sum(1, keepdims=True); n = (Q[j] * w[..., None]).sum(1); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]; v = p[:, None] - X[j]; return (((v * Q[j]).sum(-1)) * w).sum(1), n
    @staticmethod
    def tube(C, R, p, low=.8, up=np.array([0, -.45, .89])):
        """the same for a sleeve (a chain of balls C with radii R), but the way out leads from a line below the arm's middle: a beard gives way upwards and forwards, not through the arm"""
        k = np.linspace(0, len(C) - 1, 4 * len(C) - 3); C = np.stack([np.interp(k, np.arange(len(C)), C[:, i]) for i in range(3)], 1); R = np.interp(k, np.arange(len(R)), R); x = nrm(C[-1] - C[0]); e = nrm(up - x * (up @ x)); v = p[:, None] - C; q = np.linalg.norm(v, axis=2) - R; w = np.exp(-(q - q.min(1, keepdims=True)) / .008); w /= w.sum(1, keepdims=True); c = w @ C; r = w @ R; v = p - c; v = v - np.outer(v @ x, x) * (np.abs(((p - C[0]) @ x) / np.linalg.norm(C[-1] - C[0]) - .5) < .5)[:, None]
        n = nrm(v + e * (low * r)[:, None]); h = (v * n).sum(1); o = h * h + r * r - (v * v).sum(1); return np.where(o > 0, h - np.sqrt(np.maximum(o, 0)), np.linalg.norm(v, axis=1) - r + .05), n
    def bend(s, p): u = (p - s.lo) / s.step; B = [basis(u[:, i], N[i]) for i in range(3)]; return np.einsum('mi,mj,mk->mkji', *B).reshape(len(p), -1)
    def rest(s, rounds=5, out=False):
        """lay the beard on the clothes for the pose of now"""
        M = np.array([np.array(b.matrix) for b in s.pb]) @ s.inv; Hd = M[s.head]; Hi = np.linalg.inv(Hd); s.lat.matrix_basis = Matrix(Hd.tolist()) @ s.box
        at = lambda l: (lambda q: (np.vstack([a for a, _ in q]) @ Hi[:3, :3].T + Hi[:3, 3], nrm(np.vstack([b for _, b in q]) @ Hi[:3, :3].T)))([z.pose(M) for z in l]); p, m = at(s.pts); Y, Q = at(s.chest); S = (cKDTree(Y), Y, Q); arms = [((M[i][:3, :3] @ C.T).T + M[i][:3, 3], r) for i, C, r in s.arms]; arms = [(C @ Hi[:3, :3].T + Hi[:3, 3], r) for C, r in arms]
        B = (s.bend(p) * s.free[:, 0])[:, s.on]; X = np.zeros((len(s.on), 3)); log = []; face = smooth(0, .35, -.9 * m[:, 1] - .45 * m[:, 2]) * (1 - smooth(.06, .20, (p[:, 1] - s.mouth[1]) / s.H)); near = smooth(-.35, .1, -m[:, 1])
        for r in range(rounds):
            D = B @ X; A = s.R.copy(); b = np.zeros_like(X); worst = np.zeros(len(p))
            for d, n, f, g in [(*s.dist(S, p + D), face, 0.)] + [(*s.tube(C, r_, p + D), near, .5) for C, r_ in arms]:
                c = (m * n).sum(1); need = s.r * (np.clip(1 + c, 0, 1.6) - g) - d; w = smooth(0, s.soft, (D * n).sum(1) + need) * f; worst = np.maximum(worst, need * w); BW = B * w[:, None]; A += BW.T @ B; b += BW.T @ (D + need[:, None] * n)
            log.append(worst); X = np.linalg.solve(A, b)
        Z = np.zeros((len(s.free), 3)); Z[s.on] = X * s.free[s.on]; s.lat.data.points.foreach_set('co_deform', (s.co.reshape(-1, 3) + Z / s.step).astype('f').ravel()); s.lat.data.update_tag()
        if out: return p, m, s.bend(p) @ Z, (S, arms), log


def lay(ch):
    """once per character and picture; nothing happens to those without a beard (and, for the one in a waistcoat, without a fitted armhole)"""
    if ch is None: return
    if not hasattr(ch, 'beard'): ch.beard = Beard(ch) if ch.meta.get('cute') and any(o and o.name.split('.')[0].endswith('_beard') for o in ch.extras) else None
    if ch.beard: ch.beard.rest()
    if getattr(ch, 'armhole', None): ch.armhole.fit()


def tuck(ch):
    """sleeves beside the waistcoat and not in it, and the shirt below it under it (armhole.py): made here, solved in lay()"""
    import armhole
    if not hasattr(ch, 'armhole'): ch.armhole = armhole.Fit(ch)
