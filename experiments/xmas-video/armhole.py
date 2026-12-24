"""Sleeves beside a waistcoat instead of in it:   f = Fit(ch);  f.fit()   after every pose (beard.lay does it; beard.tuck makes it)
Arms and conducting stay as they are; the cloth gives way for the picture. Shirt and waistcoat are posed by hand (linear skinning), then one small sparse system per round moves both: the shirt keeps the curvature it has at rest,
turned with the arm, the waistcoat keeps its posed shape and yields softly; what lies under the waistcoat at rest stays under it, and the sleeve beyond the armhole lies on it. Written into shape keys (carried back through the
skinning). Solved from the pose alone: frames can be rendered in any order."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
import bpy
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def tris(me): me.calc_loop_triangles(); a = np.empty(3 * len(me.loop_triangles), np.int32); me.loop_triangles.foreach_get('vertices', a); return a.reshape(-1, 3)
def normals(X, T): n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); o = np.zeros_like(X); [np.add.at(o, T[:, k], n) for k in range(3)]; return nrm(o)


class Cloth:
    """a rigged mesh with a shape key for what the pose asks for"""
    def __init__(s, o, bones):
        me = o.data; n = len(me.vertices); a = np.empty(3 * n, 'f'); me.vertices.foreach_get('co', a); s.o, s.X, s.n = o, a.reshape(-1, 3).astype(float), n; s.T = tris(me); idx = {b: i for i, b in enumerate(bones)}; name = [g.name for g in o.vertex_groups]; W = np.zeros((n, len(bones)))
        for i, v in enumerate(me.vertices):
            for g in v.groups:
                if name[g.group] in idx: W[i, idx[name[g.group]]] += g.weight
        s.W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); s.W2 = None
        if not me.shape_keys: o.shape_key_add(name='Basis', from_mix=False)
        s.key = o.shape_key_add(name='armhole', from_mix=False); s.key.value = 1.
        E = np.array([e.vertices[:] for e in me.edges]); s.E = E; A = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); s.L = sp.identity(n, format='csr') - sp.diags(1 / np.maximum(1, A @ np.ones(n))) @ A; s.G = sp.csr_matrix((np.linalg.norm(s.X[E[:, 0]] - s.X[E[:, 1]], axis=1), (E[:, 0], E[:, 1])), (n, n))
    def pose(s, M):
        """Q: what the armature will do to each vertex; P: where it should be, which for the points that were given a new place (up, W2) is not the same"""
        s.Q = np.einsum('ij,jkl->ikl', s.W, M); q = s.Q if s.W2 is None else np.einsum('ij,jkl->ikl', s.W2, M); s.R = q[:, :3, :3]; s.P = np.einsum('ijk,ik->ij', s.R, s.X) + q[:, :3, 3]; return s.P
    def put(s, P): s.key.data.foreach_set('co', np.linalg.solve(s.Q[:, :3, :3], (P - s.Q[:, :3, 3])[..., None])[..., 0].astype('f').ravel()); s.o.data.update_tag()


class Fit:
    def __init__(s, ch, shirt='shirt', vest='waistcoat', gap=.0035, deep=.005, pull=.4, soft=.004, give=.03, keep=.012, rim_=2., even=.6, levels=2):
        """gap: air between sleeve and waistcoat; deep: how far below it the hidden part of the shirt stays; soft: over how much depth the contact sets in; give, keep, rim_: how firmly waistcoat, sleeve and the armhole's edge hold their posed place (small: softer, wider)"""
        named = lambda q: next(o for o in ch.extras if o and o.type == 'MESH' and o.name.split('.')[0].endswith('_' + q)); from mathutils.bvhtree import BVHTree
        s.ch, s.gap, s.soft, s.deep, s.pull, a = ch, gap, soft, deep, pull, ch.arm; s.bones = [b.name for b in a.data.bones]; s.pb = [a.pose.bones[b] for b in s.bones]; s.inv = np.array([np.array(b.matrix_local.inverted()) for b in a.data.bones]); s.J = np.array([b.head_local for b in a.data.bones]); s.S, s.V = S, V = Cloth(named(shirt), s.bones), Cloth(named(vest), s.bones)
        # the armholes: the waistcoat's open edges next to their trims
        e = np.sort(np.r_[V.T[:, [0, 1]], V.T[:, [1, 2]], V.T[:, [2, 0]]], 1); u, c = np.unique(e, axis=0, return_counts=True); rim = np.unique(u[c == 1]); s.trims = [Cloth(named('armhole' + x), s.bones) for x in 'LR']; B = u[c == 1]; lab = connected_components(sp.csr_matrix((np.ones(len(B)), (B[:, 0], B[:, 1])), (V.n, V.n)), False)[1]; H = [rim[lab[rim] == lab[rim[cKDTree(t.X).query(V.X[rim])[0].argmin()]]] for t in s.trims]; hole = np.concatenate(H)
        s.edge = np.zeros(V.n, bool); s.edge[hole] = True; s.hole = hole; s.rim = rim
        # the rolled edge cuts the corner below the arm: the waistcoat's edge comes up to its middle line, so that no shirt shows between them
        fix = np.zeros(V.n); D = np.zeros((V.n, 3)); DW = np.zeros_like(V.W); far = dijkstra(V.G, False, hole, min_only=True)
        nb = {}; [nb.setdefault(int(i), []).append(int(j)) for e_ in B for i, j in (e_, e_[::-1])]
        for h, q in zip(H, s.trims):          # its points, spaced evenly along that line (two of its edges were 4 cm long chords)
            w = [int(h[0]), nb[int(h[0])][0]]
            while len(w) < len(h): w.append(next(j for j in nb[w[-1]] if j != w[-2]))
            c = q.X.reshape(14, -1, 3).mean(0); c = np.vstack([c, c[:1]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; L = l[-1]; f = np.linspace(0, L, 1000, endpoint=False); y = np.stack([np.interp(f, l, c[:, k]) for k in range(3)], 1); g = f[cKDTree(y).query(V.X[w])[1]]; g = g if ((np.diff(g) + L / 2) % L - L / 2).sum() > 0 else (w.reverse(), g[::-1])[1]; g = np.r_[g[0], g[0] + np.cumsum((np.diff(g) + L / 2) % L - L / 2)]; n = len(w)
            K = sp.identity(n) - sp.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), (n, n)); r = np.zeros(n); r[-1] = L; g = np.linalg.solve((sp.identity(n) + even * K.T @ K).toarray(), g + even * K.T @ r) % L
            D[w] = np.stack([np.interp(g, l, c[:, k]) for k in range(3)], 1) - V.X[w]; q_ = q.W.reshape(14, -1, q.W.shape[1]).mean(0); q_ = np.vstack([q_, q_[:1]]); DW[w] = np.stack([np.interp(g, l, q_[:, k]) for k in range(q_.shape[1])], 1) - V.W[w]; fix[w] = 1e3
        n = normals(V.X, V.T); D -= n * (D * n).sum(1, keepdims=True); s.up = D; q = splu((V.L.T @ V.L + sp.diags(fix + .02 + 5. * smooth(.03, .05, far))).tocsc()); V.X = V.X + q.solve(fix[:, None] * D); W = np.maximum(0, V.W + q.solve(fix[:, None] * DW)); V.W2 = W / W.sum(1, keepdims=True)
        # how far from an armhole
        b = BVHTree.FromPolygons(V.X.tolist(), V.T.tolist()); under = np.zeros(S.n, bool)
        ot = np.setdiff1d(rim, hole); hd = cKDTree(V.X[hole]).query(S.X)[0]; nd = cKDTree(V.X[ot]).query(S.X)[0]          # the collar's edge is the other one near the shirt
        for i, p in enumerate(S.X): q, n, _, r = b.find_nearest(p); k = (S.X[i] - np.array(q)) @ np.array(n); under[i] = r < .05 and k < -(.85 if nd[i] > .045 else .6) * r
        far = [i for i, q in enumerate(s.bones) if q.startswith(('upperarm02', 'lowerarm'))]; near = [i for i, q in enumerate(s.bones) if q.startswith('upperarm01')]; under &= S.W[:, far].sum(1) + .5 * S.W[:, near].sum(1) < .5          # the sleeve's own underside is sunk in the waistcoat at rest
        dv = dijkstra(V.G, False, hole, min_only=True); s.dv = np.where(np.isfinite(dv), dv, 9.); ds = dijkstra(S.G, False, np.nonzero(under)[0], min_only=True); s.ds = np.where(np.isfinite(ds), ds, 9.); s.under = under; rolls = cKDTree(np.vstack([[v.co for v in named('roll' + x).data.vertices] for x in 'LR'])).query(S.X)[0]; arm = [i for i, q in enumerate(s.bones) if q.startswith(('upperarm', 'lowerarm'))]; s.sleeve = S.W[:, arm].sum(1) > .3
        s.ws = keep + 1. * (1 - smooth(.008, .035, rolls)) + .5 * smooth(.06, .12, hd) * ~s.sleeve + 5. * (1 - smooth(.030, .055, nd)); s.low = smooth(.030, .055, nd)          # the strap over the shoulder stays as it is
        other = np.vstack([[v.co for v in o.data.vertices] for o in ch.extras if o and o.type == 'MESH' and o.name.split('.')[0].endswith(('_belt', '_buttons_gold', '_back_gold', '_buckle_gold', '_vee'))]); od = cKDTree(other).query(V.X)[0]; s.wv = give + 3. * smooth(.10, .17, s.dv) + 10. * (1 - smooth(.004, .030, od)) + rim_ * (1 - smooth(.004, .022, s.dv))
        s.free = smooth(.010, .030, s.ds) * ~under * (S.W[:, arm].sum(1) > .3); s.LS, s.LV = S.L.T @ S.L, V.L.T @ V.L; s.lap = S.L @ S.X
        s.bind = []; me = V.o.data; a = me.attributes.get('crease_edge') or me.attributes.new('crease_edge', 'FLOAT', 'EDGE'); a.data.foreach_set('value', np.isin(V.E, rim).all(1).astype('f'))          # the open edges stay where their trims are
        for t in s.trims: d, k = cKDTree(V.X[hole]).query(t.X, 5); k = hole[k]; w = np.exp(-(d / .010) ** 2) + 1e-6; s.bind.append((k, w / w.sum(1, keepdims=True)))
        g = S.o.vertex_groups.get('tuck') or S.o.vertex_groups.new(name='tuck'); g.add(np.nonzero(under)[0].tolist(), 1., 'REPLACE'); m = S.o.modifiers.get('tuck') or S.o.modifiers.new('tuck', 'SHRINKWRAP'); m.target = V.o; m.wrap_method = 'NEAREST_SURFACEPOINT'; m.wrap_mode = 'INSIDE'; m.offset = .005; m.vertex_group = 'tuck'          # what is left of the hidden shirt above the drawn waistcoat (at the collar, too)
        own = {}          # the shirt's weave is finer than a pixel in every shot: on the smoother sleeve it drew rings like wood grain that crept along the arm. His own copy of the material, without it
        for o in (S.o, *(named(x) for x in ('rollL', 'rollR', 'collar'))):
            m = o.data.materials[0]; c = own.setdefault(m.name, None) or m.copy(); own[m.name] = c; o.data.materials[0] = c
            for q in c.node_tree.nodes:
                if q.type == 'BUMP': q.inputs['Strength'].default_value = 0.
        for o in (S.o, V.o):          # rounder than the 12 mm meshes they are made of
            m = o.modifiers.new('round', 'SUBSURF'); m.levels = m.render_levels = levels; m.use_limit_surface = False
    def touch(s, P, Y, N, C, k=10):
        """depth of points P against the waistcoat Y: signed distance, way out, weights of the nearest vertices, and how far a point lies beyond the cloth's edge"""
        d, j = cKDTree(Y).query(P, k); h = np.maximum(.010, .35 * d[:, :1]); w = np.exp(-((d - d[:, :1]) / h) ** 2) * (1.0001 - d / d[:, -1:]) ** 2; w /= w.sum(1, keepdims=True); n = nrm((N[j] * w[..., None]).sum(1)); v = P[:, None] - Y[j]; return ((v * N[j]).sum(-1) * w).sum(1), n, j, w, ((v * C[j]).sum(-1) * w).sum(1), (w * s.edge[j]).sum(1)
    def fit(s, rounds=7):
        M = np.array([np.array(b.matrix) for b in s.pb]) @ s.inv; S, V = s.S, s.V; P0, Y0 = S.pose(M).copy(), V.pose(M).copy(); n, m = S.n, V.n; P, Y = P0.copy(), Y0.copy()
        u, _, vt = np.linalg.svd(S.R); R = u @ vt; rhs = np.vstack([S.L.T @ (R @ s.lap[..., None])[..., 0] + s.ws[:, None] * P0, (s.LV + sp.diags(s.wv)) @ Y0]); K = sp.block_diag([s.LS + sp.diags(s.ws), s.LV + sp.diags(s.wv)]).tocsc()
        N = normals(Y0, V.T); C = np.zeros_like(Y0); c = (V.L @ Y0)[s.rim]; c -= N[s.rim] * (c * N[s.rim]).sum(1, keepdims=True); C[s.rim] = nrm(c)
        SN = normals(P0, S.T); g0, g1 = (M[s.bones.index(b)] @ np.append(s.J[s.bones.index(b)], 1.) for b in ('spine04', 'neck01')); g0, g1 = g0[:3], g1[:3]; u = np.clip(((P0 - g0) @ (g1 - g0)) / ((g1 - g0) @ (g1 - g0)), 0, 1)[:, None]; face = smooth(0., .35, (SN * nrm(g0 + u * (g1 - g0) - P0)).sum(1))          # only what looks at the trunk can lie on it
        Z = splu(K).solve(rhs); P = Z[:n]; i_ = np.nonzero((s.free > 0) | s.under)[0]; f, un = s.free[i_], s.under[i_]
        for r in range(rounds):
            N = normals(Y, V.T); d, nn, j, w, over, near = s.touch(P[i_], Y, N, C); on = 1 - smooth(.001, .009, over); g = s.gap + .004 * near
            a = smooth(-s.soft, 0, g - d) * smooth(-.060, -.045, d) * f * on * face[i_]; b = smooth(-s.soft, 0, d + s.deep) * un * on * (1 - smooth(.020, .035, d)); need = np.where(un, -s.deep - d, g - d); act = np.where(un, s.pull * b, 2. * a) * s.low[i_]; k = np.nonzero(act > 1e-3)[0]
            v = (1 - un[k]) * (1 - .5 * near[k]); J = sp.csr_matrix((np.r_[np.ones(len(k)), -(w[k] * v[:, None]).ravel()], (np.r_[np.arange(len(k)), np.repeat(np.arange(len(k)), w.shape[1])], np.r_[i_[k], n + j[k].ravel()])), (len(k), n + m)); x = P[i_[k]] - v[:, None] * (Y[j[k]] * w[k][..., None]).sum(1) + need[k, None] * nn[k]; A = sp.diags(act[k]); Z = splu((K + J.T @ A @ J).tocsc()).solve(rhs + J.T @ (A @ x)); P, Y = .3 * P + .7 * Z[:n], .3 * Y + .7 * Z[n:]
        # next to the armhole, at once: the hidden shirt under the waistcoat, and the sleeve's beginning through the hole, clear of the rolled edge
        N = normals(Y, V.T); i_ = np.nonzero(s.ds < .024)[0]; f = (1 - smooth(.012, .024, s.ds[i_])) * s.low[i_]
        for r in range(3): d, nn, _, _, over, _ = s.touch(P[i_], Y, N, C); P[i_] -= nn * (np.maximum(0, d + .010) * f * (1 - smooth(.010, .018, over)) * (1 - smooth(.025, .040, d)))[:, None]
        S.put(P); V.put(Y)
        u, _, vt = np.linalg.svd(V.R); R = u @ vt          # the rolled edge is carried by the armhole's edge itself: skinned alone it came off it below the arm
        for t, (k, w) in zip(s.trims, s.bind): t.pose(M); q = t.X[:, None] - V.X[k]; t.put(((Y[k] + np.einsum('ijkl,ijl->ijk', R[k], q)) * w[..., None]).sum(1))
        s.P, s.Y = P, Y; s.DP, s.DV = P - P0, Y - Y0
