"""Bodies as solids, for "does this go through that": a character at rest (skin, clothes, hair, hats, ears, antlers; no fur) as distances, negative inside.
    S = Solid.of(char, rig)     S.torso, S.head, S.legs (hands.Field in armature space);  a part ends where the next one begins, so each can be moved by its own bone
    Trunk(rig, lean, hold)      where chest and head go when the trunk leans and the head is held or turned (many postures at once)
    search(cost, x0, sd)        minimum of a cost that takes many candidates at once
Points of the body inside an instrument say nothing when a thin neck is all inside a big head, so everything here asks the other way round: points of the instrument inside the body."""
import hashlib, os
import numpy as np
from . import ik, hands
from .ik import nrm, mv, tr, rotvec, mat, inv, apply
from .place import HEAD
from .body import SPINE, NECK
ARMS = ('upperarm', 'lowerarm', 'wrist', 'metacarpal', 'finger')          # collar bone and shoulder belong to the trunk here
SKIP = ('_fur_', 'lash', 'brows', 'teeth', 'tongue', 'mouthline', 'bell', 'nail')


def surface(char, step):
    """points all over the drawn meshes, at most `step` apart, in armature space, and the part of the body each belongs to (0 torso, 1 head, 2 legs, 3 arms)"""
    A = np.linalg.inv(np.array(char.arm.matrix_world)); P, K = [], []; g = np.random.default_rng(1)
    for o in char.objects:
        if o.type != 'MESH' or len(o.data.vertices) < 30 or any(q in o.name for q in SKIP): continue
        me = o.data; n = len(me.vertices); a = np.empty(3 * n, 'f'); me.vertices.foreach_get('co', a); M = A @ np.array(o.matrix_world); V = a.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]; cls = np.array([3 if q.name.startswith(ARMS) else 1 if q.name.startswith(HEAD) else 2 if q.name.startswith(('upperleg', 'lowerleg', 'foot', 'toe')) else 0 for q in o.vertex_groups] or [0]); w = np.full((n, 4), 0.); on_head = o.parent_type == 'BONE' and o.parent_bone.startswith(HEAD)
        for i, v in enumerate(me.vertices):
            for q in v.groups: w[i, cls[q.group]] += q.weight
        k = np.where(w.sum(1) > 0, w.argmax(1), 1 if on_head else 0); me.calc_loop_triangles(); T = np.empty(3 * len(me.loop_triangles), 'i4'); me.loop_triangles.foreach_get('vertices', T); T = T.reshape(-1, 3); a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; ar = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1); m = np.ceil(ar / (.35 * step * step)).astype(int); t = np.repeat(np.arange(len(T)), m); u, v = g.random(len(t)), g.random(len(t)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]; P += [V, a[t] + (b - a)[t] * u[:, None] + (c - a)[t] * v[:, None]]; K += [k, k[T[t, 0]]]
    return np.vstack(P), np.concatenate(K)


class Solid:
    @staticmethod
    def of(char, rig):
        from scipy.ndimage import binary_fill_holes, binary_closing, binary_dilation, binary_erosion, distance_transform_edt as edt
        from scipy.spatial import cKDTree
        s = Solid(); h = .0052 * rig.H; P, K = surface(char, .75 * h); sig = hashlib.sha1(P[::7].astype('f').tobytes() + K.astype('i1').tobytes() + b'5').hexdigest()[:16]; path = os.path.join(hands.OUT, 'fields', f'body-{sig}.npz')
        if os.path.exists(path): z = np.load(path); s.torso, s.head, s.legs = (hands.Field(z['lo'], float(z['h']), z[k]) for k in ('torso', 'head', 'legs')); s.body = [hands.Field(z['lo'], float(z['h']), z['torso'])]; return s
        lo = P.min(0) - 4 * h; n = np.ceil((P.max(0) + 4 * h - lo) / h).astype(int); q = np.rint((P - lo) / h).astype(int); S = np.zeros(n, bool); S[tuple(q.T)] = True; C = binary_closing(S, iterations=3) | S; vote = binary_fill_holes(C) | (sum(np.stack([binary_fill_holes(c) for c in np.moveaxis(C, a, 0)], a).astype('i1') for a in range(3)) >= 2); full = binary_fill_holes(S | binary_dilation(binary_erosion(vote & ~S), iterations=3, mask=vote & ~S));          # clothes are open at neck, cuffs and hem: inside is what is closed in two of three kinds of slices
        out = binary_dilation(~full, iterations=2)          # hidden layers (skin under a shirt) are no surface
        keep = out[tuple(q.T)]; P, K = P[keep], K[keep]; T = cKDTree(P); near = binary_dilation(S & out, iterations=5); idx = np.argwhere(near); d, j = T.query(idx * h + lo, workers=2); D = np.where(full, edt(full) * h, edt(~full) * h); D[near] = d; lab = np.full(n, -1, 'i1'); lab[near] = K[j]; far = full & ~near; e = edt(lab < 0, return_distances=False, return_indices=True); lab = lab[tuple(e)]
        for k, name in enumerate(('torso', 'head', 'legs')):
            M = full & (lab == k); G = np.where(M, -D, np.where(near & (lab == k), D, np.maximum(edt(~M) * h, 0 * D))).astype('f'); setattr(s, name, hands.Field(lo, h, G))
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + f'.{os.getpid()}.npz'; np.savez(tmp, lo=lo, h=h, torso=s.torso.G, head=s.head.G, legs=s.legs.G); os.replace(tmp, path); return s


def trunk(rig, n=1, lean=0., hold=None, turn=0.):
    """(chest, head, shoulders L, R): how chest (spine02) and head have moved from rest, (n,4,4), and the shoulder joints, when the spine leans forward by `lean` (rad) and the neck's bones share `hold` (n,3)"""
    P = ik.Pose(rig, n)
    for b in SPINE: P.turn(b, rotvec(np.array([lean / 4, 0, turn / 4])))
    if hold is not None:
        for b, k in NECK: P.turn(b, rotvec(np.broadcast_to(hold, (n, 3)) * k))
    at = lambda b: P.fk(b) @ np.linalg.inv(rig.M[rig.i[b]]); return at('spine02'), at('head'), P.fk('upperarm01.L')[:, :3, 3], P.fk('upperarm01.R')[:, :3, 3], at('spine01')


def deep(F, p, gap=0.): return np.maximum(0, gap - F(p))
def segment(a, b, k): t = np.linspace(0, 1, k)[:, None]; return a[..., None, :] * (1 - t) + b[..., None, :] * t
def elbow(S, W, a1, a2, pole, swing=0.):
    """the elbow between shoulder and wrist, on the side of `pole`, swung by angles `swing` about the line between them; S, W (n,3)"""
    d = W - S; D = np.linalg.norm(d, axis=-1, keepdims=True); u = d / np.maximum(D, 1e-9); D = np.clip(D, abs(a1 - a2) + 1e-4, .998 * (a1 + a2)); ca = (a1 * a1 + D * D - a2 * a2) / (2 * a1 * D); q = nrm(pole - u * (pole * u).sum(-1, keepdims=True)); q = mv(rotvec(u * np.asarray(swing)[..., None]), np.broadcast_to(q, np.broadcast_shapes(q.shape, u.shape))); return S + u * a1 * ca + q * a1 * np.sqrt(np.maximum(0, 1 - ca * ca))


def search(cost, x0, sd, n=60, gens=90, seed=3, starts=3):
    """covariance adapting search (CMA-ES, short form); cost((n, d)) -> (n,)"""
    d = len(x0); best = (np.inf, x0); mu = n // 3; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w ** 2).sum(); cc, cs = 4 / (d + 4), (me + 2) / (d + me + 3); c1 = 2 / ((d + 1.3) ** 2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((d + 2) ** 2 + me)); ds = 1 + cs; chi = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
    for st in range(starts):
        g = np.random.default_rng(seed + st); m = np.zeros(d) if not st else g.normal(0, .8, d); s = .6; C = np.eye(d); pc, ps = np.zeros(d), np.zeros(d)
        for k in range(gens):
            v, B = np.linalg.eigh(C); r = np.sqrt(np.maximum(v, 1e-14)); z = g.normal(size=(n, d)); y = z * r @ B.T; x = m + s * y; f = cost(x0 + x * sd); o = np.argsort(f)[:mu]
            if f[o[0]] < best[0]: best = (float(f[o[0]]), x0 + x[o[0]] * sd)
            yw = w @ y[o]; m = m + s * yw; ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / r)); hs = np.linalg.norm(ps) < 2.4 * chi * np.sqrt(1 - (1 - cs) ** (2 * k + 2)); pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * me) * yw; C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (y[o].T * w) @ y[o]; s *= np.exp(cs / ds * (np.linalg.norm(ps) / chi - 1)); C = (C + C.T) / 2
            if s * r.max() < 2e-3: break
    return best[1], best[0]
