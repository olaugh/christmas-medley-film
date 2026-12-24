"""Batched kinematics in plain numpy: every function works on arrays whose first axis is the frame (or the pose), so a whole piece is solved at once.

    R = Rig.of(character)            rest skeleton read from the armature (names, parents, rest matrices, finger tips)
    p = Pose(R, n)                   local rotations of the driven bones, n frames; p.fk('wrist.L') -> (rotation, position) in armature space
    limb(...)                        two-bone arm or leg with twist shared to the forearm, clavicle assist
    lm(f, x0)                        batched Levenberg-Marquardt with numeric derivatives: f((n, p)) -> (n, r)
Bone axes as in base.py: +X bends, Y along the bone, Z sideways; a local rotation is Rz(z) Rx(x) Ry(y)."""
import numpy as np
EYE = np.eye(3)


# ---------------------------------------------------------------- small algebra, vectorised over leading axes
def nrm(v): return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))
def dot(a, b): return (a * b).sum(-1, keepdims=True)
def mv(R, v): return (R @ v[..., None])[..., 0]
def tr(R): return np.swapaxes(R, -1, -2)
def rx(a): c, s = np.cos(a), np.sin(a); o, i = np.zeros_like(c), np.ones_like(c); return np.stack([i, o, o, o, c, -s, o, s, c], -1).reshape(*c.shape, 3, 3)
def ry(a): c, s = np.cos(a), np.sin(a); o, i = np.zeros_like(c), np.ones_like(c); return np.stack([c, o, s, o, i, o, -s, o, c], -1).reshape(*c.shape, 3, 3)
def rz(a): c, s = np.cos(a), np.sin(a); o, i = np.zeros_like(c), np.ones_like(c); return np.stack([c, -s, o, s, c, o, o, o, i], -1).reshape(*c.shape, 3, 3)
def zxy(x, y=0., z=0.): x, y, z = np.broadcast_arrays(*(np.asarray(q, float) for q in (x, y, z))); return rz(z) @ rx(x) @ ry(y)
def rotvec(v):
    """exp of a rotation vector"""
    v = np.asarray(v, float); a = np.linalg.norm(v, axis=-1)[..., None, None]; k = v / np.maximum(1e-12, a[..., 0]); x, y, z = k[..., 0], k[..., 1], k[..., 2]; o = np.zeros_like(x)
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*x.shape, 3, 3); return EYE + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
def logvec(R):
    """rotation vector of a matrix, safe near 0 and 180 degrees"""
    q = quat(R); w = q[..., :1]; v = q[..., 1:] * np.where(w < 0, -1., 1.); w = np.abs(w); s = np.linalg.norm(v, axis=-1, keepdims=True); return v * np.where(s < 1e-9, 2., 2 * np.arctan2(s, w) / np.maximum(s, 1e-12))
def quat(R):
    """(w, x, y, z) of rotation matrices"""
    R = np.asarray(R); m = R.reshape(-1, 3, 3); t = np.stack([m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], 1); k = t.argmax(1); q = np.empty((len(m), 4)); d = lambda i, j, g: m[g, i, j]
    for c in range(4):
        g = np.nonzero(k == c)[0]
        if not len(g): continue
        if c == 0: s = np.sqrt(np.maximum(0, t[g, 0] + 1)) * 2; q[g] = np.stack([s / 4, (d(2, 1, g) - d(1, 2, g)) / s, (d(0, 2, g) - d(2, 0, g)) / s, (d(1, 0, g) - d(0, 1, g)) / s], 1)
        else:
            i = c - 1; j, l = (i + 1) % 3, (i + 2) % 3; s = np.sqrt(np.maximum(0, 1 + d(i, i, g) - d(j, j, g) - d(l, l, g))) * 2; r = np.empty((len(g), 4)); r[:, 0] = (d(l, j, g) - d(j, l, g)) / s; r[:, 1 + i] = s / 4; r[:, 1 + j] = (d(j, i, g) + d(i, j, g)) / s; r[:, 1 + l] = (d(l, i, g) + d(i, l, g)) / s; q[g] = r
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).reshape(*R.shape[:-2], 4)
def unquat(q): q = q / np.linalg.norm(q, axis=-1, keepdims=True); w, x, y, z = np.moveaxis(q, -1, 0); return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)
def slerp(A, B, u): """rotation matrices; u (n,) or scalar"""; A, B = np.broadcast_arrays(A, B); return A @ rotvec(logvec(tr(A) @ B) * np.asarray(u, float)[..., None])
def basis(y, z):
    """rotation whose Y is y and whose Z is as near z as possible"""
    y = nrm(y); z = nrm(z - y * dot(y, z)); return np.stack([np.cross(y, z), y, z], -1)
def swing(a, b):
    """the smallest rotation taking direction a to b"""
    a, b = np.broadcast_arrays(nrm(a), nrm(b)); v = np.cross(a, b); c = dot(a, b)[..., 0]; s = np.linalg.norm(v, axis=-1); return rotvec(v * (np.arctan2(s, c) / np.maximum(s, 1e-12))[..., None])
def twist_about(R, axis):
    """how far R turns about its axis (radians), by the swing-twist split"""
    q = quat(R); return 2 * np.arctan2(dot(q[..., 1:], np.broadcast_to(axis, q[..., 1:].shape))[..., 0], q[..., 0])
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi
def mat(R, p): M = np.zeros((*R.shape[:-2], 4, 4)); M[..., :3, :3] = R; M[..., :3, 3] = p; M[..., 3, 3] = 1; return M
def inv(M): R = tr(M[..., :3, :3]); return mat(R, -mv(R, M[..., :3, 3]))
def orth(M):
    """a matrix without its scale"""
    M = np.array(M, float); M[..., :3, :3] = M[..., :3, :3] / np.linalg.norm(M[..., :3, :3], axis=-2, keepdims=True); return M
def apply(M, p): return mv(M[..., :3, :3], p) + M[..., :3, 3]
def mixm(A, B, u): u = np.asarray(u, float); return mat(slerp(A[..., :3, :3], B[..., :3, :3], u), A[..., :3, 3] * (1 - u[..., None]) + B[..., :3, 3] * u[..., None])


# ---------------------------------------------------------------- the solver
def lm(f, x0, iters=25, lo=None, hi=None, h=1e-4, lam=1e-3, chunk=4096):
    """minimise |f(x)|^2 for each row of x0 independently"""
    x0 = np.asarray(x0, float)
    if len(x0) > chunk:
        i = np.array_split(np.arange(len(x0)), -(-len(x0) // chunk)); return np.concatenate([lm(lambda x, *a, j=j: f(x, j), x0[j], iters, None if lo is None else np.broadcast_to(lo, x0.shape)[j], None if hi is None else np.broadcast_to(hi, x0.shape)[j], h, lam, chunk) for j in i])
    import inspect
    two = len([p for p in inspect.signature(f).parameters.values() if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD]) > 1; n, p = x0.shape; idx = np.arange(n); g = (lambda x, k: f(x, k)) if two else (lambda x, k: f(x))
    clip = (lambda x: x) if lo is None else (lambda x: np.clip(x, lo, hi)); x = clip(x0.copy()); r = g(x, idx); c = (r * r).sum(1); L = np.full(n, lam)
    for _ in range(iters):
        J = np.empty((n, r.shape[1], p))
        for k in range(p): q = x.copy(); q[:, k] += h; J[:, :, k] = (g(q, idx) - r) / h
        A = np.einsum('nri,nrj->nij', J, J); b = np.einsum('nri,nr->ni', J, r); D = np.einsum('nii->ni', A); d = np.linalg.solve(A + np.eye(p) * (L[:, None] * (D + 1e-9))[:, None, :], b[..., None])[..., 0]
        y = clip(x - d); s = g(y, idx); e = (s * s).sum(1); ok = e < c; x[ok], r[ok] = y[ok], s[ok]; done = np.abs(c - np.minimum(e, c)).max(); c = np.minimum(c, e); L = np.where(ok, np.maximum(L * .3, 1e-9), np.minimum(L * 6, 1e6))
        if done < 1e-12 and ok.any(): break
    return x


# ---------------------------------------------------------------- the skeleton
class Rig:
    @staticmethod
    def of(char):
        bones = char.arm.data.bones; s = Rig(); s.names = [b.name for b in bones]; s.i = {n: k for k, n in enumerate(s.names)}; s.parent = [s.i[b.parent.name] if b.parent else -1 for b in bones]
        s.M = np.array([np.array(b.matrix_local) for b in bones]); u, _, v = np.linalg.svd(s.M[:, :3, :3]); s.M[:, :3, :3] = u @ v; s.len = np.array([b.length for b in bones]);          # exactly square: tiny skews double at every joint of a chain otherwise
        s.meta = char.meta; s.name = char.name; s.local = np.array([np.linalg.inv(s.M[p]) @ m if p >= 0 else m for p, m in zip(s.parent, s.M)]); s.setup(); s.feel(char); return s
    def setup(s):
        s.tip, s.rad = {}, {}
        for x in 'LR':
            for f in range(1, 6):
                r = s.meta['finger_radius'][x][f - 1]; s.rad[x, f] = r; s.tip[x, f] = np.array([0, s.meta['fingers'][x][f - 1][2] - r, 0])    # the middle of the ball of the fingertip, in the last joint's frame
        s.palm = {}
        for x in 'LR': m = np.array(s.meta['palm'][x], float); m[:3, :3] = basis(m[:3, 1], m[:3, 2]); s.palm[x] = m          # exactly square, or every fitted hand would be skewed
        s.arm = sum(s.meta['arm']); s.H = s.meta['height']
    def feel(s, char):
        """the hands as they are drawn (skin, gloves, hoofs; no fur), because meta's finger lengths and thicknesses are not always those of the mesh:
        tip, rad = the ball of each fingertip (last joint's frame); flesh[side, f] = [(joint 0..2, place in its frame, radius)] ... the last is the ball; pad[side] = [(place in the wrist's frame, radius)] of the palm"""
        from scipy.spatial import ConvexHull
        s.flesh, s.pad = {}, {}; A = np.linalg.inv(np.array(char.arm.matrix_world)); G = {}
        for o in char.objects:
            if o.type != 'MESH' or len(o.data.vertices) > 150000 or any(q in o.name for q in ('fur', 'hair', 'nail')): continue
            nm = {g.index: g.name for g in o.vertex_groups if g.name.startswith(('finger', 'metacarpal', 'wrist'))}
            if not nm: continue
            M = A @ np.array(o.matrix_world)
            for v in o.data.vertices:
                w, b = max(((q.weight, nm.get(q.group) or '') for q in v.groups), default=(0, ''))
                if b: G.setdefault(b, []).append(M[:3, :3] @ np.array(v.co) + M[:3, 3])
        G = {k: np.array(v) for k, v in G.items()}; loc = lambda bone, P: (P - s.M[s.i[bone]][:3, 3]) @ s.M[s.i[bone]][:3, :3]
        for x in 'LR':
            for f in range(1, 6):
                F = []; ok = all(len(G.get(f'finger{f}-{j}.{x}', ())) > 12 for j in (1, 2, 3)); r0 = s.rad[x, f]
                if ok:
                    for j in (1, 2, 3):
                        b = f'finger{f}-{j}.{x}'; P = np.vstack([G[q] for q in (f'finger{f}-{i}.{x}' for i in (j - 1, j, j + 1)) if q in G]); L = loc(b, P); n = np.linalg.norm(s.local[s.i[f'finger{f}-{j + 1}.{x}']][:3, 3]) if j < 3 else 0
                        if j == 3:
                            D = loc(b, G[b]); top = np.percentile(D[:, 1], 99.5); hw = .5 * np.ptp(np.percentile(D[D[:, 1] > .35 * top, 0], [2, 98])); E = D[D[:, 1] > top - .9 * hw]; E = E[ConvexHull(E).vertices]; q = np.linalg.lstsq(np.c_[2 * E, np.ones(len(E))], (E * E).sum(1), rcond=None)[0]; r = float(np.clip(np.sqrt(max(1e-9, q[3] + q[:3] @ q[:3])), .55 * hw, hw)); c = np.array([np.clip(q[0], -.35 * hw, .35 * hw), top - r, np.clip(q[2], -.35 * hw, .35 * hw)]); at = [.35 * c[1]]
                        else: at = [.5 * n, n]
                        for y in at:
                            m = np.abs(L[:, 1] - y) < .35 * r0; k = L[m] if m.sum() > 6 else L; lo, hi = np.percentile(k[:, [0, 2]], [3, 97], axis=0); d = .5 * (hi - lo); F.append((j - 1, np.array([.5 * (lo + hi)[0], y, .5 * (lo + hi)[1]]), float(np.clip(d.mean(), .6 * r0, 1.6 * r0))))
                    F.append((2, c, r)); s.tip[x, f], s.rad[x, f] = c, r
                else:
                    n = [np.linalg.norm(s.local[s.i[f'finger{f}-{j}.{x}']][:3, 3]) for j in (2, 3)]; o = lambda y: np.array([0, y, 0]); F = [(0, o(n[0] * .5), r0 * 1.12), (0, o(n[0]), r0 * 1.08), (1, o(n[1] * .5), r0 * 1.04), (1, o(n[1]), r0 * 1.02), (2, s.tip[x, f] * .5, r0), (2, s.tip[x, f], r0 * .98)]
                s.flesh[x, f] = F
            H = [G[k] for k in G if k.endswith(x) and k.startswith(('metacarpal', 'wrist', 'finger')) and not k.startswith(('finger1', 'metacarpal1')) and '-2' not in k and '-3' not in k]; w = f'wrist.{x}'; I = np.linalg.inv(s.palm[x]); K = np.array([(I @ s.finger_base(x, f)[0])[:3, 3] for f in (2, 3, 4, 5)]); o = (I @ [0, 0, 0, 1.])[:3]; o[2] = K[:, 2].mean(); Q = [*K, *(K[[0, 1, 2, 3]] * .55 + o * .45), .1 * K.mean(0) + .9 * o]; L = loc(w, np.vstack(H)) @ I[:3, :3].T + I[:3, 3] if H else np.zeros((0, 3)); s.pad[x] = []; e = .5 * np.linalg.norm(K[0] - K[1])
            for q in Q:
                m = np.hypot(L[:, 0] - q[0], L[:, 1] - q[1]) < e if len(L) else np.zeros(0, bool); lo, hi = np.percentile(L[m, 2], [4, 96]) if m.sum() > 8 else (q[2] - e, q[2] + e); r = float(np.clip(.5 * (hi - lo), .6 * e, 2.2 * e)); s.pad[x].append(((s.palm[x] @ [q[0], q[1], .5 * (lo + hi), 1.])[:3], r))
    def chain(s, bone, root=None):
        o = []; k = s.i[bone]
        while k >= 0 and s.names[k] != root: o.append(k); k = s.parent[k]
        return o[::-1]
    def head(s, bone): return s.M[s.i[bone]][:3, 3]
    def tail(s, bone): return (s.M[s.i[bone]] @ [0, s.len[s.i[bone]], 0, 1])[:3]
    def finger_base(s, side, f):
        """(first joint's rest matrix, second's and third's local rests) in the wrist's frame"""
        w = np.linalg.inv(s.M[s.i[f'wrist.{side}']]); a, b, c = (s.i[f'finger{f}-{k}.{side}'] for k in (1, 2, 3)); return w @ s.M[a], s.local[b], s.local[c]


class Pose:
    """local rotations (n, 3, 3) of the bones that move, the root's shift, and the world matrices they give"""
    def __init__(s, rig, n): s.rig, s.n, s.R, s.loc, s._w = rig, n, {}, np.zeros((n, 3)), {}
    def set(s, bone, R): s.R[bone] = np.broadcast_to(R, (s.n, 3, 3)); s._w = {}; return s
    def rot(s, bone, x=0., y=0., z=0.): return s.set(bone, zxy(x, y, z))
    def fk(s, bone):
        """world (armature) matrix of a bone, all frames"""
        w = s._w.get(bone)
        if w is None:
            k = s.rig.i[bone]; p = s.rig.parent[k]; L = s.rig.local[k]
            if p < 0: M = np.broadcast_to(L, (s.n, 4, 4)).copy(); M[:, :3, 3] += s.loc
            else: M = s.fk(s.rig.names[p]) @ L
            if bone in s.R: M = M.copy(); M[:, :3, :3] = M[:, :3, :3] @ s.R[bone]
            w = s._w[bone] = M
        return w
    def base(s, bone):
        """the bone's matrix if its own rotation were zero"""
        k = s.rig.i[bone]; p = s.rig.parent[k]; return s.fk(s.rig.names[p]) @ s.rig.local[k] if p >= 0 else np.broadcast_to(s.rig.local[k], (s.n, 4, 4))
    def world(s, bone, R): """turn the bone so that its armature-space axes are R"""; return s.set(bone, tr(s.base(bone)[:, :3, :3]) @ R)
    def turn(s, bone, R): """turn the bone by R given in armature space, on top of what it has"""; return s.world(bone, R @ s.fk(bone)[:, :3, :3])


def settle_turns(t, most=np.radians(250)):
    """a forearm that has gone once round while the wrist was sharply bent (where twist has no direction) comes back within a fifth of a second instead of staying wound up"""
    if np.abs(t).max() < most: return t
    from scipy.ndimage import gaussian_filter1d
    k = np.zeros(len(t)); c = 0.
    for i, a in enumerate(t):
        if abs(a - 2 * np.pi * c) > most: c = float(np.round(a / (2 * np.pi)))
        k[i] = c
    return t - 2 * np.pi * gaussian_filter1d(k, 4.)


def limb(P, side, target, R_end, pole, leg=False, twist=.75, up_twist=.5, clav=(.22, .10), stretch=.35):
    """bring the wrist (foot) of `side` to target (n,3) turned R_end (n,3,3). pole: direction the elbow (knee) points to. Returns dict(miss, wrist bend, twist)"""
    r = P.rig; n = P.n; a1, a2, b1, b2, e = ((f'upperleg01.{side}', f'upperleg02.{side}', f'lowerleg01.{side}', f'lowerleg02.{side}', f'foot.{side}') if leg else (f'upperarm01.{side}', f'upperarm02.{side}', f'lowerarm01.{side}', f'lowerarm02.{side}', f'wrist.{side}'))
    H = [r.head(q) for q in (a1, b1, e)]; l1, l2 = np.linalg.norm(H[1] - H[0]), np.linalg.norm(H[2] - H[1]); target = np.broadcast_to(target, (n, 3)); R_end = np.broadcast_to(R_end, (n, 3, 3)); pole = np.broadcast_to(np.asarray(pole, float), (n, 3))
    for q in (a1, a2, b1, b2, e): P.R.pop(q, None)
    P._w = {}
    if not leg:                                                         # the shoulder girdle follows the arm, and reaches when the arm is short
        c, sh = f'clavicle.{side}', f'shoulder01.{side}'; P.R.pop(c, None); P.R.pop(sh, None); P._w = {}; S = P.fk(a1)[:, :3, 3]; T0 = P.fk('spine01')[:, :3, :3]; rest = mv(T0 @ tr(r.M[r.i['spine01']][:3, :3]), H[1] - H[0]); d = target - S; mid = d * .5 + pole * .35 * np.linalg.norm(rest[0])
        P.turn(c, rotvec(logvec(swing(rest, mid)) * clav[0])); P.turn(sh, rotvec(logvec(swing(rest, mid)) * clav[1])); S = P.fk(a1)[:, :3, 3]; d = target - S; D = np.linalg.norm(d, axis=1); need = np.clip(D - .955 * (l1 + l2), 0, None); C = P.fk(c)[:, :3, 3]; arm = S - C; L = np.linalg.norm(arm, axis=1)
        full = logvec(swing(arm, d)); ang = np.linalg.norm(full, axis=1); go = np.minimum(np.minimum(stretch, ang), 1.25 * need / np.maximum(1e-6, L * np.sin(np.clip(ang, .3, np.pi - .3)))); P.turn(c, rotvec(full * (go / np.maximum(ang, 1e-6))[:, None]))
    S = P.fk(a1)[:, :3, 3]; M1, M2 = r.M[r.i[a1]][:3, :3], r.M[r.i[b1]][:3, :3]; u0, f0 = H[1] - H[0], H[2] - H[1]; h0 = nrm(np.cross(u0, f0)); fr = lambda y, x: np.stack([x, y, np.cross(x, y)], -1); F0 = lambda M, y: M.T @ fr(nrm(y), nrm(h0 - nrm(y) * (h0 @ nrm(y)))); aim = target; goal = target; lim = (l1 + l2) * .9985
    for it in range(5):                                                # the twisting halves of the bones are not quite in line, so the end lands a few mm off: aim again
        for q in (a2, b2, e): P.R.pop(q, None)
        P._w = {}; d = aim - S; D = np.linalg.norm(d, axis=1); u = d / np.maximum(D, 1e-9)[:, None]; D = np.clip(D, abs(l1 - l2) * 1.02 + 1e-4, lim); T = S + u * D[:, None]
        ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); pp = nrm(pole - u * dot(pole, u)); E = S + u * (l1 * ca)[:, None] + pp * (l1 * np.sqrt(np.maximum(0, 1 - ca * ca)))[:, None]; hx = nrm(np.cross(pp, u))      # normal of the bend plane: steady even when the arm is straight
        RU = fr(nrm(E - S), hx) @ F0(M1, u0).T; RF = fr(nrm(T - E), hx) @ F0(M2, f0).T; b0 = P.base(a1)[:, :3, :3]; loc = tr(b0) @ RU; tw = wrap(twist_about(loc, np.array([0, 1., 0]))); P.set(a1, loc @ ry(-tw * up_twist)); P.world(a2, P.base(a2)[:, :3, :3] @ ry(tw * up_twist)); P.world(b1, RF)
        b = P.base(e)[:, :3, :3]; rel = tr(b) @ R_end; ax = mv(tr(b), P.fk(b2)[:, :3, 1]); t = np.unwrap(wrap(twist_about(rel, ax))); t = settle_turns(t - 2 * np.pi * np.round(np.median(t) / (2 * np.pi))); P.rot(b2, 0, t * twist); P.world(e, R_end); off = goal - P.fk(e)[:, :3, 3]; aim = aim + off
    miss = np.linalg.norm(off, axis=1); return dict(miss=miss, bend=np.degrees(np.linalg.norm(logvec(tr(P.base(e)[:, :3, :3]) @ R_end), axis=1)), twist=np.degrees(t), elbow=E, reach=np.linalg.norm(goal - S, axis=1) / (l1 + l2))


def arm_cost(P, side, target, R_end, pole, angles, avoid=None):
    """for each candidate swivel of the elbow about the shoulder-wrist line: how much the wrist must bend and twist (n, k). Used to choose natural elbows"""
    r = P.rig; w, l = f'wrist.{side}', f'lowerarm01.{side}'; S = P.fk(f'upperarm01.{side}')[:, :3, 3]; H = [r.head(q) for q in (f'upperarm01.{side}', l, w)]; l1, l2 = np.linalg.norm(H[1] - H[0]), np.linalg.norm(H[2] - H[1]); d = target - S; D = np.clip(np.linalg.norm(d, axis=1), .05 * (l1 + l2), (l1 + l2) * .998); u = nrm(d); pp = nrm(pole - u * dot(pole, u))
    ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); sa = np.sqrt(np.maximum(0, 1 - ca * ca)); f0 = H[2] - H[1]; h0 = nrm(np.cross(H[1] - H[0], f0)); M2 = r.M[r.i[l]][:3, :3]; fr = lambda y, x: np.stack([x, y, np.cross(x, y)], -1); F0 = M2.T @ fr(nrm(f0), nrm(h0 - nrm(f0) * (h0 @ nrm(f0)))); W0 = M2.T @ r.M[r.i[w]][:3, :3]; out = []; El = []
    for a in angles:
        q = mv(rotvec(u * a), pp); E = S + u * (l1 * ca)[:, None] + q * (l1 * sa)[:, None]; RF = fr(nrm(target - E), nrm(np.cross(q, u))) @ F0.T; rel = tr(RF @ W0) @ R_end; y = mv(tr(RF @ W0), nrm(target - E)); t = wrap(twist_about(rel, y)); sw = np.linalg.norm(logvec(rel @ rotvec(-np.broadcast_to(y, (len(t), 3)) * 0)), axis=1); q_ = quat(rel); v = q_[:, 1:]; along = dot(v, y); bend = 2 * np.arctan2(np.linalg.norm(v - y * along, axis=1), np.hypot(q_[:, 0], along[:, 0]))
        c = (np.degrees(bend) / 45) ** 2 + (np.degrees(t) / 85) ** 4 + (a / 1.1) ** 2 * .5
        if avoid is not None: c = c + avoid(E)
        out.append(c); El.append(E)
    return np.stack(out, 1)


def swivel(P, side, target, R_end, pole, smooth=None, avoid=None, span=1.5, k=21, temp=.12):
    """pole directions that keep the wrist easy: a soft choice among swivels, smoothed over time by `smooth`"""
    r = P.rig; n = P.n; target = np.broadcast_to(target, (n, 3)); R_end = np.broadcast_to(R_end, (n, 3, 3)); pole = np.broadcast_to(np.asarray(pole, float), (n, 3)); an = np.linspace(-span, span, k); c = arm_cost(P, side, target, R_end, pole, an, avoid); w = np.exp(-(c - c.min(1, keepdims=True)) / temp); a = (w * an).sum(1) / w.sum(1)
    if smooth is not None: a = smooth(a)
    u = nrm(target - P.fk(f'upperarm01.{side}')[:, :3, 3]); return mv(rotvec(u * a[:, None]), nrm(pole - u * dot(pole, u)))


# ---------------------------------------------------------------- fingers
JOINT = {'spread': 0, 'a': 1, 'b': 2, 'c': 3}
LO = {1: np.radians([-40, -35, -25, -30]), 0: np.radians([-24, -28, -4, -4])}; HI = {1: np.radians([45, 48, 65, 78]), 0: np.radians([24, 96, 112, 85])}
def finger_frames(rig, side, f, q):
    """the three joints' turns and places in the wrist's frame: ((R1, p1), (R2, p2), (R3, p3)), each (n, ...)"""
    A, B, C = rig.finger_base(side, f); R1 = A[:3, :3] @ zxy(q[:, 1], 0., q[:, 0]); p1 = np.broadcast_to(A[:3, 3], (len(q), 3)); p2 = p1 + mv(R1, np.broadcast_to(B[:3, 3], (len(q), 3))); R2 = R1 @ B[:3, :3] @ rx(q[:, 2]); p3 = p2 + mv(R2, np.broadcast_to(C[:3, 3], (len(q), 3))); return (R1, p1), (R2, p2), (R2 @ C[:3, :3] @ rx(q[:, 3]), p3)
def finger_fk(rig, side, f, q):
    """q (n, 4): sideways, knuckle, middle, last joint in radians -> positions in the wrist's frame: joints 1..3 and the ball of the tip (n, 4, 3), and the last joint's rotation"""
    (_, p1), (_, p2), (R3, p3) = finger_frames(rig, side, f, q); return np.stack([p1, p2, p3, p3 + mv(R3, np.broadcast_to(rig.tip[side, f], (len(q), 3)))], 1), R3


def solve_finger(rig, side, f, goal, w, q0, clear=None, wc=1., prior=.012, iters=9):
    """finger f of `side` for all frames: the ball of the tip to goal (n, 3) in the wrist's frame with weight w (n,), staying near the angles q0 (n, 4).
    clear: (point (n,3), normal (n,3), height (n,)): the tip stays at least that high above a plane"""
    th = int(f == 1); L = sum(rig.meta['fingers'][side][f - 1]); s = 1 / L; w = np.asarray(w, float)
    def fun(q, i):
        X, R = finger_fk(rig, side, f, q); e = (X[:, 3] - goal[i]) * (s * w[i])[:, None]; d = (q - q0[i]) * np.array([1., .7, .7, .9]) * prior * (1 + 5 * (1 - w[i]))[:, None]; o = [e * 3, d * 3]
        if clear is not None: o.append(np.minimum(0, dot(X[:, 3] - clear[0][i], clear[1][i])[:, 0] - clear[2][i])[:, None] * 3 * s * wc)
        return np.concatenate(o, 1)
    q = lm(fun, np.clip(q0, LO[th], HI[th]), iters, LO[th], HI[th], lam=1e-4); X, _ = finger_fk(rig, side, f, q); return q, np.linalg.norm(X[:, 3] - goal, axis=1)


def set_fingers(P, side, Q):
    """Q (n, 5, 4) radians"""
    for f in range(1, 6):
        q = Q[:, f - 1]; P.rot(f'finger{f}-1.{side}', q[:, 1], 0., q[:, 0]); P.rot(f'finger{f}-2.{side}', q[:, 2]); P.rot(f'finger{f}-3.{side}', q[:, 3])
