"""Violin, viola, cello and double bass: where the instrument rests, the left hand on the fingerboard, the bow hand and the strokes."""
import numpy as np
import functools
from . import ik, hands, style, fretted, vary
from .ik import nrm, mv, tr, rotvec, basis, mat, inv, apply, mixm, dot
from .tracks import ease, path, smooth, window, join, noise, rng, RATE
from .score import chords
X, Y, Z = np.eye(3); I4 = np.eye(4)
SPREAD = dict(violin=(0, 2, 4, 5), viola=(0, 2, 4, 5), cello=(0, 1, 2, 3), dbass=(0, 1, 1.6, 2))          # semitones of the four fingers above the first


# ---------------------------------------------------------------- where it rests
def params(kind, x, s, I, rig):
    """a placement from a few numbers. chin instruments: yaw, rise, roll, and the place of the tail end; standing ones: lean, sideways lean, turn, place of the endpin"""
    if kind in ('violin', 'viola'):
        a, e, r, p = x[0], x[1], x[2], x[3:6]; y = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); side = nrm(np.cross(y, Z)); up = np.cross(side, y); z = up * np.cos(r) + side * np.sin(r); return mat(basis(y, z), np.asarray(p))
    lean, sidew, turn, px, py = x[:5]; y = nrm(np.array([np.sin(sidew), np.sin(lean), np.cos(lean) * np.cos(sidew)])); f = np.array([np.sin(turn), -np.cos(turn), 0]); R = basis(y, f); pin = np.array(I.at('endpin'))[:3, 3]; return mat(R, np.array([px, py, 0]) - R @ pin)


class Unit:
    """an instrument of full size as numbers only: its solid as a field, points all over it, and the anchors a placement needs"""
    def __init__(s, kind, variant=0):
        import hashlib, os, pickle, bpy, instruments as ins
        from mathutils import Matrix
        from .changes import sample
        d = os.path.dirname(ins.__file__); h = hashlib.sha1(b''.join(open(os.path.join(d, f), 'rb').read() for f in ('instruments.py', 'instruments_geo.py')) + b'8').hexdigest()[:10]; path = os.path.join(hands.OUT, 'fields', f'unit-{kind}{variant or ""}-{h}.pkl')
        if os.path.exists(path): s.__dict__.update(pickle.load(open(path, 'rb'))); s.F = hands.Field(s.F.lo, s.F.h, s.F.G); return
        I = ins.build(kind, variant, 1.); I.root.matrix_world = Matrix(); at = lambda *q: np.array(I.at(*q)); m = I.meta; s.pts = sample(I, 2600); s.body = m.get('body_length', 0.)
        if kind in ('egtr', 'bassgtr', 'nylon'):
            lo, hi = s.pts.min(0) - .02, s.pts.max(0) + .02; s.F = hands.Field.of(I, lo, hi, .007 if kind != 'bassgtr' else .008); s.nut = m['scale_length']; s.stop = {q: at('fret', *q)[:3, 3] for q in ((3, 2), (3, 7), (2, 14))}; s.pluck = {q: at('pluck', *q)[:3, 3] for q in ((2, .05), (m['strings'], .05))}; made = [*I.objs, I.root]
        else:
            big = kind in ('cello', 'dbass'); w = {'violin': .13, 'viola': .14, 'cello': .26, 'dbass': .38}[kind]
            s.F = hands.Field.of(I, (-w, -.35 if big else -.03, -.16 if big else -.07), (w, m['nut_y'] + (.28 if big else .12), .24 if big else .11), {'violin': .006, 'viola': .006, 'cello': .012, 'dbass': .018}[kind]); s.stop = {q: at('stop', *q)[:3, 3] for q in ((2, 1.), (2, 2.), (1, 7.), (2, 5.), (2, 6.))}; s.bow = {(k, u): at('bow_frame', k, u, .4, 0, 0) for k in (1, 2, 3, 4) for u in (.05, .25, .5, .75, .9)}; s.hair = I.bow.meta['hair_length']; s.back = at('chest' if big else 'shoulder')[:3, 3]; s.chin = None if big else at('chin')[:3, 3]; s.pin = at('endpin')[:3, 3] if big else None; s.nut = m['nut_y']; s.tail = None if big else np.array([[x_, 0., z_] for x_ in (-.03, 0, .03) for z_ in (-.015, 0)]); made = [*I.objs, *I.bow.objs, I.root, I.bow.root]
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.{os.getpid()}'; pickle.dump(dict(s.__dict__), open(tmp, 'wb')); os.replace(tmp, path)
        for o in made:
            try: bpy.data.objects.remove(o)
            except Exception: pass


def params(kind, x, U):
    """placement and size from a few numbers. chin instruments: yaw, rise, roll, place of the tail end, size; standing ones: lean, sideways lean, turn, place of the endpin, size"""
    if kind in ('violin', 'viola'): a, e, r = x[:3]; y = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); side = nrm(np.cross(y, Z)); up = np.cross(side, y); z = up * np.cos(r) + side * np.sin(r); return mat(basis(y, z), np.asarray(x[3:6])), float(np.exp(x[6]))
    lean, sidew, turn, px, py, ls = x; k = float(np.exp(ls)); y = nrm(np.array([np.sin(sidew), np.sin(lean), np.cos(lean) * np.cos(sidew)])); R = basis(y, np.array([np.sin(turn), -np.cos(turn), 0])); return mat(R, np.array([px, py, 0]) - R @ U.pin * k), k


def settle(kind, rig, clouds, size):
    """search a comfortable place and size: the body touches where it should and nowhere deeply, the bow clears face and body, both hands reach without crossing the instrument. clouds: points of the body in the posture of playing"""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    U = Unit(kind); H = rig.H; big = kind in ('cello', 'dbass'); g = np.random.default_rng(3); pick = lambda P, n: P[g.permutation(len(P))[:n]]; T, D, L = pick(clouds['torso'], 1300), pick(clouds['face'], 1300), pick(clouds['legs'], 900); tt, td, tl = cKDTree(clouds['torso'][::3]), cKDTree(clouds['face'][::3]), cKDTree(L); S = {q: clouds['shoulder' + q] for q in 'LR'}; La = rig.arm; a1, a2 = rig.meta['arm']; hl = sum(rig.meta['fingers']['L'][2]) + np.linalg.norm(rig.palm['L'][:3, 3])
    lw = (np.array([.35, 0, -.70]) if not big else np.array([.80, 0, .20])) * hl; pole = nrm(np.array((.25, -.15, -1.) if not big else (.9, -.15, -.35)))
    if kind == 'cello': x0 = np.array([np.radians(24), np.radians(7), 0., .0, clouds['front'] - .22 * H, np.log(size)]); sc = np.array([.10, .07, .14, .04, .05, .14])
    elif big: x0 = np.array([np.radians(10), np.radians(6), np.radians(-24), .10 * H, clouds['front'] - .16 * H, np.log(size)]); sc = np.array([.10, .07, .18, .05, .05, .12])
    else: x0 = np.array([np.radians(32), np.radians(-4), np.radians(16), S['L'][0] * .40, clouds['front'] + .01 * H, S['L'][2] - .035 * H, np.log(size)]); sc = np.array([.16, .12, .12, .03, .03, .03, .06])
    pl = np.linalg.norm(rig.palm['R'][:3, 3]); wy, wz = .063 + .21 * pl, .88 * pl          # the wrist over the bow: from the finished grips of elves and reindeer
    bx = np.linspace(0, 1, 9); sleeve = None if big else Sleeve(rig, clouds); rpole = nrm(np.array([-.75, .10, -.65])); sw_ = np.array([-1., -.6, -.3, 0, .3, .6, 1.])
    def cost(x, parts=False):
        M, k = params(kind, x, U); R, o0 = M[:3, :3], M[:3, 3]; w = lambda p: (np.asarray(p) * k) @ R.T + o0; q = lambda P: (P - o0) @ R / k; F = lambda P: U.F(q(P)) * k; o = {}
        def deep(P, a, tol): d = F(P); m = max(0, -d.min() - tol); return a * (m / (.01 * H)) ** 2 + 40 * np.maximum(0, -d - tol).mean() / (.01 * H)
        o['torso'], o['face'], o['legs'] = deep(T, 2., .004), deep(D, 3., .0), deep(L, 1., .004); o['rest'] = 2 * (max(0, tt.query(w(U.back))[0] - .012 * H) / (.02 * H)) ** 2
        if U.chin is not None: o['chin'] = .12 * (np.linalg.norm(w(U.chin) - clouds['jaw']) / (.05 * H)) ** 2
        bw = 0.
        for s_ in (1, 4):
            for u in (.05, .5, .9): B = U.bow[s_, u]; P = w(np.stack([B[:3, 3] + B[:3, 0] * (t * U.hair) + B[:3, 1] * .018 for t in bx])); bw += (max(0, .022 * H - td.query(P)[0].min()) / (.012 * H)) ** 2 + (max(0, .016 * H - tt.query(P)[0].min()) / (.012 * H)) ** 2 + ((max(0, .02 * H - tl.query(P)[0].min()) / (.012 * H)) ** 2 if big else 0)
        o['bow'] = bw; rl = 0.; cr = 0.; hf = 0.
        for key in ((2, 2.), (1, 7.) if not big else (2, 5.)):
            p = w(U.stop[key]) + R @ lw; d = p - S['L']; D_ = np.linalg.norm(d); rl += (max(0, D_ / La - .92) / .05) ** 2 + (max(0, .40 - D_ / La) / .06) ** 2; u = d / D_; Dc = min(D_, .99 * La); ca = (a1 * a1 + Dc * Dc - a2 * a2) / (2 * a1 * Dc); pp = nrm(pole - u * (pole @ u)); E = S['L'] + u * a1 * ca + pp * a1 * np.sqrt(max(0, 1 - ca * ca)); t = np.linspace(0, 1, 8)[:, None]; arm = np.vstack([S['L'] + (E - S['L']) * t[3:], E + (p - E) * t[:6]]); cr += (np.maximum(0, .030 * H - F(arm)).max() / (.012 * H)) ** 2; hf += (max(0, hl * .52 - td.query(w(U.stop[key]) + R @ lw * .55)[0]) / (.02 * H)) ** 2
        o['reachL'], o['cross'], o['handface'] = rl, cr, hf; rr = 0.
        for key in ((2, .05), (3, .75), (1, .75), (4, .05)): B = U.bow[key]; p = w(B[:3, 3] + B[:3, 1] * wy / k - B[:3, 2] * wz / k); D_ = np.linalg.norm(p - S['R']) / La; rr += (max(0, D_ - .93) / .05) ** 2 + (max(0, .36 - D_) / .06) ** 2
        if sleeve is not None:                     # the bow arm in front of the own face, worst with the hand near the chin: the easiest elbow counts
            fc = 0.
            for key in ((4, .05), (3, .05), (1, .05), (4, .5)):
                B = U.bow[key]; p = w(B[:3, 3] + B[:3, 1] * wy / k - B[:3, 2] * wz / k); d = p - S['R']; D_ = np.linalg.norm(d); u = d / D_; Dc = min(D_, .99 * La); ca = (a1 * a1 + Dc * Dc - a2 * a2) / (2 * a1 * Dc); pp = nrm(rpole - u * (rpole @ u)); E = S['R'] + u * a1 * ca + mv(rotvec(u * sw_[:, None]), np.broadcast_to(pp, (len(sw_), 3))) * a1 * np.sqrt(max(0, 1 - ca * ca)); fc += np.min((sleeve.deep(S['R'], E, p) / (.012 * H)) ** 2 + .3 * sw_ ** 2)
            o['sleeve'] = fc
        o['reachR'] = rr; o['shape'] = .10 * (((x - x0) / sc) ** 2).sum(); return o if parts else sum(o.values())
    best = None
    for k in range(7):
        a = x0 + (sc * g.normal(0, .9, len(x0)) if k else 0); r = minimize(cost, a, method='Nelder-Mead', options=dict(maxfev=650, xatol=1e-4, fatol=1e-3, initial_simplex=np.vstack([a, a + np.diag(sc)])))
        if best is None or r.fun < best.fun: best = r
    best = minimize(cost, best.x, method='Nelder-Mead', options=dict(maxfev=500, xatol=1e-4, fatol=1e-3, initial_simplex=np.vstack([best.x, best.x + np.diag(sc * .4)]))); M, k = params(kind, best.x, U); return M, k, {q: round(float(v), 2) for q, v in cost(best.x, True).items() if v > .005}, best.x


def rest_bow(kind, rig, clouds, H0, pole, hair, places, hip, body=None):
    """where the right hand waits with the bow between phrases: an easy wrist, bow and hand clear of legs, trunk, face, floor and instrument. places: where the instrument may be then (it lies in the lap or stands at the chin). body: solids (field, how it has moved from rest, above which height it counts). Returns (turn of the bow, place from the hip joint, report)"""
    from scipy.spatial import cKDTree
    U = Unit(kind); g = np.random.default_rng(11); H, m = rig.H, rig.meta; near = [cKDTree(clouds[k]) for k in ('torso', 'face', 'legs')]; S = clouds['shoulderR']; stand = kind == 'dbass'; leg = m['leg'][0]; t = np.linspace(-.05, 1.02, 16); hand = np.linalg.norm(rig.palm['R'][:3, 3])
    class One:
        def __init__(s, n): s.rig, s.n = rig, n
        def fk(s, b): return np.broadcast_to(mat(np.eye(3), S), (s.n, 4, 4))
    def cost(R, w):
        """R: turn of the bow, w: place of the wrist"""
        n = len(R); W = mat(R, np.zeros((n, 3))) @ H0; W[:, :3, 3] = w; M = W @ np.linalg.inv(H0); c = ik.arm_cost(One(n), 'R', w, W[:, :3, :3], np.asarray(pole), np.linspace(-1.2, 1.2, 9)).min(1); d = np.linalg.norm(w - S, axis=1) / rig.arm; c = c + (np.maximum(0, d - .90) / .03) ** 2 + (np.maximum(0, .55 - d) / .08) ** 2; B = M[:, None, :3, 3] + M[:, None, :3, 0] * (t[:, None] * hair) + M[:, None, :3, 1] * .012; q = np.concatenate([B, w[:, None], M[:, None, :3, 3] * .5 + w[:, None] * .5], 1); r = np.r_[np.full(16, .012 * H), .034 * H, .030 * H]
        for F, G, z in body or []: p = (q - G[:3, 3]) @ G[:3, :3]; c = c + 6 * (np.maximum(0, np.where(p[..., 2] > z, r - F(p), 0)).max(1) / (.008 * H)) ** 2          # solid.py: inside a wide dress is not "far from the cloth"
        for T in near: c = c + 3 * (np.maximum(0, r - T.query(q)[0]).max(1) / (.008 * H)) ** 2
        for G, k in places: f = U.F((q - G[:3, 3]) @ G[:3, :3] / k) * k; c = c + 3 * (np.maximum(0, r - f).max(1) / (.008 * H)) ** 2
        x = M[:, :3, 0]; c = c + 3 * (np.maximum(0, .03 * H - q[..., 2]).max(1) / (.01 * H)) ** 2 + 1.2 * np.maximum(0, x[:, 1] + .35) ** 2 + 1.5 * np.maximum(0, x[:, 2] - .55) ** 2 + .8 * np.maximum(0, -x[:, 0] - .3) ** 2 - .25 * M[:, 2, 1]; o = w - want; return c + ((o / (np.array([.05, .09, .05]) * H)) ** 2).sum(1) * .25       # the tip away from the neighbours: forward, rather down than up
    want = S + rig.arm * np.array([-.16, -.12, -.86]) if stand else hip + np.array([-.045 * H, -.62 * leg, .085 * H]); n = 3500; R = ik.unquat(g.normal(size=(n, 4))); w = want + g.normal(size=(n, 3)) * np.array([.04, .07, .04]) * H; c = cost(R, w)
    for sig in (.35, .15, .06, .03): i = np.argsort(c)[:40]; R, w = R[i], w[i]; j = g.integers(0, 40, 1600); R = np.concatenate([R, R[j] @ rotvec(g.normal(0, sig, (1600, 3)))]); w = np.concatenate([w, w[j] + g.normal(size=(1600, 3)) * sig * .08 * H]); c = cost(R, w)
    b = int(np.argmin(c)); M = mat(R[b], np.zeros(3)) @ H0; return R[b], w[b] - M[:3, 3] - hip, round(float(c[b]), 2)


class Sleeve:
    """the right (left) arm with its sleeve against the player's own face: thickness of the arm and shape of the head are measured on the character"""
    def __init__(s, rig, cloud, side='R'):
        from scipy.spatial import cKDTree
        F = cloud['face']; k = max(1, len(F) // 5000); s.F, s.N = F[::k], cloud['face_n'][::k]; s.tree = cKDTree(s.F); s.H = rig.H; A = cloud['arms']; J = [rig.head(f'{b}.{side}') for b in ('upperarm01', 'lowerarm01', 'wrist')]; r = []
        for a, b in zip(J, J[1:]): u = b - a; t = (A - a) @ u / (u @ u); m = (t > .3) & (t < .8); d = np.linalg.norm(A[m] - a - t[m, None] * u, axis=1); d = d[d < .09 * rig.H]; r.append(float(np.percentile(d, 75)) if len(d) > 9 else .035 * rig.H)
        s.r = np.r_[r[0], r[0], r[0], r[1], r[1], r[1]]; s.t = np.array([.55, .75, 1.])
    def deep(s, S, E, W, G=None):
        """how far the arm shoulder - elbow - wrist gets into the face (m); G: how the head has moved from where the cloud was taken"""
        P = np.stack([S + (E - S) * t for t in s.t] + [E + (W - E) * t for t in (.4, .7, .95)], -2)
        if G is not None: P = apply(inv(G)[..., None, :, :], P)
        d, i = s.tree.query(P); q = s.F[i]; d = d * np.where(((P - q) * s.N[i]).sum(-1) < 0, -1, 1); d = np.where(d < -.10 * s.H, 1., d); return np.maximum(0, s.r - d).max(-1)
    def avoid(s, S, W, G=None): return lambda E: np.minimum(40, (np.maximum(0, s.deep(S, E, W, G) + .003 * s.H) / (.010 * s.H)) ** 2)


def blend(rest, via, bow, a): return ik.mixm(ik.mixm(rest, via, a), ik.mixm(via, bow, a), a)
def swing_bow(kind, rig, clouds, S, H, pole, hair, scale, rest, bow, X, a, key, sleeve, body=()):
    """the way of the bow from where it waits (a = 0) to the strings (a = 1) and back, round the instrument and the player: one place to pass by for every such way, searched over the frames of that way.
    rest, bow (n,4,4): the bow at both ends; X: the instrument; H: the hand on the bow; S (n,3): the shoulder. Returns (the way, how deep the bow still gets into something, in m, at each frame)"""
    from scipy.spatial import cKDTree
    U = Unit(kind); L = rig.H; n = len(a); g = rng(key, 'swing'); T = [cKDTree(clouds[k][::2]) for k in ('torso', 'face')] + [cKDTree(clouds['legs'])]; x = np.linspace(-.04, 1., 22); r = .004 * scale; i = np.nonzero((a > .002) & (a < .998))[0]; via = ik.mixm(rest, bow, np.full(n, .5)); left = np.zeros(n); im = lambda M: M[..., None, :3, 3] + M[..., None, :3, 0] * (x[:, None] * hair) + M[..., None, :3, 1] * (.016 * scale)
    if not len(i): return blend(rest, via, bow, a), left
    pole = np.broadcast_to(pole, (n, 3))
    def inside(p, r_): return np.max([np.where((q := (p - G[:3, 3]) @ G[:3, :3])[..., 2] > z, r_ - F(q), 0) for F, G, z in body] or [np.zeros(p.shape[:-1])], 0)          # solid.py
    def deep(M, X_, every=1):
        P = im(M); d = (r + .006 - U.F(mv(tr(X_[..., None, :3, :3]), P - X_[..., None, :3, 3]) / scale) * scale).max(-1); b = np.max([(.012 * L - t.query(P[..., ::every, ::every, :])[0]).max(-1) for t in T] + [inside(P[..., ::every, ::every, :], .010 * L).max(-1)], 0)
        return np.maximum(d, np.repeat(b, every, -1)[..., :d.shape[-1]])
    class One:
        def __init__(s, S): s.rig, s.S, s.n = rig, S, len(S)
        def fk(s, b): return mat(np.broadcast_to(np.eye(3), (s.n, 3, 3)), s.S)
    for q in np.split(i, np.nonzero(np.diff(i) > 1)[0] + 1):
        k = q[np.unique(np.linspace(0, len(q) - 1, min(len(q), 90)).astype(int))]; c0 = via[k[len(k) // 2]]
        def cost(V):
            m = len(V); f = lambda A: np.broadcast_to(A[k], (m, len(k), *A.shape[1:])); M = blend(f(rest), np.broadcast_to(V[:, None], (m, len(k), 4, 4)), f(bow), f(a)); d = np.maximum(0, deep(M, f(X), 3)); W = M @ f(H); E_ = f(S) * .25 + W[..., :3, 3] * .75; d = np.maximum(d, np.max([rh * L - U.F(mv(tr(f(X)[..., :3, :3]), q - f(X)[..., :3, 3]) / scale) * scale for q, rh in ((W[..., :3, 3], .035), (W[..., :3, 3] + .06 * L * W[..., :3, 1], .030), (E_, .035))], 0) * np.clip(4 * f(a) * (1 - f(a)), 0, 1)); d = np.maximum(d, inside(W[..., :3, 3], .030 * L)); tip = M[..., :3, 3] + M[..., :3, 0] * hair; far = np.linalg.norm(np.diff(tip, axis=1), axis=-1).max(1) * RATE * len(k) / len(q); w = W[:, ::6].reshape(-1, 4, 4); sh = f(S)[:, ::6].reshape(-1, 3); e = ik.arm_cost(One(sh), 'R', w[:, :3, 3], w[:, :3, :3], f(pole)[:, ::6].reshape(-1, 3), np.linspace(-1.2, 1.2, 7), sleeve.avoid(sh, w[:, :3, 3])).min(1); D = np.linalg.norm(w[:, :3, 3] - sh, axis=1) / rig.arm; e = (np.minimum(e, 30) + (np.maximum(0, D - .93) / .03) ** 2 + (np.maximum(0, .40 - D) / .08) ** 2).reshape(m, -1); st = np.linalg.norm(np.diff(W[:, :, :3, 3], axis=1), axis=-1).sum(1) / rig.arm
            return 5 * (d.max(1) / (.006 * L)) ** 1.5 + 2 * (d / (.006 * L)).mean(1) + .6 * e.max(1) + .5 * st + (np.maximum(0, far - 3.5) / 1.) ** 2
        def make(R, w): V = mat(R, np.zeros((len(R), 3))); V[:, :3, 3] = w - mv(V[:, :3, :3], np.broadcast_to(H[k[0]][:3, 3], (len(R), 3))); return V
        w0 = apply(c0, H[k[0]][:3, 3]); R = c0[:3, :3] @ rotvec(g.normal(0, .8, (500, 3))); w = w0 + g.normal(size=(500, 3)) * .11 * L; R[0], w[0] = c0[:3, :3], w0; c = cost(make(R, w))
        for sig in (.35, .15, .07): b = np.argsort(c)[:16]; R, w, c = R[b], w[b], c[b]; j = g.integers(0, 16, 220); R2, w2 = R[j] @ rotvec(g.normal(0, sig, (220, 3))), w[j] + g.normal(size=(220, 3)) * sig * .12 * L; R, w, c = np.concatenate([R, R2]), np.concatenate([w, w2]), np.r_[c, cost(make(R2, w2))]
        b = int(np.argmin(c)); via[q] = make(R[b:b + 1], w[b:b + 1])
    M = blend(rest, via, bow, a); left[i] = deep(M[i], X[i]) - .006; return M, left


# ---------------------------------------------------------------- no two bars alike (vary.py)
@functools.lru_cache(1)
def sections(): import extract; return extract.load()['sections']
def own(player):
    """the table 'vary_bowed' with this player's own factors (its entry 'own') in it"""
    q = style.of('vary_bowed'); f = q.own.get(player, {}); [setattr(q, k, tuple(x * f[k] for x in v) if isinstance(v, tuple) else v * f[k]) for k, v in list(vars(q).items()) if k in f]; return q
class Free(vary.Vary):
    """vary.Vary for one player on one instrument, over the frames of that stint. `less`: 0 at both ends of the stint, where instruments change hands"""
    def __init__(s, name, T, notes, player=None): super().__init__(name, T, sections(), notes); s.st = own(player); s.less = window(T, [(T[0] + 2.4, T[-1] - 2.4)], 1.)
    def mix(s, ch, bar=.75, long=.35): return s.less * smooth(bar * s.bar(ch) + long * s.long(ch), .05)          # the bar, and the slow drift under it


# ---------------------------------------------------------------- the left hand
def refinger(notes, kind):
    """long plain notes given to an open string are stopped on the next lower one, so that they can sing; up to three notes on either side may take another finger or string to make room. Writes new 'fing', never pitch or time. The bow reads the same 'fing'"""
    q = style.of('vib_bow'); sp = SPREAD[kind]; up = 5 if kind == 'dbass' else 7; ev = chords(notes, .03); big = kind in ('cello', 'dbass')
    long = lambda g: len(g) == 1 and g[0]['art'] == 'plain' and g[0]['end'] - g[0]['t'] >= q.stop_from and not g[0]['fing']['semis'] and g[0]['fing']['string'] < 4
    weak = lambda g: not big and len(g) == 1 and g[0]['art'] == 'plain' and g[0]['end'] - g[0]['t'] >= q.no_fourth and g[0]['fing']['finger'] == 4 and g[0]['fing']['semis']          # a long note sings better under a stronger finger, if it is near
    L = [i for i, g in enumerate(ev) if long(g) or weak(g)]; near = {j for i in L for j in range(max(0, i - 3), min(len(ev), i + 4))}; C = []
    for i, g in enumerate(ev):
        f = g[0]['fing']; k = max(1, f['finger'] or 1); C.append([(f['string'], k if f['semis'] else 0, f['semis'], f['semis'] - sp[k - 1] if f['semis'] else None, 0. if i not in L else 2.4 if f['semis'] else 9.)])
        if i in near and len(g) == 1 and g[0]['art'] != 'trem':
            m = g[0]['midi']; o = m - f['semis'] + up * (f['string'] - 1)          # the open first string
            for s in range(1, 5):
                x = m - o + up * (s - 1)
                for k in (1, 2, 3, 4):
                    h = x - sp[k - 1]
                    if x > 0 and h >= .5 and x <= 14 and (s, k, x) != C[-1][0][:3]: C[-1].append((s, k, x, h, .7 + .10 * max(0, h - 5) + (.6 if k == 4 else .3 if k == 1 else 0.) + (.9 if kind == 'dbass' and k == 3 else 0.) + (.35 * (s - 1) if x > 7 else 0.)))
    if not L: return 0
    best = [{j: (c[4], None, c[3]) for j, c in enumerate(C[0])}]
    for i in range(1, len(ev)):
        dt = max(.06, ev[i][0]['t'] - ev[i - 1][0]['t']); row = {}
        for j, (s, k, x, h, c) in enumerate(C[i]):
            for j0, (v, _, h0) in best[-1].items():
                s0, k0, x0 = C[i - 1][j0][:3]; d = 0. if h is None or h0 is None else max(0., abs(h - h0) - 1.01); ds = abs(s - s0); w = v + c + (1. + .30 * d * min(3., max(.5, .4 / dt)) if d else 0.) + .4 * ds * (1. if ds < 2 else 2.5) + (.8 if k and k == k0 and (x != x0 or s != s0) else 0.) + (1.5 if ev[i][0]['midi'] == ev[i - 1][0]['midi'] and (s, k) != (s0, k0) else 0.)
                if j not in row or w < row[j][0]: row[j] = (w, j0, h if h is not None else h0)
        best.append(row)
    j = min(best[-1], key=lambda j: best[-1][j][0]); n = 0
    for i in range(len(ev) - 1, -1, -1):
        s, k, x, h, _ = C[i][j]
        if j: ev[i][0]['fing'] = dict(ev[i][0]['fing'], string=s, finger=k, semis=x, thumb=False, pos=None); n += 1
        j = best[i][j][1]
    return n


class Board(fretted.Neck):
    """postures on a fingerboard without frets; `fret` means semitones above the open string"""
    def __init__(s, rig, I, G, kind):
        s.rig, s.I, s.G, s.kind = rig, I, G, kind; s.sc = I.scale; s.cache = {}; big = kind in ('cello', 'dbass'); s.big = big; sc = s.sc; L = I.meta['nut_y']; root = I.root.matrix_world.copy()
        from mathutils import Matrix
        I.root.matrix_world = Matrix(); w = (.13 if not big else .16) * sc; s.field = hands.Field.of(I, (-w, I.meta['bridge_y'] + .02 * sc, -.08 * sc), (w, L + .10 * sc, (.10 if not big else .24) * sc), (.004 if not big else .006) * max(.6, sc)); I.root.matrix_world = root; s.pole = np.array((.25, -.15, -1.) if not big else (.9, -.15, -.35)); s.shoulder = (np.linalg.inv(G) @ np.r_[rig.head('upperarm01.L'), 1])[:3]; s.ipole = G[:3, :3].T @ nrm(s.pole)
    def a(s, name, *q):
        if name == 'fret': name = 'stop'
        elif name == 'string_dir': return np.array([0, 1., 0])
        return super().a(name, *q)
    def height(s, pos): return s.a('stop', 1, float(pos))[2, 3]
    def finger(s, ev):
        """from the given fingering: note['fing']"""
        s.src = [m for e in ev for m in e['src']]; m0 = s.src[0]; s.who = f"{m0.get('role')}/{m0.get('chair', 1)}/{s.kind}/left"; q = own(s.rig.name)
        for i, m in enumerate(s.src):                      # one note sings more than the next, and starts to a little later
            if 'vib' in m: g = rng(s.who, 'vibrato', i); m['vib'] = 1 + q.vib * g.uniform(-1, 1); m['vib_t'] = .05 + (q.vib_late * g.random() if m['end'] - m['t'] > .7 else 0.)
        last = None; sp = SPREAD[s.kind]
        for e in ev:
            g = {}
            for m in e['src']:
                f, se = m['fing']['finger'], float(m['fing']['semis'])
                if se > 0: g.setdefault(max(1, min(4, f or 1)), []).append((m['fing']['string'], se))
            if g: f, L = min(g.items()); base = L[0][1] - sp[f - 1]; f2, L2 = max(g.items()); last = max(.5, round(2 * .5 * (base + L2[0][1] - sp[f2 - 1])) / 2)
            e['fingers'], e['pos'] = g, last if last is not None else 2.
        first = next((e['pos'] for e in ev if e['fingers']), 2.); [e.update(pos=first) for e in ev[:next((i for i, e in enumerate(ev) if e['fingers']), 0)]]
    def sing(s, T, ev):
        """the vibrato as one curve: a slow sine that never restarts, times how much of it there is. 1 = a long expressive note. Small on short notes; begins a little after the note, grows, and goes on through a change of finger while the line sings"""
        q = style.of('vib_bow'); m0 = s.src[0]; seat = 2 * ('violin1', 'violin2', 'viola', 'cello', 'dbass', 'solo_cello').index(m0['role']) + m0.get('chair', 1); lo, hi = getattr(q, s.kind + '_hz'); hz = lo + (hi - lo) * ((seat * .618) % 1.); amp = np.zeros(len(T)); on = []          # seats far apart in rate, desk partners most of all
        for e in ev: v = [m for m in e['src'] if 'vib' in m]; on.append(v[0] if v and e['fingers'] else None)
        K = [(T[0] - 9., 0.)]; follows = lambda i: i + 1 < len(ev) and on[i] and on[i + 1] and ev[i + 1]['t'] - ev[i]['end'] < q.sings; held = 0.
        for i, (e, m) in enumerate(zip(ev, on)):
            if not m: held = 0.; continue
            t, end = e['t'], min(e['end'], ev[i + 1]['t'] if i + 1 < len(ev) else 1e9); d = end - t; ac = 'accent' in m; size = m['vib'] * (q.small + (1 - q.small) * np.clip((d - .30) / .7, 0, 1)) * (.80 + .40 * m['vel'] / 127); late = 0. if ac else min(m['vib_t'], .15 * d); rise = min(.16 if ac else q.rise, .35 * d)
            K += [(t, held)] + ([(t + late, max(held, .12 * size))] if late > .02 else []) + [(t + late + rise, .82 * size), (t + max(.62 * d, 1.15 * (late + rise)), 1.12 * size)]; sw = m.get('swell'); out = min(.18, .25 * d); K.append((end - out, .90 * size)); held = q.through * size if follows(i) else 0.
            if not held: K.append((end - .01, 0.))
            elif i + 1 < len(ev): K.append((min(end, ev[i + 1]['t'] - .03), held))
            if not held and i + 1 < len(ev) and ev[i + 1]['t'] - end > .05: K.append((ev[i + 1]['t'] - .02, 0.))
        K.append((max(K[-1][0], T[-1]) + 9., 0.)); K = [k for i, k in enumerate(K) if i == 0 or k[0] > max(z[0] for z in K[:i]) + 1e-3]; amp = np.maximum(0, smooth(fretted.through(T, K), .02)) * (1 + .10 * noise(T, .45, s.who, 'vibrato width')) * (1 + .12 * noise(T, 4.5, s.who, 'vibrato phrase'))
        amp = np.where(amp > 1, 1 + .3 * np.tanh((amp - 1) / .3), amp); f = hz * (1 + q.drift * noise(T, .9, s.who, 'vibrato rate') + .03 * (np.clip(amp, 0, 1.2) - .8)); return amp * np.sin(2 * np.pi * (rng(s.who, 'vibrato').random() + np.cumsum(f) / RATE))
    def rock(s, W, v, F, a, b, u):
        """the hand rocks along the string: the wrist goes there and back, the hand turns about the stopped place by a part of it (`turn`), the rest is taken up by the finger, which flattens and curls"""
        q = style.of('vib_bow'); N = len(F.M); i = np.arange(N); g = np.stack([ik.finger_fk(s.rig, 'L', f, F.Q[:, f - 1])[0][:, 3] for f in (2, 3, 4)], 1).mean(1); d = -mv(F.M[:, :3, :3], g); n = np.cross(d, Y); r = np.linalg.norm(n, axis=1)[:, None]; n = n / r; round_ = nrm(np.cross(n, d)); far = getattr(q, s.kind + '_travel') * s.rig.meta['arm'][1]          # d: from the fingertips to the wrist, for every posture
        way = lambda k, turn: np.concatenate([k * far * nrm(Y * q.straight * (1 - turn) + round_ * (1 - q.straight * (1 - turn))), n / r * (turn * k * far)], 1); best = way(.35, 1.); s.can = np.full((N, 2), (.35, 1.)); got = np.zeros(N)
        def push(M, A, v): return mat(rotvec(A[:, 3:] * v[:, None]) @ M[:, :3, :3], M[:, :3, 3] + A[:, :3] * v[:, None])
        for k, turn in [(k, z) for k in (.45, .6, .75, .9, 1.) for z in (1., .7, q.turn[s.big])]:          # as much as the fingers on the string can follow: where they are stretched the hand turns more about the tip, or does less
            e = np.zeros(N); A = way(k, turn)
            for sg in (-1.25, 1.25):
                iW = inv(push(F.M, A, np.full(N, sg)))
                e = np.maximum(e, .22 * ik.solve_finger(s.rig, 'L', 1, apply(iW, s.goal[:, 0]), np.full(N, .9), F.Q[:, 0])[1])          # the thumb gives a little
                for f in range(1, 5): e = np.maximum(e, (s.hold[:, f] > .9) * np.maximum(0, ik.solve_finger(s.rig, 'L', f + 1, apply(iW, s.goal[:, f] + Y * sg * k * q.tip * s.sc), np.ones(N), F.Q[:, f])[1] - F.err[:, f]))
            see = k * (1 - .5 * turn); ok = (e < .0016) & (see > got); best[ok] = A[ok]; s.can[ok] = k, turn; got[ok] = see
        return push(W, best[a] * (1 - u)[:, None] + best[b] * u[:, None], v)
    def clear(s, T, W, Q, press):
        """wrist matrices moved out of the instrument where a shift or a wide vibrato would take the hand through it (the fingers are solved afterwards)"""
        W = s.settle(T, W, Q); K, r = hands.points(s.rig, 'L', Q); W0, W = W, W.copy(); n = len(T); i = np.arange(n); e = np.eye(3) * .002; most = smooth(.05 * (1 - press) + .006 * press, .02)[:, None]          # a finger that presses can't follow far
        for k in range(14):
            P = apply(W[:, None], K); d = r * .95 - .0015 - s.field(P); j = d.argmax(1); d = np.maximum(0, d[i, j])
            if d.max() < .001: break
            p = P[i, j]; g = nrm(np.stack([s.field(p + a) - s.field(p - a) for a in e], -1)); v = g * d[:, None]; v = W[:, :3, 3] - W0[:, :3, 3] + 1.2 * smooth(v, .035); L = np.linalg.norm(v, axis=1, keepdims=True); W[:, :3, 3] = W0[:, :3, 3] + v * np.minimum(1, most / np.maximum(L, 1e-9))
        return W
    def settle(s, T, W, Q):
        """the hand sits a little otherwise in every bar: turned about its own fingertips, which stay where they are; idle fingers (Q, changed in place) lie flatter or rounder"""
        v = Free(s.who, T, s.src, s.rig.name); q = v.st; tip = apply(W, np.mean([ik.finger_fk(s.rig, 'L', f + 1, Q[:, f])[0][:, 3] for f in range(1, 5)], 0)); K, k_ = hands.points(s.rig, 'L', Q); free = smooth(np.clip(1.3 - (k_ * .95 - .0015 - s.field(apply(W[:, None], K))).max(1) / .003, 0, 1), .15); a, b = free * v.mix('settle'), free * v.mix('turn', .6, .5); R = rotvec(np.radians(q.hand_big if s.big else q.hand) * np.stack([.45 * b, a, .7 * b - .3 * a], 1)); c = v.less[:, None] * smooth(np.stack([.6 * v.bar('curl') + .4 * v.bar(f'curl {f}') for f in range(1, 5)], 1), .05)
        Q[:, 1:, 1] += np.radians(q.curl) * c; Q[:, 1:, 2] += np.radians(q.curl) * .8 * c; return mat(R @ W[:, :3, :3], tip + mv(R, W[:, :3, 3] - tip))
    def solve(s, specs):
        rig, I, n, sc = s.rig, s.I, len(specs), s.sc; goal, w, out, R0, t0 = np.zeros((n, 5, 3)), np.zeros((n, 5)), np.zeros((n, 5, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3)); sp = SPREAD[s.kind]
        for i, (g, p) in enumerate(specs):
            st = np.mean([a for L in g.values() for a, _ in L]) if g else 2.
            for f in range(1, 5):
                if f in g: q = [s.ball(f, *x) for x in g[f]]; P, N, ww = np.mean([x[0] for x in q], 0), nrm(np.mean([x[1] for x in q], 0)), 1.
                else: P, N = s.ball(f, int(np.clip(round(st), 1, 4)), float(max(.6, p + sp[f - 1]))); P = P + N * .012 * (sc if not s.big else 1); ww = .13
                goal[i, f], out[i, f], w[i, f] = P, N, ww
            m = s.a('thumb', float(min(p + (.5 if not s.big else 1.), 7. if not s.big else 9.))).copy(); r = rig.rad['L', 1]
            if not s.big: nh = I.meta['neck_half'](1); nh = nh if np.isscalar(nh) else nh[0]; goal[i, 0] = m[:3, 3] + np.array([-(nh + r * .8), 0, .35 * r + .006 * sc]); out[i, 0] = [-1, 0, 0.]; w[i, 0] = .5
            else: goal[i, 0], out[i, 0], w[i, 0] = m[:3, 3] + m[:3, 2] * (r - .001), m[:3, 2], .5
            if not s.big: R0[i] = basis(np.array([-.45, -.25, .85]), np.array([-.85, -.1, -.45])); t0[i] = s.a('stop', 1, float(max(p, .5)))[:3, 3] + np.array([.030, .012, -.030]) * rig.meta['scale'] * 1.1
            else: R0[i] = basis(np.array([-.90, .12, .20]), np.array([-.12, 0, -1.])); t0[i] = s.a('stop', 2, float(p + 1.5))[:3, 3] + np.array([.055, 0, .012]) * rig.meta['scale'] * 1.2
        F = hands.fit(rig, 'L', goal, w, R0, t0, field=s.field, out=out, shoulder=s.shoulder, pole=s.ipole, easy=58., fore=getattr(s, 'fore', None)); s.hold = w; s.goal = goal.copy(); s.goal[:, 0] = apply(F.M, ik.finger_fk(rig, 'L', 1, F.Q[:, 0])[0][:, 3]); return F        # the thumb goes where it could get to, not into the neck


# ---------------------------------------------------------------- the bow
def bow_field(I):
    """stick and frog as a distance in the bow's frame"""
    st = I.bow.meta['stick']; L = I.bow.meta['hair_length']; r = .0042 * I.scale; g = np.array(I.bow.at('grip', 'thumb'))[:3, 3]; y0 = np.array(I.bow.at('grip', 'middle'))[1, 3] - r; stick = hands.capsule((-.06 * I.scale, y0, 0), (L, y0, 0), r); b = np.array([.022, (y0 - .002) / 2, .005]) * [I.scale, 1, I.scale]; c = np.array([-.018 * I.scale, y0 / 2, 0])
    def frog(p): q = np.abs(p - c) - b; return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
    return hands.union(stick, frog)


class Tremolo:
    """the small fast strokes of an unmeasured tremolo as an offset u (share of the hair) on top of the slow place of the bow.
    One stroke is ONE direction: a full cycle of the sine is two strokes, and its amplitude is half the travel from turn to turn. The phase runs on through the whole piece, so neither a dip nor the next note resets it"""
    def __init__(s, kind, name, notes, T, I, F, v):
        s.st = q = style.of('tremolo'); N = [m for m in notes if m['art'] == 'trem']; hair = I.bow.meta['hair_length']; r = rng(name, kind, 'tremolo'); chair = N[0].get('chair', 1) if N else 1; s.T = T; box = [o for o in I.bow.objs if o.type == 'MESH']; W = np.linalg.inv(np.array(I.bow.root.matrix_world)); x = np.array([(W @ np.array(o.matrix_world) @ [*c, 1])[0] for o in box for c in o.bound_box]); s.stick = x.max() - x.min(); s.tail = -x.min()
        part = N[0].get('role', kind) if N else kind; half = rng(part, 'tremolo desk'); s.hz = getattr(q, kind + '_hz') * (1 + q.player * (1 if chair % 2 else -1) * (.55 + .45 * half.random()) + q.player * .25 * r.normal())      # desk partners on either side of the usual rate
        f = s.hz * (1 + q.wander * noise(T, 1.1, name, kind, 'tremolo rate')); s.phase = 2 * np.pi * (half.random() + .37 * chair + np.cumsum(f) / RATE)
        lev = np.full(len(T), q.level)
        for m in N:
            on = (T >= m['t'] - .06) & (T <= m['end'] + .12); sw = m.get('swell'); lev[on] = np.interp(T[on], [z[0] for z in sw], [z[1] for z in sw]) if sw else q.level
        s.level = smooth(lev, .05); a, b = getattr(q, kind + '_travel'); s.v = v; s.travel = np.minimum(a * (b / a) ** ((s.level - q.dip) / (1 - q.dip)) * (1 + v.st.trem_width * v.mix('more', .6, .7)), b * (1 + .6 * v.st.trem_width)) * (1 + q.uneven * noise(T, .21, name, kind, 'tremolo width')); s.w = window(T, join([(m['t'], m['end']) for m in N], .10), .05, .08)      # travel: share of the whole stick, turn to turn
        s.u = s.w * .5 * s.travel * s.stick / hair * np.sin(s.phase); s.most = b * (1 + q.uneven) * (1 + .6 * v.st.trem_width) * s.stick / hair; s.place = (getattr(q, kind + '_place') * s.stick - s.tail) / hair; s.hair = hair
    def yield_(s, H, grip, lead=0.):
        """the hand H (in the bow's frame) turned a little about the middle of the grip: the wrist joint turns round before the bow does and travels less; the fingertips stay where they are. lead (n,): how far the wrist goes ahead of the bow in separate strokes, m"""
        q = s.st; A = s.w * .5 * s.travel * s.stick; d = -A * (q.wrist_share * np.sin(s.phase + np.radians(q.wrist_lead)) - np.sin(s.phase)) + lead; v = H[:, :3, 3] - grip; ax = np.cross(v, [1., 0, 0]); L = np.linalg.norm(ax, axis=1); a = np.radians(q.wrist_most) * np.tanh(d / L / np.radians(q.wrist_most)); R = rotvec(ax / L[:, None] * a[:, None]); return mat(R @ H[:, :3, :3], grip + mv(R, v))
    def swing(s, P, side, W, pole):
        """the elbow higher or lower than the bar before: with more bow it opens"""
        u = nrm(W[:, :3, 3] - P.fk(f'upperarm01.{side}')[:, :3, 3]); a = s.turn_ * smooth(.7 * s.v.mix('more') + .6 * s.v.mix('elbow'), .10) * (1 if side == 'R' else -1); return mv(rotvec(u * a[:, None]), nrm(pole - u * dot(pole, u)))
    def steady(s, P, side, W, pole):
        """elbow direction that leaves the elbow as near as possible to where it would be without the fast strokes"""
        w = smooth(s.w, .06)[:, None]; pole = s.swing(P, side, W, pole)
        if not s.w.any(): return pole
        S = P.fk(f'upperarm01.{side}')[:, :3, 3]; a1, a2 = P.rig.meta['arm']; d = smooth(W[:, :3, 3], .11) - S; D = np.clip(np.linalg.norm(d, axis=1), .05 * (a1 + a2), .998 * (a1 + a2)); u = nrm(d); ca = (a1 * a1 + D * D - a2 * a2) / (2 * a1 * D); pp = nrm(pole - u * dot(pole, u)); pp = mv(rotvec(u * (np.radians(s.st.elbow_rise) * (s.level - .5) * (1 if side == 'R' else -1))[:, None] * w), pp); E = u * (a1 * ca)[:, None] + pp * (a1 * np.sqrt(np.maximum(0, 1 - ca * ca)))[:, None]; return nrm(pole * (1 - w) + nrm(E) * w)


class Bowing:
    """the right hand and the bow for a list of notes: bow matrices in the instrument's space, the hand on it, contact and height"""
    def __init__(s, rig, I, G, notes, T, st, kind, name, room=None):
        s.rig, s.I = rig, I; n = len(T); big = kind in ('cello', 'dbass'); hair = I.bow.meta['hair_length']; s.hair = hair; F = rig.meta['arm'][1]; at = lambda *q: np.array(I.at(*q)); r = rng(name, kind, 'bow'); sh = (np.linalg.inv(G) @ np.r_[rig.head('upperarm01.R'), 1])[:3]; s.pole = np.array((-.75, .25, -.6) if not big else (-.9, .1, -.25)); ip = G[:3, :3].T @ nrm(s.pole)
        # the frames of the bow on each string near the bridge and over the fingerboard, hair point 0 at the contact
        B = np.array([[at('bow_frame', k, 0., p, 0., 0.) for k in range(1, 5)] for p in (.2, .7)]); s.B = B
        # the hold, fitted at five places of the bow: the wrist bends as the arm opens
        g = lambda f: np.array(I.bow.at('grip', f)); U = np.array([0, .25, .5, .75, .95]); m = len(U); goal, w, out, R0, t0 = np.zeros((m, 5, 3)), np.tile([1., 1, 1, .9, .8], (m, 1)), np.zeros((m, 5, 3)), np.zeros((m, 3, 3)), np.zeros((m, 3)); SH, PO = np.zeros((m, 3)), np.zeros((m, 3)); nat = hands.NAT.copy(); nat[0] = np.radians([10, 12, 28, 30]); nat[1:, 1:] = np.radians([[40, 42, 22], [42, 46, 24], [42, 44, 24], [38, 40, 22]])
        for i, u in enumerate(U):
            M = B[0, 1] @ mat(np.eye(3), np.array([-u * hair, 0, 0])); iM = np.linalg.inv(M); SH[i] = apply(iM, sh); PO[i] = iM[:3, :3] @ ip
            for f, q in enumerate(('thumb', 'index', 'middle', 'ring', 'pinky')): a = g(q); goal[i, f] = a[:3, 3] + a[:3, 2] * (rig.rad['R', f + 1] * .95); out[i, f] = a[:3, 2]
            kn = np.array([ik.finger_fk(rig, 'R', f + 1, np.zeros((1, 4)))[0][0, 0] for f in range(1, 5)]); wide = np.linalg.norm(np.diff(kn, axis=0), axis=1).mean() * st.grip_span; goal[i, 1:, 0] = goal[i, 1:4, 0].mean() + np.sign(goal[i, 4, 0] - goal[i, 1, 0]) * wide * np.array([-1, 0, 1, 2]); goal[i, 0, 0] += st.grip_thumb * (goal[i, 1:3, 0].mean() - goal[i, 0, 0])          # fingers as far apart on the stick as this hand has them, not as a full-size bow would
            R0[i] = basis(np.array([.30 + .25 * u, -.42, .80]), np.array([.05, -.90, -.45])); t0[i] = goal[i, 1:3].mean(0) + np.array([-.018, .034, -.046]) * rig.meta['scale'] * 1.25
        s.grip = hands.fit(rig, 'R', goal, w, R0, t0, nat=nat, field=bow_field(I), out=out, outw=.12, shoulder=SH, pole=PO, bend=.20 if not big else .60, pull=(.35 if not big else .06, .12), easy=48.); s.goal = goal; s.U = U
        Hu = lambda u: ik.mixm(s.grip.M[np.clip((np.searchsorted(U, u) - 1), 0, m - 2)], s.grip.M[np.clip((np.searchsorted(U, u) - 1), 0, m - 2) + 1], np.clip((u - U[np.clip(np.searchsorted(U, u) - 1, 0, m - 2)]) / (U[np.clip(np.searchsorted(U, u) - 1, 0, m - 2) + 1] - U[np.clip(np.searchsorted(U, u) - 1, 0, m - 2)]), 0, 1))
        s.Hu = Hu; u = np.linspace(0, 1, 41); s.hi = np.ones(4); s.lo = np.zeros(4)                                   # as far as the arm reaches, and no further to the frog than the forearm finds room under the chin
        for k in range(4): M = B[0, k] @ mat(np.broadcast_to(np.eye(3), (41, 3, 3)), np.stack([-u * hair, u * 0, u * 0], 1)); W = M @ Hu(u); d = np.linalg.norm(W[:, :3, 3] - sh, axis=1) / rig.arm; ok = np.nonzero((d < .955) & (d > .24))[0]; f_ = room(W) if room else 0 * u; ok = ok[f_[ok] < max(st.at_face * rig.H, np.sort(f_[ok])[int(.45 * len(ok))])] if len(ok) > 8 else ok; s.lo[k], s.hi[k] = (u[ok[0]] + .03, min(.94, u[ok[-1]])) if len(ok) > 4 else (.05, .5)
        s.v = v = Free(f'{name}/{kind}/bow', T, notes, name); y = v.st; more, where = v.mix('more'), v.mix('where', .7, .45); V = lambda A, t: float(np.interp(t, T, A)); own = {id(m): i for i, m in enumerate(notes)}; size, shape = v.each('size'), v.each('shape'); s.trem = Tremolo(kind, name, notes, T, I, F, v); s.trem.turn_ = np.radians(y.elbow[big]); s.grip_at = goal[0, [0, 2, 3, 4]].mean(0)
        # strokes
        ev = chords(notes, .03); s.hits = []; keys, lift, lev, pk = [], [], [], []; d = -1; pos = .3; last = -9.; s.off = []; s.strokes = []
        for i, q in enumerate(ev):
            t = min(x['t'] for x in q); e = max(x['end'] for x in q); nx = min(x['t'] for x in ev[i + 1]) if i + 1 < len(ev) else 1e9; ks = [x['fing']['string'] for x in q]; k = float(np.mean(ks)); vel = q[0]['vel'] / 127; art = q[0]['art']; lo, hi = max(s.lo[x - 1] for x in ks), min(s.hi[x - 1] for x in ks); room = hi - lo; dur = max(.06, min(e, nx) - t)
            if t - last > .45 or i == 0: d, fresh = 1, True                                      # after a rest: down-bow from the lower half
            else: d, fresh = -d, False
            kn = float(np.mean([x['fing']['string'] for x in ev[i + 1]])) if i + 1 < len(ev) else k; L = F * (st.short + (st.long - st.short) * ease((dur - .12) / 1.5) ** .8) * (.70 + .45 * vel) * (.62 if art == 'short' else 1.) * (1 + .10 * r.normal() / 2) / hair; j = own[id(q[0])]; mo = V(more, t) + .5 * size[j]; L = min(L * np.exp(y.amount * mo + y.grow * V(v.grow, t)), room * (.92 - y.spare[big] * (.6 - .6 * np.clip(mo, -1, 1)))); mid = lo + room * (.42 if dur < .5 else .5) + room * y.part[big] * V(where, t); mid = np.clip(mid, lo + .5 * L, hi - .5 * L)
            if fresh: pos = np.clip(mid - d * L / 2, lo, hi)
            a = pos; b = np.clip(a + d * L, lo, hi); b = np.clip(.6 * b + .4 * (mid + d * L / 2), lo, hi)
            if abs(b - a) < .35 * L: b = np.clip(a + d * .6 * L, lo - .0, hi)
            if nx - e < .45 and art != 'trem' and ev[i + 1][0]['art'] == 'trem': w_ = np.clip(s.trem.place + room * y.trem_part * (V(where, nx) - .6), lo, hi) - a; b, d = (np.clip(a + np.clip(w_, -1.5 * L, 1.5 * L), lo, hi), 1 if w_ > 0 else -1) if abs(w_) > .08 else (b, d)      # the stroke before a tremolo brings the bow to its place
            t0 = t + st.turn; te = min(e, nx + st.turn); te = t0 + max(.05, (te - t0) * (.62 if art == 'short' else 1.)); s.strokes.append((t, d, a, b, te))
            if art == 'trem':
                m_ = s.trem.most / 2 + .01; at_ = lambda t: np.clip(s.trem.place + room * y.trem_part * (V(where, t) - .6), lo + m_, max(lo + m_, hi - m_)); g_ = min(.45, .5 * dur); b = at_(t0 + g_); a = b if fresh else a; keys += [(t0 + g_ * z, a + (b - a) * ease(z)) for z in np.linspace(0, 1, 9)[1:]]; keys += [(x, at_(x)) for x in np.arange(t0 + g_ + .25, te - .12, .25)]; b = at_(te); sw = q[0].get('swell'); pk += [(z[0], .62 - .5 * z[1]) for z in sw[1:]] if sw else []
            if fresh:
                keys += [(t0 - .16, a - d * .015)]; lift += [(t0 - .34 if t - last > st.rest else max(last + .12, t0 - .30), .05 * I.scale if not big else .07 * I.scale), (t0 - .02, 0.)]
            keys += [(t0, a), (te, b)]; lift += [(t0, 0.), (te, 0.)]; keys += [(t0 + (te - t0) * z, a + (b - a) * (z + y.uneven[big] * shape[j] * z * (1 - z))) for z in np.linspace(0, 1, 9)[1:-1]] if art != 'trem' and dur > .3 else []          # the bow is not drawn evenly;
            lev += [(t - st.cross, k), (max(t - st.cross + .001, min(te, nx - st.cross - min(.09 + st.cross_more * max(0, abs(k - kn) - 1), .5 * (nx - t)))), k)]; pk += [(t, .62 - .5 * vel)]
            if abs(k - kn) > 1.5 and nx - te < .20: lift += [(max(.5 * (t + nx), nx - .035 - st.cross - .5 * (.09 + st.cross_more * (abs(k - kn) - 1))), .009 * I.scale * (1.6 if big else 1.)), (nx - .02, 0.)]      # over the strings between
            if art == 'short' and nx - te > .03: lift += [(.5 * (te + min(nx + st.turn, te + .16)), st.hop * I.scale * (.7 + .6 * vel) * (1 + y.hop * mo))]
            if nx - e > .45: over = b + d * .02; keys.append((te + .10, over)); lift += [(te + .03, 0.), (te + .26, (.05 if not big else .07) * I.scale * (1 + y.hop * mo))]
            pos = b; last = max(e, te); s.hits.append((t, k))
        def curve(K, sm, p=path): K = sorted(K, key=lambda x: x[0]); return smooth(np.interp(T, [x[0] for x in K], [x[1] for x in K]), sm)
        u = curve(keys, st.round) + s.trem.u; h = np.maximum(0, curve(lift, .012)); l = np.clip(path(T, sorted(lev, key=lambda x: x[0])), 1, 4) - 1; p = np.clip(smooth(np.interp(T, [x[0] for x in pk], [x[1] for x in pk]), .15) + y.point * more, 0, 1); s.u, s.h, s.l = np.clip(u, .0, .97), h, l
        for t, k in s.hits: j = np.abs(T - t) < .012; s.h[j] = np.minimum(s.h[j], 0.)
        i = np.clip(l.astype(int), 0, 2); f = l - i; M = ik.mixm(ik.mixm(B[0, i], B[0, i + 1], f), ik.mixm(B[1, i], B[1, i + 1], f), p); s.contact = M[:, :3, 3].copy(); M = M.copy(); M[:, :3, :3] = M[:, :3, :3] @ rotvec(np.radians(np.stack([y.tilt * v.mix('tilt'), y.skew * (.7 * where + .6 * v.mix('skew')), 0 * T], 1))); M[:, :3, 3] += M[:, :3, 1] * s.h[:, None] - M[:, :3, 0] * (s.u * hair)[:, None]; s.bow = M; go = np.gradient(smooth(np.interp(T, *np.array(sorted(keys, key=lambda x: x[0])).T), .035)) * RATE * hair; lead = -y.wrist * I.scale * np.tanh(go / .25) * (1 + .7 * v.less * v.bar('more') + .5 * v.stroke('wrist')) * v.less; s.H = s.trem.yield_(Hu(s.u), s.grip_at, lead); s.W = M @ s.H
        Q0 = np.stack([np.stack([np.interp(s.u, U, s.grip.Q[:, f, j]) for j in range(4)], 1) for f in range(5)], 1); s.Q = Q0.copy(); iH = ik.inv(s.H); s.err = np.zeros((5, n))
        slip = apply(s.H @ ik.inv(Hu(s.u)), np.broadcast_to(goal[0, 4], (n, 3)))[:, 0] - goal[0, 4, 0]                                            # in a tremolo the little finger rolls along the stick with the yielding hand; the others stay
        for f in range(5): g_ = np.broadcast_to(goal[0, f], (n, 3)).copy(); g_[:, 0] += s.trem.st.pinky_roll * slip * (f == 4); s.Q[:, f], s.err[f] = ik.solve_finger(rig, 'R', f + 1, apply(iH, g_), np.full(n, .8), Q0[:, f])
        s.busy = join([(a, e) for a, _, _, _, e in s.strokes], st.rest)
