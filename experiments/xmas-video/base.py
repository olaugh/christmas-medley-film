"""The shared stylized body of every character: MakeHuman's hm08 mesh, its default 163-bone rig and weights (CC0), reshaped before
the rig is built, so that bones carry no scale and everything deforms cleanly.

    char = make_body('santa', shape={...}, proportions={...})
    top  = garment(char, limits=[('wrist', .02), ('hip', -.05), ('neck', .02)], offset=.012, mat=knit((.6,.03,.03)))
    trim(char, top, 'wrist.L', .02, mat=...); fur(char, obj, ...); char.hide_covered(top); char.save()
    char = load('santa')

Everything is made in numpy at the rest pose (Blender axes: metres, Z up, facing -Y, .L at +X), and every attached piece is a
`Shell`: points, faces and a sparse matrix B giving each point as a blend of base-mesh points, so weights and shape keys follow.

Bone axes: local Y runs along the bone. A positive rotation about local X always *bends*: fingers curl into the palm, elbows and
knees bend, thighs lift, spine / neck / head bow forward, the jaw opens, lids close, eyes look up, clavicles shrug, toes lift.
Rotation about local Y is twist (share forearm twist between lowerarm02 and wrist; upper-arm twist between upperarm01 and 02).
"""
import json, math, os, sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph
from scipy.spatial import cKDTree
import bpy
from mathutils import Matrix, Vector, Quaternion

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MH = os.path.join(ROOT, 'research/arrange/fiddle/makehuman')
OUT = os.path.join(ROOT, 'build/xmas-anim')
TARGETS = [os.path.join(OUT, 'mh-targets/repo/makehuman/data/targets'), os.path.join(MH, 'targets')]
ASSETS = os.path.join(OUT, 'assets')
CACHE = os.path.join(OUT, 'base-cache')
FING = [f'finger{i}' for i in range(1, 6)]

# ---------------------------------------------------------------- the base mesh

_B = None
class Base: pass


def _read_obj(path):
    V, VT, F, FT, G = [], [], [], [], []; g = ''
    for line in open(path, encoding='utf-8', errors='replace'):
        if line.startswith('v '): V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('vt '): VT.append([float(x) for x in line.split()[1:3]])
        elif line.startswith('g '): g = line.split(None, 1)[1].strip()
        elif line.startswith('f '):
            s = [p.split('/') for p in line.split()[1:]]
            F.append([int(p[0]) - 1 for p in s]); FT.append([int(p[1]) - 1 if len(p) > 1 and p[1] else 0 for p in s]); G.append(g)
    return np.array(V, float), np.array(VT, float).reshape(-1, 2), F, FT, G


def to_blender(P):
    return np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1) * .1


def base():
    """the raw base mesh, skeleton and weights (cached)"""
    global _B
    if _B: return _B
    b = Base(); V, VT, F, FT, G = _read_obj(os.path.join(MH, '3dobjs/base.obj'))
    b.V = to_blender(V); b.VT = VT; b.F = F; b.FT = FT; b.G = np.array(G)
    b.faces = {}
    for i, g in enumerate(G): b.faces.setdefault(g, []).append(i)
    sk = json.load(open(os.path.join(MH, 'rigs/default.mhskel'))); b.sk = sk
    b.order = []
    def visit(n):
        if n in b.order: return
        p = sk['bones'][n].get('parent')
        if p: visit(p)
        b.order.append(n)
    for n in sk['bones']: visit(n)
    b.idx = {n: i for i, n in enumerate(b.order)}
    b.parent = np.array([b.idx[sk['bones'][n]['parent']] if sk['bones'][n]['parent'] else -1 for n in b.order])
    W = np.zeros((len(V), len(b.order)), np.float32)
    for n, l in json.load(open(os.path.join(MH, 'rigs/default_weights.mhw')))['weights'].items():
        a = np.array(l); np.add.at(W[:, b.idx[n]], a[:, 0].astype(int), a[:, 1])
    W[W < .004] = 0; W /= np.maximum(1e-9, W.sum(1, keepdims=True)); b.W = W
    e = set()
    for f in F:
        for i, v in enumerate(f): u = f[i - 1]; e.add((min(u, v), max(u, v)))
    b.A = _adj(np.array(sorted(e)), len(V)); b.nbody = 13380
    # smoothed weights for changing proportions: neighbouring sizes melt into each other
    S = _smoother(b.A); Ws = W.copy()
    for _ in range(6): Ws = .4 * Ws + .6 * (S @ Ws)
    b.Ws = Ws
    # the inside of the mouth: skin that looks at more skin close by, behind the lips
    from mathutils.bvhtree import BVHTree
    bf = [F[i] for i in b.faces['body']]; N = normals(b.V, bf); m0 = b.V[np.array(sk['joints'][sk['bones']['oris05']['tail']])].mean(0); q = b.V - m0; near = np.nonzero((np.abs(q[:, 0]) < .045) & (np.abs(q[:, 2]) < .05) & (q[:, 1] > .004) & (q[:, 1] < .09) & (np.arange(len(V)) < b.nbody))[0]
    bv = BVHTree.FromPolygons(b.V.tolist(), bf); b.mouth_in = np.zeros(len(V)); hit = [i for i in near if bv.ray_cast(Vector(b.V[i] + N[i] * 1e-4), Vector(N[i]), .08)[0] is not None]; b.mouth_in[hit] = 1
    _B = b; return b


def _adj(e, n):
    d = np.ones(len(e) * 2); return sp.csr_matrix((d, (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))


def _smoother(A):
    d = np.asarray(A.sum(1)).ravel(); return sp.diags(1 / np.maximum(d, 1)) @ A + sp.diags((d == 0).astype(float))


def _desc(b, n):
    """a bone and everything below it, as a list of indices"""
    r = [b.idx[n]]
    for i, p in enumerate(b.parent):
        if p in r: r.append(i)
    return r


_T = {}
def target(name):
    """a MakeHuman target as (indices, offsets in metres); name like 'nose/nose-scale-horiz-incr'"""
    if name not in _T:
        c = os.path.join(CACHE, name.replace('/', '__') + '.npz')
        if os.path.exists(c): z = np.load(c); _T[name] = z['i'], z['d']
        else:
            for r in TARGETS:
                p = os.path.join(r, name + '.target')
                if os.path.exists(p): break
            else: raise KeyError(f'no MakeHuman target {name}')
            a = np.array([[float(x) for x in l.split()[:4]] for l in open(p) if l.strip() and l[0] not in '#"'], float).reshape(-1, 4)
            i, d = a[:, 0].astype(int), to_blender(a[:, 1:4]); os.makedirs(CACHE, exist_ok=True); np.savez(c, i=i, d=d); _T[name] = i, d
    return _T[name]


# shape words; a value may be negative where a -decr / opposite exists. '*' = both sides
SHAPES = {
    'nose_width': ('nose/nose-scale-horiz-incr', 'nose/nose-scale-horiz-decr'), 'nose_length': ('nose/nose-scale-vert-incr', 'nose/nose-scale-vert-decr'),
    'nose_depth': ('nose/nose-scale-depth-incr', 'nose/nose-scale-depth-decr'), 'nose_volume': ('nose/nose-volume-incr', 'nose/nose-volume-decr'),
    'nose_tip_up': ('nose/nose-point-up', 'nose/nose-point-down'), 'nose_tip_width': ('nose/nose-point-width-incr', 'nose/nose-point-width-decr'),
    'nose_hump': ('nose/nose-hump-incr', 'nose/nose-hump-decr'), 'nose_curve': ('nose/nose-curve-convex', 'nose/nose-curve-concave'),
    'nostrils': ('nose/nose-flaring-incr', 'nose/nose-flaring-decr'), 'nose_up': ('nose/nose-trans-up', 'nose/nose-trans-down'),
    'nose_bridge': ('nose/nose-width1-incr', 'nose/nose-width1-decr'), 'nose_wings': ('nose/nose-width3-incr', 'nose/nose-width3-decr'),
    'cheeks': ('cheek/*-cheek-volume-incr', 'cheek/*-cheek-volume-decr'), 'cheekbones': ('cheek/*-cheek-bones-incr', 'cheek/*-cheek-bones-decr'),
    'cheeks_up': ('cheek/*-cheek-trans-up', 'cheek/*-cheek-trans-down'), 'cheeks_inner': ('cheek/*-cheek-inner-incr', 'cheek/*-cheek-inner-decr'),
    'chin_width': ('chin/chin-width-incr', 'chin/chin-width-decr'), 'chin_height': ('chin/chin-height-incr', 'chin/chin-height-decr'),
    'chin_forward': ('chin/chin-prognathism-incr', 'chin/chin-prognathism-decr'), 'chin_point': ('chin/chin-prominent-incr', 'chin/chin-prominent-decr'),
    'chin_triangle': ('chin/chin-triangle',), 'jaw_drop': ('chin/chin-jaw-drop-incr', 'chin/chin-jaw-drop-decr'),
    'ear_pointed': ('ears/*-ear-shape-pointed',), 'ear_size': ('ears/*-ear-scale-incr', 'ears/*-ear-scale-decr'),
    'ear_height': ('ears/*-ear-scale-vert-incr', 'ears/*-ear-scale-vert-decr'), 'ear_wing': ('ears/*-ear-wing-incr', 'ears/*-ear-wing-decr'),
    'ear_back': ('ears/*-ear-rot-backward', 'ears/*-ear-rot-forward'), 'ear_lobe': ('ears/*-ear-lobe-incr', 'ears/*-ear-lobe-decr'),
    'eye_open': ('eyes/*-eye-height2-incr', 'eyes/*-eye-height2-decr'), 'eye_outer_up': ('eyes/*-eye-corner2-up', 'eyes/*-eye-corner2-down'),
    'eye_inner_up': ('eyes/*-eye-corner1-up', 'eyes/*-eye-corner1-down'), 'eye_bags': ('eyes/*-eye-bag-incr', 'eyes/*-eye-bag-decr'),
    'eye_wide': ('eyes/*-eye-push2-out', 'eyes/*-eye-push2-in'), 'eye_up': ('eyes/*-eye-trans-up', 'eyes/*-eye-trans-down'),
    'brow_angle': ('eyebrows/eyebrows-angle-up', 'eyebrows/eyebrows-angle-down'), 'brow_up': ('eyebrows/eyebrows-trans-up', 'eyebrows/eyebrows-trans-down'),
    'brow_ridge': ('eyebrows/eyebrows-trans-forward', 'eyebrows/eyebrows-trans-backward'),
    'mouth_width': ('mouth/mouth-scale-horiz-incr', 'mouth/mouth-scale-horiz-decr'), 'mouth_smile': ('mouth/mouth-angles-up', 'mouth/mouth-angles-down'),
    'mouth_up': ('mouth/mouth-trans-up', 'mouth/mouth-trans-down'), 'lip_lower': ('mouth/mouth-lowerlip-volume-incr', 'mouth/mouth-lowerlip-volume-decr'),
    'lip_upper': ('mouth/mouth-upperlip-volume-incr', 'mouth/mouth-upperlip-volume-decr'), 'lips_height': ('mouth/mouth-scale-vert-incr', 'mouth/mouth-scale-vert-decr'),
    'laugh_lines': ('mouth/mouth-laugh-lines-in', 'mouth/mouth-laugh-lines-out'),
    'head_fat': ('head/head-fat-incr', 'head/head-fat-decr'), 'head_round': ('head/head-round',), 'head_square': ('head/head-square',), 'head_oval': ('head/head-oval',),
    'head_triangle': ('head/head-invertedtriangular',), 'head_pear': ('head/head-triangular',), 'head_diamond': ('head/head-diamond',), 'head_age': ('head/head-age-incr', 'head/head-age-decr'),
    'head_back': ('head/head-back-scale-depth-incr', 'head/head-back-scale-depth-decr'),
    'forehead': ('forehead/forehead-trans-forward', 'forehead/forehead-trans-backward'), 'forehead_height': ('forehead/forehead-scale-vert-incr', 'forehead/forehead-scale-vert-decr'),
    'temples': ('forehead/forehead-temple-incr', 'forehead/forehead-temple-decr'),
    'double_chin': ('neck/neck-double-incr', 'neck/neck-double-decr'), 'pregnant': ('stomach/stomach-pregnant-incr', 'stomach/stomach-pregnant-decr'),
    'vshape': ('torso/torso-vshape-incr', 'torso/torso-vshape-decr'), 'hips': ('hip/hip-scale-horiz-incr', 'hip/hip-scale-horiz-decr'),
}


def _macro(shape):
    """MakeHuman's macro targets: gender 0 (woman) .. 1 (man), age 0 child .5 young 1 old, weight -1..1, ethnic mix"""
    g = shape.get('gender', 1.); age = shape.get('age', .5); w = shape.get('weight', 0.); eth = shape.get('ethnic', {'caucasian': 1})
    ages = {'child': max(0, 1 - 2 * age), 'young': 1 - abs(2 * age - 1), 'old': max(0, 2 * age - 1)}
    ws = {'minweight': max(0, -w), 'averageweight': 1 - min(1, abs(w)), 'maxweight': max(0, w)}
    tot = sum(eth.values()) or 1; r = []
    for s, gs in (('female', 1 - g), ('male', g)):
        for a, as_ in ages.items():
            if gs * as_ < 1e-4: continue
            for e, es in eth.items(): r.append((f'macrodetails/{e}-{s}-{a}', gs * as_ * es / tot))
            for k, kw in ws.items():
                if kw > 1e-4: r.append((f'macrodetails/universal-{s}-{a}-averagemuscle-{k}', gs * as_ * kw))
    return r


def shape_points(shape):
    """the base points with macro targets, shape words and raw target paths applied"""
    b = base(); V = b.V.copy()
    def add(name, w):
        for n in ([name.replace('*', 'l'), name.replace('*', 'r')] if '*' in name else [name]):
            i, d = target(n); V[i] += w * d
    for n, w in _macro(shape): add(n, w)
    for k, v in shape.items():
        if k in SHAPES and v:
            t = SHAPES[k]
            if v < 0 and len(t) < 2: raise ValueError(f'shape {k} has no negative side')
            add(t[0] if v > 0 else t[1], abs(v))
        elif '/' in k and v: add(k, v)
        elif k not in SHAPES and k not in ('gender', 'age', 'weight', 'ethnic', 'smooth', 'sculpt', 'smile_rest', 'flat_chest') and '/' not in k: raise KeyError(f'unknown shape {k}')
    return V


def smoothstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- proportions

PROPORTIONS = dict(
    height=1.7,                                   # crown of the head (without hair or hat), metres
    head=1.25, head_w=1., head_d=1., head_h=1.,   # head size relative to the body, and its three axes
    head_taper=0.,                                # + wide skull and small jaw (elf), - heavy jowls (Santa); about -.3 .. .4
    neck_len=1., neck_thick=1., neck_lift=.55,    # neck_lift: how much of the bigger head's chin drop the neck makes up for
    torso_len=1., torso_w=1., torso_d=1., shoulder_w=1., hip_w=1.,
    arm_len=1., forearm_len=1., arm_thick=1., forearm_thick=1.,
    hand=1.2, finger_len=1., finger_thick=1.1,
    leg_len=1., shin_len=1., leg_thick=1., shin_thick=1., foot=1.1, foot_len=1.,
    belly=0., belly_drop=0., belly_wide=1., belly_high=1.,         # belly 1 = Santa: a round paunch grown out of the torso
    eyes=1.4, eye_space=0., eye_depth=.3,         # eye size; space moves them apart (in eye radii); depth keeps them in the head
    muzzle=0., muzzle_w=1., muzzle_h=1., muzzle_drop=0.,   # nose, mouth and chin become a rounded snout (reindeer: muzzle 1); a nose is added on top
)


class Deform:
    """the change of proportions as a function of any points that carry weights (skin, joints, eyes, shape keys)"""
    def __init__(s, V, prop):
        b = base(); p = {**PROPORTIONS, **prop}; s.p = p; s.b = b; s.V = V
        bad = set(prop) - set(PROPORTIONS)
        if bad: raise KeyError(f'unknown proportions {bad}')
        J = {k: V[np.array(v)].mean(0) for k, v in b.sk['joints'].items()}
        s.H0 = np.array([J[b.sk['bones'][n]['head']] for n in b.order]); s.T0 = np.array([J[b.sk['bones'][n]['tail']] for n in b.order])
        n = len(b.order); s.S = np.zeros((n, 3, 3)); s.H = np.zeros((n, 3)); shift = np.zeros((n, 3))
        hs = np.diag([p['head_w'], p['head_d'], p['head_h']]) * p['head']
        head = set(_desc(b, 'head')); hands = {x: set(_desc(b, 'wrist.' + x)) for x in 'LR'}; feet = {x: set(_desc(b, 'foot.' + x)) for x in 'LR'}
        def ax(i, th, ln):
            a = s.T0[i] - s.H0[i]; a = a / np.linalg.norm(a); return th * np.eye(3) + (ln - th) * np.outer(a, a)
        for i, nm in enumerate(b.order):
            r = nm.split('.')[0]; side = nm[-1]
            if i in head: M = hs
            elif r.startswith('neck'): M = np.diag([p['neck_thick'], p['neck_thick'], p['neck_len']])
            elif r.startswith(('spine', 'breast')): M = np.diag([p['torso_w'], p['torso_d'], p['torso_len']])
            elif r in ('root', 'pelvis'): M = np.diag([p['hip_w'] * p['torso_w'], p['torso_d'], 1.])
            elif r in ('clavicle', 'shoulder01'): M = np.diag([p['shoulder_w'], .5 + .5 * p['torso_d'], 1.])
            elif r.startswith('upperarm'): M = ax(i, p['arm_thick'], p['arm_len'])
            elif r.startswith('lowerarm'): M = ax(i, p['arm_thick'] * p['forearm_thick'], p['arm_len'] * p['forearm_len'])
            elif r.startswith('upperleg'): M = ax(i, p['leg_thick'], p['leg_len'])
            elif r.startswith('lowerleg'): M = ax(i, p['leg_thick'] * p['shin_thick'], p['leg_len'] * p['shin_len'])
            elif r.startswith('finger'): M = ax(i, p['hand'] * p['finger_thick'], p['hand'] * p['finger_len'])
            elif i in hands.get(side, ()): M = np.eye(3) * p['hand']
            elif i in feet.get(side, ()): M = np.diag([1, p['foot_len'], 1.]) * p['foot']
            else: M = np.eye(3)
            s.S[i] = M
            if nm == 'neck01': shift[i] = 0
        # the bigger head's chin comes down on the chest: lengthen the neck by part of that drop
        chin = s.H0[b.idx['head']][2] - s.T0[b.idx['jaw']][2]; drop = max(0, chin * (p['head'] * p['head_h'] - 1)) * p['neck_lift']
        nk = s.T0[b.idx['neck03']][2] - s.H0[b.idx['neck01']][2]; k = 1 + drop / (nk * p['neck_len'])
        for nm in ('neck01', 'neck02', 'neck03'): s.S[b.idx[nm]][2, 2] *= k
        for i, pa in enumerate(b.parent):
            s.H[i] = s.H0[i] if pa < 0 else s.H[pa] + s.S[pa] @ (s.H0[i] - s.H0[pa])
        s.off = s.H - np.einsum('nij,nj->ni', s.S, s.H0)
        s.eye0 = {x: s.H[b.idx['eye.' + x]].copy() for x in 'LR'}
        e = V[np.unique([v for f in b.faces['helper-l-eye'] for v in b.F[f]])]
        s.eye_r0 = .5 * (e[:, 0].max() - e[:, 0].min()) * p['head']
        T = s.H + np.einsum('nij,nj->ni', s.S, s.T0 - s.H0)
        s.spine = np.array([s.H[b.idx['spine05']], s.H[b.idx['spine04']], s.H[b.idx['spine03']], s.H[b.idx['spine02']]])
        tor = [b.idx[x] for x in b.order if x.startswith(('spine', 'root', 'pelvis', 'breast'))]
        s.torso_mask = lambda W: W[:, tor].sum(1)
        s.hipz = s.H[b.idx['upperleg01.L']][2]; s.chestz = s.H[b.idx['spine01']][2]
        s.mouth = s.H[b.idx['oris05']]; s.headi = sorted(head)
        s.Tq = T; s.z0 = 0.; s.scale = 1.
        s.H = s.fields(s.H, b.Ws[:len(s.H)] * 0 + np.eye(n)); s.T = s.fields(T, np.eye(n))

    def lbs(s, P, W): return np.einsum('nb,bij,nj->ni', W, s.S, P, optimize=True) + W @ s.off

    def fields(s, P, W):
        p = s.p; P = P.copy()
        if p['belly'] > 0:
            k = p['belly']; lo, hi = s.hipz, s.chestz; L = hi - lo
            c = np.array([0, s.spine[1][1] - .02 - .055 * k, lo + L * (.40 - .22 * p['belly_drop'])])
            R = np.array([(.13 + .10 * k) * p['belly_wide'], .10 + .115 * k, (.16 + .09 * k) * p['belly_high']]); q = (P - c) / R; r = np.linalg.norm(q, axis=1)
            rn = np.maximum(r, 1e-6); w = 14.; tgt = np.logaddexp(w * rn, w * 1.) / w      # a smooth maximum of the body and the ellipsoid
            front = .72 + .28 * smoothstep(.06, -.04, P[:, 1])
            m = s.torso_mask(W) ** 1.5 * smoothstep(0, .25, r) * front
            P = P + ((q / rn[:, None]) * tgt[:, None] * R + c - P) * m[:, None]
        hw = W[:, s.headi].sum(1); H = p['head']
        P = s.taper(P, hw)
        if p['muzzle'] > 0: P = s._muzzle(P, hw, H, p)
        return P

    def enlarge_eyes(s, X, keep):
        """bigger eyes: the lids and sockets grow as a unit, nose, mouth, ears and the back of the head stay, and the skin between takes up the
        difference as smoothly as it can (a biharmonic surface). Gives the moved skin; `at` moves other points, `gain` scales shape keys"""
        p, b, r, k, n = s.p, s.b, s.eye_r0, s.p['eyes'], s.b.nbody; U = np.zeros_like(X); s.gain = np.ones(len(X)); s.eyec = {x: s.H[b.idx['eye.' + x]].copy() for x in 'LR'}; s.X0 = X
        if k == 1 and not p['eye_space']: s.U = U; return X
        s.sim = {}; near = np.zeros(n, int); N = normals(X[:n], [b.F[i] for i in b.faces['body']]); hw = b.W[:n][:, s.headi].sum(1); q = {}
        for x, sg in (('L', 1), ('R', -1)):
            sh = np.array([sg * (p['eye_space'] + .20 * (k - 1)) * r, p['eye_depth'] * (k - 1) * r, .10 * (k - 1) * r]); s.sim[x] = sh; q[x] = np.linalg.norm(X[:n] - s.eyec[x], axis=1) / r
            dv = (X[:n] - s.eyec[x]) / np.maximum(1e-9, q[x] * r)[:, None]; inner = (N * dv).sum(1) < .1      # lids and socket, but not the temple beside the eye
            i = (q[x] < np.where(dv[:, 2] < -.15, 1.10, 1.25)) & (hw > .5) & (inner | (-dv[:, 1] > .45)); U[:n][i] = (k - 1) * (X[:n][i] - s.eyec[x]) + sh; near[i] = 1
            j = i & inner & (-dv[:, 1] < .35); U[:n][j] += dv[j] * (np.minimum(q[x][j], .9 - .3 * smoothstep(.35, -.4, -dv[j, 1])) - q[x][j])[:, None] * k * r      # the back of the socket stays inside the eyeball
        qm = np.minimum(q['L'], q['R']); s.gain[:n] = 1 + (k - 1) * (1 - smoothstep(1.2, 3.2, qm)) * hw
        fixed = (near == 0) & ((hw < .98) | keep[:n] | (qm > 6.5)); free = np.nonzero((near == 0) & ~fixed)[0]; known = np.nonzero((near == 1) | fixed)[0]
        A = b.A[:n, :n].tocoo(); w = 1 / (np.linalg.norm(X[A.row] - X[A.col], axis=1) + .002); L = sp.csr_matrix((w, (A.row, A.col)), (n, n)); d = np.asarray(L.sum(1)).ravel(); L = sp.identity(n) - sp.diags(1 / d) @ L
        Q = (L.T @ L).tocsr(); from scipy.sparse.linalg import factorized
        f = factorized(Q[free][:, free].tocsc()); rhs = -Q[free][:, known] @ U[known]
        for c in range(3): U[free, c] = f(rhs[:, c])
        s.shell = N, r * k; U[:n] = s.outside(X[:n] + U[:n]) - X[:n]
        s.tree = cKDTree(X[:n]); s.U = U; h = np.arange(n, len(X)); U[h], s.gain[h] = s._near(X[h]); return X + U

    def outside(s, P):
        """outer skin never dips into an eyeball"""
        P = P.copy(); N, R = s.shell
        for x in 'LR':
            c = s.eyec[x] + s.sim[x]; d = P - c; q = np.linalg.norm(d, axis=1); u = d / np.maximum(q, 1e-9)[:, None]; m = ((N * u).sum(1) > .3) & (q < 1.5 * R) & (q > .4 * R); t = np.logaddexp(30 * q / R, 30 * 1.05) / 30 * R; P[m] += u[m] * (t - q)[m][:, None]
        return P

    def _near(s, P):
        d, i = s.tree.query(P, k=4); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True); return (s.U[i] * w[..., None]).sum(1), (s.gain[i] * w).sum(1)

    def at(s, P):
        """the same for points off the skin (joints); inside an eye exactly the eye's own change"""
        if not hasattr(s, 'tree'): return P
        o = P + s._near(P)[0] * smoothstep(.12 * s.p['head'], .05 * s.p['head'], s.tree.query(P)[0])[:, None]
        for x in 'LR':
            i = np.linalg.norm(P - s.eyec[x], axis=1) < 1.3 * s.eye_r0; o[i] = P[i] + (s.p['eyes'] - 1) * (P[i] - s.eyec[x]) + s.sim[x]
            j = s.b.idx['special05.' + x]
        return o

    def _muzzle(s, P, hw, H, p):
        """directions from a point inside the head keep their place, distances go to those of an ellipsoid snout: the human
        nose flattens out, the mouth (inside and out) and jaw travel with the skin"""
        a = p['muzzle']; c = np.array([0, s.eye0['L'][1] + .035 * H, s.mouth[2] + .018 * H]); d = P - c; r = np.linalg.norm(d, axis=1); u = d / np.maximum(r, 1e-6)[:, None]
        if not hasattr(s, 'skin_u'):                # how far out the skin is in every direction (the outermost layer)
            v = s.lbs(s.V[:s.b.nbody], s.b.Ws[:s.b.nbody]); w = s.b.Ws[:s.b.nbody][:, s.headi].sum(1); v = s.taper(v, w); q = v[w > .6] - c; qr = np.linalg.norm(q, axis=1); q = q / qr[:, None]; t = cKDTree(q)
            top = np.array([qr[i].max() for i in t.query_ball_point(q, .07)]); s.skin_u, s.skin_r = t, np.array([top[i].mean() for i in t.query_ball_point(q, .07)])
        dd, ii = s.skin_u.query(u, k=6); wt = 1 / (dd + 1e-3); surf = (s.skin_r[ii] * wt).sum(1) / wt.sum(1)
        eq = np.min([np.linalg.norm(P - s.eye0[x], axis=1) for x in 'LR'], axis=0) / s.eye_r0
        ax = np.array([0, -math.cos(.38 * p['muzzle_drop']), -math.sin(.38 * p['muzzle_drop'])]); al = u @ ax; upv = np.cross([1., 0, 0], ax); R = np.array([.043 * p['muzzle_w'], .043 * p['muzzle_h'], .070 + .060 * a]) * H
        loc = np.stack([u[:, 0], u @ upv, al], 1); tgt = 1 / np.sqrt(((loc / R) ** 2).sum(1))
        m = smoothstep(.10, .62, al) * hw * smoothstep(.056 * H, .026 * H, d[:, 2]) * smoothstep(1.5, 3.6, eq) * min(1, a * 2)
        return P + u * (r * (np.maximum(tgt, .2 * surf) / surf - 1) * m)[:, None]

    def taper(s, P, hw):
        p, H, r = s.p, s.p['head'], s.eye_r0; P = P.copy(); e = s.eye0['L']
        if not hasattr(s, 'widen'):                 # room at the temples for the bigger eyeballs
            s.widen = 0.; q = s.lbs(s.V[:s.b.nbody], s.b.Ws[:s.b.nbody]); s.face_w = q[(np.abs(q[:, 2] - e[2]) < .4 * r) & (np.abs(q[:, 1] - e[1]) < .4 * r), 0].max()
            s.widen = max(0., e[0] + (p['eye_space'] + .20 * (p['eyes'] - 1)) * r + 1.16 * p['eyes'] * r - s.face_w)
        if s.widen: P[:, 0] += np.sign(P[:, 0]) * s.widen * hw * smoothstep(.4 * e[0], 1.5 * e[0], np.abs(P[:, 0])) * np.exp(-((P[:, 2] - e[2]) / (.060 * H)) ** 2 - ((P[:, 1] - e[1] - .012 * H) / (.055 * H)) ** 2)
        if p['head_taper']:
            t = p['head_taper'] * np.tanh((P[:, 2] - s.eye0['L'][2]) / (.11 * H)) * hw; yc = s.eye0['L'][1] + .09 * H; P[:, 0] *= 1 + .5 * t; P[:, 1] += (P[:, 1] - yc) * .25 * t
        return P

    def __call__(s, P, W): return (s.fields(s.lbs(P, W), W) - [0, 0, s.z0]) * s.scale


# ---------------------------------------------------------------- shells: anything that follows the body

class Shell:
    """points + polygons + B (sparse, points x base points): weights and shape keys of the points are B @ those of the body"""
    def __init__(s, P, F, B, uv=None): s.P, s.F, s.B, s.uv = np.asarray(P, float), [list(f) for f in F], sp.csr_matrix(B), uv; s.mark = np.zeros(len(P)); s.loops = {}
    def copy(s): r = Shell(s.P.copy(), s.F, s.B.copy(), s.uv); r.mark = s.mark.copy(); r.loops = dict(s.loops); return r
    def edges(s): return _edges(s.F)
    def normals(s): return normals(s.P, s.F)

    def compact(s):
        u = np.unique(np.concatenate([np.array(f) for f in s.F])) if s.F else np.zeros(0, int); m = np.full(len(s.P), -1); m[u] = np.arange(len(u))
        s.P, s.B, s.mark = s.P[u], s.B[u], s.mark[u]; s.F = [[int(m[i]) for i in f] for f in s.F]; return s

    def clip(s, f):
        """keep the part where f > 0, cutting polygons exactly along f = 0"""
        f = np.where(np.abs(f) < 1e-7, 1e-7, f); new, rows, F = {}, [], []; n = len(s.P)
        def cut(a, b):
            k = (min(a, b), max(a, b))
            if k not in new: a, b = k; t = f[a] / (f[a] - f[b]); new[k] = n + len(rows); rows.append((a, b, t))
            return new[k]
        pos = f > 0
        for q in s.F:
            c = sum(pos[i] for i in q)
            if c == len(q): F.append(q); continue
            if c == 0: continue
            o = []
            for i, v in enumerate(q):
                u = q[i - 1]
                if pos[u] != pos[v]: o.append(cut(u, v))
                if pos[v]: o.append(v)
            if len(o) >= 3: F.append(o)
        if rows:
            r = np.array(rows); a, b, t = r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2]; k = np.arange(len(r))
            M = sp.vstack([sp.identity(n), sp.csr_matrix((np.r_[1 - t, t], (np.r_[k, k], np.r_[a, b])), (len(r), n))]).tocsr()
        else: M = sp.identity(n, format='csr')
        s.P, s.B, s.mark = M @ s.P, M @ s.B, M @ s.mark; s.F = F; return s.compact()

    def subdivide(s, smooth=True):
        """one level of Catmull-Clark"""
        n = len(s.P); ed = {}; fr, er = [], []; F = []; cnt = {}
        for fi, q in enumerate(s.F):
            for i, v in enumerate(q):
                k = (min(q[i - 1], v), max(q[i - 1], v))
                if k not in ed: ed[k] = len(ed)
                cnt.setdefault(k, []).append(fi)
        ne, nf = len(ed), len(s.F)
        for fi, q in enumerate(s.F):
            for i, v in enumerate(q):
                u, w = q[i - 1], q[(i + 1) % len(q)]
                F.append([v, n + ed[(min(v, w), max(v, w))], n + ne + fi, n + ed[(min(u, v), max(u, v))]])
        r, c, d = [], [], []
        for fi, q in enumerate(s.F): r += [fi] * len(q); c += q; d += [1 / len(q)] * len(q)
        MF = sp.csr_matrix((d, (r, c)), (nf, n)); K = np.array(list(ed)); i = np.arange(ne)
        mid = sp.csr_matrix((np.full(2 * ne, .5), (np.r_[i, i], K.T.ravel())), (ne, n))
        if smooth:
            bd = np.array([len(cnt[k]) < 2 for k in ed]); r = np.concatenate([[ed[k]] * len(v) for k, v in cnt.items()]); c = np.concatenate(list(cnt.values()))
            EF = sp.csr_matrix((np.ones(len(r)), (r, c)), (ne, nf)); EF = sp.diags(1 / np.asarray(EF.sum(1)).ravel()) @ EF
            ME = sp.diags(bd * 1.) @ mid + sp.diags(~bd * 1.) @ (.5 * mid + .5 * (EF @ MF))
            A = sp.csr_matrix((np.ones(2 * ne), (np.r_[K[:, 0], K[:, 1]], np.r_[i, i])), (n, ne)); val = np.maximum(1, np.asarray(A.sum(1)).ravel())
            VF = sp.csr_matrix((np.ones(sum(map(len, s.F))), (np.concatenate(s.F), np.repeat(np.arange(nf), [len(q) for q in s.F]))), (n, nf))
            VF = sp.diags(1 / np.maximum(1, np.asarray(VF.sum(1)).ravel())) @ VF
            Vi = sp.diags(1 / val) @ (VF @ MF) + sp.diags(2 / val) @ (sp.diags(1 / val) @ A @ mid) + sp.diags(np.maximum(0, val - 3) / val)
            Ab = A @ sp.diags(bd * 1.); nb = np.asarray(Ab.sum(1)).ravel(); isb = nb > 0
            Vb = .75 * sp.identity(n) + .25 * (sp.diags(1 / np.maximum(1, nb)) @ Ab @ mid) * 1.
            Vb = .5 * sp.identity(n) + .5 * (sp.diags(1 / np.maximum(1, nb)) @ Ab @ mid)
            MV = sp.diags(~isb * 1.) @ Vi + sp.diags(isb * 1.) @ Vb
        else: MV, ME = sp.identity(n), mid
        M = sp.vstack([MV, ME, MF]).tocsr(); s.P, s.B, s.mark = M @ s.P, M @ s.B, M @ s.mark; s.F = F; return s

    def smooth(s, n=5, k=.5, mask=None, pin_edges=False):
        S = _smoother(_adj(s.edges(), len(s.P))); m = np.ones(len(s.P)) if mask is None else mask
        bl = self_boundary(s.F)
        if bl:                                    # the rim only follows itself, so that hems stay clean
            e = np.concatenate([np.stack([np.array(l), np.roll(l, -1)], 1) for l in bl]); Sb = _smoother(_adj(e, len(s.P))); isb = np.zeros(len(s.P), bool); isb[np.unique(e)] = True
            S = sp.diags(~isb * 1.) @ S + sp.diags(isb * 1.) @ (sp.identity(len(s.P)) if pin_edges else Sb)
        for _ in range(n): s.P = s.P + (S @ s.P - s.P) * (k * m)[:, None]
        return s

    def boundary(s): return self_boundary(s.F)


def _edges(F):
    a = [np.stack([np.array(f), np.roll(f, -1)], 1) for f in F]; e = np.concatenate(a); e.sort(1); return np.unique(e, axis=0)


def self_boundary(F):
    """boundary loops, each ordered along the face direction"""
    d = {}
    for q in F:
        for i, v in enumerate(q): d[(q[i - 1], v)] = 1
    nx = {}
    for (u, v) in d:
        if (v, u) not in d: nx.setdefault(u, []).append(v)
    loops = []
    while nx:
        a = next(iter(nx)); l = [a]; v = a
        while True:
            o = nx.get(v)
            if not o: break
            w = o.pop()
            if not o: del nx[v]
            if w == a: break
            l.append(w); v = w
        if len(l) > 2: loops.append(l)
    return loops


def normals(P, F):
    N = np.zeros_like(P); by = {}
    for q in F: by.setdefault(len(q), []).append(q)
    for k, l in by.items():
        q = np.array(l); X = P[q]
        for i in range(1, k - 1):
            n = np.cross(X[:, i] - X[:, 0], X[:, i + 1] - X[:, 0])
            for j in range(k): np.add.at(N, q[:, j], n)
    return N / np.maximum(1e-12, np.linalg.norm(N, axis=1))[:, None]


# ---------------------------------------------------------------- the character

EXPR = 'expression/units/caucasian/'
KEYS = {   # shape key -> targets (weights); they go through the same change of proportions as the skin
    'smile': {'mouth-corner-puller': 1.}, 'wide': {'mouth-retraction': .8, 'mouth-corner-puller': .25}, 'round': {'mouth-pursing': .75, 'mouth-protusion': .4},
    'part': {'mouth-open': .55}, 'sad': {'mouth-depression': 1.}, 'upper': {'mouth-elevation': 1.}, 'press': {'mouth-compression': 1.},
    'browL_up': {'eyebrows-left-up': 1.}, 'browR_up': {'eyebrows-right-up': 1.}, 'browL_in': {'eyebrows-left-inner-up': 1.}, 'browR_in': {'eyebrows-right-inner-up': 1.},
    'browL_down': {'eyebrows-left-down': 1.}, 'browR_down': {'eyebrows-right-down': 1.}, 'squintL': {'eye-left-slit': .8}, 'squintR': {'eye-right-slit': .8},
    'nose_up': {'nose-left-elevation': 1., 'nose-right-elevation': 1.},
}


class Character:
    def __init__(s, name, arm=None, body=None, extras=None, meta=None):
        s.name, s.arm, s.body, s.extras, s.meta = name, arm, body, extras or [], meta or {}; s.gone = None; s._mouth = (0, 0, 0)
    @property
    def height(s): return s.meta['height']
    @property
    def objects(s): return [s.arm, s.body] + [o for o in s.extras if o]

    # -- controls ------------------------------------------------------------
    def rest(s):
        for pb in s.arm.pose.bones: pb.matrix_basis = Matrix()
        s.key({**{k: 0 for k in KEYS}, **{k: 0 for k in s.meta.get('mouth_keys', ())}, 'open': 0, 'line': 0, 'sit': 0, 'shutL': 0, 'shutR': 0}); return s

    def rot(s, bone, x=0., y=0., z=0.):
        """set a bone's rotation in degrees: x bends, y twists, z sideways"""
        s.arm.pose.bones[bone].rotation_quaternion = (Quaternion((0, 0, 1), math.radians(z)) @ Quaternion((1, 0, 0), math.radians(x)) @ Quaternion((0, 1, 0), math.radians(y)))

    def curl(s, side, finger, a=0., b=0., c=0., spread=0.):
        """finger 1 (thumb) .. 5: the three joints' bend in degrees; spread is away from the middle finger"""
        sg = s.meta['spread_sign'][side][finger - 1]
        for j, v in enumerate((a, b, c)): s.rot(f'finger{finger}-{j + 1}.{side}', v, 0, sg * spread if j == 0 else 0)

    def key(s, d):
        """shape keys by name; the attached pieces that carry the same keys follow"""
        for o in [s.body] + s.extras:
            k = getattr(o.data, 'shape_keys', None) if o else None
            if k:
                for n, v in d.items():
                    q = k.key_blocks.get(n)
                    if q: q.value = v

    def set_mouth(s, open=0., wide=0., round=0., smile=0.):
        """open, wide, round 0..1; smile 1 .. 0 (the resting face, which smiles a little) .. -1 (singing: the corners at rest; then open, wide and round choose between closed, tall ah, narrow ee, small round oo and oh)"""
        if s.meta.get('cute'):                     # drawn mouths (cute.mouths): their shape keys add up; a smile lifts cheeks and lower lids too
            q = min(1., max(0., -smile)) if 'calm' in s.meta['mouth_keys'] else 0.
            if q or getattr(s, '_sung', 1): a, b, r = (min(1., max(0., v)) for v in (open, wide, round)); k = q * (1 - r); s.key({'calm': k * (1 - b) * (1 - a), 'ah': k * (1 - b) * a, 'ee': k * b, 'purse': q * r * (1 - a), 'oh': q * r * a}); s._sung = q
            open, wide, round = ((1 - q) * v for v in (open, wide, round)); smile = max(0., smile) if q else smile
            s.key({'open': open * (1 - .45 * round), 'round': round, 'wide': wide * (1 - .5 * round), 'smile': smile * (1 - .8 * round), 'squintL': .55 * smile, 'squintR': .55 * smile}); return
        if s.meta.get('snout'):                    # reindeer (reindeer_head.Head._sing): as soon as the mouth opens to sing its line gets short and calm; with a smile it stays long and opens up to the corners. smile < 0 = the short, calm line of a closed mouth between two words
            q = min(1., max(0., open / .22)); q = q * q * (3 - 2 * q); g = max(0., smile); sing = max(q * (1 - .68 * min(1., 1.25 * g)), min(1., -min(0., smile))); s.rot('jaw', s.meta['jaw_open'] * open)
            s.key({'part': sing * (1 - round) * (1 - .45 * wide), 'round': round, 'wide': wide * (1 - q), 'smile': g * (1 - .5 * round) * (1 - .25 * q), 'upper': open * (.6 + .5 * round) * (1 - .5 * g), 'press': open * min(1., max(1.1 * g, round, .3 * wide))}); return
        o = s.meta['jaw_open']; s.rot('jaw', o * open * (1 - .25 * round))
        s.key({'wide': wide, 'round': round, 'smile': smile * (1 - .5 * round), 'part': .35 * open * (1 - round), 'upper': .45 * open * (1 - .7 * round)})

    def mouth_line(s, k=1.):
        """how thick the drawn smile is: 1 in a portrait, up to about 2 in wide shots"""
        s.key({'line': k - 1.})

    def sit(s, v=1.):
        """skirts settle on the lap: 1 when the thighs are level (upperleg01 about 88 degrees)"""
        s.key({'sit': v})

    def set_lids(s, l=0., r=0.):
        """0 open .. 1 closed (a little below 0 = wide open)"""
        u, d = s.meta['lid_close']; e = s.meta.get('lid_ease')
        if e:                                      # drawn eyes: half-closed lids look sly or sleepy. Small lid movements stay small (.42 -> .17), then the eye soon shuts (.78 -> 1), in a happy arc
            k, w, f = e; st = lambda q: q * q * (3 - 2 * q); l, r = (v if v <= 0 else v * w / k if v < k else w + (1 - w) * st(min(1., (v - k) / (f - k))) for v in (l, r)); s.key({'shut' + x: st(min(1., max(0., (v - .5) / .45))) for x, v in (('L', l), ('R', r))})
        for x, v in (('L', l), ('R', r)): s.rot('orbicularis03.' + x, u * v); s.rot('orbicularis04.' + x, d * v)

    def look(s, target_world, limit=32.):
        t = Vector(target_world); pb = s.arm.pose.bones; M = s.arm.matrix_world
        for x in 'LR':
            b = pb['eye.' + x]; P = M @ b.parent.matrix @ b.parent.bone.matrix_local.inverted() @ b.bone.matrix_local   # the eye at rest under its posed parent
            v = P.inverted() @ t; a = math.atan2(-v.x, v.y); e = math.atan2(v.z, math.hypot(v.x, v.y)); m = math.radians(limit)
            a, e = max(-m, min(m, a)), max(-m * .8, min(m * .7, e)); b.rotation_quaternion = Quaternion((0, 0, 1), a) @ Quaternion((1, 0, 0), e)

    def brow(s, raise_=0., frown=0., sad=0.):
        s.key({**{f'brow{x}_up': raise_ * 1.2 for x in 'LR'}, **{f'brow{x}_down': frown * 1.2 for x in 'LR'}, **{f'brow{x}_in': sad * 1.2 for x in 'LR'}})

    def hand_frame(s, side):
        """the palm in the wrist bone's space: X = Y x Z, Y along the fingers, Z out of the palm"""
        return Matrix(s.meta['palm'][side])

    def hide(s, hidden=True):
        for o in s.objects: o.hide_render = hidden; o.hide_viewport = hidden

    # -- build time ----------------------------------------------------------
    def j(s, bone, tail=False): return (s.T if tail else s.H)[base().idx[bone]].copy()
    def bone_w(s, *names):
        """summed weight of these bones and all below them, for all base points"""
        b = base(); i = sorted({k for n in names for k in _desc(b, n)}); return s.W[:, i].sum(1)

    def add(s, o): s.extras.append(o); return o

    def paint(s, f, channel=2):
        """write a mask f(P) -> 0..1 into the skin's tint attribute: 0 blush, 1 lips, 2 hair colour (skin(scalp=...))"""
        a = s.body.data.attributes['tint']; v = np.zeros(4 * len(a.data), np.float32); a.data.foreach_get('color', v); v = v.reshape(-1, 4); v[:, channel] = np.clip(f(s.P[s._skin_id]), 0, 1); a.data.foreach_set('color', v.ravel())

    def hide_covered(s, *shells, margin=.012):
        """drop the skin under garments, except a margin inside their openings"""
        for g in shells:
            f = getattr(g, 'field', None)
            if f is not None: s.gone |= (f > margin)[:len(s.gone)]
        s._cut_body()

    def _cut_body(s):
        me = s.body.data; import bmesh
        o = s._skin_id; keep = ~s.gone[o]
        bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(not keep[v.index] for v in f.verts)], context='FACES'); bm.to_mesh(me); bm.free()
        a = np.zeros(len(me.vertices), np.int32); me.attributes['base_id'].data.foreach_get('value', a); s._skin_id = a

    def save(s, path=None):
        path = path or os.path.join(ASSETS, s.name + '.blend'); os.makedirs(os.path.dirname(path), exist_ok=True); s.rest(); s.set_lids(); s.set_mouth()
        s.arm['xmas_meta'] = json.dumps(s.meta); s.arm['xmas_name'] = s.name; s.arm['xmas_objects'] = json.dumps([[o.name, 'body' if o is s.body else 'arm' if o is s.arm else 'extra'] for o in s.objects])
        c = bpy.data.collections.new('CHAR_' + s.name)
        for o in s.objects: c.objects.link(o)
        bpy.data.libraries.write(path, {c}, fake_user=True, compress=True); bpy.data.collections.remove(c); return path


def load(name, path=None, link_to=None):
    """append a saved character into the current file"""
    path = path or os.path.join(ASSETS, name + '.blend')
    with bpy.data.libraries.load(path, link=False) as (src, dst): dst.collections = [c for c in src.collections if c.startswith('CHAR_')]
    c = dst.collections[0]; objs = list(c.objects); (link_to or bpy.context.scene.collection).children.link(c)
    arm = next(o for o in objs if o.type == 'ARMATURE' and 'xmas_meta' in o); meta = json.loads(arm['xmas_meta']); body = next(o for o in objs if o.get('xmas_role') == 'body')
    return Character(name, arm, body, [o for o in objs if o is not arm and o is not body], meta)


def _flex_dir(char, n):
    """the direction a bone's end moves when it bends (its local Z)"""
    r, x = n.split('.')[0], n[-1]; front, up, back = np.array([0, -1., 0]), np.array([0, 0, 1.]), np.array([0, 1., 0]); H, T, i = char.H, char.T, base().idx
    if r.startswith(('finger', 'metacarpal')) or r == 'wrist':
        pn = char.palm_n[x]
        if r.startswith('finger1'):                # the thumb closes across the palm, towards the little finger
            a = H[i['finger5-1.' + x]] - H[i['finger1-1.' + x]]; return a / np.linalg.norm(a) + .75 * pn
        return pn
    if r.startswith(('upperarm', 'lowerarm')):
        u = H[i['lowerarm01.' + x]] - H[i['upperarm01.' + x]]; f = H[i['wrist.' + x]] - H[i['lowerarm01.' + x]]; f /= np.linalg.norm(f); u /= np.linalg.norm(u)
        return f - u * (u @ f) if r.startswith('upperarm') else (f * (u @ f) - u)
    if r.startswith('lowerleg'): return back
    if r.startswith(('upperleg', 'spine', 'neck', 'root', 'head')): return front
    if r.startswith('orbicularis03') or r == 'jaw': return -up
    return up


def make_body(name, shape=None, proportions=None, skin=None, eyes=None, keys=True, nails=True, face=None, style=None, line=None):
    """skin: a material (default: skin()), eyes: dict for eye_mat() or a material. style 'cute' (default, except for muzzle=1): the designed head and bean body of
    cute.py; proportions are then the words of cute.BODY (shares of the height) and face those of cute.FACE. style 'draft': MakeHuman's own anatomy, reshaped"""
    if (style or ('draft' if (proportions or {}).get('muzzle') else 'cute')) == 'cute':
        import cute; return cute.build(sys.modules[__name__], name, shape, proportions or {}, face, skin, eyes, keys, nails, line)
    shape = dict(shape or {}); b = base(); V = shape_points(shape); nb = b.nbody
    sm = {'torso': 10, 'limbs': 3, 'face': 1, 'hands': 0, **shape.get('smooth', {})}   # iterations of volume-keeping smoothing: less anatomy, more design
    W = b.W; S = _smoother(b.A); hd = _sumw(b, W, 'head'); ha = _sumw(b, W, 'wrist.L', 'wrist.R'); tor = W[:, [b.idx[x] for x in b.order if x.startswith(('spine', 'root', 'pelvis', 'breast', 'neck', 'clav', 'shoulder'))]].sum(1)
    eye = np.min([np.linalg.norm(V - V[np.array(b.sk['joints'][f'{x}-eye' if False else b.sk['bones']['eye.' + x]['head']])].mean(0), axis=1) for x in 'LR'], axis=0)
    mth = np.linalg.norm(V - V[np.array(b.sk['joints'][b.sk['bones']['oris05']['tail']])].mean(0), axis=1); body = np.arange(len(V)) < nb
    noear = np.ones(len(V))
    for x in 'lr': noear[target(f'ears/{x}-ear-scale-incr')[0]] = 0
    for _ in range(3): noear = np.minimum(noear, S @ noear)
    fine = smoothstep(.02, .035, eye) * smoothstep(.034, .055, mth) * noear      # lids, lips and ears stay crisp
    lim = np.clip(1 - hd - ha - tor, 0, 1)
    for m, n in ((tor, sm['torso']), (lim, sm['limbs']), (hd * fine, sm['face']), (ha, sm['hands'])):
        for i in range(2 * n): V = V + (S @ V - V) * ((.6 if i % 2 == 0 else -.61) * m * body)[:, None]
    if sm['torso']: V = _plain_chest(b, V, shape.get('flat_chest', shape.get('gender', 1.) > .3))
    D = Deform(V, proportions or {}); X = D(V, b.Ws); ms = D.p['head']; Hm = D.H[b.idx['oris05']]
    keep = (np.linalg.norm((X - Hm) * [.75, 1, 1], axis=1) < .036 * ms) | (noear < .5) | (np.linalg.norm((X - Hm - [0, 0, .03 * ms]) * [1, .7, .8], axis=1) < .026 * ms)
    X = D.enlarge_eyes(X, keep); D.H, D.T = D.at(D.H), D.at(D.T)
    ed = np.min([np.linalg.norm(X - D.H[b.idx['eye.' + x]], axis=1) for x in 'LR'], axis=0) / (D.eye_r0 * D.p['eyes']); md = np.linalg.norm((X - D.H[b.idx['oris05']]) * [.7, 1, 1], axis=1) / ms
    nz = np.linalg.norm((X - D.H[b.idx['oris05']] - [0, 0, .035 * ms]) * [1, 1, .8], axis=1) / ms
    lo = 1.07 + .15 * smoothstep(-.2, .3, (X[:, 2] - D.H[b.idx['eye.L'], 2]) / (D.eye_r0 * D.p['eyes'])); c_mask = smoothstep(lo, lo + .35, ed) * smoothstep(.036, .060, md) * smoothstep(.030, .05, nz) * noear
    if D.p['muzzle'] > 0: c_mask = smoothstep(lo - .03, lo + .12, ed) * smoothstep(.030, .05, md) * noear
    for _ in range(sm.get('skull', 16)):           # and once more after the changes: round skull, brow and cheeks, away from the features
        X = X + (S @ X - X) * (.5 * body * hd * c_mask)[:, None]
    if D.p['eyes'] != 1 or D.p['eye_space']: X[:nb] = D.outside(X[:nb])
    if shape.get('sculpt'): X = shape['sculpt'](X, dict(W=W, deform=D, H=D.H, T=D.T, idx=b.idx))
    z0, z1 = X[:nb, 2].min(), X[:nb, 2].max(); D.z0 = z0; D.scale = D.p['height'] / (z1 - z0); X = (X - [0, 0, z0]) * D.scale
    c = Character(name); c.P = X; c.W = W; c.D = D; c.H = (D.H - [0, 0, z0]) * D.scale; c.T = (D.T - [0, 0, z0]) * D.scale; c.V0 = V; c.gone = np.zeros(nb, bool)
    c.N = normals(X, [b.F[i] for i in b.faces['body']]); i = b.idx; c.p = D.p; c.scale = D.scale
    c.palm_n = {}
    for x in 'LR':
        a = c.j('finger2-1.' + x); e = c.j('finger5-1.' + x); w = c.j('wrist.' + x); n = np.cross(a - w, e - w) * (-1 if x == 'L' else 1); n /= np.linalg.norm(n)      # out of the palm
        c.palm_n[x] = n; assert n @ (c.j('finger3-3.' + x, True) - c.j('finger3-1.' + x)) > 0, 'palm normal'        # relaxed fingers bend towards the palm
    # shape keys: the targets on the shaped body, through the same change of proportions
    c.K = {}
    if keys:
        hv = np.nonzero(hd > .01)[0]; ref = (D(V[hv], b.Ws[hv]))
        for k, t in KEYS.items():
            d = np.zeros_like(V)
            for n, w in t.items(): a, q = target(EXPR + n); d[a] += w * q
            q = (D(V[hv] + d[hv], b.Ws[hv]) - ref) * D.gain[hv][:, None]; full = np.zeros_like(V); full[hv] = q; full[np.linalg.norm(full, axis=1) < 2e-5] = 0; c.K[k] = full
    _armature(c); _skin(c, skin); _head_parts(c, eyes); _meta(c)
    if nails: finger_nails(c, None if nails is True else nails)
    return c


def _plain_chest(b, V, flat=True):
    """replace a disc on each side of the chest with a smooth patch: nothing shows through knitwear"""
    from scipy.sparse.linalg import factorized
    n = b.nbody; r = .055 if flat else .030; V = V.copy(); A = b.A[:n, :n].tocoo(); el = np.zeros(n); np.add.at(el, A.row, np.linalg.norm(b.V[A.row] - b.V[A.col], axis=1)); el /= np.maximum(1, np.asarray(b.A[:n, :n].sum(1)).ravel()); ch = b.W[:n, [b.idx['breast.L'], b.idx['breast.R']]].sum(1) > .3; free = np.zeros(n, bool)
    for sg in (1, -1): i = np.nonzero(ch & (b.V[:n, 0] * sg > .02))[0]; c = b.V[i[el[i].argmin()]]; free |= np.linalg.norm(b.V[:n] - c, axis=1) < r
    w = 1 / (np.linalg.norm(b.V[A.row] - b.V[A.col], axis=1) + .001); L = sp.csr_matrix((w, (A.row, A.col)), (n, n)); L = sp.identity(n) - sp.diags(1 / np.asarray(L.sum(1)).ravel()) @ L; Q = L.tocsr() if flat else (L.T @ L).tocsr(); f, k = np.nonzero(free)[0], np.nonzero(~free)[0]; sol = factorized(Q[f][:, f].tocsc()); rhs = -Q[f][:, k] @ V[k]
    for j in range(3): V[f, j] = sol(rhs[:, j])
    return V


def _sumw(b, W, *n): return W[:, sorted({k for x in n for k in _desc(b, x)})].sum(1)


def _armature(c):
    b = base(); ar = bpy.data.armatures.new(c.name + '_rig'); o = bpy.data.objects.new(c.name + '_rig', ar); bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    for q in bpy.context.selected_objects: q.select_set(False)
    o.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
    for n in b.order:
        e = ar.edit_bones.new(n); i = b.idx[n]; e.head, e.tail = c.H[i], c.T[i]
        if (e.tail - e.head).length < 1e-4: e.tail = e.head + Vector((0, -.005, 0))
        e.align_roll(Vector(_flex_dir(c, n)))
        if b.parent[i] >= 0: e.parent = ar.edit_bones[b.order[b.parent[i]]]
        e.inherit_scale = 'FULL'
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in o.pose.bones: pb.rotation_mode = 'QUATERNION'
    ar.display_type = 'STICK'; o['xmas_role'] = 'arm'; c.arm = o


def make_object(c, name, P, F, B=None, W=None, mat=None, keys=True, uv=None, attrs=None, smooth=True, extra=True, corner_normals=None, vert_normals=None, face_mat=None):
    """a mesh that follows the rig. B (points x base points) or W (points x bones) gives the weights; uv is per corner"""
    b = base(); me = bpy.data.meshes.new(f'{c.name}_{name}'); P = np.asarray(P, np.float32)
    ln = np.fromiter((len(f) for f in F), np.int32, len(F)); vi = np.concatenate([np.asarray(f, np.int32) for f in F]) if not isinstance(F, np.ndarray) else F.astype(np.int32).ravel()
    me.vertices.add(len(P)); me.vertices.foreach_set('co', P.ravel()); me.loops.add(len(vi)); me.loops.foreach_set('vertex_index', vi)
    me.polygons.add(len(ln)); me.polygons.foreach_set('loop_start', np.r_[0, np.cumsum(ln)[:-1]].astype(np.int32)); me.polygons.foreach_set('loop_total', ln)
    me.polygons.foreach_set('use_smooth', np.full(len(ln), smooth))
    if face_mat is not None: me.polygons.foreach_set('material_index', np.asarray(face_mat, np.int32))
    me.update(calc_edges=True)
    if uv is not None: l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.asarray(uv, np.float32).ravel())
    a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', P.ravel())
    for k, v in (attrs or {}).items():
        v = np.asarray(v, np.float32)
        if v.ndim == 2: a = me.attributes.new(k, 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[v[:, :3], np.ones(len(v), np.float32) if v.shape[1] < 4 else v[:, 3]].astype(np.float32).ravel())
        else: a = me.attributes.new(k, 'FLOAT', 'POINT'); a.data.foreach_set('value', v)
    o = bpy.data.objects.new(f'{c.name}_{name}', me); bpy.context.scene.collection.objects.link(o); o['xmas_role'] = 'extra'
    for m in (mat if isinstance(mat, (list, tuple)) else [mat]):
        if m: me.materials.append(m)
    if vert_normals is not None: me.normals_split_custom_set_from_vertices(np.asarray(vert_normals, np.float32).reshape(-1, 3))
    if W is None: W = np.asarray(B @ c.W)
    set_weights(o, W, b.order)
    if keys and B is not None and c.K:
        ks = {k: np.asarray(B @ d) for k, d in c.K.items()}; ks = {k: d for k, d in ks.items() if np.abs(d).max() > 2e-4}
        if ks:
            o.shape_key_add(name='Basis', from_mix=False)
            for k, d in ks.items():
                q = o.shape_key_add(name=k, from_mix=False); q.data.foreach_set('co', (P + d).astype(np.float32).ravel()); q.slider_min, q.slider_max = -1., 2.; q.value = 0.
    o.parent = c.arm; m = o.modifiers.new('rig', 'ARMATURE'); m.object = c.arm; m.use_deform_preserve_volume = False
    if extra: c.add(o)
    return o


def set_weights(o, W, names, top=6):
    """dense weights (points x bones) to vertex groups, quickly: grouped by rounded value"""
    W = np.asarray(W, np.float32)
    if (W > 0).sum(1).max(initial=0) > top: th = np.partition(W, -top, 1)[:, -top][:, None]; W = np.where(W >= th, W, 0)
    W = W / np.maximum(1e-9, W.sum(1, keepdims=True)); Q = np.round(W * 250).astype(int)
    for bi in np.nonzero(Q.any(0))[0]:
        g = o.vertex_groups.new(name=names[bi]); q = Q[:, bi]; idx = np.nonzero(q)[0]; order = idx[np.argsort(q[idx], kind='stable')]; v = q[order]; cut = np.r_[0, np.nonzero(np.diff(v))[0] + 1, len(v)]
        for a, e in zip(cut[:-1], cut[1:]):
            if e > a: g.add(order[a:e].tolist(), v[a] / 250, 'REPLACE')


def _skin(c, mat):
    b = base(); nb = b.nbody; F = [b.F[i] for i in b.faces['body']]; uv = b.VT[np.concatenate([b.FT[i] for i in b.faces['body']])]
    B = sp.identity(len(c.P), format='csr')[:nb]
    c.masks = skin_masks(c)
    o = make_object(c, 'body', c.P[:nb], F, B, mat=mat or skin(), uv=uv, extra=False, attrs={'tint': c.masks[:nb], 'inside': b.mouth_in[:nb]})
    a = o.data.attributes.new('base_id', 'INT', 'POINT'); a.data.foreach_set('value', np.arange(nb, dtype=np.int32)); c._skin_id = np.arange(nb)
    o['xmas_role'] = 'body'; c.body = o; m = o.modifiers.new('subd', 'SUBSURF'); m.levels = 0; m.render_levels = 1


def skin_masks(c):
    """R = blush (cheeks, nose, ears, knuckles, fingertips), G = lips, B = nails"""
    b = base(); P, N = c.P, c.N; s = c.scale * c.p['head']; M = np.zeros((len(P), 3)); g = lambda q, r: np.exp(-(np.linalg.norm(P - q, axis=1) / r) ** 2)
    eL, eR = c.j('eye.L'), c.j('eye.R'); mouth = c.j('oris05', True); hw = c.bone_w('head')
    for x, e in (('L', eL), ('R', eR)):
        k = c.j('risorius03.' + x) * .35 + e * .30 + mouth * .35; k[0] = e[0] * 1.25; M[:, 0] += .9 * g(k + [0, -.015 * s, 0], .032 * s) * hw
    nose = P[np.argmin(P[:b.nbody, 1] + 9 * (np.abs(P[:b.nbody, 0]) > .012 * s) + 9 * (hw[:b.nbody] < .9) + 9 * (P[:b.nbody, 2] < mouth[2] + .008 * s))]; c.nose = nose
    M[:, 0] += .8 * g(nose, .018 * s) * hw
    ear = smoothstep(.072, .085, np.abs(b.V[:, 0])) * hw * (np.abs(b.V[:, 2] - b.V[b.nbody - 1, 2]) < 9); M[:, 0] += .55 * ear
    for x in 'LR':
        for f in range(1, 6):
            t = c.j(f'finger{f}-3.{x}', True); d = t - c.j(f'finger{f}-3.{x}'); L = np.linalg.norm(d); d = d / L; q = P - t; al = q @ d
            hv = c.W[:, b.idx[f'finger{f}-3.{x}']] > .5; M[:, 0] += .5 * hv * smoothstep(-.6 * L, .1 * L, al)
            c.meta.setdefault('_tip', {})[f'{f}{x}'] = float(al[hv].max())
    for x in 'LR':
        for f in range(1, 6):
            i = b.idx[f'finger{f}-3.{x}']; a, t = c.H[i], c.T[i]; d = t - a; L = np.linalg.norm(d); d /= L; z = np.array(_flex_dir(c, f'finger{f}-3.{x}')); z = z - d * (z @ d); z /= np.linalg.norm(z); q = P - a; hv = c.W[:, i] > .5; al = q @ d; tip = al[hv].max()
            sd = q @ np.cross(d, z); r = np.abs(sd[hv]).max(); up = -(N[:b.nbody] @ z); up = np.r_[up, np.zeros(len(P) - b.nbody)]
            M[:, 2] = np.maximum(M[:, 2], hv * smoothstep(.35, .7, up) * smoothstep(tip - .75 * L * (tip / L), tip - .62 * L * (tip / L), al) * 1.)
    M[:, 2] *= 0                                   # (the mesh is too coarse there for painted nails; kept for hair colour)
    # lips: by the UV-independent trick of the lip-colour region: points near the mouth line whose lip bones dominate
    li = [b.idx[n] for n in b.order if n.startswith('oris')]; M[:, 1] = smoothstep(.55, .95, c.W[:, li].sum(1))
    return np.clip(M, 0, 1)


def _head_parts(c, eyes):
    """eyeballs (spheres with a cornea), teeth, tongue"""
    b = base(); em = eyes if isinstance(eyes, bpy.types.Material) else eye_mat(**(eyes or {}))
    R = {}; Ps, Fs, Ws, U = [], [], [], []; n0 = 0; r = c.D.eye_r0 * c.p['eyes'] * c.scale
    na, nr = 40, 26
    for x in 'LR':
        ctr = c.j('eye.' + x); d = np.array([0, -1., 0]); th = np.linspace(0, math.pi, nr) ** 1.; th = math.pi * (np.linspace(0, 1, nr) ** 1.25)
        t, a = np.meshgrid(th, np.linspace(0, 2 * math.pi, na, endpoint=False), indexing='ij')
        bulge = 1 + .045 * np.exp(-(t / .42) ** 4)                    # the cornea
        Q = np.stack([np.sin(t) * np.cos(a), -np.cos(t) * bulge, np.sin(t) * np.sin(a)], -1).reshape(-1, 3) * r * .985 + ctr
        F = [[i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j] for i in range(nr - 1) for j in range(na)]
        Ps.append(Q); Fs += [[k + n0 for k in f] for f in F]; n0 += len(Q); w = np.zeros((len(Q), len(b.order)), np.float32); w[:, b.idx['eye.' + x]] = 1; Ws.append(w)
        U.append(np.stack([t.ravel() / math.pi, a.ravel(), np.zeros(t.size)], -1)); U[-1] = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), t / math.pi], -1).reshape(-1, 3)
        R[x] = r
    c.eyes = make_object(c, 'eyes', np.concatenate(Ps), Fs, W=np.concatenate(Ws), mat=em, attrs={'eye': np.concatenate(U)}); c.eye_r = r
    for g, nm, m in ((('helper-upper-teeth', 'helper-lower-teeth'), 'teeth', simple('teeth', (.85, .82, .74), rough=.25)), (('helper-tongue',), 'tongue', simple('tongue', (.55, .13, .12), rough=.35))):
        s = base_shell(c, *g).subdivide(); z0 = s.P[:, 2].min(); s.P[:, 2] = z0 + (s.P[:, 2] - z0) * (.62 if nm == 'tongue' else 1.)
        if nm == 'teeth': up = np.asarray(s.B[:, b.F[b.faces['helper-upper-teeth'][0]][0] - 60:b.F[b.faces['helper-upper-teeth'][0]][0] + 100].sum(1)).ravel() > .5; s.P[up, 2] -= .0022 * c.scale * c.p['head']
        if c.p['muzzle']: s.P[:, 0] *= .78; s.P[:, 1] += .010 * c.scale * c.p['head']       # well inside the snout's cheeks
        make_object(c, nm, s.P, s.F, s.B, mat=m)


def finger_nails(c, mat=None, size=1.):
    """small curved nail plates set into the fingertips (rigid with the last joints)"""
    b = base(); Ps, Fs, Ws, N0 = [], [], [], 0; nu, nv = 9, 9; mat = mat or simple('nail', (.88, .56, .44), .28, coat=.4)
    for x in 'LR':
        for f in range(1, 6):
            i = b.idx[f'finger{f}-3.{x}']; a, t = c.H[i], c.T[i]; d = t - a; L = np.linalg.norm(d); d /= L; hv = np.nonzero(c.W[:b.nbody, i] > .4)[0]; V = c.P[hv]; z = _flex_dir(c, f'finger{f}-3.{x}') if f > 1 else None
            if f == 1:                             # the thumb's nail faces away from its pad: along its hinge
                M = np.array(c.arm.data.bones[f'finger1-3.{x}'].matrix_local)[:3, :3]; z = M[:, 2]
            up = -(z - d * (z @ d)); up /= np.linalg.norm(up); s = np.cross(d, up); q = V - a; al = q @ d; tip = al.max(); mid = tip - .30 * (tip - .15 * L); sel = np.abs(al - mid) < .3 * L; hw = np.abs((q @ s)[sel]).max(); h = (q @ up)[sel].max(); cs = ((q @ s)[sel].max() + (q @ s)[sel].min()) / 2
            u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv)); r = np.maximum(np.abs(u), np.abs(v)); k = np.where(r > 0, r / np.maximum(1e-9, (np.abs(u) ** 3.2 + np.abs(v) ** 3.2) ** (1 / 3.2)), 1); u, v = u * k, v * k; w_, l_ = hw * .66 * size, (tip - .1 * L) * .27 * size
            p = a + d * (mid + .02 * L) + s * cs + (u * w_).reshape(-1, 1) * s + (v * l_).reshape(-1, 1) * d; j = cKDTree(V[:, :]); 
            nn = c.N[hv]; o = np.nonzero(nn @ up > .2)[0]; tr = cKDTree(np.stack([V[o] @ s, V[o] @ d], 1)); dd, ii = tr.query(np.stack([p @ s, p @ d], 1), k=min(5, len(o))); ww = 1 / (dd + 5e-4); hz = ((V[o] @ up)[ii] * ww).sum(1) / ww.sum(1); arch = 1 - .55 * (u.ravel() ** 2) * .5; hz = .5 * hz + .5 * hz.max(); edge = np.maximum(np.abs(u), np.abs(v)).ravel(); lift = hw * (.10 * (1 - edge ** 4) - .10 * edge ** 6 - .22 * u.ravel() ** 2); p = p + up * (hz + lift - p @ up)[:, None]
            Ps.append(p); Fs += [[N0 + r_ * nu + c_, N0 + r_ * nu + c_ + 1, N0 + (r_ + 1) * nu + c_ + 1, N0 + (r_ + 1) * nu + c_] for r_ in range(nv - 1) for c_ in range(nu - 1)]; N0 += nu * nv; W = np.zeros((nu * nv, len(b.order)), np.float32); W[:, i] = 1; Ws.append(W)
            if normals(p, [[0, 1, nu + 1, nu]])[0] @ up < 0: n = (nu - 1) * (nv - 1); Fs[-n:] = [q_[::-1] for q_ in Fs[-n:]]
    return make_object(c, 'nails', np.concatenate(Ps), Fs, W=np.concatenate(Ws), mat=mat)


def base_shell(c, *groups, faces=None):
    """part of the shaped base mesh (body, helper-tights, helper-skirt, helper-hair ...) as a Shell"""
    b = base(); f = [b.F[i] for g in groups for i in b.faces[g]] if faces is None else faces
    return Shell(c.P, f, sp.identity(len(c.P), format='csr')).compact()


def _meta(c):
    b = base(); m = c.meta; P, N = c.P[:b.nbody], c.N[:b.nbody]; tips = m.pop('_tip'); m['height'] = float(c.p['height']); m['eye_bones'] = ['eye.L', 'eye.R']; m['eye_radius'] = float(c.eye_r)
    m['jaw_open'] = 24.; m['mouth_keys'] = list(KEYS); m['palm'], m['fingers'], m['finger_radius'], m['spread_sign'] = {}, {}, {}, {}
    bones = c.arm.data.bones; m['scale'] = float(c.scale)
    for x in 'LR':
        w = np.array(bones['wrist.' + x].matrix_local); k2, k5, k3 = (c.j(f'finger{i}-1.{x}') for i in (2, 5, 3)); wr = c.j('wrist.' + x)
        y = k3 - wr; y /= np.linalg.norm(y); z = c.palm_n[x] - y * (y @ c.palm_n[x]); z /= np.linalg.norm(z); X = np.cross(y, z)
        o = (k2 + k5) / 2 * .55 + wr * .45; hp = np.nonzero(c.bone_w('wrist.' + x)[:b.nbody] > .5)[0]; q = P[hp] - o; near = np.linalg.norm(q - np.outer(q @ z, z), axis=1) < .02 * c.scale * c.p['hand']
        o = o + z * (q[near] @ z).max(); A = np.eye(4); A[:3, 0], A[:3, 1], A[:3, 2], A[:3, 3] = X, y, z, o; m['palm'][x] = (np.linalg.inv(w) @ A).tolist()
        m['fingers'][x] = [[float(np.linalg.norm(c.j(f'finger{f}-{j}.{x}', True) - c.j(f'finger{f}-{j}.{x}'))) + (tips[f'{f}{x}'] if j == 3 else 0) for j in (1, 2, 3)] for f in range(1, 6)]
        rr, sg = [], []
        for f in range(1, 6):
            a, t = c.j(f'finger{f}-3.{x}'), c.j(f'finger{f}-3.{x}', True); d = (t - a) / np.linalg.norm(t - a); v = P[c.W[:b.nbody, b.idx[f'finger{f}-3.{x}']] > .6] - a; al = v @ d; rad = np.linalg.norm(v - np.outer(al, d), axis=1)
            rr.append(float(np.median(rad[(al > .2 * np.linalg.norm(t - a)) & (al < .8 * np.linalg.norm(t - a))]))); mid = c.j('finger3-1.' + x) - c.j(f'finger{f}-1.{x}')
            M = np.array(bones[f'finger{f}-1.{x}'].matrix_local)[:3, :3]; sg.append(float(np.sign(M[:, 0] @ mid) or 1.))    # + about Z turns Y towards -X
        m['finger_radius'][x] = rr; m['spread_sign'][x] = sg
    m['arm'] = [float(np.linalg.norm(c.j('lowerarm01.L') - c.j('upperarm01.L'))), float(np.linalg.norm(c.j('wrist.L') - c.j('lowerarm01.L')))]
    m['leg'] = [float(np.linalg.norm(c.j('lowerleg01.L') - c.j('upperleg01.L'))), float(np.linalg.norm(c.j('foot.L') - c.j('lowerleg01.L')))]
    m['shoulder_z'] = float(c.j('upperarm01.L')[2]); m['hip_z'] = float(c.j('upperleg01.L')[2]); m['ankle_z'] = float(c.j('foot.L')[2]); m['chin'] = c.j('jaw', True).tolist(); m['nose'] = c.nose.tolist()
    th = c.bone_w('upperleg01.L')[:b.nbody] > .6; hip = np.abs(P[:, 1] - c.j('upperleg01.L')[1]) < .25; ax = c.j('upperleg01.L'); q = P[th & (P[:, 2] < ax[2] - .12)]; back = float((q[:, 1] - ax[1]).max())
    m['seat'] = m['leg'][1] + m['ankle_z'] - back                # height of a seat when the shins are vertical and the thighs level
    tors = c.D.torso_mask(c.W)[:b.nbody] > .5; m['belly_front'] = float(P[tors, 1].min()); m['belly_z'] = float(P[tors][np.argmin(P[tors, 1]), 2]); m['back'] = float(P[tors, 1].max())
    # how far the lids turn to meet: the mean elevation of the lid edges seen from the eye's centre
    u, d = [], []
    for x in 'LR':
        e = c.j('eye.' + x); v = P - e; rr = np.linalg.norm(v, axis=1); az = np.abs(np.arctan2(v[:, 0], -v[:, 1])); el = np.degrees(np.arctan2(v[:, 2], -v[:, 1])); sel = (rr < 1.2 * c.eye_r) & (az < .3) & (v[:, 1] < 0)
        wu, wd = c.W[:b.nbody, b.idx['orbicularis03.' + x]], c.W[:b.nbody, b.idx['orbicularis04.' + x]]; k = sel & (wu > .5); u.append(el[k].min() if k.any() else 15.); k = sel & (wd > .5); d.append(el[k].max() if k.any() else -15.)
    U, L = float(np.mean(u)), float(np.mean(d)); m['lid_open'] = [U, L]; meet = L + .22 * (U - L); m['lid_close'] = [1.18 * (U - meet + 5.), 1.18 * (meet - L + 4.)]


# ---------------------------------------------------------------- materials

def _mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; p = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if not p:
        p = nt.nodes.new('ShaderNodeBsdfPrincipled'); o = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(p.outputs[0], o.inputs[0])
    return m, nt, p


class G:
    """a small builder for node graphs: g('ShaderNodeMath', a, b, operation='ADD')"""
    def __init__(s, nt): s.nt = nt
    def __call__(s, t, *a, out=0, inp=None, **k):
        n = s.nt.nodes.new(t)
        for q, v in k.items(): setattr(n, q, v)
        for i, v in list(enumerate(a)) + list((inp or {}).items()):
            if v is None: continue
            if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, n.inputs[i])
            else:
                if isinstance(v, (tuple, list)) and len(v) == 3 and n.inputs[i].type == 'RGBA': v = (*v, 1)
                n.inputs[i].default_value = v
        return n.outputs[out]
    def m(s, op, a, b=0., c=0., clamp=False): return s('ShaderNodeMath', a, b, c, operation=op, use_clamp=clamp)
    def mix(s, f, a, b, mode='MIX'):
        n = s.nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode
        for i, v in ((0, f), (6, a), (7, b)):
            if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, n.inputs[i])
            else: n.inputs[i].default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 else v
        return n.outputs[2]
    def attr(s, name, out='Vector'): n = s.nt.nodes.new('ShaderNodeAttribute'); n.attribute_name = name; return n.outputs[out]
    def noise(s, v, scale, detail=2., rough=.5): return s('ShaderNodeTexNoise', inp={'Vector': v, 'Scale': scale, 'Detail': detail, 'Roughness': rough})
    def bump(s, h, dist, strength=1., normal=None): return s('ShaderNodeBump', inp={'Height': h, 'Distance': dist, 'Strength': strength, **({'Normal': normal} if normal else {})})
    def ramp(s, f, *stops):
        n = s.nt.nodes.new('ShaderNodeValToRGB'); s.nt.links.new(f, n.inputs[0]); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for q, (p, c) in zip(e, stops): q.position = p; q.color = (*c, 1) if len(c) == 3 else c
        return n.outputs[0]
    def set(s, node, **k):
        for q, v in k.items():
            i = node.inputs[q.replace('_', ' ')]
            if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, i)
            else: i.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 and i.type == 'RGBA' else v


def lin(c):
    """sRGB (0..1 or '#rrggbb') to linear"""
    if isinstance(c, str): c = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c)


def simple(name, color, rough=.5, metal=0., coat=0., sheen=0., emit=0.):
    m, nt, p = _mat(name); g = G(nt); g.set(p, Base_Color=color, Roughness=rough, Metallic=metal, Coat_Weight=coat, Sheen_Weight=sheen)
    if emit: g.set(p, Emission_Color=color, Emission_Strength=emit)
    return m


def skin(color=(.86, .45, .27), blush=(.80, .11, .07), blush_amount=.55, lips=(.55, .16, .13), lip_amount=.6, rough=.48, name='skin', spots=0., scalp=None, pale=None, fuzz=0.):
    """soft skin: subsurface, blush on cheeks, nose, ears and fingertips, tinted lips, fine pores"""
    m, nt, p = _mat(name); g = G(nt); r = g.attr('rest'); t = g('ShaderNodeSeparateColor', g.attr('tint', 'Color')); t = t.node.outputs
    n = g.noise(r, 22., 3.); col = g.mix(g.m('MULTIPLY_ADD', n, .5, -.1, True), color, tuple(x * y for x, y in zip(color, (.86, .74, .70))))
    if spots: v = g('ShaderNodeTexVoronoi', inp={'Vector': r, 'Scale': 190.}); col = g.mix(g.m('MULTIPLY', g.m('LESS_THAN', v, .22), g.m('MULTIPLY', t[0], spots)), col, tuple(x * y for x, y in zip(color, (.55, .35, .25))))
    if pale: col = g.mix(g.attr('pale', 'Fac'), col, pale)                          # a lighter patch round the mouth (attribute of the cute heads)
    col = g.mix(g.m('MULTIPLY', t[0], blush_amount), col, blush); col = g.mix(g.m('MULTIPLY', t[1], lip_amount), col, lips)
    ins = g.attr('inside', 'Fac'); col = g.mix(ins, col, (.16, .012, .012))
    if scalp: col = g.mix(t[2], col, scalp)             # the blue mask, see Character.paint: hair colour under the hair
    g.set(p, Base_Color=col, Roughness=g.m('SUBTRACT', g.m('MULTIPLY_ADD', g.noise(r, 60., 2.), .15, rough - .07), g.m('MULTIPLY', t[1], .12)), Subsurface_Weight=.35, Subsurface_Radius=(1., .35, .2), Subsurface_Scale=.012, Specular_IOR_Level=.42, Normal=g.bump(g.noise(r, 900., 2.), .0004, .35))
    if fuzz: g.set(p, Subsurface_Weight=.6, Subsurface_Radius=(1., .36, .20), Subsurface_Scale=.020, Sheen_Weight=fuzz, Sheen_Roughness=.45, Sheen_Tint=tuple(min(1., .10 + v) for v in color) + (1.,), Specular_IOR_Level=.30)      # soft peach skin
    return m


def eye_mat(iris=(.10, .22, .42), iris2=None, pupil=.40, size=.36, white=(.86, .85, .82), name='eye'):
    """painted eye: pupil, fibres lighter towards the bottom, dark limbal ring, warm corners, a wet coat and a constant catch-light"""
    m, nt, p = _mat(name); g = G(nt); e = g('ShaderNodeSeparateXYZ', g.attr('eye')).node.outputs; x, z, t = e[0], e[1], e[2]
    r = g.m('DIVIDE', t, size * .5); ang = g.m('ARCTAN2', z, x); fib = g.noise(g('ShaderNodeCombineXYZ', g.m('MULTIPLY', g.m('COSINE', ang), 3.), g.m('MULTIPLY', g.m('SINE', ang), 3.), g.m('MULTIPLY', r, .35)), 7., 3.)
    i2 = iris2 or tuple(min(1, v * 3.2 + .05) for v in iris); lit = g.m('ADD', g.m('MULTIPLY', z, -1.1), g.m('MULTIPLY_ADD', fib, .9, -.12), clamp=True)
    c = g.mix(lit, iris, i2); c = g.mix(g.m('MULTIPLY', g('ShaderNodeMapRange', r, .72, 1., 0., 1., interpolation_type='SMOOTHSTEP'), .85), c, tuple(v * .12 for v in iris))
    c = g.mix(g('ShaderNodeMapRange', r, pupil - .04, pupil + .04, 1., 0., interpolation_type='SMOOTHSTEP'), c, (.004, .004, .006))
    w = g.mix(g('ShaderNodeMapRange', t, .22, .5, 0., .6), white, tuple(a * b for a, b in zip(white, (.95, .62, .55)))); c = g.mix(g('ShaderNodeMapRange', r, .97, 1.05, 0., 1., interpolation_type='SMOOTHSTEP'), c, w)
    # catch-light: where the mirror direction, in camera space, points to the upper left
    R = g('ShaderNodeTexCoord', out=6); C = g('ShaderNodeVectorTransform', R, vector_type='VECTOR', convert_from='WORLD', convert_to='CAMERA'); d = g('ShaderNodeVectorMath', C, (-.42, .62, -.66), operation='DOT_PRODUCT', out=1)
    d2 = g('ShaderNodeVectorMath', C, (.50, -.45, -.74), operation='DOT_PRODUCT', out=1)
    hl = g.m('ADD', g('ShaderNodeMapRange', d, .962, .972, 0., 1.), g('ShaderNodeMapRange', d2, .985, .993, 0., .25))
    g.set(p, Base_Color=c, Roughness=.28, Coat_Weight=1., Coat_Roughness=.03, Subsurface_Weight=.1, Subsurface_Scale=.003, Emission_Color=(1., .97, .92), Emission_Strength=g.m('MULTIPLY', hl, 1.6)); return m


def cloth(name, color, kind='felt', color2=None, scale=1., rough=.85, sheen=.35, stripes=None, bump=1.):
    """fabric: felt, wool (rough felt), velvet, corduroy, cotton, or a knit ('knit' = stocking stitch, 'rib'). scale 1 = real size, larger = coarser.
    color2 / stripes (width in metres along the garment's length) for two-coloured fabrics; needs the UVs in metres that garment(), trim() and skirt() make"""
    m, nt, p = _mat(name); g = G(nt); r = g.attr('rest'); uv = g('ShaderNodeUVMap', uv_map='UVMap'); col = color; c2 = color2 or tuple(v * .72 for v in color)
    if stripes:
        v = g('ShaderNodeSeparateXYZ', uv, out=1); col = g.mix(g.m('GREATER_THAN', g.m('FRACT', g.m('DIVIDE', v, 2 * stripes)), .5), color, c2)
    if kind in ('knit', 'rib'):
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = knit_image(kind); s = 1 / (.044 * scale); nt.links.new(g('ShaderNodeVectorMath', uv, (s, s, s), operation='MULTIPLY'), t.inputs[0]); h = t.outputs[0]
        dark = lambda c: g.mix(g('ShaderNodeMapRange', h, .05, .75, 0., 1.), g.mix(1., c, (.30, .28, .30), 'MULTIPLY'), c); col = g.mix(g.m('MULTIPLY', g.noise(r, 9.), .25), dark(col), dark(tuple(v * .8 for v in color)) if not stripes else dark(col))
        nrm = g.bump(h, .0035 * scale * bump, 1.); g.set(p, Base_Color=col, Roughness=.9, Sheen_Weight=sheen, Sheen_Roughness=.4, Normal=nrm, Specular_IOR_Level=.2); return m
    if kind == 'velvet':
        f = g('ShaderNodeLayerWeight', .5, out=1); n = g.noise(r, 14., 3.); col = g.mix(g.m('MULTIPLY_ADD', n, .7, -.1, True), col, tuple(v * .45 for v in color)); lite = tuple(min(1, v * 1.5 + .06) for v in color); col = g.mix(g.m('MULTIPLY', g.m('POWER', f, 2.), .85), col, lite)
        g.set(p, Base_Color=col, Roughness=.75, Sheen_Weight=.8, Sheen_Tint=lite, Sheen_Roughness=.35, Specular_IOR_Level=.15, Normal=g.bump(g.noise(r, 700., 2.), .0006, .5)); return m
    if kind == 'corduroy':
        u = g('ShaderNodeSeparateXYZ', uv, out=0); h = g.m('POWER', g.m('ABSOLUTE', g.m('SINE', g.m('MULTIPLY', u, math.pi / (.0065 * scale)))), .6); col = g.mix(h, tuple(v * .35 for v in color), col); nrm = g.bump(h, .002 * scale, 1.)
    elif kind == 'cotton':
        s = g('ShaderNodeSeparateXYZ', uv).node.outputs; k = math.pi / (.0011 * scale); h = g.m('MULTIPLY', g.m('SINE', g.m('MULTIPLY', s[0], k)), g.m('SINE', g.m('MULTIPLY', s[1], k))); nrm = g.bump(h, .0003, .6)
    else:
        n1, n2 = g.noise(r, 160. / scale, 4., .7), g.noise(r, 900. / scale, 2., .7); h = g.m('ADD', n1, g.m('MULTIPLY', n2, .6)); amt = .0016 if kind == 'wool' else .0009
        col = g.mix(g('ShaderNodeMapRange', n1, .3, .7, 0., 1.), g.mix(1., col, (.62, .60, .62), 'MULTIPLY'), col); nrm = g.bump(h, amt * bump * scale, .8)
    g.set(p, Base_Color=col, Roughness=rough, Sheen_Weight=sheen, Sheen_Roughness=.5, Specular_IOR_Level=.25, Normal=nrm); return m


def knit_image(kind='knit', px=512, n=8):
    """a tileable height map of 8 x 8 stitches (44 mm): V-shaped loops of two-ply yarn; 'rib' alternates two columns out, two in"""
    path = os.path.join(CACHE, f'{kind}.png')
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True); from PIL import Image
        v, u = np.meshgrid(np.arange(px) / px * n, np.arange(px) / px * n, indexing='ij'); v = v[::-1] * 1.25 if False else v[::-1]; col = np.floor(u).astype(int); x = u - col - .5; rng = np.random.RandomState(3); jx = rng.randn(n, n) * .05
        H = np.zeros_like(u)
        for k in (-1, 0, 1):                      # each stitch is two legs leaning outwards as they rise
            for side in (-1, 1):
                row = np.floor(v) + k; j = jx[row.astype(int) % n, col % n]; y = v - row - .5
                cx, slope = side * .235 + j * .3, side * .34; d = (x - cx) - slope * (y * .62); l = y / .98; w = .235 * np.sqrt(np.clip(1 - l * l, 0, 1)) + 1e-6; q = np.abs(d) / w
                h = np.sqrt(np.clip(1 - q * q, 0, 1)) * (.62 + .30 * (l * .5 + .5)); ply = .06 * np.sin(2 * np.pi * (y * 3.1 + side * d * 5)) + .03 * np.sin(2 * np.pi * (y * 11 + d * 17)); H = np.maximum(H, np.where(q < 1, h + ply * (q < 1), 0))
        if kind == 'rib': H = H * np.where((col // 2) % 2 == 0, 1., .55)
        Image.fromarray((np.clip(H, 0, 1) * 255).astype(np.uint8)).save(path)
    for i in bpy.data.images:
        if i.name.startswith(f'{kind}.png'): return i
    i = bpy.data.images.load(path); i.colorspace_settings.name = 'Non-Color'; i.pack(); return i


def leather(name, color=(.035, .022, .016), rough=.38, coat=.3):
    m, nt, p = _mat(name); g = G(nt); r = g.attr('rest'); v = g('ShaderNodeTexVoronoi', inp={'Vector': r, 'Scale': 260.}, feature='DISTANCE_TO_EDGE'); n = g.noise(r, 12., 3.)
    g.set(p, Base_Color=g.mix(g.m('MULTIPLY_ADD', n, .8, -.15, True), color, tuple(min(1, x * 2.0 + .01) for x in color)), Roughness=g.m('MULTIPLY_ADD', n, .3, rough - .15), Coat_Weight=coat, Coat_Roughness=.3, Normal=g.bump(g('ShaderNodeMapRange', v, 0., .12, 0., 1.), .0005, .25)); return m


def fur_mat(name, root, tip, rough=.65, vary=.25, spots=None):
    """for fur() and groom(): root to tip colour, strands vary; attributes 'tip' (0..1) and 'rnd'. spots: (colour, scale, amount)"""
    m, nt, p = _mat(name); g = G(nt); t, rn = g.attr('tip', 'Fac'), g.attr('rnd', 'Fac'); r = g.attr('rest'); c = g.mix(g.m('POWER', t, .8), root, tip)
    if spots: c = g.mix(g('ShaderNodeMapRange', g.noise(r, spots[1], 1.), .60 - .2 * spots[2], .66 - .2 * spots[2], 0., 1.), c, spots[0])
    c = g.mix(1., c, g.mix(rn, (1 - vary,) * 3, (1. + vary * .6,) * 3), 'MULTIPLY'); g.set(p, Base_Color=c, Roughness=rough, Specular_IOR_Level=.3, Sheen_Weight=.25, Sheen_Roughness=.4, Subsurface_Weight=.0); return m


# ---------------------------------------------------------------- clothes

CHAINS = {'arm': ('upperarm01', 'lowerarm01', 'wrist', 'finger3-1'), 'leg': ('upperleg01', 'lowerleg01', 'foot')}
MARKS = {'shoulder': ('arm', 0), 'elbow': ('arm', 1), 'wrist': ('arm', 2), 'knuckle': ('arm', 3), 'thigh': ('leg', 0), 'knee': ('leg', 1), 'ankle': ('leg', 2)}


def _along(c, kind, x):
    """distance along an arm or leg for all base points, and which points belong to it"""
    J = np.array([c.j(f'{n}.{x}') for n in CHAINS[kind]] + ([c.j('finger3-3.' + x, True)] if kind == 'arm' else [c.j('foot.' + x) - [0, 0, .2]]))
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]; best = np.full(len(c.P), 1e9); s = np.zeros(len(c.P))
    for i in range(len(J) - 1):
        d = J[i + 1] - J[i]; l = np.linalg.norm(d); d /= l; t = (c.P - J[i]) @ d; lo = -9 if i == 0 else 0; hi = 9 if i == len(J) - 2 else l; tc = np.clip(t, lo, hi); q = np.linalg.norm(c.P - J[i] - tc[:, None] * d, axis=1); m = q < best - 1e-9; best[m] = q[m]; s[m] = L[i] + tc[m]
    return s, c.bone_w({'arm': 'upperarm01.', 'leg': 'upperleg01.'}[kind] + x) > (.5 if kind == 'arm' else .35), L


def field(c, limits):
    """a signed field on all base points: positive (metres) where a garment with these limits lies. Limits, each (mark, distance):
       'wrist' 'elbow' 'shoulder' 'knuckle' 'knee' 'ankle' 'thigh'   sleeve or leg ends this far beyond the mark (negative: before it)
       '>wrist' '>ankle' '>knee' ...                                 starts there instead (gloves, boots, socks); everything else is dropped
       'hem' z above the hip joint: ends there (tops); 'waist' ends upward there (trousers); 'neck' distance up the neck; 'vneck' (depth, width)
       'tips' share of the last finger joints (hoof caps, fingerless gloves use '<tips')"""
    limits = [(l[0], *l[1]) if len(l) == 2 and isinstance(l[1], (tuple, list)) else l for l in limits]
    if any(l[0] == 'vneck' for l in limits) and not any(l[0] == 'neck' for l in limits): limits = limits + [('neck', -.005)]          # the V is cut into a garment that ends at the neck
    P, W = c.P, c.W; big = np.full(len(P), .5); fs, names = [], []; arm = {x: c.bone_w('upperarm01.' + x) for x in 'LR'}; ar = arm['L'] + arm['R'] > .5; hz = c.j('upperleg01.L')[2]
    for l in limits:
        k, d = l[0], l[1]
        if k.lstrip('>') in MARKS:
            kind, i = MARKS[k.lstrip('>')]
            if k[0] == '>': own = np.zeros(len(P), bool)
            for x in 'LR':
                s, mem, L = _along(c, kind, x)
                if k[0] == '>': fs.append(np.where(mem, s - L[i] - d, big)); own |= mem
                elif k == 'shoulder': fs.append(np.where(arm[x] > .02, (.5 - arm[x]) * .12 + d, big))
                else: fs.append(np.where(mem, L[i] + d - s, big))
                names.append(k.lstrip('>') + '.' + x)
            if k[0] == '>': fs.append(np.where(own, big, -.5)); names.append('-')
        elif k == 'hem': fs.append(np.where(ar, big, P[:, 2] - hz - d)); names.append('hem')
        elif k == 'waist': fs.append(np.where(ar, -.5, hz + d - P[:, 2])); names.append('waist')
        elif k == 'neck':
            a, b_ = c.j('neck01'), c.j('neck03', True); n = (b_ - a) / np.linalg.norm(b_ - a); n = n + np.array([0, -.35, 0]); n /= np.linalg.norm(n); fs.append(np.where(ar, big, (a - P) @ n + d + .01 * c.scale)); names.append('neck')
        elif k == 'vneck':
            a = c.j('neck01'); dz = a[2] + .02 - P[:, 2]; f = np.abs(P[:, 0]) - l[2] * (1 - dz / d); fs.append(np.where((P[:, 1] < a[1]) & ~ar, f * .7, big)); names.append('neck')
        elif k in ('tips', '<tips'):
            f = np.full(len(P), -.5 if k == 'tips' else .5)
            for x in 'LR':
                for q in range(1, 6): a, t = c.j(f'finger{q}-3.{x}'), c.j(f'finger{q}-3.{x}', True); L = np.linalg.norm(t - a); m = c.bone_w(f'finger{q}-2.{x}') > .5; v = ((P - a) @ (t - a)) / L - (1 - d) * L; f[m] = v[m] if k == 'tips' else -v[m]
            fs.append(f); names.append('tips')
        else: raise KeyError(k)
    F = np.stack(fs); return F.min(0), np.array(names)[F.argmin(0)]


def garment(c, name, limits, offset=.010, mat=None, source='body', loosen=6, folds=0., fold_size=.05, subdiv=0, hem=.004, push=None, extra_field=None, over=None):
    """cloth over the body: the faces inside the limits (see field()), moved out by `offset` metres, relaxed `loosen` times (bridging folds of
    the body) but never closer than 60 % of the offset, with soft folds and a rolled hem of thickness `hem`. Returns a Shell with
    .obj, .field (for hide_covered) and .loops {'wrist.L': loop, 'hem': ...} for trim(). push(P, N) -> extra offset per point; over = a garment (or list) to stay outside of"""
    f, nm = field(c, limits)
    if extra_field is not None: f = np.minimum(f, extra_field(c.P))
    s = base_shell(c, *{'body': ['body'], 'tights': ['helper-tights']}.get(source, [source]))
    if source == 'body':                           # not the inside of the mouth or the eye sockets
        pass
    s.lab = None; full_f = f; Bf = np.asarray(s.B @ f).ravel(); s.clip(Bf)
    if subdiv:
        for _ in range(subdiv): s.subdivide()
    drape(s, offset if push is None else offset + push(s.P, s.normals()), loosen, folds, fold_size)
    for o in ([over] if isinstance(over, Shell) else over or []): s.P = fit(c, s.P, max(.004, offset * .4), over=o); s.smooth(2, .4, pin_edges=True)
    _finish(c, s, name, mat, hem, full_f, nm); return s


def drape(s, offset, loosen=6, folds=0., fold_size=.05):
    """move a shell out along its normals, relax it, keep it outside; optional soft folds"""
    P0, N0 = s.P.copy(), s.normals(); off = np.broadcast_to(offset, (len(P0),)).copy(); s.P = P0 + N0 * off[:, None]
    for _ in range(3):
        s.smooth(loosen, .5); d = ((s.P - P0) * N0).sum(1); s.P += N0 * np.maximum(0, .6 * off - d)[:, None]
    s.smooth(1, .4)
    if folds:
        q = P0 / fold_size; n = np.zeros(len(P0)); rng = np.random.RandomState(5)
        for k in range(7): a = rng.randn(3) * [1.1, 1.1, .55]; n += np.sin(q @ a + rng.rand() * 6.3 + 1.3 * np.sin(q @ (rng.randn(3) * .5)))
        n = n / 7 ** .5; edge = 1.; s.P += N0 * (folds * (np.maximum(n, -.3) ** 1))[:, None]
    return s


def _loops(c, s, nm_of=None):
    """name the rims after the limit that cut them"""
    out = {}
    for l in s.boundary():
        p = s.P[l]; n = None
        if nm_of is not None:
            i = s.B[l]; v = [nm_of[j] for j in i.indices]; w = i.data; tot = {}
            for a, b_ in zip(v, w): tot[a] = tot.get(a, 0) + b_
            n = max(tot, key=tot.get)
        n = n or 'rim'; k = n; j = 2
        while k in out: k = f'{n}#{j}'; j += 1
        out[k] = Loop(p, s.normals()[l], s.B[l])
    return out


class Loop:
    """a closed line on the body: points, outward normals, B rows; `resample` spaces it evenly"""
    def __init__(s, P, N, B, W=None, sit=None): s.P, s.N, s.B, s.W, s.sit = P, N, sp.csr_matrix(B), W, sit
    @property
    def length(s): return float(np.linalg.norm(s.P - np.roll(s.P, -1, 0), axis=1).sum())
    def resample(s, n, smooth=3):
        d = np.linalg.norm(np.roll(s.P, -1, 0) - s.P, axis=1); t = np.r_[0, np.cumsum(d)]; q = np.arange(n) / n * t[-1]; i = np.clip(np.searchsorted(t, q, side='right') - 1, 0, len(d) - 1); f = (q - t[i]) / np.maximum(d[i], 1e-12); j = (i + 1) % len(d); k = np.arange(n)
        M = sp.csr_matrix((np.r_[1 - f, f], (np.r_[k, k], np.r_[i, j])), (n, len(d))); C = sp.csr_matrix((np.r_[np.full(n, .5), np.full(n, .25), np.full(n, .25)], (np.r_[k, k, k], np.r_[k, (k + 1) % n, (k - 1) % n])), (n, n))
        for _ in range(smooth): M = C @ M
        N = M @ s.N; return Loop(M @ s.P, N / np.linalg.norm(N, axis=1)[:, None], M @ s.B, None if s.W is None else M @ s.W, None if s.sit is None else M @ s.sit)
    def shift(s, normal=0., along=0.):
        """moved outward / along the surface across the line (positive = towards the side the garment covers)"""
        t = np.roll(s.P, -1, 0) - np.roll(s.P, 1, 0); t /= np.linalg.norm(t, axis=1)[:, None]; b = np.cross(s.N, t); return Loop(s.P + normal * s.N + along * b, s.N, s.B, s.W, s.sit)


def _finish(c, s, name, mat, hem, f, nm):
    s.field, s.loops = f, _loops(c, s, nm); s.name = name
    if hem:                                       # the cloth's edge: turned in, with visible thickness
        N = s.normals(); n0 = len(s.P); P, B, F = [s.P], [s.B], list(s.F); k = n0
        for l in s.boundary():
            l = np.array(l); p, n = s.P[l], N[l]; t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.maximum(1e-9, np.linalg.norm(t, axis=1))[:, None]; o = -np.cross(n, t); prev = l
            for a, b_ in ((-.15, .55), (-.75, .75), (-1.25, .1), (-1.3, -2.2)): P.append(p + hem * (a * n + b_ * o)); B.append(s.B[l]); cur = np.arange(k, k + len(l)); k += len(l); F += [[int(prev[(i + 1) % len(l)]), int(prev[i]), int(cur[i]), int(cur[(i + 1) % len(l)])] for i in range(len(l))]; prev = cur
        s.P, s.B, s.F = np.concatenate(P), sp.vstack(B).tocsr(), F; s.mark = np.zeros(len(s.P))
    s.uv = cyl_uv(c, s); s.obj = make_object(c, name, s.P, s.F, s.B, mat=mat, uv=s.uv); return s


def cyl_uv(c, s):
    """UVs in metres: v along the limb or the body, u around it (a whole number of 44 mm tiles, so knit closes without a seam)"""
    W = np.asarray(s.B @ np.stack([c.bone_w('upperarm01.L'), c.bone_w('upperarm01.R'), c.bone_w('upperleg01.L'), c.bone_w('upperleg01.R')], 1)); lab = np.where(W.max(1) > .5, W.argmax(1), 4); U = []
    for k in range(5):
        if k < 4:
            kind, x = ('arm', 'arm', 'leg', 'leg')[k], 'LRLR'[k]; J = np.array([c.j(f'{n}.{x}') for n in CHAINS[kind]]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]; best = np.full(len(s.P), 1e9); v = np.zeros(len(s.P)); a = np.zeros(len(s.P)); R = np.zeros(len(s.P))
            ref = np.array([0, 1., 0]) if kind == 'leg' else np.array([0, 1., 0.])
            for i in range(len(J) - 1):
                d = J[i + 1] - J[i]; l = np.linalg.norm(d); d /= l; e1 = ref - d * (ref @ d); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1); t = (s.P - J[i]) @ d; tc = np.clip(t, -9 if i == 0 else 0, 9 if i == len(J) - 2 else l); q = s.P - J[i] - tc[:, None] * d; r = np.linalg.norm(q, axis=1); m = r < best; best[m] = r[m]; v[m] = L[i] + tc[m]; a[m] = np.arctan2(q[m] @ e2, q[m] @ e1)
            rr = np.median(best[lab == k]) if (lab == k).any() else .05
        else: ctr = np.array([0, c.j('spine03')[1]]); a = np.arctan2(s.P[:, 0], -(s.P[:, 1] - ctr[1])); v = s.P[:, 2]; m = lab == 4; rr = np.median(np.hypot(s.P[m, 0], s.P[m, 1] - ctr[1])) if m.any() else .15
        nt = max(1, round(2 * math.pi * rr / .044)); U.append((a / (2 * math.pi) * nt * .044, v, nt * .044))
    out = []
    for f in s.F:
        k = np.bincount(lab[f], minlength=5).argmax(); u, v, per = U[k]; uu = u[f].copy()
        if uu.max() - uu.min() > per / 2: uu[uu < 0] += per
        out.append(np.stack([uu, v[f]], 1))
    return np.concatenate(out)


PROFILES = {   # (outward, along) in units of (thickness, half width)
    'tube': [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)],
    'band': [(1, -.86), (1.06, -.5), (1.08, 0), (1.06, .5), (1, .86), (.72, 1), (0, 1), (-.3, .9), (-.3, -.9), (0, -1), (.72, -1)],
    'roll': [(.25 + .95 * math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]}


def trim(c, name, loop, width=.02, thick=.012, mat=None, profile='tube', lift=0., along=0., step=.008, wobble=0., bone=None):
    """a band, fur roll, ribbed cuff, collar or belt around a Loop (garment.loops[...] or ring(...)). width = half the width along the limb"""
    n = max(16, int(loop.length / step)); l = loop.resample(n); l = l.shift(lift, along); t = np.roll(l.P, -1, 0) - np.roll(l.P, 1, 0); t /= np.linalg.norm(t, axis=1)[:, None]; N = l.N - t * (l.N * t).sum(1)[:, None]; N /= np.linalg.norm(N, axis=1)[:, None]; b = np.cross(N, t)
    pr = PROFILES[profile] if isinstance(profile, str) else profile; k = len(pr); w = 1 + wobble * np.sin(np.arange(n) * 1.7) * np.sin(np.arange(n) * .61)
    P = np.concatenate([l.P + (thick * a * w)[:, None] * N + (width * e * w)[:, None] * b for a, e in pr]); F = [[j * n + i, j * n + (i + 1) % n, ((j + 1) % k) * n + (i + 1) % n, ((j + 1) % k) * n + i] for j in range(k) for i in range(n)]
    s = Shell(P, F, sp.vstack([l.B] * k)); vol = np.einsum('ij,ij->', s.normals(), s.P - np.tile(l.P, (k, 1)))
    if vol < 0: s.F = [f[::-1] for f in s.F]
    prv = np.array(pr) * [thick, width]; ar = np.r_[0, np.cumsum(np.linalg.norm(np.roll(prv, -1, 0) - prv, axis=1))]; per = max(1, round(l.length / .044)) * .044; uv = []
    for j in range(k):
        for i in range(n): q = [(i / n * per, ar[j]), ((i + 1) / n * per, ar[j]), ((i + 1) / n * per, ar[j + 1]), (i / n * per, ar[j + 1])]; uv += q[::-1] if vol < 0 else q
    s.uv = np.array(uv); s.name = name; s.W = None if l.W is None else np.concatenate([l.W] * k); s.obj = make_object(c, name, s.P, s.F, None if s.W is not None else s.B, W=s.W, mat=mat, uv=s.uv); s.loop = l
    if l.sit is not None: s.sit = s.P + np.concatenate([l.sit] * k); _sit_key(s.obj, s.P, s.sit)
    return s


def ring(c, shell, z=None, mark=None, d=0., plane=None):
    """the outline of a garment (or base_shell(c, 'body')) at height z, or `d` metres past a mark such as 'wrist.L', or on a plane (point, normal): a Loop for trim()"""
    s = shell.copy()
    if mark: k, x = mark.split('.'); kind, i = MARKS[k]; sa, mem, L = _along(c, kind, x); f = np.asarray(s.B @ np.where(mem, sa - L[i] - d, -.5)).ravel()
    elif plane: f = (s.P - np.array(plane[0])) @ np.array(plane[1])
    else: f = s.P[:, 2] - z; ar = np.asarray(s.B @ (c.bone_w('upperarm01.L') + c.bone_w('upperarm01.R'))).ravel() > .5; f = np.where(ar, -.5, f)
    g = f.copy(); s.mark = g; s.clip(f); ls = [l for l in s.boundary() if np.abs(s.mark[l]).max() < 1e-5]; N = s.normals()
    if not ls: raise ValueError('nothing to cut there')
    l = max(ls, key=lambda q: np.linalg.norm(s.P[q] - np.roll(s.P[q], -1, 0), axis=1).sum()); o = Loop(s.P[l], N[l], s.B[l])
    if getattr(shell, 'sit', None) is not None: dd, i = cKDTree(shell.P).query(o.P, k=3); w = 1 / (dd + 1e-5); w /= w.sum(1, keepdims=True); o.W = (shell.W[i] * w[..., None]).sum(1); o.sit = ((shell.sit - shell.P)[i] * w[..., None]).sum(1)       # belts on skirts sit down too
    return o


def skirt(c, name, top, bottom, flare=.25, offset=.014, waves=0., n_waves=9, mat=None, over=None, legs=.8, hem=.004, open_front=0., na=96, nz=26):
    """cloth hanging from height `top` to `bottom` (metres): it follows the widest part above it (belly, hips), then falls with a flare. The lower
    part follows the thighs by the share `legs`, for sitting. open_front: gap angle in degrees (coats). over: a garment to stay outside of"""
    b = base(); body = np.arange(len(c.P)) < b.nbody; ar = c.bone_w('upperarm01.L') + c.bone_w('upperarm01.R') + c.bone_w('neck01') > .3; Q = c.P[body & ~ar]
    if over is not None: Q = np.concatenate([Q, over.P])
    cy = c.j('spine05')[1] * .5 + c.j('upperleg01.L')[1] * .5; z = top + (bottom - top) * np.linspace(0, 1, nz); a = np.linspace(-math.pi, math.pi, na, endpoint=False); ca = np.stack([np.sin(a), -np.cos(a)], 1)
    R = np.zeros((nz, na)); dz = abs(z[1] - z[0])
    for i in range(nz):                            # the convex outline of the slice, seen from the axis
        q = Q[np.abs(Q[:, 2] - z[i]) < max(dz, .02)][:, :2] - [0, cy]
        if len(q):
            h = (q @ ca.T).max(0); K = np.cos(a[:, None] - a[None]); R[i] = np.where(K > .2, h[None] / np.maximum(K, .2), 9).min(1)
    r = R[0] + min(offset, .006); out = [r]; slope = np.zeros(na)
    for i in range(1, nz): slope = np.minimum(flare, slope + flare * .25); r = np.maximum(R[i] + offset, r + dz * slope * (R[i] < r)); out.append(r)
    R = np.array(out); C = _smoother(_grid_adj(nz, na)); v = R.ravel()
    for _ in range(12): v = np.maximum(.5 * v + .5 * (C @ v), R.ravel() - .012); v[:2 * na] = R[:2].ravel()
    R = v.reshape(nz, na); tt = np.linspace(0, 1, nz)[:, None]
    if waves: R = R + waves * tt ** 1.3 * (np.cos(n_waves * a + .9 * np.sin(2 * a + 1.) + .6 * tt * np.sin(3 * a)) ** 1)
    X = np.stack([R * np.sin(a), cy - R * np.cos(a), np.repeat(z[:, None], na, 1)], -1).reshape(-1, 3)
    F = [[(i + 1) * na + j, (i + 1) * na + (j + 1) % na, i * na + (j + 1) % na, i * na + j] for i in range(nz - 1) for j in range(na)]
    # weights: from the skin at the top; lower down the hips and the thigh on that side
    tr = cKDTree(c.P[:b.nbody][~ar[:b.nbody]]); ids = np.nonzero(~ar[:b.nbody])[0]; d, i = tr.query(X, k=8); w = 1 / (d + .01); w /= w.sum(1, keepdims=True); k = np.repeat(np.arange(len(X)), 8); B0 = sp.csr_matrix((w.ravel(), (k, ids[i].ravel())), (len(X), len(c.P)))
    W = np.asarray(B0 @ c.W); t = smoothstep(c.j('upperleg01.L')[2] + .08 * c.scale, c.j('upperleg01.L')[2] - .16 * c.scale, X[:, 2]); T = np.zeros_like(W); s_ = smoothstep(-.09 * c.scale, .09 * c.scale, X[:, 0]); T[:, b.idx['root']] = 1 - legs; T[:, b.idx['upperleg01.L']] = legs * s_; T[:, b.idx['upperleg01.R']] = legs * (1 - s_)
    W = W * (1 - t)[:, None] + T * t[:, None]; s = Shell(X, F, B0); s.W = W; per = max(1, round(R.mean() * 2 * math.pi / .044)) * .044
    if open_front: s.F = [f for f in s.F if abs(a[f[0] % na] + math.pi / na) > math.radians(open_front) / 2]
    u = a / (2 * math.pi) * per; s.uv = np.array([(u[q % na] + (per if (q % na == 0 and max(p % na for p in f) == na - 1) else 0), X[q, 2]) for f in s.F for q in f]); n0 = len(X)
    N = s.normals(); s.loops = {}
    if hem:
        P, WW, BB = [s.P], [W], [B0]; k = n0; uv = [s.uv]
        for l in s.boundary():
            l = np.array(l); p, n = s.P[l], N[l]; tg = np.roll(p, -1, 0) - np.roll(p, 1, 0); tg /= np.maximum(1e-9, np.linalg.norm(tg, axis=1))[:, None]; o = -np.cross(n, tg); prev = l; s.loops['top' if p[:, 2].min() > top - 1e-6 else 'hem'] = Loop(p, n, B0[l]); s.loops['top' if p[:, 2].min() > top - 1e-6 else 'hem'].W = W[l]
            for x, y in ((-.5, .6), (-1.2, .1), (-1.3, -4.)): P.append(p + hem * (x * n + y * o)); WW.append(W[l]); BB.append(B0[l]); cur = np.arange(k, k + len(l)); k += len(l); F2 = [[int(prev[(i + 1) % len(l)]), int(prev[i]), int(cur[i]), int(cur[(i + 1) % len(l)])] for i in range(len(l))]; s.F += F2; uv.append(np.zeros((4 * len(F2), 2))); prev = cur
        s.P, s.W, s.B, s.uv = np.concatenate(P), np.concatenate(WW), sp.vstack(BB).tocsr(), np.concatenate(uv)
    s.name = name; s.field = None; s.obj = make_object(c, name, s.P, s.F, W=s.W, mat=mat, uv=s.uv); s.sit = sit_drape(c, s, X, nz, na, offset, n0); _sit_key(s.obj, s.P, s.sit)
    for l in s.loops.values(): l.sit = l.P + 0; j = cKDTree(s.P[:n0]).query(l.P)[1]; l.sit = s.sit[j] - s.P[j]
    return s


def _sit_key(o, P, S):
    if not o.data.shape_keys: o.shape_key_add(name='Basis', from_mix=False)
    q = o.shape_key_add(name='sit', from_mix=False); q.data.foreach_set('co', S.astype(np.float32).ravel()); q.slider_min, q.slider_max, q.value = 0., 1., 0.


def sit_drape(c, s, X, nz, na, offset, n0):
    """the skirt of a seated person (thighs level, char.sit(1)): every column of cloth falls until it meets lap or seat, slides over it and hangs
    on from the edge. Given as rest-pose points, so that skinning with the thighs lifted by 88 degrees puts them there"""
    b = base(); hip = {x: c.j('upperleg01.' + x) for x in 'LR'}; T = c.meta['leg'][0]; th = c.P[:b.nbody][(c.W[:b.nbody, b.idx['upperleg01.L']] + c.W[:b.nbody, b.idx['upperleg02.L']]) > .8]; a0 = hip['L']; dn = c.j('lowerleg01.L') - a0; dn /= np.linalg.norm(dn); q = th - a0; r0 = np.percentile(np.linalg.norm(q - np.outer(q @ dn, dn), axis=1), 80); r1 = r0 * .86; seat = a0[2] - r0
    def lap(P):                                    # height of the support under each point, and whether there is any
        h = np.full(len(P), -9.)
        for x in 'LR': y = np.clip((hip[x][1] - P[:, 1]) / T, -.2, 1.08); r = r0 + (r1 - r0) * np.clip(y, 0, 1); cx = hip[x][0]; dx = np.abs(P[:, 0] - cx) / (r + offset); on = (dx < 1) & (hip[x][1] - P[:, 1] < T * 1.10) & (P[:, 1] - hip[x][1] < r0 * .6); h = np.where(on, np.maximum(h, hip[x][2] + (r + offset * 1.6) * np.sqrt(np.clip(1 - dx ** 2, 0, 1))), h)
        gap = (np.abs(P[:, 0]) < abs(hip['L'][0])) & (hip['L'][1] - P[:, 1] < T * 1.05) & (P[:, 1] - hip['L'][1] < r0 * .6); h = np.where(gap, np.maximum(h, hip['L'][2] + r0 * .75), h); return np.where((np.hypot(P[:, 0] / 1.4, P[:, 1] - hip['L'][1]) < r0 * 1.7) & (h < -1), seat + .004, h)
    G_ = X.reshape(nz, na, 3); out = [G_[0].copy()]; P = G_[0].copy(); ctr = np.array([0, c.j('spine05')[1], 0]); d = P - ctr; d[:, 2] = 0; d /= np.linalg.norm(d, axis=1)[:, None]; f = smoothstep(.15, -.75, d[:, 1]); d = d * (1 - f)[:, None] + np.array([0, -1., 0]) * f[:, None]; d /= np.linalg.norm(d, axis=1)[:, None]
    for i in range(1, nz):
        L = np.linalg.norm(G_[i] - G_[i - 1], axis=1); sub = 6
        for _ in range(sub):
            st = L / sub; Q = P + np.array([0, 0, -1.]) * st[:, None] + (G_[i] - G_[i - 1]) * [1, 1, 0] / sub * (P[:, 2] > seat + r0 * 1.2)[:, None]; h = lap(Q); hit = Q[:, 2] < h; S = P + d * st[:, None]; hs = lap(S); S[:, 2] = np.where(hs > -1, np.minimum(np.maximum(hs, P[:, 2] - st), P[:, 2] + st), S[:, 2]); P = np.where(hit[:, None], S, Q)
        out.append(P.copy())
    Y = np.array(out).reshape(-1, 3); C = _smoother(_grid_adj(nz, na)); top_ = np.arange(len(Y)) < na
    for _ in range(14): Y = np.where(top_[:, None], Y, .45 * Y + .55 * (C @ Y)); h = lap(Y); k = (h > -1) & (Y[:, 2] < h) & (Y[:, 2] > h - r0 * .8); Y[k, 2] = h[k]
    Y = np.concatenate([Y, Y[cKDTree(X).query(s.P[n0:])[1]] + (s.P[n0:] - X[cKDTree(X).query(s.P[n0:])[1]])])
    M = np.tile(np.eye(4), (len(b.order), 1, 1))          # skinning matrices of the seated pose; the drape is stored before them
    for x in 'LR':
        R = np.eye(4); B0 = np.array(c.arm.data.bones['upperleg01.' + x].matrix_local); t = math.radians(88); R[1:3, 1:3] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]; A = B0 @ R @ np.linalg.inv(B0)
        for i in _desc(b, 'upperleg01.' + x): M[i] = A
    W = s.W.copy()
    if (W > 0).sum(1).max() > 6: tq = np.partition(W, -6, 1)[:, -6][:, None]; W = np.where(W >= tq, W, 0)
    W = np.round(W / W.sum(1, keepdims=True) * 250); W /= W.sum(1, keepdims=True); K = np.einsum('nb,bij->nij', W, M); return np.linalg.solve(K[:, :3, :3], (Y - K[:, :3, 3])[..., None])[..., 0]


def _grid_adj(nz, na):
    i = np.arange(nz * na).reshape(nz, na); e = np.concatenate([np.stack([i.ravel(), np.roll(i, -1, 1).ravel()], 1), np.stack([i[:-1].ravel(), i[1:].ravel()], 1)]); return _adj(e, nz * na)


# ---------------------------------------------------------------- fitting other meshes

def fit(c, P, offset=.004, over=None, reach=.08):
    """shrinkwrap from inside: points that lie under the skin (or under a garment given by over=shell) come out to `offset` above it"""
    X, F = (c.P[:base().nbody], None) if over is None else (over.P, over.F); N = c.N[:len(X)] if over is None else over.normals(); t = cKDTree(X); P = np.array(P, float)
    for _ in range(3): d, i = t.query(P, k=4); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); q = (X[i] * w[..., None]).sum(1); n = (N[i] * w[..., None]).sum(1); n /= np.maximum(1e-9, np.linalg.norm(n, axis=1))[:, None]; h = ((P - q) * n).sum(1); m = (h < offset) & (d[:, 0] < reach); P[m] += n[m] * (offset - h[m])[:, None]
    return P


def nearest_B(c, P, k=4, only=None):
    """B rows for arbitrary points: a blend of the nearest skin points (only = a boolean mask on the base points)"""
    b = base(); ids = np.nonzero(np.ones(b.nbody, bool) if only is None else only[:b.nbody])[0]; d, i = cKDTree(c.P[ids]).query(P, k=k); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True)
    return sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(P)), k), ids[i].ravel())), (len(P), len(c.P)))


def bind(c, obj, bone=None, only=None, keys=True):
    """make an existing mesh object (built around the rest pose, in world space) follow the character: rigidly with one bone (hat, badge, antlers),
    or like the nearest skin (belts, scarves). It joins c.extras"""
    b = base(); M = np.array(obj.matrix_world); me = obj.data; P = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; me.vertices.foreach_set('co', P.astype(np.float32).ravel()); obj.matrix_world = Matrix()
    if 'rest' not in me.attributes: a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', P.astype(np.float32).ravel())
    if bone: W = np.zeros((len(P), len(b.order)), np.float32); W[:, b.idx[bone]] = 1; set_weights(obj, W, b.order)
    else:
        B = nearest_B(c, P, only=only); set_weights(obj, np.asarray(B @ c.W), b.order)
        ks = {k: np.asarray(B @ d) for k, d in c.K.items()} if keys else {}; ks = {k: d for k, d in ks.items() if np.abs(d).max() > 3e-4}
        if ks:
            obj.shape_key_add(name='Basis', from_mix=False)
            for k, d in ks.items(): q = obj.shape_key_add(name=k, from_mix=False); q.data.foreach_set('co', (P + d).astype(np.float32).ravel()); q.slider_min, q.slider_max, q.value = -1., 2., 0.
    obj.parent = c.arm; m = obj.modifiers.new('rig', 'ARMATURE'); m.object = c.arm; obj['xmas_role'] = 'extra'; me.update(); return c.add(obj)


# ---------------------------------------------------------------- fur and hair (opaque blades and locks: no transparency, cheap in EEVEE)

def fur(c, name, shell, density=90000, length=.016, width=.0017, flow=(0, 0, -1), lift=.45, curl=.22, vary=.4, mat=None, mask=None, seed=0, clump=.35, soft=.75):
    """tapered blades (3 triangles each) grown from a shell: density per square metre, flow = the way it is brushed, lift 0 lying .. 1 standing.
    mask(P) -> 0..1 thins and shortens. Shaded mostly with the surface's normal (soft), which makes it read as fur. 30-80 k/m2 covers"""
    rng = np.random.RandomState(seed); T = np.array([(f[0], f[i], f[i + 1]) for f in shell.F for i in range(1, len(f) - 1)]); X = shell.P; N = shell.normals(); A = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1) / 2
    n = int(A.sum() * density); t = T[np.searchsorted(np.cumsum(A), rng.rand(n) * A.sum()).clip(0, len(T) - 1)]; u, v = rng.rand(2, n); s = u + v > 1; u[s], v[s] = 1 - u[s], 1 - v[s]; w = np.stack([1 - u - v, u, v], 1); P = (X[t] * w[..., None]).sum(1)
    m = np.ones(n) if mask is None else np.clip(mask(P), 0, 1); k = rng.rand(n) < m * 1.5; t, w, P, m = t[k], w[k], P[k], m[k]; n = len(P); Nn = (N[t] * w[..., None]).sum(1); Nn /= np.linalg.norm(Nn, axis=1)[:, None]
    f = np.broadcast_to(flow(P, Nn) if callable(flow) else np.array(flow, float), P.shape); f = f - Nn * (f * Nn).sum(1)[:, None]; f = f / np.maximum(.15, np.linalg.norm(f, axis=1))[:, None]
    if clump and n > 50: cc = P[rng.randint(0, n, max(4, n // 14))]; i = cKDTree(cc).query(P)[1]; g = cc[i] - P; g -= Nn * (g * Nn).sum(1)[:, None]; f = f + clump * g / (.35 * length) * .5; jit = rng.randn(len(cc), 3)[i] * .22
    else: jit = 0
    L = length * (1 - vary + 2 * vary * rng.rand(n)) * (.35 + .65 * m); d0 = lift * Nn + (1 - lift) * f + jit + rng.randn(n, 3) * .10; d0 /= np.linalg.norm(d0, axis=1)[:, None]; d1 = d0 + f * (.6 * (1 - lift) + .25) + curl * rng.randn(n, 3) * .6 - .12 * Nn; d1 /= np.linalg.norm(d1, axis=1)[:, None]
    side = np.cross(d0, Nn + rng.randn(n, 3) * .5); side /= np.maximum(1e-6, np.linalg.norm(side, axis=1))[:, None]; wd = (width * (.7 + .6 * rng.rand(n)))[:, None] / 2; a = P - Nn * .0008; mid = a + d0 * (L * .5)[:, None]; tip = mid + d1 * (L * .5)[:, None]
    V = np.stack([a - side * wd, a + side * wd, mid + side * wd * .8, mid - side * wd * .8, tip], 1).reshape(-1, 3); o = np.arange(n)[:, None] * 5; F = np.concatenate([np.concatenate([o + [0, 1, 2], o + [0, 2, 3]], 0), o + [3, 2, 4]]); bn = np.cross(side, d0); bn *= np.sign((bn * Nn).sum(1))[:, None]
    NN = np.repeat(soft * Nn + (1 - soft) * bn, 5, 0) + np.tile(np.array([0, 0, .0, .0, .0])[:, None], (n, 1)); NN += np.stack([-side, side, side, -side, 0 * side], 1).reshape(-1, 3) * .25; NN /= np.linalg.norm(NN, axis=1)[:, None]
    M = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), 3), t.ravel())), (n, len(X))); W = np.asarray((M @ shell.B) @ c.W) if getattr(shell, 'W', None) is None else np.asarray(M @ shell.W); rp = np.repeat(np.arange(n), 5)
    B5 = (M @ shell.B)[rp] if c.K else None; ob = make_object(c, name, V, F, B=B5, W=W[rp] if not isinstance(W, sp.spmatrix) else None, mat=mat, vert_normals=NN, attrs={'tip': np.tile([0, 0, .55, .55, 1.], n), 'rnd': np.repeat(rng.rand(n), 5)}); ob['blades'] = n
    if getattr(shell, 'sit', None) is not None: _sit_key(ob, V, V + np.asarray(M @ (shell.sit - shell.P))[rp])
    return ob


def limb_flow(c, down=.35):
    """a flow for fur(): along every limb from the body outwards, backwards over the head, down the torso"""
    b = base(); D = c.T - c.H; D = D / np.linalg.norm(D, axis=1)[:, None]
    for i, n in enumerate(b.order):
        r = n.split('.')[0]
        if r.startswith(('spine', 'neck', 'root', 'pelvis', 'breast', 'clavicle', 'shoulder')): D[i] = [0, .1, -1]
        elif i in c.D.headi: D[i] = [0, 1, .12]
    V = c.W[:b.nbody] @ D; t = cKDTree(c.P[:b.nbody]); return lambda P, N=None: V[t.query(P)[1]] + np.array([0, 0, -down])


def scalp(c, field_=None, groups=('body',)):
    """head skin as a shell, cut by field_(P) > 0; for hair, beards, caps"""
    s = base_shell(c, *groups); hw = np.asarray(s.B @ c.bone_w('head')).ravel(); s.clip(hw - .5)
    if field_ is not None: s.clip(field_(s.P))
    return s


def groom(c, name, roots, normals_, flow, length=.08, n=9, radius=.006, taper=1.6, flat=.55, lift=.5, gravity=.6, curl=0., curl_turns=2., clear=.003, mat=None, seed=0, B=None, stiff=False, cards=6):
    """hair in sculpted locks: each root grows a tapered, slightly flat strand of cards along flow(P) (a direction, or a function of points), falling
    with gravity and never entering the skin. length and radius may be arrays per lock. Give the roots from sample(shell, count)"""
    rng = np.random.RandomState(seed); X = np.array(roots, float); m = len(X); N0 = np.array(normals_, float); L = np.broadcast_to(length, (m,)) * (.8 + .4 * rng.rand(m)); b = base(); t = cKDTree(c.P[:b.nbody]); Q = [X - N0 * .003]; P = X.copy(); d = N0 * lift
    for i in range(1, n):
        f = flow(P) if callable(flow) else np.broadcast_to(np.array(flow, float), P.shape); s = i / (n - 1); D = N0 * lift * (1 - s) ** 2 + f * (1 - .3 * s) + np.array([0, 0, -gravity * s]); d = .55 * d + .45 * D; d /= np.maximum(1e-9, np.linalg.norm(d, axis=1))[:, None]; P = P + d * (L / (n - 1))[:, None]
        _, j = t.query(P); h = ((P - c.P[j]) * c.N[j]).sum(1); push = np.maximum(0, clear + .5 * np.broadcast_to(radius, (m,)) - h) * (np.linalg.norm(P - c.P[j], axis=1) < .05); P = P + c.N[j] * push[:, None]; Q.append(P.copy())
    Q = np.stack(Q, 1); return locks(c, name, Q, radius, taper, flat, curl, curl_turns, mat, seed, B if B is not None else nearest_B(c, X), cards)


def locks(c, name, Q, radius=.006, taper=1.6, flat=.55, curl=0., curl_turns=2., mat=None, seed=0, B=None, sides=6):
    """tapered locks along given curves Q (locks, points, 3); B (one row per lock, or per point) makes them follow the skin"""
    rng = np.random.RandomState(seed); m, n = Q.shape[:2]; s = np.linspace(0, 1, n); T = np.gradient(Q, axis=1); T /= np.maximum(1e-9, np.linalg.norm(T, axis=2))[..., None]; ctr = c.j('head') + [0, 0, .05 * c.scale * c.p['head']]; U = Q - ctr; U -= T * (U * T).sum(2)[..., None]; U /= np.maximum(1e-9, np.linalg.norm(U, axis=2))[..., None]; S = np.cross(T, U)
    if curl: ph = rng.rand(m)[:, None] * 6.3 + s[None] * curl_turns * 6.283; amp = (np.broadcast_to(curl, (m,))[:, None] * s[None] ** .7)[..., None]; Q = Q + amp * (np.cos(ph)[..., None] * S + np.sin(ph)[..., None] * U)
    R = np.broadcast_to(radius, (m,))[:, None] * (np.minimum(1, .45 + 2.2 * s) * (1 - s ** taper) + .02)[None] * (.85 + .3 * rng.rand(m))[:, None]; a = np.linspace(0, 2 * math.pi, sides, endpoint=False); V, NN = [], []
    for q in a: o = np.cos(q) * S + flat * np.sin(q) * U; V.append(Q + R[..., None] * o); nn = np.cos(q) * flat * S + np.sin(q) * U; NN.append(nn / np.linalg.norm(nn, axis=2)[..., None])
    V = np.stack(V, 2); NN = np.stack(NN, 2); I = np.arange(m * n * sides).reshape(m, n, sides); F = np.stack([I[:, :-1], np.roll(I, -1, 2)[:, :-1], np.roll(I, -1, 2)[:, 1:], I[:, 1:]], -1).reshape(-1, 4); k = V.reshape(-1, 3); rp = np.repeat(np.arange(m), n * sides) if B.shape[0] == m else np.repeat(np.arange(m * n), sides)
    uv = np.stack([np.tile(np.arange(sides) / sides, m * n), np.tile(np.repeat(s, sides), m)], 1); o = make_object(c, name, k, F, B=sp.csr_matrix(B)[rp], mat=mat, uv=uv[F.ravel()], attrs={'tip': np.tile(np.repeat(s, sides), m), 'rnd': np.repeat(rng.rand(m), n * sides)}); o['locks'] = m; return o


def hair_mat(name, color, tip=None, strands=70., rough=.42):
    """for groom() and locks(): fine strands along each lock"""
    m, nt, p = _mat(name); g = G(nt); uv = g('ShaderNodeSeparateXYZ', g('ShaderNodeUVMap', uv_map='UVMap')).node.outputs; rn, t = g.attr('rnd', 'Fac'), g.attr('tip', 'Fac'); q = g('ShaderNodeCombineXYZ', g.m('MULTIPLY', uv[0], strands), g.m('MULTIPLY', uv[1], 2.5), g.m('MULTIPLY', rn, 90.)); h = g.noise(q, 1., 3., .65)
    c = g.mix(t, color, tip or tuple(min(1, v * 1.25) for v in color)); c = g.mix(1., c, g.ramp(h, (.25, (.45,) * 3), (.7, (1.1,) * 3)), 'MULTIPLY'); c = g.mix(1., c, g.mix(rn, (.75,) * 3, (1.15,) * 3), 'MULTIPLY'); g.set(p, Base_Color=c, Roughness=rough, Anisotropic=.6, Specular_IOR_Level=.28, Sheen_Weight=.0, Normal=g.bump(h, .0012, .7)); return m


def sample(shell, n, seed=0, spread=True):
    """n evenly spread points on a shell -> points, normals, B rows"""
    rng = np.random.RandomState(seed); T = np.array([(f[0], f[i], f[i + 1]) for f in shell.F for i in range(1, len(f) - 1)]); X = shell.P; N = shell.normals(); A = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1); k = n * (12 if spread else 1); t = T[np.searchsorted(np.cumsum(A), rng.rand(k) * A.sum()).clip(0, len(T) - 1)]
    u, v = rng.rand(2, k); s = u + v > 1; u[s], v[s] = 1 - u[s], 1 - v[s]; w = np.stack([1 - u - v, u, v], 1); P = (X[t] * w[..., None]).sum(1)
    if spread:                                     # farthest-first choice
        sel = [0]; d = np.linalg.norm(P - P[0], axis=1)
        for _ in range(n - 1): i = int(d.argmax()); sel.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
        t, w, P = t[sel], w[sel], P[sel]
    n = len(P); M = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), 3), t.ravel())), (n, len(X))); Nn = M @ N; return P, Nn / np.linalg.norm(Nn, axis=1)[:, None], M @ shell.B


def eyebrows(c, mat, thick=.005, length=.022, count=26, height=1.42, span=(-.75, 1.15), arch=.22, seed=2, name='brows'):
    """a brow of short locks over each eye that follows the brow controls. height, span and arch in eye radii"""
    b = base(); r = c.eye_r; Q, N, D, B = [], [], [], []; hw = c.bone_w('head')[:b.nbody] > .5; P, Nn = c.P[:b.nbody], c.N[:b.nbody]; front = hw & (Nn[:, 1] < -.1); ids = np.nonzero(front)[0]; t = cKDTree(P[ids][:, [0, 2]]); rng = np.random.RandomState(seed)
    for x, sg in (('L', 1), ('R', -1)):
        e = c.j('eye.' + x)
        for i in range(count):
            s = (i + .5) / count; u = span[0] + (span[1] - span[0]) * s; z = height + arch * (1 - ((s - .55) / .55) ** 2) + (rng.rand() - .5) * .22; q = np.array([e[0] + sg * u * r, e[2] + z * r]); d, j = t.query(q, k=6); w = 1 / (d + 1e-4); w /= w.sum(); i6 = ids[j]; y = (P[i6, 1] * w).sum(); n = (Nn[i6] * w[:, None]).sum(0); n /= np.linalg.norm(n)
            Q.append([q[0], y, q[1]]); N.append(n); D.append([sg * 1., .1, .55 - 1.0 * s])
    Q, N, D = np.array(Q), np.array(N), np.array(D); BB = nearest_B(c, Q, 4); D = D - N * (D * N).sum(1)[:, None]; D /= np.linalg.norm(D, axis=1)[:, None]; s = np.linspace(0, 1, 5)[None, :, None]; C = Q[:, None] + (D[:, None] + .25 * N[:, None] * (1 - s)) * s * length + N[:, None] * thick * .45 * np.sin(np.pi * np.minimum(1, .25 + s)); return locks(c, name, C, thick, 2.2, .6, mat=mat, seed=seed, B=BB)


def eyelashes(c, mat=None, lower=False):
    """MakeHuman's own lash strips on the lids"""
    s = base_shell(c, *(f'helper-{x}-eyelashes-{i}' for x in 'lr' for i in ((1, 2) if lower else (2,)))); return make_object(c, 'lashes', s.P, s.F, s.B, mat=mat or simple('lashes', (.012, .008, .007), .6))


def shoes(c, name, mat, sole=None, offset=.010, width=1.12, toe=1.18, curl=0., curl_height=.09, height=None, shaft=.0, sole_h=.012, opening=1.12):
    """a pair of closed shoes or boots shaped on a last, not on the toes. toe: length beyond the toes (share of the foot); curl 0..1 rolls the
    point up (elf shoes); shaft: metres the boot rises above the ankle; sole: a second material for the lowest band. Returns the Shell;
    .loops['ankle.L'/'.R'] are the openings, .tips the points of the toes (for bells or pompoms)"""
    b = base(); k = c.scale; Ps, Fs, Bs, fm, uvs = [], [], [], [], []; n0 = 0; m = 28; s = None; tips, loops = {}, {}; ground = 0.
    for x in 'LR':
        W = c.bone_w('foot.' + x)[:b.nbody]; P = c.P[:b.nbody][W > .5]; an = c.j('foot.' + x); d = np.array([0, -1., 0]); y0, y1 = P[:, 1].max(), P[:, 1].min(); L = y0 - y1; ctr = lambda y: np.interp(-y, -np.array(ys), xs)
        ys = np.linspace(y0, y1, 9); xs, hw, hh = [], [], []
        for y in ys: q = P[np.abs(P[:, 1] - y) < L * .09]; xs.append((q[:, 0].max() + q[:, 0].min()) / 2); hw.append((q[:, 0].max() - q[:, 0].min()) / 2); hh.append(q[:, 2].max())
        xs, hw, hh = np.array(xs), np.array(hw), np.array(hh); top = an[2] - .002 * k
        # stations from the heel to the toe: centre, half width, height
        n = 20; u = np.linspace(0, 1, n); u = u + .06 * np.sin(u * 2 * math.pi) * -1 if False else np.sin(np.linspace(0, 1, n) * math.pi / 2) ** 1.0 * .5 + np.linspace(0, 1, n) * .5; Y = y0 + offset * 1.2 - (L * toe + offset * 2) * u; f = np.clip((y0 - Y) / L, 0, 1); cx = np.interp(f, np.linspace(0, 1, 9), xs); w = np.interp(f, np.linspace(0, 1, 9), np.convolve(np.pad(hw, 1, mode='edge'), [.25, .5, .25], 'valid')) * width + offset; h = np.interp(f, np.linspace(0, 1, 9), hh) + offset
        over_ = np.clip((y0 - Y) / L - .80, 0, None) / (toe + 2 * offset / L * .9 - .80); w = w * np.sqrt(np.clip(1 - (over_ * (.985 - .12 * curl)) ** (2.8 if not curl else 2.2), .01, 1)); w *= np.sqrt(np.clip(1 - (1 - np.clip(u / .13, 0, 1)) ** 2 * .75, .02, 1)); h = np.minimum(h, top); h = np.where(f > .22, np.minimum(h, np.interp(f, [.22, .55, .82, 1], [top, max(hh[5], .07 * k) + offset, max(hh[7], .045 * k) + offset * 1.6, .042 * k + offset * 1.3])), h) * np.where(over_ > 0, np.sqrt(np.clip(1 - (over_ * (.9 if curl else .985)) ** 2.6, .02, 1)), 1)
        a = np.linspace(0, 2 * math.pi, m, endpoint=False); R = []
        for i in range(n):
            ce, se = np.cos(a), np.sin(a); e = 2 / 2.7; px = np.sign(ce) * np.abs(ce) ** e * w[i]; flat = se < 0; pz = np.where(flat, -np.abs(se) ** .45 * h[i] * .5, np.abs(se) ** .9 * h[i] * .5) + h[i] * .5; px = np.where(flat, px, px * (1 - .16 * se)); base_z = 0.
            t = over_[i]; y, z = Y[i], pz
            if curl and t > 0:
                r = curl_height * k * .5; th = curl * 3.6 * t ** 1.15; yy = Y[np.argmax(over_ > 0)]; cy_, cz = yy - L * .16 * min(1, t * 1.6) , 0; off = pz - h[i] * .5; y = cy_ - math.sin(th) * (r + off * .9) + 0 * off; z = r - math.cos(th) * (r - 0 * off) + h[i] * .5 * math.cos(min(th, 1.2)) + off * (math.cos(th) - 1) * 0 + off * math.cos(th) * .0 + (pz - h[i] * .5) * abs(math.cos(th)); y = np.broadcast_to(y, a.shape)
            R.append(np.stack([cx[i] + px, np.broadcast_to(y, a.shape), z], 1))
        R = np.array(R); G_ = R.copy(); P2 = [R.reshape(-1, 3)]; F2 = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(n - 1) for j in range(m)]; P2.append(R[0].mean(0)[None]); P2.append(R[-1].mean(0)[None]); q = n * m; F2 += [[q, (j + 1) % m, j] for j in range(m)] + [[q + 1, (n - 1) * m + j, (n - 1) * m + (j + 1) % m] for j in range(m)]; P2 = np.concatenate(P2); mats = [1 if P2[f_][:, 2].mean() < sole_h * k else 0 for f_ in F2]
        tips[x] = P2[q + 1].copy(); B2 = nearest_B(c, P2, 6, only=np.r_[W > .5, np.zeros(len(c.P) - b.nbody, bool)]); Ps.append(P2); Fs += [[v + n0 for v in f_] for f_ in F2]; fm += mats; n0 += len(P2)
        # the shaft: rings around the ankle and shin, starting inside the shoe
        leg = c.bone_w('lowerleg01.' + x)[:b.nbody] > .3; Q = c.P[:b.nbody][leg]; zs = np.linspace(an[2] * .55, an[2] + .035 * k + shaft, 10 + int(shaft / .02)); ring_ = []; kn = c.j('lowerleg01.' + x)
        for z in zs:
            dz = np.abs(Q[:, 2] - max(z, an[2] * 1.02)); q = Q[dz < max(.012 * k, np.partition(dz, 24)[24])]; cc = (an + (kn - an) * (max(z, an[2]) - an[2]) / (kn[2] - an[2]))[:2]; g = q[:, :2] - cc; g = g[np.linalg.norm(g, axis=1) < .16 * k]; dirs = np.stack([np.cos(a), np.sin(a)], 1); r = np.array([(g @ dd).max() for dd in dirs]) + offset; t = (z - an[2]) / max(1e-3, .035 * k + shaft); r = r * (1 + (opening - 1) * smoothstep(0, 1, np.array(t))); ring_.append(np.c_[cc + dirs * r[:, None], np.full(m, z)])
        G2 = np.array(ring_); l = len(zs); P3 = G2.reshape(-1, 3); F3 = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(l - 1) for j in range(m)]; inn = G2[-1].copy(); cc = inn.mean(0); rolls = [cc + (inn - cc) * .965 + [0, 0, .003 * k], cc + (inn - cc) * .92, cc + (inn - cc) * .90 - [0, 0, .04 * k]]
        for e_ in rolls: st = len(P3) - m; P3 = np.concatenate([P3, e_]); F3 += [[st + j, st + (j + 1) % m, st + m + (j + 1) % m, st + m + j] for j in range(m)]
        B3 = nearest_B(c, P3, 6, only=np.r_[(W > .3) | leg, np.zeros(len(c.P) - b.nbody, bool)]); Ps.append(P3); Fs += [[v + n0 for v in f_] for f_ in F3]; fm += [0] * len(F3); n0 += len(P3); Bs += [B2, B3]; o = G2[-1] - cc; loops['ankle.' + x] = Loop(G2[-1], o / np.linalg.norm(o, axis=1)[:, None], B3[(l - 1) * m:l * m])
    s = Shell(np.concatenate(Ps), Fs, sp.vstack(Bs)); Nn = s.normals()
    # outward faces (left and right are built the same way round)
    if np.einsum('ij,ij->', Nn[:n * m], s.P[:n * m] - s.P[:n * m].mean(0)) < 0: s.F = [f_[::-1] if i < 0 else f_ for i, f_ in enumerate(s.F)]
    s.F = _outward(s); s.uv = cyl_uv(c, s); s.name = name; s.loops, s.tips = loops, tips; z = c.P[:, 2]; s.field = np.minimum(np.where((c.bone_w('lowerleg01.L') + c.bone_w('lowerleg01.R')) > .3, c.j('foot.L')[2] + .035 * k + shaft - z, -1), .5)
    s.obj = make_object(c, name, s.P, s.F, s.B, mat=[mat, sole or mat], uv=s.uv, face_mat=fm); return s


def _outward(s):
    """flip connected pieces whose faces look inwards"""
    n = len(s.P); comp = sp.csgraph.connected_components(_adj(s.edges(), n))[1]; N = s.normals(); out = []; sign = {}
    for k in range(comp.max() + 1): i = comp == k; q = s.P[i] - s.P[i].mean(0); q[:, 2] *= .3; sign[k] = (N[i] * q).sum()
    return [f[::-1] if sign[comp[f[0]]] < 0 else f for f in s.F]


# soft clumped hair, beards, brows, lashes and other parts for the cute heads (make_body's default): see cute.py
from cute import clumps, hair_shell, cloud, soft_hair, brows, lash_line, freckles, boots, fluff, wool_mat, soft_hat, sculpted, spot, face_spot, skin_rows      # noqa: E402
