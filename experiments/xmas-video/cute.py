"""The cute characters: a designed head and a soft bean body on MakeHuman's rig. base.make_body() calls build() here.

The body keeps the topology of the MakeHuman mesh (so garment(), skirt(), shoes() ... work), but its joints are placed for a 2.5-3 heads figure
and its surface is pushed onto soft tubes and a pear. The head is a surface of our own: a smooth blend of a few ellipsoids (skull, cheeks, chin, nose)
with two round openings for the eyes and a mouth; lids are caps that turn on the lid bones, the mouth is a set of drawn outlines (shape keys).
MakeHuman's own head points stay in the arrays as invisible followers on the new surface, so every older helper finds skin there.

Everything about a head is given in head heights H from the middle of the head: x to the character's left, y backwards, z up.
"""
import math
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree, ConvexHull
import bpy

# all as shares of the total height
BODY = dict(
    head=.40,                                     # height of the head
    neck=.0,                                      # extra gap between shoulders and chin
    hip=.225, ankle=.052,                         # heights of the joints
    shoulder_x=.092, shoulder_drop=.046,          # shoulder joint: from the middle, and below the chin
    hip_x=.055, stance=0.,
    arm=.368, fore=.50,                           # shoulder to wrist; share of the forearm
    arm_r=.037, wrist_r=.0262, leg_r=.056, shin_r=.044,
    belly_w=.132, belly_d=.120, belly_front=0.,   # half width and depth of the pear; belly_front moves its middle forward
    chest=.74, bean=None,                         # shoulders / belly
    hand=.120, hand_w=1.55, finger_r=.0097, finger_len=.92, palm_r=1.15, fan=7.,        # hand length (share of the height), width against a human hand; fan: degrees the fingers spread
    foot=1.0,
)

FACE = dict(
    w=1.06, d=.98,                                # width and depth of the head against its height
    skull=1., cheek=.275, cheek_x=.220, cheek_z=-.195, cheek_y=-.105, chin=.19, chin_z=-.310, jaw=1.,
    eye_x=.212, eye_z=-.040, eye_r=.158, eye_out=.18, eye_w=.80, eye_h=.95, eye_tilt=4., eye_yaw=14.,
    lid=53., lid_low=-57.,                        # elevation of the open lids' edges (90 = never seen)
    iris=.585, pupil=.57,
    nose=.047, nose_z=-.160, nose_out=.95, nose_w=1.18,
    muzzle=.046, muzzle_w=.20, chin_out=.022, apple=.012,         # soft swellings: round the mouth, at the chin, under the eyes (how far they stand out)
    mouth_z=-.296, mouth_w=.150, mouth_curve=.062, mouth_y=0., open=1., line_open=None, tache=0, teeth=1.2, gap=0.,        # mouth_w: HALF the width of the resting smile; gap: between the front teeth; line_open: the line's width while the mouth is open (None = line); tache: a small mouth under a big moustache (mouths, moustache)
    line=.019,                                    # thickness of the drawn smile, against the width of the head
    ear='elf', ear_z=-.055, ear_y=.03, ear_len=.30, ear_w=.17, ear_up=22., ear_back=24.,
    brow_z=.185, brow_x=.215,
    blush=1.,
)

HEADS = dict(                                     # different heads, so that a crowd is not one doll in many clothes: kid(face={**K.HEADS['pear'], ...})
    round=dict(),
    pear=dict(w=1.02, skull=.94, cheek=.315, cheek_x=.235, cheek_z=-.225, chin=.215, eye_x=.198, eye_r=.150, mouth_w=.158, nose_z=-.150),
    wide=dict(w=1.16, d=1.0, cheek=.290, cheek_x=.262, eye_x=.236, eye_r=.165, nose=.043, nose_w=1.35, mouth_w=.168),
    heart=dict(w=1.08, cheek=.245, cheek_x=.215, cheek_z=-.150, chin=.150, eye_x=.218, eye_r=.168, nose=.036, mouth_w=.132, mouth_z=-.300),
    egg=dict(w=.96, d=.96, cheek=.255, cheek_x=.190, chin=.190, eye_x=.190, eye_r=.146, eye_z=-.020, nose=.058, mouth_w=.142),
)
SUNG = ['calm', 'ah', 'purse', 'oh', 'ee']          # sung mouths, whole poses that share out one weight (Character.set_mouth with smile < 0): corners at rest closed, tall ah, small round closed, round oh, narrow ee
EXTRA_KEYS = ['open'] + SUNG


def smoothstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def unit(v): return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


# ---------------------------------------------------------------- the surface of the head

class Head:
    def __init__(s, face=None):
        bad = set(face or {}) - set(FACE)
        if bad: raise KeyError(f'unknown face words {bad}')
        f = s.f = {**FACE, **(face or {})}; w, d = f['w'] / 2, f['d'] / 2; j = f['jaw']
        # centre, radii, softness of the blend
        s.prims = [((0, .015, .045), (w * .985 * f['skull'], d, .455), 0), ((0, .02, -.12), (w * .90 * j, d * .88, .36), .16)]
        for sg in (1, -1): s.prims.append(((sg * f['cheek_x'], f['cheek_y'], f['cheek_z']), (f['cheek'] * 1.05, f['cheek'] * 1.12, f['cheek'] * .92), .13))
        s.prims.append(((0, -.20, f['chin_z']), (f['chin'] * 1.15, f['chin'], f['chin'] * .85), .13))
        s.top, s.bottom = 0., 0.; s.zs = 1.; s.zo = 0.
        t = s.radius(np.array([[0, 0, 1.], [0, 0, -1.]])); hi, lo = t[0], -t[1]                            # exactly one head high
        z = np.linspace(-.6, .6, 500); s.zs = 1.
        # eyes: middle of the eyeball, so that it stands out of the face by eye_out radii
        s.eyes = {}
        r = f['eye_r']; ey = s.front(np.array([[f['eye_x'], f['eye_z']]]))[0]
        for x, sg in (('L', 1), ('R', -1)):
            e = np.array([sg * f['eye_x'], ey[1] + r * (1 - f['eye_out']), f['eye_z']]); a, t = math.radians(f['eye_yaw']) * sg, math.radians(f['eye_tilt']) * sg
            Fw = np.array([math.sin(a), -math.cos(a), 0]); X = np.array([math.cos(a), math.sin(a), 0]); Z = np.array([0, 0, 1.]); X, Z = X * math.cos(t) + Z * math.sin(t), Z * math.cos(t) - X * math.sin(t); s.eyes[x] = (e, X, Fw, Z)
        def swell(x, z, out, r, k):               # a soft cushion on the face that stands out by about `out`
            if out <= 0: return
            for sg in ((1, -1) if x else (1,)): q = s.front(np.array([[sg * x, z]]))[0]; N = s.normal(q[None])[0] * [1, 1, .4]; N /= np.linalg.norm(N); add.append((tuple(q - N * (r[1] - out + k * .22)), r, k))
        add = []; swell(0, f['mouth_z'] + .012, f['muzzle'], (f['muzzle_w'], .15, .115), .07); swell(0, f['chin_z'] - .085, f['chin_out'], (.10, .09, .065), .05); swell(.285, f['eye_z'] - f['eye_r'] * f['eye_h'] - .045, f['apple'], (.105, .08, .062), .05); s.prims += add
        n = s.front(np.array([[0, f['nose_z']]]))[0]; k = f['nose']; s.nose_at = n + [0, -k * f['nose_out'], 0]; s.prims.append((tuple(n + [0, k * (1 - f['nose_out']) - k * .35, 0]), (k * f['nose_w'], k * 1.05, k * .95), k * .26))
        s.nose = s.front(np.array([[0, f['nose_z']]]))[0]

    def sdf(s, P):
        r_ = None
        for c, r, k in s.prims:
            q = P - np.array(c); r = np.array(r); a = np.linalg.norm(q / r, axis=-1); b = np.linalg.norm(q / r ** 2, axis=-1); d = a * (a - 1) / np.maximum(b, 1e-9)
            if r_ is None: r_ = d
            else: h = np.clip(.5 + .5 * (r_ - d) / k, 0, 1); r_ = r_ * (1 - h) + d * h - k * h * (1 - h)
        return r_

    def radius(s, u):
        lo, hi = np.zeros(len(u)), np.full(len(u), .9)
        for _ in range(26): m = (lo + hi) / 2; i = s.sdf(u * m[:, None]) < 0; lo, hi = np.where(i, m, lo), np.where(i, hi, m)
        return hi

    def cast(s, O, D, reach=1.6):
        """first hit from outside along D (a coarse march, then bisection), and whether there was one"""
        t = np.linspace(0, reach, 60); hit = np.full(len(O), reach); lo = np.zeros(len(O)); done = np.zeros(len(O), bool)
        for a, b in zip(t[:-1], t[1:]):
            i = ~done & (s.sdf(O + D * b) < 0); lo[i], hit[i] = a, b; done |= i
        for _ in range(22): m = (lo + hit) / 2; i = s.sdf(O + D * m[:, None]) < 0; hit = np.where(i, m, hit); lo = np.where(i, lo, m)
        return O + D * hit[:, None], done

    def front(s, xz):
        """points of the bare surface straight behind (x, z), seen from the front"""
        xz = np.asarray(xz, float); O = np.stack([xz[:, 0], np.full(len(xz), -.8), xz[:, 1]], 1); return s.cast(O, np.tile([0., 1., 0], (len(xz), 1)))[0]

    def normal(s, P, e=2e-3): return unit(np.stack([s.sdf(P + d) - s.sdf(P - d) for d in np.eye(3) * e], 1))

    def eye_q(s, P, x):
        """how far a point lies from the middle of an eye: 1 = on the edge of its opening; also the angle round it"""
        e, X, F, Z = s.eyes[x]; r = s.f['eye_r']; q = P - e; a, b, c = q @ X / (s.f['eye_w'] * r), q @ Z / (s.f['eye_h'] * r), q @ F; k = np.hypot(a, b); return np.where(c > -.3 * r, k, 9.), np.arctan2(b, a)

    def around_eyes(s, P):
        """the skin comes down onto the eyeball at the edge of the opening"""
        r = s.f['eye_r']; P = P.copy()
        for x in 'LR':
            e = s.eyes[x][0]; k, _ = s.eye_q(P, x); d = P - e; l = np.linalg.norm(d, axis=1); w = smoothstep(1.0, 1.62, k); want = 1.085 * r * (1 - w) + np.maximum(l, 1.085 * r) * w; m = k < 1.63; P[m] = e + d[m] / l[m][:, None] * want[m][:, None]
        return P

    def point(s, u):
        """the finished skin in the directions u from the middle of the head"""
        u = unit(np.asarray(u, float)); return s.around_eyes(u * s.radius(u)[:, None])


# the mouth: outlines (half width, corner lift, upper edge, lower edge, forward), all in head heights
def mouths(f):
    w, c, o = f['mouth_w'], f['mouth_curve'], f['open']
    if f['tache']:                                 # under a big moustache: as soon as the mouth opens its upper edge goes up behind the moustache, and only the U of the lower lip is seen
        u = .072
        return dict(rest=(w, c, 0, 0, 0), open=(w * .95, c * .8, u, .095 * o, 0), smile=(w * 1.14, c * 1.38, 0, 0, 0), wide=(w * 1.05, c * .9, u * .7, .030, 0), round=(.050, 0, u * .9, .040, .016, 1.),
                    part=(w * .95, c * .9, u * .7, .028, 0), sad=(w * .66, -c * .3, 0, 0, 0), upper=(w * .95, c, u * .3, 0, 0), press=(w * .8, c * .6, 0, 0, -.004),
                    calm=(w * .80, c * .62, 0, 0, 0, .70, -.010), ah=(.070, c * .35, .060 + u * .4, .095 * o, .004, 1., -.014), purse=(.036, 0, .055, .018, .014, .85, -.016), oh=(.060, c * .17, .050 + u * .4, .066 * o, .012, .97, -.016), ee=(w * .85, c * .60, u * .85, .034, 0, .80, -.010))
    return dict(rest=(w, c, 0, 0, 0), open=(w * .90, c * .75, .008, .122 * o, 0), smile=(w * 1.20, c * 1.50, 0, 0, 0), wide=(w * 1.02, c * .8, .010, .038, 0), round=(w * .29, 0, .026, .036, .022, 1.),
                part=(w * .92, c * .9, .006, .034, 0), sad=(w * .66, -c * .45, 0, 0, 0), upper=(w * .95, c, .012, 0, 0), press=(w * .72, c * .5, 0, 0, -.006),
                calm=(w * .42, c * .14, 0, 0, 0, .70, -.014), ah=(w * .385, c * .30, .055, .090 * o, .004, 1., -.014), purse=(w * .22, 0, .013, .016, .020, .85, -.020), oh=(w * .39, c * .17, .047, .062 * o, .015, .97, -.020), ee=(w * .60, c * .36, .018, .034, 0, .80, -.018))        # sung: the last number moves the whole mouth down to where the middle of the smile is


def outline(m, th):
    """x, z of the mouth's edge at the angles th (0 = the left corner, going up)"""
    W, C, up, dn = m[:4]; p = m[5] if len(m) > 5 else .66; x = W * np.cos(th); q = np.abs(np.sin(th)) ** np.where(np.sin(th) < 0, p * (.84 if len(m) > 6 else 1.), p); return np.stack([x, (m[6] if len(m) > 6 else 0.) + C * np.cos(th) ** 2 - C * .55 + np.where(np.sin(th) >= 0, up * q, -dn * q)], -1)


S_MAX = .140
CHIN = dict(open=.030, ah=.026, oh=.016, ee=.004)          # how far the chin goes down with the mouth
JUT = dict(ah=.050, oh=.034, ee=.018, purse=.010)          # how far the lower lip comes forward: the face recedes to the neck there, and seen from the side an opening on it is a slanting gash


class Mesh:
    """points, faces, colours and shape keys of the head with ears, in head heights"""
    def __init__(s, h, spacing=.0185):
        f = h.f; s.h = h; mc = np.array([0, f['mouth_z']]); w = f['mouth_w']; a0, b0 = w, .046; s.a0, s.b0, s.mc = a0, b0, mc
        # seeds: edge loops, rings round them, an even spread elsewhere
        ne, nm = 76, 76; seeds, tag, bad = [], [], []; s.loop = {}; n0 = 0
        for x in 'LR':
            e, X, F, Z = h.eyes[x]; r = f['eye_r']; t = np.linspace(0, 2 * math.pi, ne, endpoint=False)
            for k in (1., 1.05, 1.12, 1.22, 1.35, 1.52):
                q = e + (X * (k * f['eye_w'] * r * np.cos(t))[:, None] + Z * (k * f['eye_h'] * r * np.sin(t))[:, None]) - F * .0; P, ok = h.cast(q + F * .5, np.tile(-F, (ne, 1)))
                if k == 1.: s.loop[x] = np.arange(n0, n0 + ne)
                seeds.append(P); tag.append(np.full(ne, 0 if k == 1 else 1)); bad.append(~ok); n0 += ne
        t = np.linspace(0, 2 * math.pi, nm, endpoint=False)
        for d in (0, .007, .015, .026, .041, .060, .083, .110):
            q = mc + np.stack([(a0 + d) * np.cos(t), (b0 + d) * np.sin(t)], 1); P, ok = h.cast(np.stack([q[:, 0], np.full(nm, -.8), q[:, 1]], 1), np.tile([0., 1., 0], (nm, 1))); bad.append(~ok | (h.normal(P)[:, 1] > -.35))
            if d == 0: s.loop['M'] = np.arange(n0, n0 + nm)
            seeds.append(P); tag.append(np.full(nm, 0 if d == 0 else 1)); n0 += nm
        rn = max(.075, 1.75 * f['nose']); q = np.concatenate([[[0., 0.]]] + [d * np.stack([np.cos(a), np.sin(a)], 1) for d in np.arange(.0065, rn, .0065) for a in [np.linspace(0, 2 * math.pi, max(6, int(2 * math.pi * d / .0068)), endpoint=False)]]) + [0, f['nose_z']]       # the button of the nose needs a fine mesh
        P, ok = h.cast(np.stack([q[:, 0], np.full(len(q), -.8), q[:, 1]], 1), np.tile([0., 1., 0], (len(q), 1))); seeds.append(P); tag.append(np.full(len(P), 3)); bad.append(~ok); n0 += len(P)
        n = int(4 * math.pi * .25 / (spacing ** 2 * .87)); i = np.arange(n) + .5; ph = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** .5) * i; u = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); seeds.append(u * h.radius(u)[:, None]); tag.append(np.full(n, 2)); bad.append(np.zeros(n, bool)); bad = np.concatenate(bad)
        P = np.concatenate(seeds); tag = np.concatenate(tag); keep = tag == 0; inn = np.hypot(P[:, 0], P[:, 2] - f['nose_z']) < rn; inn &= P[:, 1] < 0; kx = {x: h.eye_q(P, x)[0] for x in 'LR'}; km = s.mouth_q(P); out = (kx['L'] < 1.0 - 1e-6) | (kx['R'] < 1.0 - 1e-6) | (km[1] < -1e-6); out |= (tag == 2) & ((kx['L'] < 1.55) | (kx['R'] < 1.55) | (km[1] < np.where(P[:, 2] < mc[1] - .06, .06, .115))); out |= bad | ((tag == 1) | (tag == 2)) & inn & (np.hypot(P[:, 0], P[:, 2] - f['nose_z']) < rn - .004);
        # thin out where families of rings meet: the loops first, then in order
        cand = np.nonzero(~keep & ~out)[0]; T = cKDTree(P[cand]); alive = np.ones(len(P), bool); alive[out & ~keep] = False; gap = np.where(tag == 1, .0045, spacing * .55); pos = {int(c): k for k, c in enumerate(cand)}; tl = cKDTree(P[keep])
        lm = np.minimum(np.abs(np.minimum(kx['L'], kx['R']) - 1) * .13, np.maximum(km[1], 0)); gap = np.where(tag == 1, np.clip(.0045 + .10 * lm, .0045, .013), gap); gap = np.where(tag == 3, .0048, gap)
        for c in cand:
            if not alive[c]: continue
            for q in T.query_ball_point(P[c], gap[c]):
                q = cand[q]
                if q > c: alive[q] = False
        idx = np.nonzero(alive)[0]; mp = np.full(len(P), -1); mp[idx] = np.arange(len(idx)); P = P[idx]; s.loop = {k: mp[v] for k, v in s.loop.items()}; hull = ConvexHull(unit(P)); T = hull.simplices; nr = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); fl = (nr * P[T].mean(1)).sum(1) < 0; T[fl] = T[fl][:, ::-1]
        for l in s.loop.values(): m = np.isin(T, l).all(1); T = T[~m]
        F = [list(map(int, q)) for q in T]; s.canon = P.copy(); P = h.around_eyes(P); P[np.concatenate([s.loop['L'], s.loop['R']])] = h.around_eyes(P[np.concatenate([s.loop['L'], s.loop['R']])])
        s.F = F; s.P = P; s.K = {}; N = len(P); s.inside = np.zeros(N); s.nskin = N
        s._mouth_shapes(); s._soft_keys(); s._rolls(); s._ears()

    # -- the mouth: every point carries an angle and a distance from the drawn opening
    def mouth_q(s, P):
        q = P[:, [0, 2]] - s.mc; k = np.zeros(len(P)); lo, hi = np.full(len(P), -min(s.a0, s.b0) * .999), np.full(len(P), 1.)
        for _ in range(34): m = (lo + hi) / 2; i = (q[:, 0] / (s.a0 + m)) ** 2 + (q[:, 1] / (s.b0 + m)) ** 2 > 1; lo, hi = np.where(i, m, lo), np.where(i, hi, m)
        d = np.where(P[:, 1] < 0, hi, 9.); return np.arctan2(q[:, 1] / (s.b0 + hi), q[:, 0] / (s.a0 + hi)), d

    def _warp(s, name, P0, th, d):
        """the skin with the mouth drawn as `name` (rest: the closed smile)"""
        m = s.M[name]; can = np.stack([s.a0 * np.cos(th), s.b0 * np.sin(th)], 1); D = outline(m, th) - can; t = np.clip(d / S_MAX, 0, 1); fall = (1 - t) ** 2 * (1 + 2 * t); q = P0[:, [0, 2]] + D * fall[:, None]
        if name in CHIN: drop = CHIN[name] * s.h.f['open'] * np.exp(-((P0[:, 2] + .37) / .10) ** 2 - (P0[:, 0] / .20) ** 2) * (d > 0) * smoothstep(.0, .06, d) * (P0[:, 2] < s.mc[1])
        if name == 'open': q[:, 1] -= drop
        O = np.stack([q[:, 0], np.full(len(q), -.8), q[:, 1]], 1); X, ok = s.h.cast(O, np.tile([0., 1., 0], (len(q), 1))); X[~ok] = P0[~ok]; X[:, 1] -= m[4] * fall ** 1.5
        if name in JUT: X[:, 1] -= JUT[name] * fall * smoothstep(.035, -.075, q[:, 1] - s.mc[1] - m[6])
        if name in SUNG and name in CHIN: X[:, 2] -= drop          # sung: the chin itself goes down. Sliding the skin down over a head that stays folds it under the jaw (pale streaks there)
        X[:, 1] += .0085 * (1 - np.sqrt(np.clip(1 - (1 - np.clip(d / .017, 0, 1)) ** 2, 0, 1)))          # the lips are only a soft edge
        return X

    def _mouth_shapes(s):
        h = s.h; s.M = mouths(h.f); P = s.canon; th, d = s.mouth_q(P); near = (d < S_MAX) | ((np.abs(P[:, 0]) < .3) & (P[:, 2] < s.mc[1]) & (P[:, 1] < -.05)); near &= np.abs(h.front(P[:, [0, 2]])[:, 1] - P[:, 1]) < .01; s.th, s.d, s.near = th, d, near; i = np.nonzero(near)[0]
        ns = h.f['nose'] * h.f['nose_w']; keep = np.maximum(smoothstep(ns * .85, ns * .85 + .030, np.hypot(P[i, 0], P[i, 2] - h.f['nose_z'])), 1 - smoothstep(.006, .034, d[i]))[:, None]        # the nose does not crumple with the mouth
        P0 = h.around_eyes(P[i]); R = P0 + keep * (h.around_eyes(s._warp('rest', P[i], th[i], d[i])) - P0); s.P[i] = R
        for k in s.M:
            if k == 'rest': continue
            X = P0 + keep * (h.around_eyes(s._warp(k, P[i], th[i], d[i])) - P0); D = np.zeros((len(P), 3)); D[i] = X - R; s.K[k] = D

    def _soft_keys(s):
        """cheeks, brows, lower lids: small slides over the surface"""
        h, P, f = s.h, s.P, s.h.f
        def slide(D): return h.around_eyes(_on(h, P + D)) - P if False else D
        cheek = np.zeros_like(P)
        for sg in (1, -1): g = np.exp(-(np.linalg.norm((P - [sg * .27, -.36, -.215]) / [.13, .2, .095], axis=1)) ** 2); cheek += g[:, None] * [sg * .010, -.012, .022]
        s.K['smile'] = s.K['smile'] + cheek
        for x, sg in (('L', 1), ('R', -1)):
            c = np.array([sg * f['brow_x'], -.40, f['brow_z']]); q = (P - c) / [.20, .3, .105]; g = np.exp(-(q ** 2).sum(1)) * (P[:, 1] < 0); inn = smoothstep(.12, -.12, sg * (P[:, 0] - c[0])); N = h.normal(P)
            for k, v in (('up', g[:, None] * [0, 0, .055]), ('in', (g * inn)[:, None] * [0, 0, .062] + (g * (1 - inn))[:, None] * [0, 0, -.012]), ('down', (g * inn)[:, None] * [-sg * .012, 0, -.050] + (g * (1 - inn))[:, None] * [0, 0, -.004])):
                s.K[f'brow{x}_{k}'] = v - N * (v * N).sum(1)[:, None]
            e, X, F, Z = h.eyes[x]; k, a = h.eye_q(P, x); g = smoothstep(1.75, 1.0, k) * smoothstep(.25, -.75, np.sin(a)); t = np.radians(15.) * g; q = P - e; z, y = q @ Z, q @ F; q2 = q + np.outer(z * np.cos(t) + y * np.sin(t) - z, Z) + np.outer(y * np.cos(t) - z * np.sin(t) - y, F); s.K['squint' + x] = q2 - q
        s.K['nose_up'] = np.exp(-(np.linalg.norm(P - h.nose, axis=1) / .05) ** 2)[:, None] * [0, 0, .012]

    def _add(s, P, F, K=None, inside=0.):
        n = len(s.P); s.P = np.concatenate([s.P, P]); s.F += [[v + n if v >= 0 else -v - 1 for v in q] for q in F]; s.inside = np.r_[s.inside, np.broadcast_to(inside, (len(P),))]
        for k in s.K: s.K[k] = np.concatenate([s.K[k], np.zeros_like(P) if K is None or k not in K else K[k]])
        return np.arange(n, n + len(P))

    def _strip(s, rings, loop, inside, cap=False, keys=None):
        """rings of points that carry a loop on into the head"""
        prev = loop; m = len(loop)
        for j, (R, ins) in enumerate(zip(rings, inside)):
            i = s._add(R, [], None if keys is None else {k: v[j] for k, v in keys.items()}, ins); s.F += [[int(prev[a]), int(prev[(a + 1) % m]), int(i[(a + 1) % m]), int(i[a])] for a in range(m)]; prev = i
        if cap: c = s._add(s.P[prev].mean(0)[None], [], {k: v[prev].mean(0)[None] for k, v in s.K.items()}, inside[-1]); s.F += [[int(prev[a]), int(prev[(a + 1) % m]), int(c[0])] for a in range(m)]

    def _rolls(s):
        h = s.h; r = h.f['eye_r']; s.rim = {}
        for x in 'LR':                             # the edge of the eye opening turns in with a round lip
            l = s.loop[x]; e = h.eyes[x][0]; P = s.P[l]; u = unit(P - e); c = unit((P - e).mean(0)); t = unit(c - u * (u @ c)[:, None]); s.rim[x] = P.copy(); lip = .030 * r
            s._strip([e + unit(u + t * a) * (b * r) for a, b in ((.018, 1.072), (.022, 1.055), (.010, 1.030), (-.06, .99))], l, [.12, .30, .4, .4])
        # the mouth: a soft bag behind the lips, one for every outline
        l = s.loop['M']; th = s.th[l]; c0 = s.mc
        def bag(E, m):
            C = E.mean(0); out = [E + (C - E) * [0.02, 0, .02] + [0, .012, 0], E + [0, .035, 0] + (E - C) * [.10, 0, .10], E + [0, .080, 0] + (E - C) * [.05, 0, .10], (E - C) * [.6, .3, .6] + C + [0, .125, 0]]
            for q in out: q[:, 1] = np.maximum(q[:, 1], -.60)
            return out
        R = bag(s.P[l], None); Ks = {k: [b - a for a, b in zip(R, bag(s.P[l] + s.K[k][l], None))] for k in s.M if k != 'rest'}; s._strip(R, l, [.55, .9, 1., 1.], True, Ks)

    def _ears(s):
        f = s.h.f; s.ear = {}
        if not f['ear']: return
        L, W = f['ear_len'], f['ear_w'] / 2; na = 28; pointed = f['ear'] == 'elf'
        t = np.linspace(0, 1, 22); t = 1 - (1 - t) ** 1.35
        w = W * (np.sin(np.pi * np.clip(.20 + .80 * t, 0, 1)) ** .80 * (1 - .30 * t) * 1.18 if pointed else np.sqrt(np.clip(1 - ((t - .36) / .64) ** 2, 0, 1)) * 1.0); w = np.maximum(w, .0045)
        th = .030 * (1 - .62 * t) if pointed else .034 * np.sqrt(np.clip(1.02 - ((t - .3) / .72) ** 2, .02, 1)); th = np.minimum(th, w * .9)
        a = np.linspace(0, 2 * math.pi, na, endpoint=False)
        for x, sg in (('L', 1), ('R', -1)):
            up, bk = math.radians(f['ear_up']), math.radians(f['ear_back']); D = np.array([math.cos(up) * math.cos(bk), math.cos(up) * math.sin(bk), math.sin(up)]); S = unit(np.array([-math.sin(up), 0, math.cos(up)])); S = unit(S - D * (S @ D)); Fr = np.cross(S, D); Fr = Fr if Fr[1] < 0 else -Fr       # Fr: the open side, forwards
            base_ = np.array([f['w'] / 2 * .90, f['ear_y'], f['ear_z']]); R, dish = [], []
            for i in range(len(t)):
                v, q = np.cos(a) * w[i], np.sin(a); fr = q > 0; hollow = np.where(fr, 1 - (v / w[i]) ** 2, 0) ** 1.0 * smoothstep(0.02, .3, t[i]) * smoothstep(1., .72, t[i]); n = np.where(fr, th[i] * np.abs(q) ** .6 - hollow * th[i] * 1.5, -th[i] * np.abs(q) ** .8)
                c = base_ + D * L * t[i] + S * (.030 * math.sin(t[i] * 2.4) if pointed else 0) + np.array([0, .035 * t[i] ** 2, 0]) * (1 if pointed else 0); R.append(c + v[:, None] * S + n[:, None] * Fr); dish.append(hollow)
            R = np.concatenate(R); R[:, 0] *= sg; m = len(t); F = [[i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j] for i in range(m - 1) for j in range(na)] + [[(m - 1) * na + j for j in range(na)]]
            vol = 0.
            c0 = R.mean(0)
            for q in F[:-1]: n = np.cross(R[q[1]] - R[q[0]], R[q[2]] - R[q[0]]); vol += n @ (R[q].mean(0) - R[(q[0] // na) * na:(q[0] // na) * na + na].mean(0))
            if vol < 0: F = [q[::-1] for q in F]
            s.ear[x] = s._add(R, F), np.concatenate(dish)


def _on(h, P): u = unit(P); return u * h.radius(u)[:, None]


# ---------------------------------------------------------------- the body

class Frame:
    """joints and skinning transforms of the new proportions: what base.Deform is for the older bodies"""
    def __init__(s, B, V, p):
        b = s.b = B.base(); s.V = V; s.p = p; h = p['height']; J = {k: V[np.array(v)].mean(0) for k, v in b.sk['joints'].items()}; n = len(b.order); ix = b.idx
        s.H0 = np.array([J[b.sk['bones'][q]['head']] for q in b.order]); s.T0 = np.array([J[b.sk['bones'][q]['tail']] for q in b.order]); H0, T0 = s.H0, s.T0; s.S = np.zeros((n, 3, 3)); s.H = np.zeros((n, 3))
        hd = set(B._desc(b, 'head')); hands = {x: set(B._desc(b, 'wrist.' + x)) for x in 'LR'}; feet = {x: set(B._desc(b, 'foot.' + x)) for x in 'LR'}; s.headi = sorted(hd)
        ln = lambda a, c: np.linalg.norm(H0[ix[c]] - H0[ix[a]]); up, fo = ln('upperarm01.L', 'lowerarm01.L'), ln('lowerarm01.L', 'wrist.L'); chin = h * (1 - p['head']); neck_z = chin - h * (.006 + p['neck']); sh_z = chin - h * p['shoulder_drop']; hz = h * p['hip']
        tl = (neck_z - hz) / (H0[ix['neck01']][2] - H0[ix['upperleg01.L']][2]); cl = (h * p['shoulder_x']) / H0[ix['upperarm01.L']][0]; leg = (hz - h * p['ankle']) / (H0[ix['upperleg01.L']][2] - H0[ix['foot.L']][2]); raw_hand = ln('wrist.L', 'finger3-1.L') + np.linalg.norm(T0[ix['finger3-3.L']] - H0[ix['finger3-1.L']])
        A = {}
        for x in 'LR':                             # hands: shorter, much wider and thicker
            k, i2, i5, w = H0[ix['finger3-1.' + x]], H0[ix['finger2-1.' + x]], H0[ix['finger5-1.' + x]], H0[ix['wrist.' + x]]; y = unit(k - w); X = unit((i2 - i5) - y * ((i2 - i5) @ y)); z = np.cross(X, y); g = h * p['hand'] / raw_hand; A[x] = g * (np.outer(y, y) + p['hand_w'] * np.outer(X, X) + p['hand_w'] * 1.15 * np.outer(z, z))
        def ax(i, th, l): a = unit(T0[i] - H0[i]); return th * np.eye(3) + (l - th) * np.outer(a, a)
        for i, nm in enumerate(b.order):
            r, x = nm.split('.')[0], nm[-1]
            if i in hd: M = np.eye(3) * h * p['head'] / .235
            elif r.startswith('neck'): M = np.diag([.62 * h, .62 * h, .4 * h]) / 1.1
            elif r.startswith(('spine', 'breast')): M = np.diag([tl, tl, tl])
            elif r in ('root', 'pelvis'): M = np.diag([h * p['hip_x'] / H0[ix['upperleg01.L']][0], tl, 1.])
            elif r in ('clavicle', 'shoulder01'): M = np.diag([cl, tl, 1.])
            elif r.startswith('upperarm'): M = ax(i, tl, h * p['arm'] * (1 - p['fore']) / up)
            elif r.startswith('lowerarm'): M = ax(i, tl, h * p['arm'] * p['fore'] / fo)
            elif r.startswith(('upperleg', 'lowerleg')): M = np.diag([.35 * leg / .28 * .62 + p['stance'], leg, leg])
            elif r.startswith('finger1'): M = A[x] * .92
            elif r.startswith('finger'): M = p['finger_len'] * A[x]
            elif i in hands.get(x, ()): M = A[x]
            elif i in feet.get(x, ()): M = np.eye(3) * p['foot'] * h * .62
            else: M = np.eye(3)
            s.S[i] = M
        s.S[ix['root']] = np.diag([1, 1, 1.]) * tl
        for i, pa in enumerate(b.parent): s.H[i] = H0[i] if pa < 0 else s.H[pa] + s.S[pa] @ (H0[i] - H0[pa])
        d = np.array([0, 0, hz - s.H[ix['upperleg01.L']][2]]); s.H += d
        dn = neck_z - s.H[ix['neck01']][2]                                                    # spread what is missing over the spine
        zz = np.clip((s.H[:, 2] - hz) / max(1e-6, s.H[ix['neck01']][2] - hz), 0, 1); own = np.array([nm.startswith(('spine', 'breast', 'neck')) or i in hd for i, nm in enumerate(b.order)]); s.H[own, 2] += dn * zz[own]
        for x in 'LR':                             # shoulders at the wanted height
            i = ix['upperarm01.' + x]; dz = sh_z - s.H[i][2]
            for j in B._desc(b, 'upperarm01.' + x): s.H[j, 2] += dz
            for q, k in (('clavicle.', .35), ('shoulder01.', .8)): s.H[ix[q + x], 2] += dz * k
        for x in 'LR':                             # the fingers fan out a little, so that five can be counted in use
            k = {f: ix[f'finger{f}-1.{x}'] for f in range(2, 6)}; nn = unit(np.cross(s.H[k[2]] - s.H[ix['wrist.' + x]], s.H[k[5]] - s.H[ix['wrist.' + x]])); mid = (s.H[k[2]] + s.H[k[5]]) / 2
            for f, g in ((2, 1.), (3, .25), (4, .40), (5, 1.15)):
                a = math.radians(p['fan'] * g); K_ = np.array([[0, -nn[2], nn[1]], [nn[2], 0, -nn[0]], [-nn[1], nn[0], 0]]); R_ = np.eye(3) + math.sin(a) * K_ + (1 - math.cos(a)) * K_ @ K_; o = s.H[k[f]].copy(); d = s.S[k[f]] @ (T0[k[f]] - H0[k[f]])
                if (R_ @ d) @ (o - mid) < d @ (o - mid): R_ = R_.T
                for j in B._desc(b, f'finger{f}-1.{x}'): s.H[j] = o + R_ @ (s.H[j] - o); s.S[j] = R_ @ s.S[j]
        s.off = s.H - np.einsum('nij,nj->ni', s.S, H0); s.T = s.H + np.einsum('nij,nj->ni', s.S, T0 - H0)
        for x in 'LR': s.T[ix['shoulder01.' + x]] = s.H[ix['upperarm01.' + x]]; s.T[ix['clavicle.' + x]] = s.H[ix['shoulder01.' + x]]
        # the neck is short and ends inside the head
        H_ = h * p['head']; s.pivot = np.array([0, .035 * H_, chin + .10 * H_]); a = s.H[ix['neck01']].copy(); a[:2] = 0, .02 * H_
        for k, q in enumerate(('neck01', 'neck02', 'neck03')): s.H[ix[q]] = a + (s.pivot - a) * k / 3; s.T[ix[q]] = a + (s.pivot - a) * (k + 1) / 3
        s.T[ix['spine01']] = s.H[ix['neck01']]; s.centre = np.array([0, -.015 * H_, chin + .5 * H_]); s.HH = H_
        tor = [ix[q] for q in b.order if q.startswith(('spine', 'root', 'pelvis', 'breast'))]; s.torso_mask = lambda W: W[:, tor].sum(1); s.scale = 1.; s.z0 = 0.; s.hipz = hz; s.chestz = s.H[ix['spine01']][2]

    def lbs(s, P, W): return np.einsum('nb,bij,nj->ni', W, s.S, P, optimize=True) + W @ s.off
    def at(s, P): return P


def _tube(P, J, R, tip=False):
    """points pushed out (or in) to a pipe along the joints J; R(t) the radius at t metres; tip: closed with a round end"""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]; best = np.full(len(P), 1e9); foot = np.zeros_like(P); t = np.zeros(len(P)); D = np.zeros_like(P)
    for i in range(len(J) - 1):
        d = J[i + 1] - J[i]; l = np.linalg.norm(d); d = d / l; u = (P - J[i]) @ d; u = np.clip(u, -9 if i == 0 else 0, 9 if i == len(J) - 2 else l); f = J[i] + u[:, None] * d; q = np.linalg.norm(P - f, axis=1); m = q < best - 1e-9; best[m] = q[m]; foot[m] = f[m]; t[m] = L[i] + u[m]; D[m] = d
    out = (P - foot) / np.maximum(best, 1e-6)[:, None]; want = R(t)
    if tip:                                        # the end closes like a ball
        e = L[-1]; w = R(np.array([e]))[0]; k = t - (e - w); top = max(w, k.max(initial=0.)); a = np.clip(k / top, 0, 1) * math.pi / 2; m = k > 0; want = np.where(m, w * np.cos(a), want); foot = foot + D * np.where(m, w * np.sin(a) - k, 0)[:, None]
    return foot + out * want[:, None], t


BEAN = ((-.30, .45), (-.16, .74), (-.02, .93), (.15, 1.), (.35, .985), (.55, .90), (.75, .80), (.90, .64), (1.0, .46), (1.12, .36), (1.5, .34))


def body_points(B, D):
    """MakeHuman's body on the new joints, then pushed onto a pear and soft tubes"""
    b, p = D.b, D.p; h = p['height']; ix = b.idx; hi = D.headi; W = b.Ws.copy(); W[:, ix['neck03']] += W[:, hi].sum(1); W[:, hi] = 0; X = D.lbs(D.V, W); S = B._smoother(b.A); hw = B._sumw(b, b.W, 'head'); body = np.arange(len(X)) < b.nbody; J = lambda n, t=False: (D.T if t else D.H)[ix[n]]
    hands = B._sumw(b, b.W, 'wrist.L', 'wrist.R'); feet = B._sumw(b, b.W, 'foot.L', 'foot.R'); tor = D.torso_mask(b.W); nk = B._sumw(b, b.W, 'neck01'); sh = B._sumw(b, b.W, 'clavicle.L', 'clavicle.R') - B._sumw(b, b.W, 'upperarm01.L', 'upperarm01.R')
    def shape(X, k=1.):
        X = X.copy(); hz, nz = D.hipz, J('neck01')[2]; bean = np.array(p['bean'] or BEAN)
        if p['bean'] is None: bean[5:9, 1] *= np.array([.96, .93, .97, 1.]) * (p['chest'] / .74)
        v = (X[:, 2] - hz) / (nz - hz); w = np.interp(v, bean[:, 0], bean[:, 1]); yc = J('spine04')[1] * 0 + .012 * h - p['belly_front'] * h * np.exp(-((v - .25) / .38) ** 2); q = X[:, :2] - np.stack([0 * yc, yc], 1); rw, rd = p['belly_w'] * h * w, p['belly_d'] * h * w * np.where(q[:, 1] > 0, .86, 1.); c = np.hypot(q[:, 0] / rw, q[:, 1] / rd)
        m = np.clip(tor + sh + nk, 0, 1) * (hw <= .5) * smoothstep(-.55, -.12, v); g = (1 / np.maximum(c, 1e-6) - 1) * m * k; X[:, :2] += q * g[:, None]
        for x in 'LR':
            m = np.clip(B._sumw(b, b.W, 'upperarm01.' + x) - B._sumw(b, b.W, 'wrist.' + x), 0, 1) ** 1.5; a = np.array([J('upperarm01.' + x), J('lowerarm01.' + x), J('wrist.' + x)]); L = h * p['arm']; Y, t = _tube(X, a, lambda t: h * np.interp(t / L, [-.1, .12, .34, .5, .8, 1.], [p['arm_r'] * 1.14, p['arm_r'] * 1.16, p['arm_r'] * 1.10, p['arm_r'], p['arm_r'] * .84 + p['wrist_r'] * .10, p['wrist_r']])); X += (Y - X) * (m * k)[:, None]
            m = np.clip(B._sumw(b, b.W, 'upperleg01.' + x) - B._sumw(b, b.W, 'foot.' + x), 0, 1) ** 1.5; a = np.array([J('upperleg01.' + x), J('lowerleg01.' + x), J('foot.' + x)]); L = D.hipz - h * p['ankle']; Y, t = _tube(X, a, lambda t: h * np.interp(t / L, [-.1, .3, 1.], [p['leg_r'] * 1.05, p['leg_r'], p['shin_r']])); X += (Y - X) * (m * k)[:, None]
        return X
    X = shape(X); soft = body * np.clip(1 - 1.2 * hands - feet * .8, 0, 1) * (hw < .5)
    for i in range(3):
        for _ in range(9): X = X + (S @ X - X) * (.6 * soft)[:, None]
        X = shape(X, .55 if i < 2 else .25)
    for _ in range(4): X = X + (S @ X - X) * (.5 * soft)[:, None]
    return X


# ---------------------------------------------------------------- hands: a blended surface of fat capsules, from above the elbow to the fingertips

class Hand:
    """the left forearm and hand in rest pose (mirror x for the right); .P .F .W"""
    def __init__(s, B, D, h, p, step=None):
        step = step or .0034 * h
        b = D.b; ix = b.idx; J = lambda n, t=False: (D.T if t else D.H)[ix[n + '.L']].copy(); s.ix = ix; r = p['finger_r'] * h; w = J('wrist'); kn = [J(f'finger{f}-1') for f in range(1, 6)]; el = J('lowerarm01'); sh = J('upperarm01')
        s.fr = np.array([1.12, 1., 1.02, 1., .90]) * r; s.fing = []
        for f in range(1, 6):
            a = np.array([J(f'finger{f}-{j}') for j in (1, 2, 3)] + [J(f'finger{f}-3', True)]); s.fing.append(a)
        ar, wr = p['arm_r'] * h * .99, p['wrist_r'] * h; k5 = np.array([q[0] for q in s.fing]); y = unit(k5[2] - w); s.prims = []        # (points, radii, blend)
        s.prims.append((np.array([el + (sh - el) * .40, el, w, w + y * .3 * np.linalg.norm(k5[2] - w)]), np.array([ar, ar, wr, wr * .92]), 0.))
        pr = p['palm_r'] * r
        for i in (1, 2, 3, 4): s.prims.append((np.array([w * .75 + k5[i] * .25, k5[i]]), np.array([pr * 1.18, pr]), 1.5 * r))
        s.prims.append((np.array([w * .8 + k5[0] * .2, k5[0], s.fing[0][1]]), np.array([pr * 1.05, pr * 1.18, s.fr[0]]), 1.4 * r))
        n = np.cross(k5[1] - w, k5[4] - w) * -1; n = unit(n); s.prims.append((np.array([w * .55 + k5[2] * .25 + k5[4] * .2 + n * r * .15, w * .45 + k5[2] * .55 + n * r * .15]), np.array([pr * 1.15, pr * 1.10]), 1.5 * r))
        for i, a in enumerate(s.fing): d = unit(a[3] - a[2]); s.prims.append((np.r_[a[:3], [a[3] + d * s.fr[i] * .12]], s.fr[i] * np.array([1.0, 1.04, 1.02, .97]), .22 * r))
        X, F = surface_net(s.sdf, *s.box(unit(w - el), n, step), step); s.P, s.F = X, F; s._weights(B, D, h, p)
    def box(s, y, n, step):
        x = unit(np.cross(y, n)); n = np.cross(x, y); R = np.stack([x, y, n], 1); q = np.concatenate([a @ R + r[:, None] * sg for a, r, _ in s.prims for sg in (1, -1)]); return R, q.min(0) - 3 * step, q.max(0) + 3 * step
    def sdf(s, P):
        out = None
        for a, r, k in s.prims:
            d = np.full(len(P), 9.)
            for i in range(len(a) - 1): v = a[i + 1] - a[i]; t = np.clip((P - a[i]) @ v / (v @ v), 0, 1); d = np.minimum(d, np.linalg.norm(P - a[i] - t[:, None] * v, axis=1) - (r[i] + (r[i + 1] - r[i]) * t))
            if out is None: out = d
            else: h = np.clip(.5 + .5 * (out - d) / k, 0, 1); out = out * (1 - h) + d * h - k * h * (1 - h)
        return out
    def normal(s, P, e=4e-4): return unit(np.stack([s.sdf(P + d) - s.sdf(P - d) for d in np.eye(3) * e], 1))
    def onto(s, P):
        P = P.copy()
        for _ in range(8): P = P - s.normal(P) * (s.sdf(P) * .9)[:, None]
        return P
    def _weights(s, B, D, h, p):
        P, ix = s.P, s.ix; W = np.zeros((len(P), len(D.b.order)), np.float32); w = D.H[ix['wrist.L']]; el = D.H[ix['lowerarm01.L']]; sh = D.H[ix['upperarm01.L']]; y = w - el; L = np.linalg.norm(y); y = y / L; rw = p['wrist_r'] * h; ra = p['arm_r'] * h
        t = (P - w) @ y; hand = smoothstep(-.9 * rw, .7 * rw, t); be = (P - el) @ unit(y + unit(el - sh)); fore = smoothstep(-.9 * ra, .9 * ra, be); q = smoothstep(.1, .9, ((P - el) @ y) / L)
        best = np.full(len(P), 9.); own = np.zeros(len(P), int); al = np.zeros(len(P)); cum = []
        for i, a in enumerate(s.fing):
            l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; cum.append(l); bd = np.full(len(P), 9.); bt = np.zeros(len(P))
            for j in range(3): v = a[j + 1] - a[j]; ln = np.linalg.norm(v); u = (P - a[j]) @ v / ln; uc = np.clip(u, -9 if j == 0 else 0, 9 if j == 2 else ln); d = np.linalg.norm(P - a[j] - uc[:, None] * v / ln, axis=1); m = d < bd - 1e-9; bd[m] = d[m]; bt[m] = l[j] + uc[m]
            # behind the knuckle only the palm counts; the thumb's hold on the palm is weak
            bd = bd - s.fr[i] + np.maximum(0, -bt) * (.4 if i else .9); m = bd < best; best[m], own[m], al[m] = bd[m], i, bt[m]
        c = np.zeros((len(P), 4)); r = s.fr[own]; l = np.array(cum)[own]; j1, j2, j3 = (smoothstep(l[:, j] - (.9 if j else 1.0) * r, l[:, j] + (.9 if j else .8) * r, al) for j in range(3)); near = smoothstep(2.2 * r, .8 * r, best); j1 = j1 * near; f = np.stack([j1 * (1 - j2), j1 * j2 * (1 - j3), j1 * j2 * j3], 1) * hand[:, None]
        W[:, ix['upperarm02.L']] = 1 - fore; W[:, ix['lowerarm01.L']] = fore * (1 - hand) * (1 - q); W[:, ix['lowerarm02.L']] = fore * (1 - hand) * q; W[:, ix['wrist.L']] = hand - f.sum(1)
        for i in range(5):
            for j in range(3): W[own == i, ix[f'finger{i + 1}-{j + 1}.L']] = f[own == i, j]
        W[W < .004] = 0; s.W = W / W.sum(1, keepdims=True); s.own, s.al, s.cum, s.handw = own, al, cum, hand
    def mirrored(s, b):
        m = np.array([b.idx[n[:-1] + ('R' if n.endswith('.L') else 'L')] if n.endswith(('.L', '.R')) else i for i, n in enumerate(b.order)]); return s.P * [-1, 1, 1], [q[::-1] for q in s.F], s.W[:, m]


def surface_net(f, R, lo, hi, step):
    """a smooth quad mesh of f = 0 on a grid in the axes R (columns)"""
    n = np.ceil((hi - lo) / step).astype(int) + 1; g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3); X = (lo + g * step) @ R.T; V = np.concatenate([f(X[i:i + 200000]) for i in range(0, len(X), 200000)]).reshape(n); I = V < 0; c = tuple(k - 1 for k in n); acc = np.zeros(c + (3,)); cnt = np.zeros(c); G = np.stack(np.meshgrid(*[np.arange(k) for k in c], indexing='ij'), -1)
    off = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for ax in range(3):
        o1, o2 = [k for k in range(3) if k != ax]
        for u, v in off:
            a = [slice(None)] * 3; a[ax] = slice(0, n[ax] - 1); a[o1] = slice(u, n[o1] - 1 + u); a[o2] = slice(v, n[o2] - 1 + v); e = list(a); e[ax] = slice(1, n[ax]); va, vb = V[tuple(a)], V[tuple(e)]; m = (va < 0) != (vb < 0); t = np.where(m, va / np.where(m, va - vb, 1), 0); q = np.zeros(c + (3,)); q[..., ax] = t; q[..., o1] = u; q[..., o2] = v; acc += q * m[..., None]; cnt += m
    use = cnt > 0; idx = np.full(c, -1); idx[use] = np.arange(use.sum()); P = (lo + (G[use] + acc[use] / cnt[use][:, None]) * step) @ R.T; F = []
    for ax in range(3):
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3; a = [slice(None)] * 3; a[ax] = slice(0, n[ax] - 1); a[o1] = slice(1, n[o1] - 1); a[o2] = slice(1, n[o2] - 1); e = list(a); e[ax] = slice(1, n[ax]); A, E = I[tuple(a)], I[tuple(e)]
        for m, flip in ((A & ~E, False), (~A & E, True)):
            w = np.argwhere(m); w[:, o1] += 1; w[:, o2] += 1; q = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)): k = w.copy(); k[:, o1] -= u; k[:, o2] -= v; q.append(idx[k[:, 0], k[:, 1], k[:, 2]])
            q = np.stack(q, 1); F.append(q[:, ::-1] if flip else q)
    F = np.concatenate(F); e = 3e-4
    for _ in range(3): N = unit(np.stack([f(P + d) - f(P - d) for d in np.eye(3) * e], 1)); P = P - N * f(P)[:, None]
    return P, F.tolist()


# ---------------------------------------------------------------- putting a character together

OLD_WORDS = ('neck_len', 'torso_len')


def build(B, name, shape, prop, face, skin, eyes, keys, nails, line=None):
    b = B.base(); nb = b.nbody; bad = set(prop) - set(BODY) - set(B.PROPORTIONS)
    if bad: raise KeyError(f'unknown proportions {bad}')
    p = {**BODY, 'height': 1.10, **{k: v for k, v in prop.items() if k in BODY or k == 'height'}}
    if p['head'] > .9: p['head'] = BODY['head']                       # a number meant for the older bodies
    if p['foot'] > 1.01 and 'hand' in prop and prop['hand'] > .5: p['foot'] = 1.
    if p['hand'] > .5: p['hand'] = BODY['hand']
    V = B.shape_points({k: v for k, v in shape.items() if k in ('gender', 'age', 'weight', 'ethnic')} if shape else {}); V = B.shape_points(dict(gender=.5, age=.4))
    h_ = p['height']
    for _ in range(2):                                                # the soles end up on the floor and the crown at the given height
        D = Frame(B, V, p); X = body_points(B, D); low = X[:nb][B._sumw(b, b.W, 'head')[:nb] < .5, 2].min(); p = {**p, 'height': p['height'] + h_ - (p['height'] - low)} if _ == 0 else p
    h = Head(face); H, C = D.HH, D.centre; f = h.f
    zt = h.radius(np.array([[0, 0, 1.], [0, 0, -1.]])); z = np.linspace(-1, 1, 41); lo = -zt[1]; hi = zt[0]; u = unit(np.stack([0 * z, np.full(41, -.35) * (1 - z * z) ** .5, z], 1)); q = u * h.radius(u)[:, None]; lo, hi = min(lo, q[:, 2].min()), max(hi, q[:, 2].max()); k = H / (hi - lo); C = C + [0, 0, -H / 2 - lo * k]; D.k, D.C = k, C          # the head fills its height exactly
    put = lambda q: q * k + C
    m = Mesh(h)
    # MakeHuman's head points follow on the new skin
    hw = B._sumw(b, b.W, 'head'); q = (V - [0, -.045, .680]) / [.075, .102, .105]; g = put(_on(h, q)); w = (hw > .5)[:, None]; X = X * (1 - w) + g * w
    top = C[2] - .5 * H + .085 * H; nkp = (hw <= .5) & (b.Ws[:, [b.idx['neck02'], b.idx['neck03'], b.idx['head']]].sum(1) > .5); X[nkp, 2] = np.minimum(X[nkp, 2], top)
    hd = Hand(B, D, p['height'], p); wrl = B._sumw(b, b.W, 'wrist.L') > .5; wrr = B._sumw(b, b.W, 'wrist.R') > .5; X[wrl] = hd.onto(X[wrl]); X[wrr] = hd.onto(X[wrr] * [-1, 1, 1]) * [-1, 1, 1]
    M = put(m.P); n0 = len(X); n1 = n0 + len(M); PR, FR, WR = hd.mirrored(b); P = np.concatenate([X, M, hd.P, PR]); s = P[:, 2]; feet = P[:nb, 2].min(); P[:, 2] -= 0.
    c = B.Character(name); c.cute = True; c.head, c.hmesh = h, m; c.first = n0; c.hand0 = n1; c.hand = hd; hf = [[v + n1 for v in q] for q in hd.F] + [[v + n1 + len(hd.P) for v in q] for q in FR]; c.P = P; c.V0 = V; c.D = D; D.H, D.T = D.H.copy(), D.T.copy(); ix = b.idx
    zmin = X[:nb][hw[:nb] < .5, 2].min(); c.P[:, 2] -= zmin; D.H[:, 2] -= zmin; D.T[:, 2] -= zmin; C = C - [0, 0, zmin]; D.C = C      # soles on the floor
    put = lambda q: np.asarray(q) * k + C; c.put = put; c.k = k
    # joints of the head
    Hd = D.H; hd0 = D.H[ix['head']].copy(); D.H[ix['head']] = D.pivot - [0, 0, zmin]; D.T[ix['head']] = put([0, 0, .42]); mz = f['mouth_z']; mp = h.front(np.array([[0, mz], [0, -.40]]))
    for i in D.headi[1:]:
        for A in (D.H, D.T): j = (D.H0 if A is D.H else D.T0)[i]; q = (j - [0, -.045, .680]) / [.075, .102, .105]; r = np.linalg.norm(q); A[i] = put(unit(q[None])[0] * h.radius(unit(q[None]))[0] * min(r, 1.) * .97)
    D.H[ix['jaw']], D.T[ix['jaw']] = put([0, -.02, -.20]), put(mp[1]); D.T[ix['oris05']] = put(mp[0]); D.H[ix['oris05']] = put(mp[0] + [0, .03, 0]); r = f['eye_r']
    for x in 'LR':
        e = h.eyes[x][0]
        for n, a in (('eye.', 0), ('orbicularis03.', 25), ('orbicularis04.', -25)): D.H[ix[n + x]] = put(e); D.T[ix[n + x]] = put(e + r * np.array([0, -math.cos(math.radians(a)), math.sin(math.radians(a))]))
        D.H[ix['special05.' + x]], D.T[ix['special05.' + x]] = put(e + [0, .1, 0]), put(e)
    W = np.zeros((len(P), len(b.order)), np.float32); W[:n0] = b.W; hs = hw > .5; W[:n0][hs] = 0; W[:n0][hs, ix['head']] = 1; W[n0:n1, ix['head']] = 1; W[n1:] = np.concatenate([hd.W, WR]); c.W = W
    nk = [ix[q] for q in ('neck01', 'neck02', 'neck03')]; hv = [i for i in D.headi if i != ix['head']]; t = W[:n0][:, hv].sum(1); W[:n0][:, hv] = 0; W[:n0, ix['head']] += t
    leg = [i for i, q in enumerate(b.order) if q.startswith(('upperleg', 'lowerleg', 'foot', 'toe'))]; tt = (D.H[ix['upperleg01.L']][2] - P[:n0, 2]) / (D.H[ix['upperleg01.L']][2] - D.H[ix['foot.L']][2]); have = W[:n0][:, leg].sum(1); arms = W[:n0][:, [i for i, q in enumerate(b.order) if q.startswith(('clavicle', 'shoulder', 'upperarm', 'lowerarm', 'wrist', 'finger', 'metacarpal'))]].sum(1)
    want = np.maximum(have, smoothstep(.04, .30, tt)) * (arms < .05) * (np.abs(P[:n0, 0]) > .002 * p['height']); q = (want > have + 1e-4); a = np.zeros((n0, len(b.order)), np.float32); a[:, leg] = W[:n0][:, leg]
    for sg, x in ((1, 'L'), (-1, 'R')): m_ = q & (have < .02) & (P[:n0, 0] * sg > 0); a[m_] = 0; a[m_, ix['upperleg01.' + x]] = 1
    a /= np.maximum(a.sum(1, keepdims=True), 1e-6); rest_ = W[:n0].copy(); rest_[:, leg] = 0; rest_ /= np.maximum(rest_.sum(1, keepdims=True), 1e-6); W[:n0][q] = (a * want[:, None] + rest_ * (1 - want[:, None]))[q]
    D.eye_r0 = r * k; D.p = {**B.PROPORTIONS, 'height': p['height'], 'head': k / .235 * .235 * 1. / 1., 'hand': 1.2, 'eyes': 1., 'muzzle': 0.}
    c.scale = p['height'] / 1.7; D.p['head'] = k / .235 / c.scale * 1.; D.p['hand'] = p['hand'] * p['height'] / .19 / c.scale; D.scale = c.scale; c.p = D.p; c.dims = p; c.H, c.T = D.H, D.T
    c.gone = np.zeros(len(P), bool); c.HH = H; c.eye_r = r * k * 1.
    bf = [b.F[i] for i in b.faces['body']]; c.N = B.normals(c.P, bf); mf = [[v + n0 for v in q] for q in m.F]; mf = mf + hf; Nm = B.normals(c.P, mf); c.N[n0:] = Nm[n0:]; gh = np.nonzero(hs[:nb])[0]; u = (c.P[gh] - C) / k; c.N[gh] = h.normal(u)
    fa = B._sumw(b, b.W, 'lowerarm01.L', 'lowerarm01.R'); fz = [b.F[i] for i in b.faces['body'] if hw[b.F[i]].max() <= .5 and fa[b.F[i]].min() < .5]; c.body_faces = fz + mf
    c.palm_n = {}
    for x in 'LR': a, e, w_ = c.j('finger2-1.' + x), c.j('finger5-1.' + x), c.j('wrist.' + x); n = np.cross(a - w_, e - w_) * (-1 if x == 'L' else 1); c.palm_n[x] = n / np.linalg.norm(n)
    c.K = {}
    if keys:
        d, i = cKDTree(m.P[:m.nskin]).query((c.P[:n0][hs] - C) / k, k=4); w = 1 / (d + 1e-3); w /= w.sum(1, keepdims=True)
        for q, v in m.K.items(): a = np.zeros_like(P); a[n0:n1] = v * k; a[:n0][hs] = (v[i] * w[..., None]).sum(1) * k; c.K[q] = a
    B._armature(c); _skin(B, c, skin); _parts(B, c, eyes); c.line_mat = line or B.simple('smileline', (.16, .030, .022), .55); _mouth_line(B, c); B._meta(c); _meta(B, c)
    if nails and nails is not True: B.finger_nails(c, nails, .8)      # soft-toy hands have none unless a material is given (varnish)
    return c


def _skin(B, c, mat):
    b = B.base(); n0 = c.first; used = np.unique(np.concatenate([np.array(q) for q in c.body_faces])); mp = np.full(len(c.P), -1); mp[used] = np.arange(len(used)); F = [[int(mp[v]) for v in q] for q in c.body_faces]; I = sp.identity(len(c.P), format='csr')[used]; T = c.masks = masks(B, c); ins = np.zeros(len(c.P)); ins[n0:c.hand0] = c.hmesh.inside
    o = B.make_object(c, 'body', c.P[used], F, I, mat=mat or B.skin(), uv=np.zeros((sum(map(len, F)), 2)), extra=False, attrs={'tint': T[used], 'inside': ins[used], 'pale': c.pale[used]}); a = o.data.attributes.new('base_id', 'INT', 'POINT'); a.data.foreach_set('value', used.astype(np.int32)); c._skin_id = used; o['xmas_role'] = 'body'; c.body = o; m = o.modifiers.new('subd', 'SUBSURF'); m.levels = 0; m.render_levels = 1


def masks(B, c):
    """R blush, G lips (a thin darker line round the mouth, the inside of the lids)"""
    b, h, m = B.base(), c.head, c.hmesh; f = h.f; T = np.zeros((len(c.P), 3)); P = m.P; n0, n1 = c.first, c.hand0; v = np.zeros(len(P)); g = lambda q, r: np.exp(-(((P - q) / r) ** 2).sum(1))
    for sg in (1, -1): q = h.front(np.array([[sg * .310, -.232]]))[0]; v += .92 * f['blush'] * g(q, np.array([.135, .3, .098]))
    v += .85 * g(h.nose, f['nose'] * 1.45); v[m.nskin:] *= m.inside[m.nskin:] < .05
    for x in m.ear: i, d = m.ear[x]; v[i] = .42 + .55 * d
    T[n0:n1, 0] = np.clip(v, 0, 1); d = np.full(len(P), 9.); d[:m.nskin] = m.d; T[n0:n1, 1] = smoothstep(.0085, .002, d) * (P[:, 1] < 0); i = m.inside > 0; T[n0:n1, 1][i] = np.maximum(T[n0:n1, 1][i], .8 * (m.inside[i] >= .5)); T[n0:n1, 0][i] = np.maximum(T[n0:n1, 0][i], np.minimum(1, m.inside[i] * 2.) * (m.inside[i] < .5)); m.inside = np.where(m.inside < .5, 0, m.inside)
    dd, j = cKDTree(P[:m.nskin]).query((c.P[:n0] - c.D.C) / c.k); hs = dd < .03; T[:n0][hs] = T[n0:n1][j[hs]]
    hd = c.hand; l = np.array(hd.cum); end = l[hd.own, 3]; v = .80 * smoothstep(end * .45, end, hd.al) * (hd.handw > .5) * (hd.al > 0) + .42 * hd.handw * np.exp(-((hd.al) / (1.2 * hd.fr[1])) ** 2) * (hd.own > 0); T[n1:, 0] = np.concatenate([v, v])
    for x in 'LR':
        for q in range(1, 6): m = (hd.own == q - 1) & (hd.al > 0); t = hd.fing[q - 1]; c.meta.setdefault('_tip', {})[f'{q}{x}'] = float(((hd.P[m] - t[2]) @ unit(t[3] - t[2])).max())
    q = (P - h.front(np.array([[0, f['mouth_z'] - .012]]))[0]) / [.235, .20, .135]; a = np.zeros(len(c.P)); a[n0:n1] = np.exp(-(np.abs(q) ** 2.6).sum(1)) * (c.hmesh.inside < .05); c.pale = a      # lighter round the mouth, as on the reindeer
    c.nose = c.put(h.nose); return np.clip(T, 0, 1)


EYE_SHARE = .52   # the big eyes turn this much of what eye.L / eye.R do (30 degrees -> 16), so that no look becomes sly
BOW = .33         # how much the edge of a lid drops towards the corners (radians at 90 degrees): half-closed eyes look soft, closed ones happy


def _cap(r, lo, hi, psi=82., n=(30, 44), thick=.040):
    """a lid: a strip of a sphere between two angles about the sideways axis, with a rounded edge at `lo`"""
    e = np.radians(np.r_[np.linspace(lo, lo + np.sign(hi - lo) * 5, 4)[:-1], np.linspace(lo + np.sign(hi - lo) * 5, hi, n[0])]); p = np.radians(np.linspace(-psi, psi, n[1])); R = r * (1 + thick * np.sqrt(np.clip(1 - (1 - np.clip(np.arange(len(e)) / 3., 0, 1)) ** 2, 0, 1)) + .012); E, Q = np.meshgrid(e, p, indexing='ij'); E = E - BOW * (1 - np.cos(Q)) * np.clip(1 - (E - e[0]) / (e[-1] - e[0]), 0, 1); RR = R[:, None]
    P = np.stack([RR * np.sin(Q), -RR * np.cos(Q) * np.cos(E), RR * np.cos(Q) * np.sin(E)], -1).reshape(-1, 3); a, b = E.shape; F = [[i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j] for i in range(a - 1) for j in range(b - 1)]
    k = len(P); In = P[:b] * (.985 / (1.012)); P = np.concatenate([P, In]); F += [[k + j, k + j + 1, j + 1, j] for j in range(b - 1)]
    if hi < lo: F = [q[::-1] for q in F]
    return P, F


MEET = -20.       # elevation at which the lids meet (degrees, as seen from the middle of the eye)
ARC = (-.44, .40)       # the closed eye is a happy arc: height of its corners, and how much its middle lies higher (eye radii)


def add_keys(o, X, keys):
    if not o.data.shape_keys: o.shape_key_add(name='Basis', from_mix=False)
    for q, d in keys.items(): k = o.shape_key_add(name=q, from_mix=False); k.data.foreach_set('co', (X + d).astype(np.float32).ravel()); k.slider_min, k.slider_max, k.value = -1., 2., 0.


def _shut(c, x, P, n, m, upper):
    """how a lid (P about the middle of the eye, n rows of m points, then a row inside) changes its form when it closes: its edge becomes an upward arc, its dome
    half as high, and it runs into the skin round the eye. In the lid's rest position: the bone's turn is taken back out"""
    f = c.head.f; r = c.eye_r; _, X, F, Z = c.head.eyes[x]; al = math.radians(f['lid'] - MEET if upper else f['lid_low'] - MEET - 1.); ca, sa = math.cos(al), math.sin(al)
    def turn(q, s_): z, y = q[:, 2], -q[:, 1]; return np.stack([q[:, 0], -(y * ca + s_ * z * sa), z * ca - s_ * y * sa], 1)      # s_ = 1: down by al
    Q = turn(P, 1); a, b = Q @ X, Q @ Z; row = np.r_[np.repeat(np.arange(n), m), np.zeros(m, int)]; col = np.r_[np.tile(np.arange(m), n), np.arange(m)]; A, B_ = f['eye_w'] * r, f['eye_h'] * r
    ae, be = a[:m], b[:m]; line = ARC[0] * r + ARC[1] * r * (1 - (ae / A) ** 2) + (0 if upper else .07 * r); w = 1 - smoothstep(0, .62, row / (n - 1)); b = b + (np.maximum(line, -B_ * 1.05) - be)[col] * w
    k = np.hypot(a / A, b / B_); th = np.arctan2(b / B_, a / A); R1 = 1.088 * r; dep = lambda u, v, R: np.sqrt(np.maximum(R * R - u * u - v * v, 1e-8)); fr = dep(A * np.cos(th), B_ * np.sin(th), R1); s0 = dep(a, b, R1); fr = fr * smoothstep(.0, 1., k) + .74 * r * (1 - smoothstep(0., 1., k)); flat = fr + .46 * (s0 - fr)
    out = np.where(k < 1, flat, np.minimum(s0, dep(a, b, 1.03 * r + .058 * r * (1 - smoothstep(1., 1.10, k))))); out = out - (0 if upper else .030 * r) - np.r_[np.zeros(n * m), np.full(m, .035 * r)]
    return turn(a[:, None] * X + b[:, None] * Z + out[:, None] * F, -1) - P


def _parts(B, c, eyes):
    """eyeballs, lids, teeth, tongue"""
    b, h, m = B.base(), c.head, c.hmesh; f, k = h.f, c.k; r = f['eye_r'] * k; em = eyes if isinstance(eyes, bpy.types.Material) else eye_mat(B, **{**dict(size=f['iris'], pupil=f['pupil']), **(eyes or {})}); Ps, Fs, Ws, U = [], [], [], []; n0 = 0; na, nr = 56, 36
    for x in 'LR':
        ctr = c.j('eye.' + x); th = math.pi * (np.linspace(0, 1, nr) ** 1.25); t, a = np.meshgrid(th, np.linspace(0, 2 * math.pi, na, endpoint=False), indexing='ij'); Q = np.stack([np.sin(t) * np.cos(a), -np.cos(t), np.sin(t) * np.sin(a)], -1).reshape(-1, 3) * r * .992 + ctr
        Fs += [[n0 + v for v in (i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j)] for i in range(nr - 1) for j in range(na)]; n0 += len(Q); Ps.append(Q); w = np.zeros((len(Q), len(b.order)), np.float32); w[:, b.idx['eye.' + x]] = EYE_SHARE; w[:, b.idx['head']] = 1 - EYE_SHARE; Ws.append(w); U.append(np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), t / math.pi], -1).reshape(-1, 3))
    c.eyes = B.make_object(c, 'eyes', np.concatenate(Ps), Fs, W=np.concatenate(Ws), mat=em, attrs={'eye': np.concatenate(U)}); X = np.concatenate(Ps); K = {}
    for i, x in enumerate('LR'): d = np.zeros_like(X); h_ = len(X) // 2; q = slice(i * h_, (i + 1) * h_); d[q] = (X[q] - c.j('eye.' + x)) * -.27; K['shut' + x] = d      # the ball draws back behind the flat lid
    add_keys(c.eyes, X, K); Ps, Fs, Ws, T = [], [], [], []; n0 = 0; D = {'L': [], 'R': []}; c.lid_shut = {}
    for x in 'LR':
        for bone, lo, hi in (('orbicularis03.', f['lid'], f['lid'] + 118), ('orbicularis04.', f['lid_low'], f['lid_low'] - 100)):
            P, F = _cap(r, lo, hi); d = _shut(c, x, P, len(P) // 44 - 1, 44, bone[-2] == '3'); D[x].append(d); D['LR'[x == 'L']].append(0 * d); P = P + c.j('eye.' + x)
            if bone[-2] == '3': c.lid_shut[x] = P[:44], d[:44]
            w = np.zeros((len(P), len(b.order)), np.float32); w[:, b.idx[bone + x]] = 1; Ps.append(P); Fs += [[v + n0 for v in q] for q in F]; n0 += len(P); Ws.append(w); t = np.zeros((len(P), 3)); t[:, 0] = .16; T.append(t)
    P = np.concatenate(Ps); c.lids = B.make_object(c, 'lids', P, Fs, W=np.concatenate(Ws), mat=c.body.data.materials[0], attrs={'tint': np.concatenate(T), 'inside': np.zeros(len(P))}); add_keys(c.lids, P, {'shut' + x: np.concatenate(D[x]) for x in 'LR'})
    # teeth: one soft white band behind the upper lip; tongue: a cushion on the floor of the mouth
    l = c.first + m.loop['M']; up, dn = l[len(l) // 4], l[3 * len(l) // 4]; mz = f['mouth_z']; y0 = m.P[m.loop['M'][len(l) // 4]][1]; W_ = f['mouth_w']; row = lambda i, n, w: sp.csr_matrix((np.full(n, w), (np.arange(n), np.full(n, i))), (n, len(c.P)))
    if f['teeth']:
        P, F, k0 = [], [], 0; tw, thh = .0165 * f['teeth'], .025 * f['teeth']; t, a = np.meshgrid(np.linspace(.02, math.pi - .02, 14), np.linspace(0, 2 * math.pi, 24, endpoint=False), indexing='ij'); sq = lambda v, e: np.sign(v) * np.abs(v) ** e
        for sg in (1, -1):                         # two small front teeth with round corners
            q = np.stack([sg * tw * (1.03 + f['gap']) + tw * sq(np.sin(t), .5) * sq(np.cos(a), .5), y0 + .038 + .010 * sq(np.sin(t), .5) * sq(np.sin(a), .5), mz + f['mouth_curve'] * -.5 - .006 + thh * sq(np.cos(t), .6)], -1).reshape(-1, 3); P.append(q); F += [[k0 + i * 24 + j, k0 + i * 24 + (j + 1) % 24, k0 + (i + 1) * 24 + (j + 1) % 24, k0 + (i + 1) * 24 + j] for i in range(13) for j in range(24)] + [[k0 + j for j in range(24)][::-1], [k0 + 13 * 24 + j for j in range(24)]]; k0 += len(q)
        P = np.concatenate(P) + [0, 0, .032 * bool(f['tache'])]; s = B.Shell(c.put(P), F, row(up, len(P), 1.)); s.F = B._outward(s); t_ = B.make_object(c, 'teeth', s.P, s.F, s.B, mat=B.simple('teeth', (.93, .90, .84), rough=.25, coat=.4)); _sung_aside(c, t_, dict(**(dict(open=(.014, 1.), wide=(.004, 1.)) if f['tache'] else {}), calm=(.030, 1.), ah=(.040, 1.), purse=(.055, 1.), oh=(.055, 1.), ee=(.045, 1.)))
    t, a = np.meshgrid(np.linspace(.03, math.pi - .03, 14), np.linspace(0, 2 * math.pi, 24, endpoint=False), indexing='ij'); P = np.stack([W_ * .86 * np.sin(t) * np.cos(a), .058 * np.cos(t) * 1. + y0 + .078, .036 * np.sin(t) * np.sin(a) + mz - .020 + .006 * np.cos(2 * a) * np.sin(t)], -1).reshape(-1, 3); F = [[i * 24 + j, i * 24 + (j + 1) % 24, (i + 1) * 24 + (j + 1) % 24, (i + 1) * 24 + j] for i in range(13) for j in range(24)] + [list(range(24))[::-1], [13 * 24 + j for j in range(24)]]
    s = B.Shell(c.put(P), F, row(dn, len(P), .86)); s.F = B._outward(s); W = np.zeros((len(P), len(b.order)), np.float32); W[:, b.idx['head']] = 1; o = B.make_object(c, 'tongue', s.P, s.F, s.B, W=W, mat=B.simple('tongue', (.70, .13, .13), rough=.32, coat=.3)); _sung_aside(c, o, dict(calm=(-.024, .75), ah=(-.016, .55), purse=(-.030, .30), oh=(-.036, .36), ee=(-.032, .75)))


def _sung_aside(c, o, how):
    """teeth and tongue keep out of a singing mouth: moved up behind the lip, or down (head heights), and made narrower, in the sung shapes"""
    k = o.data.shape_keys.key_blocks; n = len(o.data.vertices); a = np.empty(3 * n, np.float32)
    for q, (d, w) in how.items():
        b = k.get(q) or o.shape_key_add(name=q, from_mix=False); b.data.foreach_get('co', a); a[2::3] += d * c.k; a[::3] *= w; a[1::3] += (1 - w) * .05 * c.k; b.data.foreach_set('co', a); b.slider_min, b.slider_max, b.value = -1., 2., 0.


def _mouth_line(B, c, mat=None):
    """the drawn smile: a soft flat cord on the edge of the mouth. Closed, its upper and lower halves are one line; open, it is the edge of the lips.
    Its key 'line' doubles its width (Character.mouth_line)"""
    m, h = c.hmesh, c.head; f = h.f; l = m.loop['M']; n = len(l); r0 = f['line'] * f['w'] / 2; th = m.th[l]; w = r0 * (1 + .45 * np.abs(np.cos(th)) ** 8); r1 = r0 if f['line_open'] is None else f['line_open'] * f['w'] / 2; a = np.linspace(0, 2 * math.pi, 10, endpoint=False); na = len(a)
    def tube(E, w):
        C = E + [0, -.0030, 0]; N = np.tile([0., -1., 0], (n, 1)); T = np.roll(C, -1, 0) - np.roll(C, 1, 0); T = unit(T - N * (T * N).sum(1)[:, None]); S = np.cross(T, N); P = (C[:, None] + w[:, None, None] * (np.cos(a)[None, :, None] * S[:, None] + .42 * np.sin(a)[None, :, None] * N[:, None])).reshape(-1, 3); out = [P]
        for i in (0, n // 2): t, q = np.meshgrid(np.linspace(.05, math.pi - .05, 9), np.linspace(0, 2 * math.pi, 14, endpoint=False), indexing='ij'); out.append(C[i] + w[i] * np.stack([np.sin(t) * np.cos(q), .42 * np.cos(t), np.sin(t) * np.sin(q)], -1).reshape(-1, 3))
        return np.concatenate(out)
    E = m.P[l]; P = tube(E, w); F = [[i * na + j, i * na + (j + 1) % na, ((i + 1) % n) * na + (j + 1) % na, ((i + 1) % n) * na + j] for i in range(n) for j in range(na)]; k = n * na
    for _ in range(2): F += [[k + i * 14 + j, k + i * 14 + (j + 1) % 14, k + (i + 1) * 14 + (j + 1) % 14, k + (i + 1) * 14 + j] for i in range(8) for j in range(14)] + [[k + j for j in range(14)][::-1], [k + 8 * 14 + j for j in range(14)]]; k += 9 * 14
    K = {q: (tube(E + m.K[q][l], r1 * (1 + .06 * np.abs(np.cos(th)) ** 8) if q in SUNG else w * r1 / r0 if q in ('open', 'round') else w) - P) * c.k for q in m.M if q != 'rest'}; K['line'] = (tube(E, 2 * w) - P) * c.k          # sung: an even line; the thick ends of the smile would make points of the corners
    X = c.put(P); W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1
    N = B.normals(X, F); q = np.arange(n * na); F = F if (N[q] * (X[q] - np.repeat(c.put(E), na, 0))).sum() > 0 else [v[::-1] for v in F]; o = B.make_object(c, 'mouthline', X, F, W=W, mat=mat or c.line_mat); o.shape_key_add(name='Basis', from_mix=False)
    for q, d in K.items(): s = o.shape_key_add(name=q, from_mix=False); s.data.foreach_set('co', (X + d).astype(np.float32).ravel()); s.slider_min, s.slider_max, s.value = -1., 2., 0.
    return o


def _meta(B, c):
    f = c.head.f; m = c.meta; m['cute'] = 1; m['jaw_open'] = 0.; m['mouth_keys'] = list(B.KEYS) + EXTRA_KEYS; m['nose'] = c.nose.tolist(); m['chin'] = c.put(c.head.front(np.array([[0, -.42]]))[0]).tolist(); U, L = f['lid'], f['lid_low']; meet = MEET; m['lid_ease'] = [.42, .17, .78]; m['eye_share'] = EYE_SHARE; m['lid_open'] = [U, L]; m['lid_close'] = [U - meet, meet - L + 1.]
    m['head_height'] = float(c.HH); m['eye_radius'] = float(c.eye_r); m['head_width'] = float(c.HH * f['w']); m['head_centre'] = c.D.C.tolist()


def eye_mat(B, iris=(.10, .22, .42), iris2=None, pupil=.52, size=.46, white=(.90, .89, .87), name='eye', glint=1.):
    """big friendly eyes: a large pupil, an iris that glows towards the bottom, a dark ring, one large and one small highlight that stay at the upper left and lower right as seen by the camera"""
    m, nt, p = B._mat(name); g = B.G(nt); e = g('ShaderNodeSeparateXYZ', g.attr('eye')).node.outputs; x, z, t = e[0], e[1], e[2]; r = g.m('DIVIDE', t, size * .5); i2 = iris2 or tuple(min(1, v * 3.6 + .10 * v / max(iris)) for v in iris); ss = lambda v, a, b_, c_, d: g('ShaderNodeMapRange', v, a, b_, c_, d, interpolation_type='SMOOTHSTEP')
    lit = ss(g.m('ADD', z, g.m('MULTIPLY', r, -.10)), .25, -.62, 0., 1.); ang = g.m('ARCTAN2', z, x); fib = g.noise(g('ShaderNodeCombineXYZ', g.m('MULTIPLY', g.m('COSINE', ang), 2.2), g.m('MULTIPLY', g.m('SINE', ang), 2.2), 0.), 4., 2.); c = g.mix(lit, iris, i2); c = g.mix(g.m('MULTIPLY', fib, .30), c, tuple(v * .35 for v in iris))
    c = g.mix(ss(r, .74, .98, 0., .88), c, tuple(v * .10 for v in iris)); c = g.mix(ss(r, pupil - .05, pupil + .05, 1., 0.), c, (.003, .003, .004)); w = g.mix(ss(z, .30, .85, 0., .55), white, tuple(a * q for a, q in zip(white, (.50, .55, .68)))); c = g.mix(ss(r, .96, 1.04, 0., 1.), c, w)
    N = g('ShaderNodeVectorTransform', g('ShaderNodeNewGeometry', out=1), vector_type='NORMAL', convert_from='WORLD', convert_to='CAMERA'); D = lambda v: g('ShaderNodeVectorMath', N, tuple(np.array(v) / np.linalg.norm(v)), operation='DOT_PRODUCT', out=1); d1, d2 = D((-.25, .30, -.90)), D((.23, -.24, -.92)); hl = g.m('ADD', ss(d1, math.cos(math.radians(12.5)), math.cos(math.radians(10.5)), 0., 1.), ss(d2, math.cos(math.radians(6.2)), math.cos(math.radians(4.6)), 0., .75), clamp=True)
    g.set(p, Base_Color=g.mix(hl, c, (1, 1, 1)), Roughness=.22, Coat_Weight=.15, Coat_Roughness=.05, Specular_IOR_Level=.3, Emission_Color=(1., .98, .94), Emission_Strength=g.m('MULTIPLY', hl, 1.5 * glint)); return m


# ---------------------------------------------------------------- hair, beards, brows, lashes: a few thick soft clumps

def ball_dir(az, el):
    """a direction from the middle of the head: azimuth (0 = the face, + = the character's left, 180 = back), elevation, degrees"""
    a, e = np.radians(np.asarray(az, float)), np.radians(np.asarray(el, float)); a, e = np.broadcast_arrays(a, e); return np.stack([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], -1)


def spot(c, az, el, lift=0.):
    """a point on the head (or `lift` head heights above it) in that direction, in scene metres"""
    u = np.atleast_2d(ball_dir(az, el)); q = u * c.head.radius(u)[:, None]; q = c.put(q + c.head.normal(q) * np.reshape(lift, (-1, 1))); return q[0] if np.ndim(az) == 0 and np.ndim(el) == 0 else q


def face_spot(c, x, z, lift=0.):
    """a point on the face at x, z (head heights from the middle), seen from the front"""
    q = c.head.front(np.stack(np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(z, float)), 1)); q = c.put(q + c.head.normal(q) * np.reshape(lift, (-1, 1))); return q[0] if np.ndim(x) == 0 else q


def skin_rows(c, P, k=4):
    """rows of B that make points follow the head's skin with all its expressions"""
    i0 = c.first; S = c.P[i0:i0 + c.hmesh.nskin]; d, i = cKDTree(S).query(np.atleast_2d(P), k=k); w = 1 / (d + 1e-3); w /= w.sum(1, keepdims=True); n = len(d); return sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), i0 + i.ravel())), (n, len(c.P)))


def curve(pts, n):
    P = np.array(pts, float); P = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]); s = (.5 - .5 * np.cos(np.linspace(0, math.pi, n))) * .8 + np.linspace(0, 1, n) * .2; t = s * (len(P) - 3 - 1e-9); i = t.astype(int); f = (t - i)[:, None]; a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
    return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - 3 * c + d - a) * f ** 3), s


def clumps(c, name, curves, r, mat, flat=.62, root=.62, belly=.42, tip=2.2, sides=20, n=26, rows='head', up=None, follow=1., grow=None, ride=None):
    """fat soft locks with round ends. curves: one list of points (metres) each; r: half width in metres (one number or one each); flat: thickness / width;
    root: width at the start, belly: where it is widest, tip: larger = blunter end. rows: a bone name (rigid), or 'skin' = every point moves with the face
    under it, or 'root' = the whole lock moves with the skin at its start. ride: curves on the skin that a lock moves with instead of its own ('skin'). up: outward direction (default: away from the middle of the head)"""
    import base as B
    m = len(curves); r = np.broadcast_to(r, (m,)); flat = np.broadcast_to(flat, (m,)); ctr = c.D.C; V, F, UV, tp, rn, own, Cs = [], [], [], [], [], [], []; n0 = 0; a = np.linspace(0, 2 * math.pi, sides, endpoint=False); rng = np.random.RandomState(3)
    for k, pts in enumerate(curves):
        C, s = curve(pts, n); T = unit(np.gradient(C, axis=0)); U = C - ctr if up is None else np.broadcast_to(np.asarray(up, float) if np.ndim(up) == 1 else np.asarray(up)[k], C.shape); U = unit(U - T * (U * T).sum(1)[:, None])
        for _ in range(3): U = unit(U + np.roll(U, 1, 0) * (np.arange(n) > 0)[:, None] + np.roll(U, -1, 0) * (np.arange(n) < n - 1)[:, None]); U = unit(U - T * (U * T).sum(1)[:, None])
        S = np.cross(T, U); w = (root + (1 - root) * np.sin(np.pi / 2 * np.clip(s / belly, 0, 1))) * np.clip(1 - np.clip((s - belly) / (1 - belly), 0, 1) ** tip, 0, 1) ** .55 * np.clip(s / .03, 0, 1) ** .5; w = np.maximum(w, .02) * r[k]
        co, si = np.cos(a), np.sin(a); X = C[:, None] + w[:, None, None] * (co[None, :, None] * S[:, None] + (flat[k] * np.sign(si) * np.abs(si) ** .9)[None, :, None] * U[:, None]); V.append(X.reshape(-1, 3)); I = np.arange(n * sides).reshape(n, sides) + n0; q = np.stack([I[:-1], np.roll(I, -1, 1)[:-1], np.roll(I, -1, 1)[1:], I[1:]], -1).reshape(-1, 4); F += q.tolist() + [I[0][::-1].tolist(), I[-1].tolist()]
        j = np.tile(np.arange(sides), n - 1); i = np.repeat(np.arange(n - 1), sides); uv = np.stack([np.stack([j / sides, s[i]], 1), np.stack([(j + 1) / sides, s[i]], 1), np.stack([(j + 1) / sides, s[i + 1]], 1), np.stack([j / sides, s[i + 1]], 1)], 1).reshape(-1, 2); UV += [uv, np.zeros((2 * sides, 2))]; tp.append(np.repeat(s, sides)); rn.append(np.full(n * sides, rng.rand())); Cs.append(C); n0 += n * sides
    P = np.concatenate(V); kw = {}
    if rows in ('skin', 'root'):
        R = [skin_rows(c, C if rows == 'skin' else C[:1]) for C in Cs] if ride is None else [_glide(skin_rows(c, curve(q, n)[0]), n) for q in ride]; BB = sp.vstack([q[np.repeat(np.arange(n), sides) if rows == 'skin' else np.zeros(n * sides, int)] for q in R]).tocsr(); W = None; kw = dict(B=BB)
        if follow != 1.: W0 = np.zeros((len(P), len(B.base().order)), np.float32); W0[:, B.base().idx['head']] = 1; kw = dict(B=BB * follow, W=W0)
    else: W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx[rows]] = 1; kw = dict(W=W)
    o = B.make_object(c, name, P, _facing(P, F, V), mat=mat, uv=np.concatenate(UV), attrs={'tip': np.concatenate(tp), 'rnd': np.concatenate(rn), 'groove': np.zeros(len(P))}, **kw); o['curves'] = m; return o


def _glide(R, n):
    """neighbouring points of a lock move alike (rows of skin_rows along it)"""
    i = np.arange(n); S = sp.csr_matrix((np.full(3 * n, 1 / 3), (np.tile(i, 3), np.r_[i, np.maximum(i - 1, 0), np.minimum(i + 1, n - 1)])), (n, n))
    for _ in range(3): R = S @ R
    return R


def moustache(c, mat, pts, r, name='moustache', high=.060, **kw):
    """two wings that lie over the mouth (OWNER 2026-12-23: version B, and only ONE mouth to be seen): they hide the ends of the smile and its upper edge, and the middle shows
    below as one short happy arc; the head needs the face word `tache`. pts: (x, z, lift) from the middle outwards, head heights; r: half width. The lower edge belongs about
    .06 above the lowest point of the smile in the middle, .04 at x = .08. The wings move with the skin `high` above them, never with the lower lip"""
    f = lambda sg, dz, l: [face_spot(c, sg * x, z + dz, l * q) for x, z, q in pts]
    return clumps(c, name, [f(sg, 0, 1) for sg in (1, -1)], r * c.HH, mat, ride=[f(sg, high, 0) for sg in (1, -1)], **{**dict(flat=.85, root=.84, belly=.42, tip=1.9, rows='skin'), **kw})


def _facing(P, F, V):
    """all locks are built the same way round: turn them once if they look inwards"""
    k = len(V[0]); q = P[np.array([f for f in F[:200] if len(f) == 4 and max(f) < k])]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); return [f[::-1] for f in F] if (n * (q.mean(1) - V[0].mean(0))).sum() < 0 else F


def hair_shell(c, name, line, mat, thick=.045, grooves=26, depth=.35, centre=(0, 88), swirl=0., scallop=0., part=None, na=200, nt=44, sharp=.7, shape=None, edge=9.):
    """a head of hair as one soft moulded cap with grooves that run away from one or more centres [(azimuth, elevation)]. line: {azimuth: elevation} of the
    hairline in degrees (negative azimuths only if it is lopsided); thick in head heights; scallop: degrees by which the locks stick out at the hairline; part: (azimuth) of a
    parting on top; shape(u) -> extra lift for directions u; edge: how round it ends at the hairline (9 = a thick rim, 3 = it sinks softly into the skin)"""
    import base as B
    h = c.head; k = dict(line)
    if min(k) >= 0: k.update({-q: v for q, v in line.items()})
    q = np.array(sorted(k.items()), float); az = np.linspace(-180, 180, na, endpoint=False); xs = np.r_[q[:, 0] - 360, q[:, 0], q[:, 0] + 360]; ys = np.tile(q[:, 1], 3); el0 = np.interp(az, xs, ys); w = np.hanning(9); w /= w.sum(); el0 = np.convolve(np.r_[el0[-4:], el0, el0[:4]], w, 'valid')
    cs = [ball_dir(*v) for v in ([centre] if np.ndim(centre[0]) == 0 else centre)]
    def ridge(u):
        d = np.stack([np.arccos(np.clip(u @ q, -1, 1)) for q in cs], 1); i = d.argmin(1); v = np.zeros(len(u))
        for j, q in enumerate(cs):
            e1 = unit(np.cross(q, [.0, .98, .2])); e2 = np.cross(q, e1); m = i == j; a = np.arctan2(u[m] @ e2, u[m] @ e1); v[m] = np.abs(np.cos(grooves / 2 * a + swirl * d[m, j]))
        g = v ** sharp * smoothstep(.02, .35, d.min(1)) + (1 - smoothstep(.02, .35, d.min(1)))
        if part is not None: t = np.array([math.cos(math.radians(part)), math.sin(math.radians(part)), 0]); pd = np.abs(u @ t); g = np.minimum(g, np.where((u[:, 1] < .35), smoothstep(-.01, .10, pd), 1.))
        return g
    u0 = ball_dir(az, el0); g0 = ridge(u0); el0 = el0 - scallop * (g0 - .4); t = np.linspace(0, 1, nt); t = 1 - (1 - t) ** 1.5; R, G_ = [], []
    for i, q in enumerate(t):
        el = 90 + (el0 - 90) * q; u = ball_dir(az, el); g = ridge(u); l = thick * np.sqrt(np.clip(1 - q ** edge, 0, 1)) ** (1.6 if edge < 6 else 1.) * (1 - depth * (1 - g)) + .002
        if shape is not None: l = l + shape(u) * np.sqrt(np.clip(1 - q ** 9, 0, 1))
        p = u * h.radius(u)[:, None]; R.append(p + h.normal(p) * l[:, None]); G_.append(1 - g)
    u = ball_dir(az, el0 + 5); p = u * h.radius(u)[:, None]; R.append(p - h.normal(p) * .03); G_.append(np.zeros(na)); X = c.put(np.concatenate(R[1:])); top = c.put(R[0].mean(0)); m = len(R) - 1; P = np.concatenate([X, top[None]]); F = [[i * na + j, (i + 1) * na + j, (i + 1) * na + (j + 1) % na, i * na + (j + 1) % na] for i in range(m - 1) for j in range(na)] + [[len(X), j, (j + 1) % na] for j in range(na)]
    N = B.normals(P, F); F = F if ((P - c.D.C) * N).sum() > 0 else [f[::-1] for f in F]; W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; uv = np.r_[np.stack([np.tile(np.arange(na) / na, m), np.repeat(t[1:].tolist() + [1.], na)], 1), [[0, 0]]]; s = B.Shell(P, F, sp.csr_matrix((len(P), len(c.P)))); s.W = W
    s.obj = B.make_object(c, name, P, F, W=W, mat=mat, uv=np.concatenate([uv[f] for f in F]), attrs={'tip': np.r_[np.repeat(t[1:].tolist() + [1.], na), 0], 'rnd': np.full(len(P), .5), 'groove': np.r_[np.concatenate(G_[1:]), 0]}); return s


def fuzz(c, name, P, F, W, mat, count=5000, length=.012, width=.0016, lift=.75, curl=.7, seed=0):
    """a thin down of short soft blades (5 points each) over curls or sheepskin, so that the outline is woolly like the reindeer's. Light: count is the number of blades"""
    import base as B
    s = B.Shell(P, F, sp.csr_matrix((len(P), len(c.P)))); s.W = W; T = [(f[0], f[i], f[i + 1]) for f in F for i in range(1, len(f) - 1)]; T = np.array(T); A = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum() / 2
    return B.fur(c, name, s, count / A, length, width, flow=(.1, .1, -.3), lift=lift, curl=curl, vary=.4, mat=mat, seed=seed, clump=.5, soft=.8)


def cloud(c, name, at, r, mat, lumps=34, size=.52, depth=.30, squash=(1, 1, 1), seed=0, bone='head', n=72, down=None, uneven=0.):
    """a cushion of curls: a ball of soft round lumps (afro puffs, sheepskin, pompoms). r in metres"""
    import base as B
    rng = np.random.RandomState(seed); i = np.arange(lumps) + .5; ph = np.arccos(1 - 2 * i / lumps); th = math.pi * (1 + 5 ** .5) * i; L = unit(np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1) + rng.randn(lumps, 3) * .10); ws = size * (.85 + .3 * rng.rand(lumps)); m = n // 2; t, a = np.meshgrid(np.linspace(.012, math.pi - .012, m), np.linspace(0, 2 * math.pi, n, endpoint=False), indexing='ij'); u = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1).reshape(-1, 3)
    hs_ = 1 + uneven * (rng.rand(lumps) - .5) * 2; d = np.arccos(np.clip(u @ L.T, -1, 1)); b = np.sqrt(np.clip(1 - (d / ws) ** 2, 0, 1)) * hs_; v = np.log(np.exp(14 * b).sum(1) / 1.) / 14; v = np.clip(v, 0, 1.1); P = np.asarray(at) + u * (r * (1 - depth + depth * v))[:, None] * squash; F = [[i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n] for i in range(m - 1) for j in range(n)] + [list(range(n)), [(m - 1) * n + j for j in range(n)][::-1]]
    W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx[bone]] = 1
    if down: fuzz(c, name + '_down', P, F, W, **down)
    uv = np.stack([a.ravel() / 6.283, t.ravel() / 3.1416], 1); return B.make_object(c, name, P, F, W=W, mat=mat, uv=np.concatenate([uv[f] for f in F]), attrs={'tip': np.clip(v, 0, 1) * .6, 'rnd': np.full(len(P), .5), 'groove': np.clip(1.05 - v, 0, 1)})


def soft_hair(name, color, tip=None, lines=7., rough=.52, spec=.25, sheen=.15, curly=0.):
    """for clumps(), hair_shell(), cloud(): a smooth body with a few broad strand lines, darker in the grooves. curly > 0: a fine crinkle instead of lines"""
    import base as B
    m, nt, p = B._mat(name); g = B.G(nt); uv = g('ShaderNodeSeparateXYZ', g('ShaderNodeUVMap', uv_map='UVMap')).node.outputs; rn, t, gr = g.attr('rnd', 'Fac'), g.attr('tip', 'Fac'), g.attr('groove', 'Fac'); r = g.attr('rest'); c2 = tip or tuple(min(1, v * 1.35 + .01) for v in color)
    if curly: h = g.noise(r, 150., 3., .6); bump = g.bump(h, .0040 * curly, .9)
    else:
        a = g.m('MULTIPLY', uv[0], 6.28318); q = g('ShaderNodeCombineXYZ', g.m('MULTIPLY', g.m('COSINE', a), lines / 6.28), g.m('MULTIPLY', g.m('SINE', a), lines / 6.28), g.m('ADD', g.m('MULTIPLY', uv[1], .35), g.m('MULTIPLY', rn, 90.))); h = g.noise(q, 2.2, 2., .5); h = g.m('MULTIPLY_ADD', g.m('SUBTRACT', h, .5), g.m('SUBTRACT', 1., g.m('MULTIPLY', gr, 1.4), clamp=True), .5); bump = g.bump(h, .0035, .55)
    c = g.mix(t, color, c2); c = g.mix(1., c, g.ramp(h, (.30, (.72,) * 3), (.66, (1.08,) * 3)), 'MULTIPLY'); c = g.mix(1., c, g.mix(rn, (.90,) * 3, (1.08,) * 3), 'MULTIPLY'); c = g.mix(g.m('MULTIPLY', gr, .75, clamp=True), c, tuple(v * .38 for v in color)); g.set(p, Base_Color=c, Roughness=rough, Specular_IOR_Level=spec, Sheen_Weight=sheen, Sheen_Roughness=.4, Normal=bump); return m


def brows(c, mat, thick=.021, length=.105, z=None, x=None, tilt=6., arch=.016, flat=.55, name='brows', lift=.004, parts=1):
    """two soft caterpillars that move with the brow controls. Sizes in head heights; tilt: + = inner ends higher (gentle), - = determined"""
    f = c.head.f; z = f['brow_z'] if z is None else z; x = f['brow_x'] if x is None else x; Q = []
    for sg in (1, -1):
        for k in range(parts):
            a, e = -1 + 2 * k / parts * .92, -1 + 2 * (k + 1) / parts * (.92 if k < parts - 1 else 1); q = np.linspace(a, min(1, e + (.25 if parts > 1 else 0)), 7); Q.append(face_spot(c, sg * (x + q * length), z + arch * (1 - q * q) - q * length * math.tan(math.radians(tilt)), lift + thick * flat * .35))
    return clumps(c, name, Q, thick * c.k, mat, flat=flat, root=.55, belly=.40, tip=2.6, rows='skin', sides=16, up=(0, -1., .15))


def lash_line(c, mat, width=.055, flicks=0, flick=.20, wing=.6, span=(-50, 62), name='lashline'):
    """a dark soft line on the edge of the upper lids, thicker towards the outside, with 0-3 thick lashes at the outer corner; sizes in eye radii"""
    import base as B
    r = c.eye_r; e0 = math.radians(c.head.f['lid']); Ps, Fs, Ws, n0 = [], [], [], 0; ix = B.base().idx; D = {'L': [], 'R': []}
    def add(P, F, x):
        nonlocal n0
        P = P + c.j('eye.' + x); E, dE = c.lid_shut[x]; dd, i = cKDTree(E).query(P, k=3); w = 1 / (dd + 1e-4); w /= w.sum(1, keepdims=True); D[x].append((dE[i] * w[..., None]).sum(1)); D['LR'[x == 'L']].append(np.zeros_like(P)); Ps.append(P); Fs.extend([[v + n0 for v in f] for f in F]); W = np.zeros((len(P), len(ix)), np.float32); W[:, ix['orbicularis03.' + x]] = 1; Ws.append(W); n0 += len(P)
    def pipe(C, w, flat=.7, m=10):
        T = unit(np.gradient(C, axis=0)); U = unit(C - T * (C * T).sum(1)[:, None]); S = np.cross(T, U); a = np.linspace(0, 2 * math.pi, m, endpoint=False); P = (C[:, None] + w[:, None, None] * (np.cos(a)[None, :, None] * S[:, None] + flat * np.sin(a)[None, :, None] * U[:, None])).reshape(-1, 3); n = len(C); F = [[i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j] for i in range(n - 1) for j in range(m)] + [list(range(m))[::-1], [(n - 1) * m + j for j in range(m)]]; return P, F
    on = lambda ps, e, R: np.stack([R * np.sin(ps), -R * np.cos(ps) * np.cos(e), R * np.cos(ps) * np.sin(e)], -1)
    for x, sg in (('L', 1), ('R', -1)):
        t = np.linspace(0, 1, 30); ps = np.radians(span[0] + (span[1] - span[0]) * t) * sg; P, F = pipe(on(ps, e0 - .015 - BOW * (1 - np.cos(ps)), r * 1.040), width * r * (.30 + .70 * smoothstep(0, .75, t)) * np.sqrt(np.clip(1 - ((t - .5) / .5) ** 12, .02, 1))); add(P, F, x)
        for i in range(flicks):
            p0 = math.radians(span[1] - 6 - i * 15) * sg; q = np.linspace(0, 1, 9); a = on(np.full(9, p0), np.full(9, e0 - .015 - BOW * (1 - math.cos(p0))), r * 1.03); L = flick * r * (1 - .13 * i); d = np.array([sg * wing * 1.5, -.16, .36 + .26 * i]); d /= np.linalg.norm(d); C = a + (d * q[:, None] + np.array([0, 0, .30]) * (q ** 2)[:, None]) * L; P, F = pipe(C, width * r * 1.0 * np.sqrt(np.clip(1 - np.clip((q - .55) / .47, 0, 1) ** 2, 0, 1)) * (1.05 - .25 * q) + .002 * r, .85, 10); add(P, F, x)
    s = B.Shell(np.concatenate(Ps), Fs, sp.csr_matrix((n0, len(c.P)))); o = B.make_object(c, name, s.P, B._outward(s), W=np.concatenate(Ws), mat=mat); add_keys(o, s.P, {'shut' + x: np.concatenate(D[x]) for x in 'LR'}); return o


def freckles(c, mat, n=9, x=(.15, .33), z=(-.285, -.226), r=.0055, seed=4, nose=2):
    """flat soft dots on the cheeks that move with the skin"""
    import base as B
    rng = np.random.RandomState(seed); Ps, Fs, n0 = [], [], 0; a = np.linspace(0, 2 * math.pi, 12, endpoint=False); pts = []
    for sg in (1, -1):
        q = []
        while len(q) < n:
            v = np.array([x[0] + (x[1] - x[0]) * rng.rand(), z[0] + (z[1] - z[0]) * rng.rand()]) + [0, .0]
            if all(np.linalg.norm(v - w) > 3.1 * r for w in q): q.append(v)
        pts += [(sg * v[0], v[1]) for v in q]
    for px, pz in pts:
        R = r * (.7 + .6 * rng.rand()); q = np.concatenate([[[px, pz]], np.stack([px + R * np.cos(a), pz + R * np.sin(a)], 1)]); P = face_spot(c, q[:, 0], q[:, 1], .0012); Ps.append(P); Fs += [[n0, n0 + 1 + i, n0 + 1 + (i + 1) % 12] for i in range(12)]; n0 += 13
    P = np.concatenate(Ps); N = B.normals(P, Fs); Fs = Fs if N[0][1] < 0 else [f[::-1] for f in Fs]; return B.make_object(c, 'freckles', P, Fs, B=skin_rows(c, P), mat=mat)


# ---------------------------------------------------------------- boots

def boots(c, name, mat, sole=None, shaft=.05, toe=1., puff=1., curl=0., sole_h=.016, cuff=True, gap=.006, length=1., step=None):
    """big soft boots: a round toe, a chubby shaft, a flat sole of its own colour. shaft: metres above the ankle; toe: size of the toe cap; curl 0..1: an elf's
    upturned point. Returns a Shell with .field (hide_covered), .loops['ankle.L'] (the top edge, for fur), .tips (for bells)"""
    import base as B
    b = B.base(); ix = b.idx; hh = c.height; u = hh / 1.10; an = c.j('foot.L'); kn = c.j('lowerleg01.L'); q = c.P[:b.nbody][b.W[:, ix['foot.L']][:b.nbody] + B._sumw(b, b.W, 'foot.L')[:b.nbody] > .5]; y0, y1 = q[:, 1].max(), q[:, 1].min(); L = (y0 - y1) * length; cx = (q[:, 0].max() + q[:, 0].min()) / 2 + .002; ry = c.dims['shin_r'] * hh + gap
    rt = .044 * u * toe * puff; cy = y1 + .022 * u - (L - (y0 - y1)); top = an[2] + shaft; leg = an + (kn - an) * np.clip((top - an[2]) / max(1e-6, kn[2] - an[2]), 0, 1.3); leg[2] = top
    E = [((cx, cy, .033 * u * toe), (rt * 1.08, rt * 1.18, .041 * u * toe * puff), 0), ((cx, (cy + an[1]) / 2, .036 * u), (.036 * u * puff, .060 * u, .036 * u), .030 * u), ((an[0], an[1] + .006 * u, .034 * u), (.040 * u * puff, .044 * u, .040 * u), .030 * u)]; caps = [(np.array([[an[0], an[1], .045 * u], leg]), np.array([ry * 1.02, ry * 1.12]), .022 * u)]
    if curl:
        t = np.linspace(0, 1, 7); R = .040 * u * curl; w = cy - rt * .9; C = np.stack([np.full(7, cx), w - np.sin(t * 3.0) * R - .012 * u * t, .030 * u + (1 - np.cos(t * 3.0)) * R], 1); caps.append((C, .024 * u * (1 - .62 * t), .022 * u)); tipL = C[-1]
    else: tipL = np.array([cx, cy - rt, .04 * u])
    def f(P):
        d = None
        for ce, r, k in E:
            q = P - np.array(ce); r = np.array(r); a = np.linalg.norm(q / r, axis=1); g = a * (a - 1) / np.maximum(np.linalg.norm(q / r ** 2, axis=1), 1e-9)
            if d is None: d = g
            else: h = np.clip(.5 + .5 * (d - g) / k, 0, 1); d = d * (1 - h) + g * h - k * h * (1 - h)
        for a, r, k in caps:
            g = np.full(len(P), 9.)
            for i in range(len(a) - 1): v = a[i + 1] - a[i]; t = np.clip((P - a[i]) @ v / (v @ v), 0, 1); g = np.minimum(g, np.linalg.norm(P - a[i] - t[:, None] * v, axis=1) - (r[i] + (r[i + 1] - r[i]) * t))
            if a is caps[0][0]: j = .008 * u; e = P[:, 2] - top; h = np.clip(.5 - .5 * (g - e) / j, 0, 1); g = g * (1 - h) + e * h + j * h * (1 - h)
            h = np.clip(.5 + .5 * (d - g) / k, 0, 1); d = d * (1 - h) + g * h - k * h * (1 - h)
        k = .008 * u
        for g in (.0005 - P[:, 2],): h = np.clip(.5 - .5 * (d - g) / k, 0, 1); d = d * (1 - h) + g * h + k * h * (1 - h)      # cut flat below and at the top, with soft edges
        return d
    step = step or .0044 * u; lo = np.array([min(cx, an[0]) - .075 * u * max(1, puff), cy - rt * 1.4 - (.085 * u if curl else 0), -.004]); hi = np.array([max(cx, leg[0]) + .075 * u * max(1, puff), y0 + .045 * u, max(top, .085 * u + (.05 * u if curl else 0)) + .012]); X, F = surface_net(f, np.eye(3), lo, hi, step); N = B.normals(X, F); sh = sole_h * u
    # a welt between sole and upper
    X = X + N * [1, 1, 0] * (.0035 * u * (smoothstep(sh * 1.05, sh * .75, X[:, 2])))[:, None]; n = len(X); fm = [1 if X[q][:, 2].mean() < sh * .92 else 0 for q in F]; W = np.zeros((2 * n, len(b.order)), np.float32); s_ = smoothstep(an[2] - .004 * u, an[2] + .030 * u, X[:, 2]) * smoothstep(an[1] - .078 * u, an[1] - .054 * u, X[:, 1]); toe_ = [i for i, m in enumerate(b.order) if m == 'toe1-1.L']
    for o, x in ((0, 'L'), (n, 'R')): W[o:o + n, ix['foot.' + x]] = 1 - s_; W[o:o + n, ix['lowerleg02.' + x]] = s_
    P = np.concatenate([X, X * [-1, 1, 1]]); F2 = F + [[v + n for v in q[::-1]] for q in F]; s = B.Shell(P, F2, sp.csr_matrix((2 * n, len(c.P)))); s.W = W; s.name = name; s.B = B.nearest_B(c, P, 4, only=np.r_[B._sumw(b, b.W, 'lowerleg01.L', 'lowerleg01.R') > .3, np.zeros(len(c.P) - len(b.W), bool)]); z = c.P[:, 2]; s.field = np.minimum(np.where(c.bone_w('lowerleg01.L') + c.bone_w('lowerleg01.R') > .3, top - .006 - z, -1), .5)
    s.uv = np.concatenate([np.stack([P[q, 0] + P[q, 1], P[q, 2]], 1) for q in F2]); s.obj = B.make_object(c, name, P, F2, W=W, mat=[mat, sole or mat], uv=s.uv, face_mat=fm + fm); s.tips = {'L': tipL, 'R': tipL * [-1, 1, 1]}; s.loops = {}; a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    for sg, x in ((1, 'L'), (-1, 'R')):
        N = np.stack([np.cos(a), np.sin(a), 0 * a], 1); C = leg * [sg, 1, 1] + [0, 0, -.006 * u]; w = np.zeros((48, len(b.order)), np.float32); w[:, ix['lowerleg02.' + x]] = 1; s.loops['ankle.' + x] = B.Loop(C + N * ry * 1.10, N, sp.csr_matrix((48, len(c.P))), w)
    return s


# ---------------------------------------------------------------- soft trims and hats

def fluff(c, name, loop, r, mat=None, lumps=None, depth=.30, along=0., lift=0., flat=1., n=18, seed=0, down=None):
    """a roll of sheepskin round a Loop (garment.loops[...], hat.brim, boots.loops[...]): soft round tufts instead of blades. r in metres"""
    import base as B
    m = max(48, int(loop.length / (r * .16))); l = loop.resample(m).shift(lift, along); T = unit(np.roll(l.P, -1, 0) - np.roll(l.P, 1, 0)); N = unit(l.N - T * (l.N * T).sum(1)[:, None]); S = np.cross(N, T); a = np.linspace(0, 2 * math.pi, n, endpoint=False); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.roll(l.P, -1, 0) - l.P, axis=1))]; L = s_[-1]; s_ = s_[:-1]; rng = np.random.RandomState(seed)
    k = lumps or max(6, int(L / (r * .95))); c1 = []                     # tufts in rows round the roll, every other row shifted
    for i in range(k):
        for j in range(5): c1.append(((i + .5 * (j % 2) + .25 * rng.rand()) / k * L, 2 * math.pi * (j + .2 * rng.rand()) / 5))
    c1 = np.array(c1); ds = np.abs(s_[:, None, None] - c1[None, None, :, 0]); ds = np.minimum(ds, L - ds) / (r * .80); da = np.abs(a[None, :, None] - c1[None, None, :, 1]); da = np.minimum(da, 2 * math.pi - da) / .85; b = np.sqrt(np.clip(1 - ds ** 2 - da ** 2, 0, 1)); v = np.log(np.exp(12 * b).sum(2)) / 12; v = np.clip(v, 0, 1.12)
    R = r * (1 - depth + depth * v); P = l.P[:, None] + R[..., None] * (np.cos(a)[None, :, None] * N[:, None] * flat + np.sin(a)[None, :, None] * S[:, None]); P = P.reshape(-1, 3); F = [[i * n + j, i * n + (j + 1) % n, ((i + 1) % m) * n + (j + 1) % n, ((i + 1) % m) * n + j] for i in range(m) for j in range(n)]; Nn = B.normals(P, F)
    if (Nn * (P - np.repeat(l.P, n, 0))).sum() < 0: F = [q[::-1] for q in F]
    rep = np.repeat(np.arange(m), n); s = B.Shell(P, F, sp.csr_matrix(l.B)[rep]); s.W = None if l.W is None else l.W[rep]; kw = dict(B=s.B) if s.W is None else dict(W=s.W); s.obj = B.make_object(c, name, P, F, mat=mat or wool_mat(), attrs={'groove': np.clip(1.05 - v.ravel(), 0, 1)}, **kw); s.name = name
    if l.sit is not None: s.sit = P + l.sit[rep]; B._sit_key(s.obj, P, s.sit)
    if down: fuzz(c, name + '_down', P, F, s.W if s.W is not None else np.asarray(s.B @ c.W), **down)
    return s


def wool_mat(color=(.86, .85, .83), name='sheepskin', shade=.62):
    """for fluff() and cloud(): matt, soft, a little darker between the tufts"""
    import base as B
    m = bpy.data.materials.get(name)
    if m: return m
    m, nt, p = B._mat(name); g = B.G(nt); r = g.attr('rest'); h = g.noise(r, 190., 4., .7); c = g.mix(g.m('MULTIPLY', g.attr('groove', 'Fac'), .8, clamp=True), color, tuple(v * q for v, q in zip(color, (shade, shade * 1.02, shade * 1.08)))); c = g.mix(1., c, g.ramp(h, (.3, (.88,) * 3), (.7, (1.03,) * 3)), 'MULTIPLY'); g.set(p, Base_Color=c, Roughness=.95, Specular_IOR_Level=.1, Sheen_Weight=.6, Sheen_Roughness=.5, Subsurface_Weight=.2, Subsurface_Radius=(1., .9, .8), Subsurface_Scale=.01, Normal=g.bump(h, .0040, .8)); return m


def soft_hat(c, sk, mat, path, z=.27, tilt=14., gap=.045, name='hat', rings=54, n=72, folds=.0, seed=0):
    """a floppy pointed hat round a drawn curve. path: [(x, y, z, radius) ...] in head heights from the middle of the head, from above the brim to the tip; z: height of
    the brim, tilt: higher in front, gap over the skull (head heights; leave room for hair). Returns the Shell with .brim (Loop), .tip (point, direction), .line (for people.under_hat)"""
    import base as B
    u = c.k; br = sk.outline(n, tilt, c.D.C[2] + z * u, gap * u); ctr0 = br.mean(0); a = np.linspace(0, 2 * math.pi, n, endpoint=False); up0 = np.array([0, math.sin(math.radians(tilt)), math.cos(math.radians(tilt))]); R0 = np.linalg.norm(br - ctr0, axis=1); pts = np.array(path, float); K0 = np.concatenate([[[*((ctr0 - c.D.C) / u), R0.mean() / u]], pts]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K0[:, :3], axis=0), axis=1))]
    from scipy.interpolate import PchipInterpolator, CubicSpline
    t = np.linspace(0, d[-1], rings); C = np.stack([CubicSpline(d, K0[:, i], bc_type=((1, float(up0[i])), 'not-a-knot'))(t) for i in range(3)], 1); rr = PchipInterpolator(d, K0[:, 3])(t); T = unit(np.gradient(C, axis=0)); T[0] = up0; e = np.array([1., 0, 0]); P = []; rng = np.random.RandomState(seed); ph = rng.rand(3) * 6.3
    for i in range(rings):
        q = T[i]; X = unit(e - q * (e @ q)); e = X; Y = np.cross(q, X); Y = Y if Y[1] > 0 or i else -Y; circ = np.sin(a)[:, None] * X - np.cos(a)[:, None] * Y; m = smoothstep(0, .42, t[i] / d[-1]); own = (br - ctr0) / R0.mean(); f = 1 + folds * np.sin(t[i] / d[-1] * 30 + ph[0] + 1.1 * np.sin(a + ph[1])) * smoothstep(.3, .6, t[i] / d[-1]); P.append(c.put(C[i]) + (own * (1 - m) + circ * m) * (rr[i] * u * f * (math.sqrt(max(0., 1 - max(0., (i - rings + 5) / 5) ** 2)) if i > rings - 5 else 1.))[..., None])
    P = np.concatenate(P); low = np.arange(len(P)) < n; P[low] = br; P = np.where(low[:, None], P, sk.out(P, gap * u)); F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(rings - 1) for j in range(n)]; s = B.Shell(P, F, sp.csr_matrix((len(P), len(c.P)))); s.smooth(10, .5, mask=np.r_[np.ones(len(P) - 4 * n), np.zeros(4 * n)], pin_edges=True); P = s.P
    if (s.normals() * (P - np.repeat(c.put(C), n, 0))).sum() < 0: s.F = [q[::-1] for q in s.F]
    N = s.normals(); per = max(1, round(2 * math.pi * R0.mean() / .044)) * .044; uv = []
    for q in s.F: j = np.array(q) % n; x = j / n * per; x = np.where((j == 0) & (max(j) == n - 1), per, x); uv.append(np.stack([x, t[np.array(q) // n] * u], 1))
    inner = br - (br - ctr0) * .07 + up0 * .06 * u; k = len(P); X = np.concatenate([P, inner]); F2 = s.F + [[j, k + j, k + (j + 1) % n, (j + 1) % n] for j in range(n)]; W = np.zeros((len(X), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; s.W = W[:k]; s.obj = B.make_object(c, name, X, F2, W=W, mat=mat, uv=np.concatenate(uv + [np.zeros((4 * n, 2))])); s.brim = B.Loop(P[:n], N[:n], s.B[:n], s.W[:n]); s.tip = (P[-n:].mean(0), T[-1]); s.line = (ctr0, up0); s.name = name; return s


def sculpted(c, name, locks, mat, blend=.030, cut=(), step=.011, hold=(.05, .60), blobs=()):
    """one soft carved mass (a beard, a mane): fat locks melted together, so that there are grooves between them but no loose roots. All sizes in head heights from
    the middle of the head. locks: [(points, radius at the start, in the belly, at the end), ...]; blobs: [(centre, radii)] to fill behind; cut: [(centre, radii)] to
    take away (room for a mouth). It follows the skin under the mouth: fully within hold[0] of it, not at all beyond hold[1]"""
    import base as B
    L = []
    for pts, r0, r1, r2 in locks: C, t = curve(np.array(pts, float), 34); L.append((C, (lambda q: np.convolve(np.pad(q, 4, 'edge'), np.ones(9) / 9, 'valid'))(np.interp(t, [0, .45, .7, 1], [r0, r1, r1 * .93, r2])), t))
    def one(P, C, R):
        d = np.full(len(P), 9.); at = np.zeros(len(P)); n = len(C)
        for i in range(n - 1): v = C[i + 1] - C[i]; t = np.clip((P - C[i]) @ v / (v @ v), 0, 1); q = np.linalg.norm(P - C[i] - t[:, None] * v, axis=1) - (R[i] + (R[i + 1] - R[i]) * t); m = q < d; d[m] = q[m]; at[m] = ((i + t) / (n - 1))[m]
        return d, at
    def f(P):
        d = np.full(len(P), 9.)
        for C, R, _ in L:
            lo, hi = C.min(0) - R.max() - .10, C.max(0) + R.max() + .10; m = ((P > lo) & (P < hi)).all(1)
            if m.any(): g = one(P[m], C, R)[0]; e = d[m]; h = np.clip(.5 + .5 * (e - g) / blend, 0, 1); d[m] = e * (1 - h) + g * h - blend * h * (1 - h)
        ell = lambda P, ce, r: (lambda q, r: (lambda a: a * (a - 1) / np.maximum(np.linalg.norm(q / r ** 2, axis=1), 1e-9))(np.linalg.norm(q / r, axis=1)))(P - np.array(ce, float), np.array(r, float))
        for ce, r in blobs: g = ell(P, ce, r); h = np.clip(.5 + .5 * (d - g) / blend, 0, 1); d = d * (1 - h) + g * h - blend * h * (1 - h)
        for ce, r in cut: g = -ell(P, ce, r); h = np.clip(.5 - .5 * (d - g) / .05, 0, 1); d = d * (1 - h) + g * h + .05 * h * (1 - h)
        return d
    A = np.concatenate([C for C, _, _ in L]); m = max(R.max() for _, R, _ in L) + .06; X, F = surface_net(f, np.eye(3), A.min(0) - m, A.max(0) + m, step); D = np.stack([np.stack(one(X, C, R)) for C, R, _ in L], 0); order = np.sort(D[:, 0], 0); gro = np.clip(1 - (order[1] - order[0]) / .035, 0, 1); uv, tip, rnd = [], np.zeros(len(X)), np.zeros(len(X)); own = D[:, 0].argmin(0); tip = D[own, 1, np.arange(len(X))]; rnd = (own * .618) % 1
    an = []
    for C, R, _ in L: T = unit(np.gradient(C, axis=0)); i = np.clip((D[len(an), 1] * (len(C) - 1)).round().astype(int), 0, len(C) - 1); U = unit(np.cross(T[i], [1., .1, 0])); V = np.cross(T[i], U); q = X - C[i]; an.append(np.arctan2((q * U).sum(1), (q * V).sum(1)) / (2 * math.pi))
    for q in F: q = np.array(q); o = np.bincount(own[q]).argmax(); a = an[o][q]; a = np.where(a - a[0] > .5, a - 1, np.where(a - a[0] < -.5, a + 1, a)); uv.append(np.stack([a, D[o, 1, q]], 1))
    P = c.put(X); at = np.array([0, 0, c.head.f['mouth_z'] - .055]); hold_ = smoothstep(hold[1], hold[0], np.linalg.norm((X - at)[:, [0, 2]], axis=1)); B0 = skin_rows(c, face_spot(c, 0., at[2])[None]).tocsr()[np.zeros(len(P), int)]; W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; s_ = B.Shell(P, F, sp.csr_matrix((len(P), len(c.P)))); F = B._outward(s_)
    return B.make_object(c, name, P, F, B=sp.diags(hold_) @ B0, W=W, mat=mat, uv=np.concatenate(uv), attrs={'tip': tip, 'rnd': rnd, 'groove': gro * .8})
