"""Changing instruments: nothing floats, nothing jumps. The old instrument is carried to its own stand, the new one is taken from its stand; the hands that carry are the hands that touch.
    prepare(p, acting)   before the trunk is built: when everything happens, the body turning to the stands, the violin coming down from the chin
    run(p, acting)       after the acts' hands: stands, paths of instruments, hands and strap during each change; before the first and after the last use a thing rests on its stand
    play(show, name, ...) the strap at one moment (called by Show._apply)
A guitarist who changes wears ONE strap all evening (over the left shoulder, round the back). It opens at both ends: a clip at the horn, a clip at the hip. So no loop ever has to pass over a big head, ears or antlers.
Every time comes from the score: a change lies between the last note before and the first note after; the script's own seconds (style 'swap') are used when there is room, and all shortened alike when there isn't (p.report says by how much)."""
import math
import numpy as np
from . import ik, hands, style, props, body as bd
from .ik import nrm, mv, tr, rotvec, basis, mat, inv, apply, mixm
from .tracks import ease, smooth, window, join, RATE
X, Y, Z = np.eye(3); WORN = ('egtr', 'bassgtr', 'nylon'); CHIN = ('violin', 'viola'); BOWED = CHIN + ('cello', 'dbass'); NS = 60; IS = 20         # strap: 60 points, the 20th lies on the shoulder


# ---------------------------------------------------------------- things that belong to a change: stands, bow holder, strap
def hanger(h, gap, back, low, foot):
    """a stand that holds an instrument by its neck: yoke at height h around the origin's axis, post `back` behind it, a pad at height `low`"""
    import instruments as ins
    I = ins.Instrument('hanger', 0, 1.)
    from instruments_geo import Geo, T, R
    g = Geo(); k = .011 * max(.6, min(1.2, h)); b = back + k * 1.6; top = h - .012
    g.tube([(0, b, .05), (0, b, top * .5), (0, b, top)], k, 'gold', 14); g.ball(k * 1.7, 'red', T(0, b, top + k))
    for a in (25, 155, 270): c, q = math.cos(math.radians(a)), math.sin(math.radians(a)); g.tube([(0, b, .055 + k), (c * foot * .5, b + q * foot * .5, .040), (c * foot, b + q * foot, k * .8)], k * .8, 'gold', 10); g.ball(k * 1.25, 'rubber', T(c * foot, b + q * foot, k * 1.1), 14, 8)
    g.tube([(0, b, top - .010), (0, b * .55, top - .006), (0, k * 2.2 + .010, top)], k * .75, 'gold', 10)
    w = gap + k * .9; g.tube([(-w, -k * 3.2, top + .012), (-w, -k * 1.5, top + .002), (-w, .008, top - .002), (-w * .5, k * 1.6 + .010, top - .003), (w * .5, k * 1.6 + .010, top - .003), (w, .008, top - .002), (w, -k * 1.5, top + .002), (w, -k * 3.2, top + .012)], k * .85, 'red', 12)
    for sg in (-1, 1): g.ball(k * 1.25, 'feltwhite', T(sg * w, -k * 3.2, top + .013), 14, 8)
    if low > 0: g.tube([(-.055, b - k * 1.2, low), (.055, b - k * 1.2, low)], k * 1.0, 'red', 12)
    I.part('stand', g); return I


def quiver(z0, z1, run, n, foot):
    """a holder for bows lying aslant, tip down: a cup for the tip at height z0, open clips at z1, `run` further along +y; the frog sticks out above. Root: the floor under the clips"""
    import instruments as ins
    I = ins.Instrument('quiver', 0, 1.)
    from instruments_geo import Geo, T
    g = Geo(); g.tube([(0, 0, .02), (0, 0, z1 - .030)], .007, 'gold', 12)
    for a in (90, 210, 330): c, q = math.cos(math.radians(a)), math.sin(math.radians(a)); g.tube([(0, 0, .040), (c * foot * .5, q * foot * .5, .030), (c * foot, q * foot, .007)], .006, 'gold', 10)
    d = np.array([0, run, z1 - z0]); d = d / np.linalg.norm(d); u = np.array([0, -d[2], d[1]]) if run > .02 else np.array([0, 1., 0]); u = u * (1 if u[2] >= 0 else -1); low = -u * .026
    for i in range(int(n)):
        x = 0. if n == 1 else (.055 if i else -.055); C, B = np.array([x, 0, z1]), np.array([x, -run, z0]); g.tube([(0, 0, z1 - .030), C + low * 1.1], .005, 'gold', 8); g.tube([C + low, B + low, B - d * .012 + low * .6, B - d * .016], .0045, 'gold', 8); g.ball(.011, 'red', T(*(B - d * .018)), 16, 10)
        for k in (0., .30): c = C + (B - C) * k; g.tube([c + X * .011 + u * .004, c + X * .012 + low * .45, c + low * .8, c - X * .012 + low * .45, c - X * .011 + u * .004], .0035, 'red', 8)
    I.part('quiver', g); return I


def sash(width, length, kind):
    """a strap lying straight along y, z outwards; play() bends it"""
    import instruments as ins
    I = ins.Instrument('sash', 0, 1.)
    from instruments_geo import Geo, frame
    g = Geo(); u = np.linspace(0, length, NS); p = np.c_[u * 0, u, u * 0]; n = np.tile(Z, (NS, 1)); g.strip(p, width, n, ('ribbon', 'strapgreen')[int(kind) % 2], lift=.001, thick=.003); [g.tube(p + X * sg * width * .42 + Z * .0042, .0011, 'cream', 6) for sg in (-1, 1)]
    for i in range(4, NS - 4, 4): ins.put_flake(g, width * .27, 'cream', frame(p[i], Z, Y), lift=.0048)
    for y in (0., length): g.box(width * .62, .030, .010, 'gold', .003, c=(0, y + (.008 if not y else -.008), .003))
    o = I.part('band', g); I.meta['length'] = length; m = len(o.data.vertices); a = np.empty(3 * m, 'f'); o.data.vertices.foreach_get('co', a); a = a.reshape(-1, 3).astype(float); q = np.clip(a[:, 1] / length * (NS - 1), 0, NS - 1 - 1e-6); I.meta['i'] = q.astype(int); I.meta['u'] = (q - I.meta['i'])[:, None]; I.meta['x'], I.meta['z'] = a[:, :1], a[:, 2:]; return I


def perch(h, run, foot):
    """a little stand beside a percussionist: two padded forks, `run` apart along -y, on which a mallet lies when nobody holds it. Root: the floor below the first fork; the shaft lies at height h"""
    import instruments as ins
    I = ins.Instrument('perch', 0, 1.)
    from instruments_geo import Geo
    g = Geo(); m = -.5 * run; g.tube([(0, m, .02), (0, m, h - .045)], .007, 'gold', 12); g.tube([(0, 0, h - .045), (0, -run, h - .045)], .006, 'gold', 10)
    for a in (90, 210, 330): c, q = math.cos(math.radians(a)), math.sin(math.radians(a)); g.tube([(0, m, .040), (c * foot * .5, m + q * foot * .5, .030), (c * foot, m + q * foot, .007)], .006, 'gold', 10)
    for y in (0, -run): g.tube([(0, y, h - .045), (0, y, h - .014)], .005, 'gold', 8); g.tube([(-.016, y, h + .008), (-.011, y, h - .009), (0, y, h - .013), (.011, y, h - .009), (.016, y, h + .008)], .0045, 'red', 8)
    I.part('perch', g); return I
def steps(width, treads):
    """a small flight of steps before a riser; treads: (from y, to y, height), numbers in a row, y away from the riser. Root: the floor at the riser's edge"""
    import instruments as ins
    I = ins.Instrument('steps', 0, 1.)
    from instruments_geo import Geo
    g = Geo(); q = np.reshape(treads, (-1, 3)); h = .5 * width
    for y0, y1, z in q:
        for k in range(1, 4): y = y0 + (y1 - y0) * (k - .5) / 3; w = .46 * (y1 - y0) / 3; g.tube([(-h, y - w * .2, z - .010), (h, y - w * .2, z - .010)], .010, 'red', 10); g.tube([(-h, y + w * .8, z - .010), (h, y + w * .8, z - .010)], .010, 'red', 10)
        for x in (-h, h): g.tube([(x, y0, z - .016), (x, y1, z - .016)], .012, 'gold', 10); g.tube([(x, y1 - .012, .006), (x, y1 - .012, z - .016)], .010, 'gold', 10); g.tube([(x, y0 + .012, .006), (x, y0 + .012, z - .016)], .010, 'gold', 10)
    I.part('steps', g); return I
def pouf(r, h):
    """a round cushion to sit on"""
    import instruments as ins
    I = ins.Instrument('pouf', 0, 1.)
    from instruments_geo import Geo, T
    g = Geo(); a = np.linspace(-math.pi / 2, math.pi / 2, 15); k = h * .46; g.lathe([(max(1e-4, r - k + k * math.cos(q)), h * .5 + h * .5 * math.sin(q)) for q in a], 'velvet', 48, cap0=True, cap1=True); b = np.linspace(0, 2 * math.pi, 65)[:-1]; g.tube(np.c_[r * 1.0 * np.cos(b), r * 1.0 * np.sin(b), b * 0 + h * .5], .006, 'gold', 8, True); I.part('pouf', g); return I
props.MAKE.update(perch=perch, steps=steps, hanger=hanger, quiver=quiver, sash=sash, pouf=pouf)


# ---------------------------------------------------------------- paths
def hump(u, k=1.): return np.sin(np.pi * np.clip(u, 0, 1) ** k) ** 2
def bump(u): u = np.clip(u, 0, 1); return 64 * (u * (1 - u)) ** 3
class Track:
    """a place that goes from one (moving) goal to the next; moves may overlap and stay smooth"""
    def __init__(s, t, M, Q=None, pole=None): n = len(t); s.t = t; s.M = np.array(np.broadcast_to(M, (n, 4, 4)), float); s.Q = None if Q is None else np.array(np.broadcast_to(Q, (n, 5, 4)), float); s.pole = None if pole is None else np.array(np.broadcast_to(pole, (n, 3)), float)
    def go(s, a, b, M, Q=None, pole=None, lift=None, open=.35):
        x = (s.t - a) / max(1e-3, b - a); u = ease(x); s.M = mixm(s.M, np.broadcast_to(M, s.M.shape), u)
        if lift is not None: s.M[:, :3, 3] += lift(x) if callable(lift) else np.outer(bump(x), lift)
        if Q is not None: s.Q = s.Q * (1 - u)[:, None, None] + Q * u[:, None, None]; f = 1 - open * bump(x); s.Q[:, 1:, 1:] *= f[:, None, None]
        if pole is not None: s.pole = s.pole * (1 - u)[:, None] + np.broadcast_to(pole, s.pole.shape) * u[:, None]
        return s


def elbow_to(P, side, pos):
    """where the elbow points for a hand at pos (n,3): out, back and down for a hand in front, and carried along as the arm swings round the shoulder. It turns over only where no hand goes (behind and above the other shoulder)"""
    u1 = nrm(np.array([.35 if side == 'L' else -.35, -.65, -.60])); po = np.asarray(POLE[side], float); e = nrm(po - u1 * (po @ u1)); u = nrm(pos - P.fk(f'upperarm01.{side}')[:, :3, 3]); return mv(ik.swing(np.broadcast_to(u1, u.shape), u), np.broadcast_to(e, u.shape))
def neutral(P, side, pos, pole):
    """the wrist's rotation when neither forearm nor wrist turns, for a hand at pos (n,3) with the elbow at pole"""
    r = P.rig; a, l, w = f'upperarm01.{side}', f'lowerarm01.{side}', f'wrist.{side}'; S = P.fk(a)[:, :3, 3]; H = [r.head(q) for q in (a, l, w)]; l1, l2 = np.linalg.norm(H[1] - H[0]), np.linalg.norm(H[2] - H[1]); d = pos - S; D = np.linalg.norm(d, axis=1); u = nrm(d); D = np.clip(D, .1 * (l1 + l2), (l1 + l2) * .998); q = nrm(pole - u * (pole * u).sum(1, keepdims=True)); ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); E = S + u * (l1 * ca)[:, None] + q * (l1 * np.sqrt(np.maximum(0, 1 - ca * ca)))[:, None]
    f0 = H[2] - H[1]; h0 = nrm(np.cross(H[1] - H[0], f0)); fr = lambda y, x: np.stack([x, y, np.cross(x, y)], -1); return fr(nrm(S + u * D[:, None] - E), nrm(np.cross(q, u))) @ fr(nrm(f0), nrm(h0 - nrm(f0) * (h0 @ nrm(f0)))).T @ r.M[r.i[w]][:3, :3]


class Hand(Track):
    """a hand's way from hold to hold. Its turn is blended as the forearm feels it (away from an untwisted arm), so that it never goes round the long way"""
    def __init__(s, P, side, t, M, Q, pole): super().__init__(t, M, Q, pole); s.P, s.side = P, side; s.v = s.rel(s.M)
    def base(s, pos): return neutral(s.P, s.side, pos, elbow_to(s.P, s.side, pos))
    def rel(s, M, k=0):
        """k: the frame whose short way counts (for a goal, the arrival: seen from far off its turn means nothing)"""
        v = ik.logvec(tr(s.base(M[:, :3, 3])) @ M[:, :3, :3]); a = np.linalg.norm(v, axis=1, keepdims=True); alt = v - 2 * np.pi * v / np.maximum(a, 1e-9); o = v.copy()          # of the two ways to say it, the one near the frame before
        for i, j in [(i, i - 1) for i in range(k + 1, len(v))] + [(i, i + 1) for i in range(k - 1, -1, -1)]:
            if np.linalg.norm(alt[i] - o[j]) < np.linalg.norm(v[i] - o[j]): o[i] = alt[i]
        return o
    def go(s, a, b, M, Q=None, pole=None, lift=None, open=.35):
        M = np.array(np.broadcast_to(M, s.M.shape)); v = s.rel(M, min(len(s.t) - 1, int(np.searchsorted(s.t, b)))); u = ease((s.t - a) / max(1e-3, b - a)); super().go(a, b, M, Q, pole, lift, open); s.v = s.v * (1 - u)[:, None] + v * u[:, None]; m = u < 1; R = s.base(s.M[:, :3, 3]) @ rotvec(s.v); s.M[m, :3, :3] = R[m]; return s


def one(P, k, m):
    """the trunk of frame k, m times"""
    q = ik.Pose(P.rig, m); q.loc = np.repeat(P.loc[k:k + 1], m, 0); q.R = {b: np.repeat(v[k:k + 1], m, 0) for b, v in P.R.items()}; return q
def frames(P, i):
    q = ik.Pose(P.rig, len(i)); q.loc = P.loc[i]; q.R = {b: v[i] for b, v in P.R.items()}; return q
def moved(P, bone): return P.fk(bone) @ np.linalg.inv(P.rig.M[P.rig.i[bone]])
ANG = np.linspace(-1.5, 1.5, 15)
def sleeve(p, side):
    """forearm and upper arm in their sleeves, as balls along the bones: (elbow to wrist: shares, radii), (shoulder to elbow: shares, radii)"""
    c = p.__dict__.setdefault('sleeves', {})
    if side not in c:
        S, E, W = (p.rig.head(f'{q}.{side}') for q in ('upperarm01', 'lowerarm01', 'wrist')); V = p.cloud['arms']; c[side] = []
        for a, b, us in ((E, W, np.linspace(.04, .96, 9)), (S, E, np.array([.55, .7, .85]))):
            d = b - a; L = np.linalg.norm(d); u = (V - a) @ d / L ** 2; r = np.linalg.norm(V - a - np.outer(u, d), axis=1); ok = r < .5 * L; c[side].append((us, np.array([np.percentile(r[m], 97) if (m := ok & (np.abs(u - x) < .06)).sum() > 5 else .03 * p.rig.H for x in us])))
    return c[side]
def arm_near(p, side, S, E, W, head, chest, guitars=(), air=.014):
    """how far forearm and upper arm come within `air` of the head, or into trunk and guitars, in m; S, E, W (..., 3); head, chest, guitars: (what takes armature space to rest space, broadcast against (..., balls, 3))"""
    (uf, rf), (uu, ru) = sleeve(p, side); F = E[..., None, :] + (W - E)[..., None, :] * uf[:, None]; U = S[..., None, :] + (E - S)[..., None, :] * uu[:, None]; d = np.maximum(rf + air - p.solid.head(apply(head, F)), 0).max(-1); d = np.maximum(d, (ru + .5 * air - p.solid.head(apply(head, U))).max(-1)); d = np.maximum(d, (rf + .002 - p.solid.torso(apply(chest, F)))[..., 2:].max(-1))
    for f, M in guitars: d = np.maximum(d, (rf + .002 - f(apply(M, F))).max(-1))
    st = style.of('swap'); return d + st.elbow_low[1] * np.maximum(0, E[..., 2] - S[..., 2] + st.elbow_low[0] * p.rig.H)          # and a raised elbow lays the sleeve against the jaw
def rush(v): return .4 * (v / 2) ** 2 + 12 * np.maximum(0, v - 2.8) ** 2          # what an elbow's speed (m/s) costs
def elbow_way(P, side, W, R, pole, avoid, span=1.5, k=31):
    """like ik.swivel, but the elbow's whole way is chosen at once: the easiest swivels that clear head, trunk and guitars and can be reached from one frame to the next without a rush"""
    n = len(W); an = np.linspace(-span, span, k); c = np.minimum(ik.arm_cost(P, side, W, R, pole, an, avoid), 400.); S = P.fk(f'upperarm01.{side}')[:, :3, 3]; l1, l2 = (np.linalg.norm(P.rig.head(f'{b}.{side}') - P.rig.head(f'{a}.{side}')) for a, b in (('upperarm01', 'lowerarm01'), ('lowerarm01', 'wrist')))
    d = W - S; D = np.linalg.norm(d, axis=1, keepdims=True); u = d / D; D = np.clip(D, .05 * (l1 + l2), .998 * (l1 + l2)); ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); p0 = nrm(pole - u * (pole * u).sum(1, keepdims=True)); E = np.stack([S + u * l1 * ca + mv(rotvec(u * a), p0) * l1 * np.sqrt(np.maximum(0, 1 - ca * ca)) for a in an], 1)
    best, back = c[0].copy(), np.zeros((n, k), int)
    for i in range(1, n): v = np.linalg.norm(E[i][None] - E[i - 1][:, None], axis=-1) * RATE; q = best[:, None] + rush(v); back[i] = q.argmin(0); best = q.min(0) + c[i]
    j = np.zeros(n, int); j[-1] = best.argmin()
    for i in range(n - 1, 0, -1): j[i - 1] = back[i, j[i]]
    a = smooth(an[j], .05); return mv(rotvec(u * a[:, None]), p0)
def ease_of(P, side, W, pole, avoid=None):
    """how hard each wrist pose W (n,4,4) is for the arm: bend, twist, reach (and what the arm is to avoid)"""
    S = P.fk(f'upperarm01.{side}')[:, :3, 3]; d = np.linalg.norm(W[:, :3, 3] - S, axis=1) / P.rig.arm; c = ik.arm_cost(P, side, W[:, :3, 3], W[:, :3, :3], pole, ANG, avoid).min(1); return c + (np.maximum(0, d - .93) / .03) ** 2 + (np.maximum(0, .42 - d) / .08) ** 2, d
POLE = dict(L=np.array([.70, .45, -.55]), R=np.array([-.70, .45, -.55]))


# ---------------------------------------------------------------- holds
def neck_left(act):
    """the left hand closed round the neck near the head, as for a chord: (wrist in the instrument's space, fingers)"""
    N = act.f.neck; k = act.q.kind; spec = {'bassgtr': ({1: [(3, 4)], 2: [(3, 5)], 3: [(2, 6)], 4: [(2, 7)]}, 4), 'egtr': ({1: [(4, 5)], 2: [(4, 6)], 3: [(3, 7)], 4: [(2, 8)]}, 5), 'nylon': ({1: [(4, 5)], 2: [(4, 6)], 3: [(3, 7)], 4: [(2, 8)]}, 5)}.get(k) or ({1: [(3, 2.)], 2: [(3, 4.)], 3: [(2, 5.)], 4: [(2, 6.)]}, 2.)
    F = N.solve([spec]); return F.M[0], F.Q[0]


def neck_right(act):
    """the right hand round the neck from behind, between body and left hand: palm at the back, fingers over the bass side, thumb along the treble side"""
    N, rig, I = act.f.neck, act.rig, act.inst; fr = 11. if act.q.kind != 'bassgtr' else 10.; m = np.array(I.at('thumb', fr)); y0, zb = m[1, 3], m[2, 3]; nh = I.meta['neck_half'](fr); top = np.array(I.at('fret', 1, 9))[2, 3]; r = np.array([rig.rad['R', f] for f in range(1, 6)]); pitch = 2.15 * r[2]; goal, out, w = np.zeros((1, 5, 3)), np.zeros((1, 5, 3)), np.array([[.5, .8, .8, .8, .7]])
    for f in range(1, 5): goal[0, f] = [-nh * .55, y0 + (1.6 - f) * pitch, top + r[f]]; out[0, f] = [-.3, 0, 1]
    goal[0, 0] = [nh + r[0] * .9, y0 + 1.6 * pitch, zb * .35]; out[0, 0] = [1, 0, 0]; t0 = np.array([.010, y0, zb - .012 - r[2]]); F = hands.fit(rig, 'R', goal, w, basis(np.array([-1., .1, .1]), Z), t0, field=N.field, out=out, outw=.1, pull=(.25, .06)); return F.M[0], F.Q[0]


def pinch(rig, side='R'):
    """thumb and forefinger closed on a clip: (point in the wrist's frame, fingers)"""
    Q = hands.NAT.copy(); Q[0] = np.radians([5, 10, 14, 25]); Q[1] = np.radians([0, 46, 60, 30]); Q[2] = np.radians([0, 54, 66, 34]); Q[3] = np.radians([0, 58, 68, 36]); Q[4] = np.radians([0, 56, 62, 34]); tip = lambda f: ik.finger_fk(rig, side, f, Q[None, f - 1])[0][0, 3]
    for _ in range(4):
        a, b = tip(1), tip(2); c = .5 * a + .5 * b; d = nrm(b - a)
        for f, q in ((1, c - d * (rig.rad[side, 1] * .95 + .002)), (2, c + d * (rig.rad[side, 2] * .95 + .002))): Q[f - 1] = ik.solve_finger(rig, side, f, q[None], np.ones(1), Q[None, f - 1])[0][0]
    return .5 * (tip(1) + tip(2)), Q


# ---------------------------------------------------------------- the strap
def trunk_(p):
    """the clothes over the trunk without a wide skirt: cloth that gives way to a hand and hangs outside a strap"""
    T = p.cloud['torso']; m = p.rig.meta; c = np.median(T[T[:, 2] > m['hip_z']][:, :2], 0); r = np.linalg.norm(T[:, :2] - c, axis=1); up = T[:, 2] > .45 * m['hip_z'] + .55 * m['shoulder_z']; return T[r < 1.28 * np.percentile(r[up], 98)]
class Sash:
    """the strap's shapes in the chest's rest frame: loose (lying on the clothes) and clipped to each guitar"""
    def __init__(s, p, guitars):
        from scipy.spatial import ConvexHull
        s.p = p; rig = p.rig; s.key = p.name + '.strap'; T = trunk_(p); nk, sh = rig.head('neck01'), rig.head('upperarm01.L'); S = nk * .45 + sh * .55; s.worn = []; st = style.of('swap')
        for g in guitars:
            I = g.inst; A, B = (np.array(g.G @ np.array(I.at(q)))[:3, 3] for q in ('strap_a', 'strap_b')); n = nrm(np.cross(A - S, B - S)); e = nrm(A - B); f = np.cross(n, e); L = T[np.abs((T - S) @ n) < .022 * rig.H]; q = np.c_[(L - S) @ e, (L - S) @ f]; h = q[ConvexHull(q).vertices]; c = h.mean(0); h = h + nrm(h - c) * .007
            ang = lambda v: np.arctan2(v[..., 1] - c[1], v[..., 0] - c[0]); a2, b2 = np.array([(A - S) @ e, (A - S) @ f]), np.array([(B - S) @ e, (B - S) @ f]); a0, a1, a_s = ang(a2), ang(b2), ang(np.zeros(2)); way = 1 if ((a_s - a0) % (2 * np.pi)) < ((a1 - a0) % (2 * np.pi)) else -1; rel = lambda a: ((a - a_s) * way + np.pi) % (2 * np.pi) - np.pi        # angle from the shoulder, positive towards the back
            m = len(h); D = np.vstack([h[i] + (h[(i + 1) % m] - h[i]) * u for i in range(m) for u in np.linspace(0, 1, 12)[:-1]]); k = ((ang(D) - a_s) * way) % (2 * np.pi); o = np.argsort(k); D, k = D[o], k[o]; ring = lambda x: np.stack([np.interp(np.asarray(x) % (2 * np.pi), np.r_[k - 2 * np.pi, k, k + 2 * np.pi], np.tile(D[:, j], 3)) for j in (0, 1)], -1); ka, kb = -((a_s - a0) * way % (2 * np.pi)), ((a1 - a_s) * way) % (2 * np.pi); w3 = lambda q: S + np.outer(q[:, 0], e) + np.outer(q[:, 1], f)
            def shape(front, back): pts = np.vstack([line(front), line(back)[1:]]); nn = nrm(pts - c); nn[1:-1] = nrm(np.c_[-np.gradient(pts, axis=0)[1:-1, 1], np.gradient(pts, axis=0)[1:-1, 0]]); sg = np.sign((nn * (pts - c)).sum(1, keepdims=True)); nn = smooth2(nn * np.where(sg == 0, 1, sg)); return w3(pts), nrm(np.outer(nn[:, 0], e) + np.outer(nn[:, 1], f))
            def line(q): d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; m_ = IS + 1 if q is not None and not line.back else NS - IS; line.back = not line.back; u = np.linspace(0, d[-1], m_); return np.stack([np.interp(u, d, q[:, j]) for j in (0, 1)], 1)
            line.back = False; t0 = min(-.05, ka + .12); worn = shape(np.vstack([a2, ring(np.linspace(t0, 0, 24))]), np.vstack([ring(np.linspace(0, kb - .12, 50)), b2])); s.worn.append(worn)
            if g is guitars[0]:                                              # loose: the front end lies on the chest, the other at the hip
                x = np.linspace(0, -2.4, 200); q = ring(x); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; kf = float(np.interp(st.strap_front * rig.H, d, x)); s.loose = shape(ring(np.linspace(kf, 0, 24)), ring(np.linspace(0, kb + st.strap_hip, 50)))
        ln = float(np.linalg.norm(np.diff(s.worn[0][0], axis=0), axis=1).sum()); sc = guitars[0].inst.scale; p.show.prop(s.key, 'sash', .05 * max(.6, sc), ln, int(p.name == 'mrs_claus')); s.rows = np.zeros((p.n, 2 * len(guitars) + 6), 'f4')         # weights front, back of each guitar; how far the ends are off that (m)
        s.data = dict(key=s.key, loose=np.stack(s.loose), worn=np.array([np.stack(w) for w in s.worn]))
def smooth2(v):
    for _ in range(3): v = np.vstack([v[:1], (v[:-2] + 2 * v[1:-1] + v[2:]) / 4, v[-1:]])
    return v
_i = np.arange(NS); FRONT = 1 - ease((_i - 14.) / 12.); BACK = 1 - FRONT; TF = ease((IS - _i) / IS); TB = ease((_i - 34.) / 25.)
def path_of(d, r):
    """points and outward normals of the strap for one row of weights"""
    K = len(d['worn']); r = np.asarray(r, float); w = (r[:K, None] * FRONT + r[K:2 * K, None] * BACK)[:, None, :, None]; a = d['loose'] + ((d['worn'] - d['loose']) * w).sum(0); return a[0] + np.outer(TF, r[2 * K:2 * K + 3]) + np.outer(TB, r[2 * K + 3:]), a[1]
def play(show, d, i, j, u):
    """bend the strap as it is at this moment"""
    q = d.get('sash')
    if not q: return
    r = q['rows'][i] * (1 - u) + q['rows'][j] * u; key = tuple(np.round(r, 5)); c = (q['key'], 'sash')
    if show._last.get(c) == key: return
    show._last[c] = key; I = show.I[q['key']]; m = I.meta; P, N = path_of(q, r); t = nrm(np.gradient(P, axis=0)); N = nrm(N - t * (N * t).sum(1, keepdims=True)); W = np.cross(t, N); k, v = m['i'], m['u']; at = lambda A: A[k] * (1 - v) + A[k + 1] * v; V = at(P) + at(W) * m['x'] + at(N) * m['z']; me = I.parts['band'].data; me.vertices.foreach_set('co', V.astype('f').ravel()); me.update()


# ---------------------------------------------------------------- one change
class Swap:
    """from act A to act B. s.t[name]: when things happen (film seconds)"""
    def __init__(s, p, i, qa, qb):
        s.p, s.i, s.st = p, i, style.of('swap'); st = s.st; s.a, s.b = a, b = qa.kind, qb.kind; s.ka, s.kb = f'{p.name}.{a}.{qa.look}', f'{p.name}.{b}.{qb.look}'; c = p.changes[i]
        last = max((n['end'] for n in qa.notes), default=c['t0']); nxt = min((n['t'] for n in qb.notes), default=c['t1'] + 1); s.last, s.next = last, nxt; room = nxt - st.ready - (last + st.let_ring); before = p.swaps
        s.sideA = 'R' if a in WORN and any(q.sideB == 'R' and q.kb == s.ka for q in before) else 'L'; s.sideB = 'L' if b in CHIN or any(q.sideA == 'L' and q.ka == s.kb for q in before) else 'R'
        s.lap = False; s.free_arm = a in WORN or b in WORN; s.script()
        if b in WORN and room < st.lap_below * s.need: s.lap = a in CHIN; s.script()          # no time for the strap at all: stay on the seat, the guitar on the thigh
        need = s.need; s.k = k = min(st.stretch, room / need); s.t0 = last + st.let_ring + min(st.linger, .35 * max(0, room - need * k)); s.t = {q: s.t0 + v * k for q, v in s.e.items()}; s.t1 = s.t0 + need * k; p.report[f'change {a} {b}'] = dict(start=round(s.t0, 2), ready=round(s.t1, 2), next_note=round(nxt, 2), wants=round(need, 2), has=round(room, 2), speed=round(1 / k, 2), **(dict(lap=True) if s.lap else {}))
    def script(s):
        """the order of the hands' tasks in the script's own seconds; each hand does one thing at a time"""
        st, a, b = s.st, s.a, s.b; e = s.e = {}; r = l = 0.
        def step(name, d): e[name] = d
        # --- putting away
        if a in WORN:
            e['hip0'] = r; r += st.reach; e['hip1'] = r; r += st.click; e['hip2'] = r; r += st.carry_end; e['hip3'] = r; e['horn0'] = r; r += st.reach_near; e['horn1'] = r; r += st.click; e['horn2'] = r; r += st.carry_end; e['horn3'] = r; e['gripL'] = st.reach
            if s.sideA == 'L': o = r - .10
            else: e['neckR'] = r; r += st.reach; o = e['neckR1'] = r; l = r + st.overlap
        else:
            e['bow0'] = r; r += st.reach if a in CHIN else st.reach + .15; e['bow1'] = r; r += st.bow_in; e['bow2'] = r; e['gripL'] = st.reach; o = .05 if a in CHIN else r + st.reach
            if a == 'dbass': e['bout0'] = r; r += st.reach; e['bout1'] = r
        d = st.to_stand * (1.35 if a == 'dbass' else 1.); e['away0'] = o; e['away1'] = o + d; e['rest'] = o + d + st.settle_stand
        if a == 'dbass': r = e['bout2'] = o + d
        if s.sideA == 'L': l = e['rest'] + st.let_go
        else: r = e['rest'] + st.let_go
        # --- taking up
        if b in WORN:
            if s.sideB == 'R': e['take0'] = r; r += st.reach_far; e['take1'] = r; o = r + st.grasp; e['up0'] = o; e['up1'] = o + st.from_stand; e['up2'] = e['up1'] + st.to_chest; e['neckL0'] = max(l, e['up1'] - .10); e['neckL1'] = max(e['neckL0'] + st.reach, e['up2'] - .08); r = max(e['up2'], e['neckL1'] + st.overlap)
            else: e['take0'] = l; l += st.reach_far; e['take1'] = l; o = l + st.grasp; e['up0'] = o; e['up1'] = o + st.from_stand; e['up2'] = e['up1'] + st.to_chest; r = max(r, e['up2'] - .25)
            e['free'] = r
            if s.lap: e['down0'] = e['up2'] - .15; e['down1'] = e['down0'] + st.weight; e['play0'] = r; e['play1'] = r + st.back_to_play; s.need = max(e['play1'], e['down1']); return
            e['chest0'] = r; r += st.reach_near; e['chest1'] = r; r += st.carry_end; e['chest2'] = r; r += st.click; e['back0'] = r; r += st.reach_near; e['back1'] = r; r += st.carry_end; e['back2'] = r; r += st.click; e['down0'] = r - .10; e['down1'] = r - .10 + st.weight; e['play0'] = r + st.after_weight; e['play1'] = e['play0'] + st.back_to_play; s.need = max(e['play1'], e['down1'])
        else:
            e['take0'] = l; l += st.reach; e['take1'] = l; o = l + st.grasp; e['up0'] = o; e['up1'] = o + st.from_stand; e['up2'] = e['up1'] + st.to_chest; e['nbow0'] = r; r += st.reach; e['nbow1'] = r; r += st.grasp; e['nbow2'] = r; r += st.bow_in; e['nbow3'] = r; r += st.to_chest; e['play1'] = r; s.need = max(r, e['up2'])
    def body(s):
        """turn and bend towards the stands, a look at each, and the violin comes down"""
        B, st, T, t, H = s.p.body, s.st, s.p.T, s.t, s.p.rig.H; sg = dict(L=1., R=-1.)
        def reach(side, a, b, k=1.):
            w = k * window(T, [(a, b)], max(.15, .38 * s.k), max(.15, .45 * s.k)) * sg[side]; B.hip[:, 2] += np.radians(st.turn_hip) * w; B.spine[:, 2] += np.radians(st.turn_chest) * w; B.spine[:, 1] += np.radians(st.lean_side) * w; B.spine[:, 0] += np.radians(st.lean_front) * np.abs(w); B.shift[:, 0] += st.shift * H * w; B.shift[:, 2] -= st.dip * H * np.abs(w)
        reach(s.sideA, t['away1'], t['rest']); reach(s.sideB, t['take1'], t['up0'], 1.)
        if 'bow1' in t and s.a in BOWED: reach('R', t['bow1'], t['bow2'], .5)
        if 'nbow1' in t: reach('R', t['nbow1'], t['nbow2'], .5)
        look = lambda a, b, what, w=1.2: s.p.gaze.append((a, b, what, w))
        look(t['away0'], t['rest'], 'left' if s.sideA == 'L' else 'right'); look(t['take0'] + .1, t['up1'], 'left' if s.sideB == 'L' else 'right')
        if 'hip0' in t: look(t['hip0'] + .05, t['hip1'], 'right'); look(t['horn0'], t['horn2'], 'right')
        if 'chest0' in t:
            look(t['chest1'], t['back0'], 'right'); look(t['up1'], t['chest1'], 'left', 1.); look(t['back1'] - .2, t['down1'] - .1, 'right'); w = window(T, [(t['down1'] - .02, t['down1'] + .02)], .12, .35); B.shift[:, 2] -= st.weight_dip * H * w; B.spine[:, 0] += np.radians(1.5) * w
        if s.a in CHIN:                                # down from the chin at once, not at the end of the part's window
            f = 1 - ease((T - s.t0) / max(.30, st.off_chin * s.k)); m = T > s.last; i0 = np.searchsorted(T, s.last); lvl = s.A.up[max(0, i0 - 1)]; s.A.up = np.where(m, np.where(T < s.B.q.a + 1.2, lvl * f, 0), s.A.up); B.hold = np.where((T > s.last) & (T < s.next - 1.), np.minimum(np.where(T < s.t1 + .5, lvl, 1.) * np.where(T < s.t1 + .5, f, 1.), 1.), B.hold) if not s.b in CHIN else np.where((T > s.last) & (T <= s.t1), lvl * f, B.hold)
    # -- the geometry of it, once the trunk is known
    def run(s, sash):
        p, st, t, A, B, rig = s.p, s.st, s.t, s.A, s.B, s.p.rig; i0, i1 = np.searchsorted(p.T, s.t0 - .02), min(p.n, np.searchsorted(p.T, max(s.t1, s.t['rest'] + .5)) + 2); s.idx = i = np.arange(i0, i1); tt = p.T[i]; s.P = P = frames(p.P, i); C3 = moved(P, 'spine03'); k_at = s.k_at = lambda x: int(np.clip(np.searchsorted(p.T, x), 0, p.n - 1))
        grab = lambda act, V: V[np.clip(i - act.i[0], 0, len(act.i) - 1)]; own = lambda act, x: tuple(grab(act, v) for v in act.mine[x])
        h = {x: Hand(P, x, tt, *own(A, x)) for x in 'LR'}; pc, pq = p.pinch; loosen = .3
        OA = Track(tt, grab(A, A.X)); LA, LAq = s.hold(A, 'L'); restA = s.park(A, s.sideA, k_at(t['rest'])); fwd = np.array([0, -1., 0]); up = Z; H = rig.H
        restB = s.park(B, s.sideB, k_at(t['take1']))
        if s.b in WORN and s.a in BOWED: V = sample(B.inst, 160); p.obst.append(('way', np.vstack([apply(mixm(restB['M'], moved(P, 'spine03')[-1] @ B.G, np.array(u)), V) + np.array([0, -1., 0]) * .10 * rig.H * 4 * u * (1 - u) for u in (0, .25, .5, .75, 1.)])))
        # the old one goes to its stand
        s.ways = []; num = lambda a: next((j for j, q in enumerate(p.guitars) if q.key == a.key), None); ga = num(A)
        if s.a in WORN:
            hang = restA['M'].copy(); hang[:3, 3] += Z * st.clear * H + restA['front'] * st.clear * .5 * H; o0, o1 = t['away0'], t['away1']; mid = .5 * (o0 + o1); low = OA.M.copy(); low[:, :3, 3] += (fwd * st.yield_ - up * st.yield_ * .7) * H; OA.go(t['hip2'], t['horn1'], low); s.make_room(OA, fwd, up); way = mixm(OA.M, np.broadcast_to(hang, OA.M.shape), .42); way[:, :3, 3] += fwd * .10 * H + up * .03 * H; OA.go(o0, mid + .10 * (o1 - o0), way); OA.go(mid - .12 * (o1 - o0), o1, hang)
        elif s.a in CHIN:                                                # the violin goes where the hand takes it, so that the forearm never turns the long way round
            hang = restA['M'].copy(); hang[:3, 3] += Z * st.clear * .5 * H + restA['front'] * st.clear * H; L = h['L']; tie = mixm(inv(OA.M) @ L.M, np.broadcast_to(LA, L.M.shape), ease((tt - s.t0) / (t['gripL'] - s.t0))); tie[:, 2, 3] -= st.let_down * H * bump((tt - s.t0) / (t['gripL'] - s.t0)); L.go(t['away0'], t['away1'], hang @ LA, LAq, POLE['L'], lift=fwd * .05 * H, open=0.); OA.M = L.M @ inv(tie)
        else: hang = restA['M'].copy(); hang[:3, 3] += Z * .012 * H + restA['front'] * .03 * H; OA.go(t['away0'], t['away1'], hang, lift=Z * .015 * H)
        OA.go(t['away1'] - .10 * s.k, t['rest'], restA['M'])
        if s.a != 'dbass': s.clear(A, OA, window(tt, [(t['away0'] + .25 * s.k, t['away1'] - .12)], .25, .15), t['away0'])
        s.objs = {A.key: OA.M}
        if s.a in CHIN: L.M = OA.M @ tie; L.v = L.rel(L.M)
        else: s.around(h['L'], s.t0, t['gripL'], OA.M @ LA, LAq, POLE['L'], None, [(s.field(A), OA.M)], open=.3, side='L')
        if s.sideA == 'L' and s.b in WORN and s.sideB == 'R' and t['neckL0'] - t['rest'] > .45: h['L'].go(t['rest'] + .04, min(t['neckL0'], t['rest'] + .75), *(q[i] for q in p.H['L'][:2]), lift=fwd * .05 * H, open=.5)          # it doesn't cling to the old neck while the body turns to the new one
        # the right hand first
        if s.a in WORN:
            s.strap(sash, h['R'], ga, off=True, guitar=OA.M, C3=C3, other=[(s.field(B), np.broadcast_to(restB['M'], OA.M.shape))])
            if s.sideA == 'R': RA, RAq = s.hold(A, 'R'); s.around(h['R'], t['neckR'], t['neckR1'], OA.M @ RA, RAq, POLE['R'], fwd * .06 * H, [(s.field(A), OA.M)])
            if A.key + '.pick' in p.objs: Mk = np.array(A.r.tool[np.clip(i - A.i[0], 0, len(A.i) - 1)]); rk = s.pick_rest(A); s.objs[A.key + '.pick'] = OA.M @ mixm(Mk, np.broadcast_to(rk, Mk.shape), ease((tt - s.t0) / .16))
        else: s.bow(A, h['R'], grab, t['bow0'], t['bow1'], t['bow2'], True)
        if s.a == 'dbass': G, Gq = s.hold(A, 'bout'); h['R'].go(t['bout0'], t['bout1'], OA.M @ G, Gq, POLE['R'], lift=fwd * .08 * H)
        # the new one comes
        OB = Track(tt, restB['M']); hang = restB['M'].copy(); hang[:3, 3] += Z * st.clear * H + restB['front'] * st.clear * .8 * H; LB, LBq = s.hold(B, 'L')
        if s.b in WORN:
            wornB = C3 @ B.G; high = wornB.copy(); high[:, :3, 3] += up * st.raise_ * H + fwd * st.off_body * H; piv = high[:, :3, 3] + mv(high[:, :3, :3], np.broadcast_to(np.array([0, .10 * B.inst.meta['scale_length'], 0]), (len(high), 3))); turn = rotvec(np.array([0, 0, -np.radians(st.neck_out)])); high[:, :3, 3] = piv + (high[:, :3, 3] - piv) @ turn.T; high[:, :3, :3] = turn @ high[:, :3, :3];          # the neck points away from the player on the way, so that the head passes beside the face
            OB.go(t['up0'], t['up1'], mixm(np.broadcast_to(hang, high.shape), high, .22)); OB.go(t['up1'] - .30 * (t['up1'] - t['up0']), t['up2'], high, lift=fwd * .05 * H); OB.go(t['down0'], t['down1'], wornB); s.clear(B, OB, window(tt, [(t['up0'] + .1, t['up2'] - .30 * s.k)], .1, .28 * s.k), t['up0'])
            if s.sideB == 'R': RB, RBq = s.hold(B, 'R'); h['R'].go(t['take0'], t['take1'], OB.M @ RB, RBq, POLE['R'], lift=fwd * .04 * H, open=.6); s.around(h['L'], t['neckL0'], t['neckL1'], OB.M @ LB, LBq, POLE['L'], fwd * .05 * H, [(s.field(B), OB.M)], open=.6, side='L')
            else: h['L'].go(t['take0'], t['take1'], OB.M @ LB, LBq, POLE['L'], lift=fwd * .04 * H, open=.6)
            if not s.lap: s.strap(sash, h['R'], num(B), off=False, guitar=OB.M, C3=C3, other=[(s.field(A), np.broadcast_to(restA['M'], OB.M.shape))])
            if not s.lap and s.free_arm: q = h['R'].M.copy(); v = q[:, :3, 3] - C3[:, :3, 3]; v[:, 2] = 0; q[:, :3, 3] += nrm(v) * st.hip_off * H; h['R'].go(t['back2'] - .06, t['back2'] + .20, q)          # the guitar settles against the body: the hand that has closed the clip gives way outward
            s.around(h['R'], t['play0'], t['play1'], *own(B, 'R'), fwd * .05 * H, [(s.field(B), OB.M)] + ([(s.field(A), np.broadcast_to(restA['M'], OB.M.shape))] if s.free_arm else []), open=.2); s.around(h['L'], t['down1'], max(t['play1'], t['down1'] + .45), *own(B, 'L'), None, [(s.field(B), OB.M)], open=.35, side='L')
            if B.key + '.pick' in p.objs: Mk = np.array(B.r.tool[np.clip(i - B.i[0], 0, len(B.i) - 1)]); rk = s.pick_rest(B); s.objs[B.key + '.pick'] = OB.M @ mixm(np.broadcast_to(rk, Mk.shape), Mk, ease((tt - (t['play1'] - .12)) / .12))
        else:
            old = B.i, B.t; B.i, B.t = i, tt; q = getattr(B, '_sub', None); lap = B.resting(); B.i, B.t = old; L = h['L']; L.go(t['take0'], t['take1'], restB['M'] @ LB, LBq, POLE['L'], lift=fwd * .05 * H, open=.6); L.go(t['up0'], t['up0'] + .6 * (t['up1'] - t['up0']), hang @ LB); L.go(t['up0'] + .3 * (t['up1'] - t['up0']), t['up2'], lap @ LB, lift=fwd * .04 * H); on = tt >= t['up0']; OB.M[on] = (L.M @ inv(LB))[on]; s.clear(B, OB, window(tt, [(t['up0'] + .1, t['up1'])], .1, .25), t['up0']); L.M[on] = (OB.M @ LB)[on]; L.v = L.rel(L.M); s.bow(B, h['R'], grab, t['nbow0'], t['nbow1'], t['nbow2'], False); h['L'].go(t['up2'], t['up2'] + .4, *own(B, 'L'), open=.1)
        s.objs[B.key] = OB.M
        if s.sideA == 'L' and s.a not in CHIN: s.slide(h['L'], OA.M, t['gripL'], t['rest'])
        if s.b in WORN: s.slide(h['L'], OB.M, t['neckL1'] if s.sideB == 'R' else t['take1'], t['down1'])
        p.report[f'ways round {s.a}-{s.b} (time, mm in before, after)'] = s.ways
        # write it down; the elbows take the easiest way in between
        iw = inv(p.world[i]); inner = window(tt, [(s.t0 + .35, s.t1 - .35)], .3)
        for x in 'LR':
            q = h[x]; po = elbow_to(P, x, q.M[:, :3, 3]); a = elbow_way(P, x, q.M[:, :3, 3], q.M[:, :3, :3], po, s.off_arm(x, q.M[:, :3, 3], [(s.field(a_), inv(s.objs[a_.key])) for a_ in (A, B) if a_.q.kind in WORN])) if x == 'R' and s.free_arm else ik.swivel(P, x, q.M[:, :3, 3], q.M[:, :3, :3], po, smooth=lambda v: smooth(v, .18), span=1.5); H_ = p.H[x]; H_[0][i], H_[1][i], H_[2][i] = q.M, q.Q, q.pole * (1 - inner[:, None]) + a * inner[:, None]
        for k, M in s.objs.items(): O = p.objs.setdefault(k, np.full((p.n, 4, 4), np.nan)); O[i] = p.world[i] @ M
        s.h = h; return s
    def make_room(s, O, fwd, up):
        """the right hand comes for the neck between body and guitar: the left hand holds the guitar out for it, sleeve and all"""
        t, r = s.t, s.st.arm_room
        if s.sideA == 'R': M = O.M.copy(); M[:, :3, 3] += (fwd * r[0] - up * r[1]) * s.p.rig.H; O.go(t['horn2'], t['neckR'] + .6 * (t['neckR1'] - t['neckR']), M)
    def heads(s, i):
        """the head as it will be held (p.seen, from the first round), as a movement from rest"""
        return s.p.seen[i] if getattr(s.p, 'seen', None) is not None else moved(s.P, 'spine01')[i - s.idx[0]]
    def off_arm(s, side, W, guitars=()):
        """for ik.swivel: what an elbow costs whose arm comes near the chin, or goes through trunk and guitars"""
        S = s.P.fk(f'upperarm01.{side}')[:, :3, 3]; hd, C = inv(s.heads(s.idx))[:, None], inv(moved(s.P, 'spine03'))[:, None]; G = [(f, M[:, None]) for f, M in guitars]; return lambda E: 4 * (arm_near(s.p, side, S, E, W, hd, C, G) / .010) ** 1.5
    def slide(s, h, O, a, b):
        """a hand that holds a neck slides down it as far as the arm asks, instead of losing it"""
        from scipy.ndimage import maximum_filter1d
        y = nrm(O[:, :3, 1]); d = h.M[:, :3, 3] - s.P.fk(f'upperarm01.{h.side}')[:, :3, 3]; c = (d * y).sum(1); far = (d * d).sum(1) - (.97 * s.p.rig.arm) ** 2; k = np.where(far > 0, c - np.sqrt(np.maximum(0, c * c - far)), 0); k = np.clip(k, 0, .22 * s.p.rig.H) * window(h.t, [(a, b)], .2, .35); k = smooth(maximum_filter1d(k, 9), .06); h.M[:, :3, 3] -= y * k[:, None]; h.v = h.rel(h.M); s.slid = getattr(s, 'slid', 0) + k; s.p.report[f'hand slides down the neck {a:.1f}'] = f'{100 * k.max():.1f} cm'
    def field(s, act):
        if act.key not in s.p.fields: V = sample(act.inst, 4000); s.p.fields[act.key] = hands.Field.of(act.inst, V.min(0) - .10, V.max(0) + .10, .016 * max(.6, act.inst.scale))
        return s.p.fields[act.key]
    def clear(s, act, O, w, a):
        """an instrument on its way keeps clear of head, chest and legs: it is held a little further out where it would come too near"""
        from scipy.ndimage import maximum_filter1d
        p = s.p; F = s.field(act); r = np.random.default_rng(4); few = lambda V, n: V[r.permutation(len(V))[:n]]; rig = p.rig; q = np.concatenate([apply(moved(s.P, b)[:, None], few(p.cloud[c], n)) for c, b, n in (('torso', 'spine03', 500), ('head', 'spine01', 700))], 1); f = moved(s.P, 'spine04')[:, :3, 1] * -1; f[:, 2] = 0; f = nrm(f); tot = np.zeros(len(w))
        for _ in range(4):
            d = F(apply(inv(O.M)[:, None], q)).min(1); need = np.maximum(0, s.st.room * rig.H - d) * w; need = smooth(maximum_filter1d(need, 9), .07); O.M[:, :3, 3] += f * need[:, None]; tot += need
        p.report[f'{act.q.kind} held out'] = f'{100 * tot.max():.1f} cm at {p.T[s.idx][tot.argmax()]:.2f}'
    def around(s, R, a, b, M, Q, pole, lift, guitars, open=.35, side='R'):
        """a hand's way from one place to the next, bent so that it goes round the guitars (tracks) and the body, not through them"""
        p = s.p; H = p.rig.H; T = R.t; k = np.nonzero((T > a) & (T < b))[0]; lift = np.zeros(3) if lift is None else np.asarray(lift, float)
        if len(k) < 3: return R.go(a, b, M, Q, pole, lift=lift, open=open)
        nd, rs, shapes = (90, (.05, .10, .16, .23), (0, .6, 1., 1.6)) if side == 'R' else (40, (.05, .10, .16), (0, 1.))
        S = Hand(frames(s.P, k), side, T[k], R.M[k], R.Q[k], R.pole[k]); S.v = R.v[k].copy(); cut = lambda v, d: v[k] if v is not None and np.ndim(v) == d else v; S.go(a, b, cut(M, 3), Q if Q is None or np.ndim(Q) == 2 else Q[k], cut(pole, 2), open=open); u0 = (T[k] - a) / (b - a)
        K, rad = hands.points(p.rig, side, S.Q); few = max(1, len(np.asarray(rad).ravel()) // 32) if np.ndim(rad) == 1 else max(1, np.shape(rad)[-1] // 32); K, rad = K[..., ::few, :], rad[..., ::few]; q = apply(S.M[:, None], K); dirs = nrm(np.random.default_rng(3).normal(size=(nd, 3))); cand = np.vstack([lift, *[lift + dirs * r * H for r in rs]]); cand, ks = np.tile(cand, (len(shapes), 1)), np.repeat(shapes, len(cand)); us = np.array([bump(u0) if k_ == 0 else hump(u0, k_) for k_ in shapes])[np.repeat(np.arange(len(shapes)), len(cand) // len(shapes))]; C = inv(moved(s.P, 'spine03')[k]); hd = inv(moved(s.P, 'spine01')[k]); air = .010 if side == 'R' and s.free_arm else 0.; S0 = s.P.fk(f'upperarm01.{side}')[k][None, :, :3, 3]; two = np.zeros_like(cand); swing = lambda x: np.sin(2 * np.pi * np.clip(x, 0, 1)) * hump(x)          # two: out on one side, back on the other
        if air: hd = inv(s.heads(s.idx[k]))
        def turned(c, t2, u): return apply(mat(S.base(S.M[:, :3, 3] + np.outer(u, c) + np.outer(swing(u0), t2)) @ rotvec(S.v), S.M[:, :3, 3])[:, None], K)          # the hand's points as it will be turned on this way
        def price(cand, two, us):
            """(what each way costs, how deep the hand gets on it frame by frame)"""
            L = cand[:, None] * us[:, :, None] + two[:, None] * swing(u0)[None, :, None]; way = q[None] + L[:, :, None]; bad = np.zeros(way.shape[:3])
            for F, G in guitars: bad = np.maximum(bad, rad - F(apply(inv(G[k])[None, :, None], way)))
            for F, W, more in ((p.solid.torso, C, 0.), (p.solid.head, hd, air + .004 * (air > 0))): bad = np.maximum(bad, (rad + more - F(apply(W[None, :, None], way))) * (.8 if not more else 1.))
            e = bad.max(2); W_ = S.M[None, :, :3, 3] + L; far = np.linalg.norm(W_ - S0, axis=-1) / p.rig.arm; far = np.maximum(0, far - np.maximum(.97, np.linalg.norm(S.M[None, :, :3, 3] + np.outer(bump(u0), lift) - S0, axis=-1) / p.rig.arm)).max(1); v = np.linalg.norm(np.diff(W_, axis=1), axis=-1).max(1) * RATE
            if air: out = np.clip((S0[..., 0] - W_[..., 0]) / .10, 0, 1) * np.maximum(0, W_[..., 2] - S0[..., 2] + .10 * H); far = far + (out ** 2).mean(1) * 4e3 / 60          # beside the body the hand stays low: up there the shoulder would rise to the jaw
            return (s.arm_on_way(side, k, W_, guitars, S.M, u0, 60 * far + (np.maximum(0, e - .004) ** 2).sum(1) * 4e4 / len(k)) if air else 0.) + 60 * far + 1.5 * np.maximum(0, v - 2.6) ** 2 + (np.maximum(0, e - (.001 if air else .004)) ** 2).sum(1) * (4e5 if air else 4e4) / len(k) + 2.5 * np.linalg.norm(cand - lift, axis=1) / H + (.8 * np.linalg.norm(cand, axis=1) + 2 * np.linalg.norm(two, axis=1)) / H, e
        cost, e = price(cand, two, us); first = e[0].max(); g = np.random.default_rng(6)
        for sd in (.06, .03, .015, .008) * (air > 0): b_ = int(np.argmin(cost)); q = turned(cand[b_], two[b_], us[b_]); o = np.argsort(cost)[:12]; o = np.r_[o, g.choice(o, 260)]; n = np.r_[np.zeros(12), np.ones(260)][:, None] * sd * H; cand, two, us, ks = cand[o] + n * g.normal(size=(272, 3)), two[o] + n * g.normal(size=(272, 3)), us[o], ks[o]; cost, e = price(cand, two, us)
        j = int(np.argmin(cost)); s.ways.append((round(a, 2), round(1e3 * first), round(1e3 * e[j].max()))); return R.go(a, b, M, Q, pole, lift=lambda x: np.outer(bump(x) if ks[j] == 0 else hump(x, ks[j]), cand[j]) + np.outer(swing(x), two[j]), open=open)
    def arm_on_way(s, side, k, W, guitars, M, u0, first):
        """the arm behind the hand on each way W (ways, frames, 3): what its best elbow costs, frame by frame"""
        o = np.full(len(W), 1e3); best = np.argsort(first)[:220]; f = np.arange(0, len(k), 3); P = frames(s.P, k[f]); S = P.fk(f'upperarm01.{side}')[:, :3, 3]; l1, l2 = (np.linalg.norm(s.p.rig.head(f'{b}.{side}') - s.p.rig.head(f'{a}.{side}')) for a, b in (('upperarm01', 'lowerarm01'), ('lowerarm01', 'wrist'))); w = W[best][:, f]; d = w - S; D = np.linalg.norm(d, axis=-1, keepdims=True); u = d / D; D = np.clip(D, .1 * (l1 + l2), .998 * (l1 + l2)); ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); po = elbow_to(P, side, M[f, :3, 3]); q = nrm(po - u * (po * u).sum(-1, keepdims=True)); hd, C = inv(s.heads(s.idx[k[f]]))[:, None], inv(moved(P, 'spine03'))[:, None]; G = [(F, inv(X[k[f]])[:, None]) for F, X in guitars]; c, El = [], []
        for a in np.linspace(-1.4, 1.4, 9): qa = mv(rotvec(u * a), q); E = S + u * l1 * ca + qa * l1 * np.sqrt(np.maximum(0, 1 - ca * ca)); c.append((arm_near(s.p, side, S, E, w, hd, C, G) / .010) ** 2 * 3 + .15 * a * a); El.append(E)
        c, El = np.minimum(c, 1e3), np.array(El); b = c[:, :, 0]          # and it has to get from one elbow to the next in time
        for i in range(1, len(f)): b = c[:, :, i] + (b[:, None] + rush(np.linalg.norm(El[None, :, :, i] - El[:, None, :, i - 1], axis=-1) * RATE / 3)).min(0)
        o[best] = b.min(0) / len(f) * 4; return o
    def measure(s):
        """after everything is posed: the hands on what they carry, the instruments against the body, both every film frame"""
        p, t = s.p, s.t; P, i = p.P, s.idx[::2]; T = p.T[i]; o = {}; name = f'{s.a}-{s.b}'; W = {x: P.fk(f'wrist.{x}')[i] for x in 'LR'}; iw = inv(p.world[i])
        def grip(x, act, a, b):
            m = (T >= a) & (T <= b)
            if m.any(): G = iw[m] @ p.objs[act.key][i][m]; e = apply(G, s.hold(act, x)[0][:3, 3]) - W[x][m][:, :3, 3]; y = nrm(G[:, :3, 1]); e = e - y * (e * y).sum(1, keepdims=True) * (x == 'L'); o.setdefault(('change', name, 'neck'), []).append((T[m], np.linalg.norm(e, axis=1)))
        grip('L', s.A, t['gripL'], t['rest'] if s.sideA == 'L' else t['neckR1']); g = ('neckL1', 'down1') if s.b in WORN and s.sideB == 'R' else ('take1', 'up2'); grip('L', s.B, t[g[0]], t[g[1]])
        if s.sideB == 'R' and s.b in WORN: grip('R', s.B, t['take1'], t['free'])
        if s.sideA == 'R': grip('R', s.A, t['neckR1'], t['rest'])
        for x in 'LR':                                                     # the free hand, on its way, against the instrument it is about to touch
            K, rad = hands.points(p.rig, x, p.H[x][1][i]); q = apply(W[x][:, None], K)
            for act in (s.A, s.B):
                if act.q.kind in WORN and x == 'R': o['change', name, act.q.kind, 'hand in'] = (T, 1000 * np.maximum(0, rad * .9 - s.field(act)(apply(inv(iw @ p.objs[act.key][i])[:, None], q))).max(1))
        r = np.random.default_rng(2); few = lambda V, n: V[r.permutation(len(V))[:n]]; body = [(few(p.cloud['torso'], 700), 'spine03'), (few(p.cloud['head'], 900), 'head'), *[(few(p.cloud['legs'][p.cloud['legs'][:, 0] * g > 0], 200), f'upperleg01.{x}') for x, g in (('L', 1), ('R', -1))]]
        for act in (s.A, s.B):
            F = s.field(act); G = inv(iw @ p.objs[act.key][i]); d = np.zeros(len(i)); f = {}
            for c, b in body: q = apply(moved(P, b)[i][:, None], c); e = np.maximum(0, -F(apply(G[:, None], q))).max(1); f[b] = e; d = np.maximum(d, e)
            o['change', name, act.q.kind, 'in body'] = (T, d * 1000); s.p.report[f'{name} {act.q.kind} mm in'] = {b: (round(1e3 * float(e.max())), round(float(T[e.argmax()]), 2)) for b, e in f.items()}
        return {k: tuple(np.concatenate(q) for q in zip(*v)) if isinstance(v, list) else v for k, v in o.items()}
    def hold(s, act, how):
        f = dict(L=neck_left, R=neck_right, bout=bout_right)[how]; k = act.key, how
        if s.p.holds.get(k) is None: s.p.holds[k] = f(act)
        return s.p.holds[k]
    def pick_rest(s, act):
        """a pick in its holder at the edge of the guitar's top, near the playing hand"""
        return mat(act.r.PM[-1][:3, :3], act.r.PM[-1][:3, 3] + np.array([.018, -.02, .006]) * act.inst.scale)
    def strap(s, sash, R, g, off, guitar, C3, other=()):
        """the clips at hip and horn: the right hand opens or closes them, the strap's ends go with it"""
        p, st, t = s.p, s.st, s.t; K = len(sash.worn); T = p.T[s.idx]; rows = sash.rows; pc, pq = p.pinch; act = (s.A if off else s.B); H = p.rig.H
        names = (('hip', 'hip0', 'hip1', 'hip2', 'hip3', K + g, 2 * K + 3, NS - 1), ('horn', 'horn0', 'horn1', 'horn2', 'horn3', g, 2 * K, 0)) if off else (('horn', 'chest0', 'chest1', 'chest2', 'back0', g, 2 * K, 0), ('hip', 'back0', 'back1', 'back2', 'down0', K + g, 2 * K + 3, NS - 1)); PIN = {0: 3, NS - 1: NS - 5}      # held a little inside the clip
        for what, a, b, c, d, col, oc, pt in names:
            u = ease((T - (t[c] if off else t[b])) / max(1e-3, (t[d] - t[c]) if off else (t[c] - t[b]))); w = 1 - u if off else u; rows[s.idx, col] = w; nn = (sash.loose[1][pt] + sash.worn[g][1][pt]) * .5; rows[np.ix_(s.idx, range(oc, oc + 3))] += np.outer(bump(u) * st.end_out * H, nn); after = np.arange(s.idx[-1] + 1, p.n); before = np.arange(0, s.idx[0]); rows[after, col] = 0. if off else 1.
            if off: rows[before, col] = np.maximum(rows[before, col], 0) if any(q is not s and q.i < s.i for q in p.swaps) else 1.
        # where the ends are while the guitar moves: the clipped end stays on its button
        M = guitar @ np.linalg.inv(act.G)[None]; rel = inv(C3) @ M
        for col, oc, pt in ((g, 2 * K, 0), (K + g, 2 * K + 3, NS - 1)): q = sash.worn[g][0][pt]; d = apply(rel, np.broadcast_to(q, (len(T), 3))) - q; rows[np.ix_(s.idx, range(oc, oc + 3))] += d * rows[s.idx, col][:, None]
        i_ = s.idx; a_, d_ = (t['horn0'], t['horn2']) if off else (t['chest0'] + .1, t['chest2'] + .05)
        eye = p.world[i_] @ C3; spot = np.array([path_of(sash.data, rows[k])[0][3] for k in i_]); new = off not in s.__dict__.setdefault('eyes', {})
        if new: s.eyes[off] = np.zeros((p.n, 3)); p.gaze.append((a_, d_, s.eyes[off], 1.6)); w = window(p.T, [(t['hip1'] if off else a_ + .10, t['horn3'] if off else d_ - .05)], .40, .40); p.body.neck[:, 0] -= np.radians(st.chin_up) * w
        v = apply(eye, spot); s.eyes[off][:] = v[0]; s.eyes[off][i_] = v; s.eyes[off][i_[-1]:] = v[-1]
        for what, a, b, c, d, col, oc, pt in names:
            ends = np.array([path_of(sash.data, rows[k])[0] for k in s.idx]); best = None
            for pin in ((3, 6, 9) if pt == 0 else (NS - 5, NS - 8, NS - 11)):          # held as near the clip as hand and wrist allow
                e = apply(C3, ends[:, pin]); at = [(s.k_at(t[x]), e[s.k_at(t[x]) - s.idx[0]], rel[s.k_at(t[x]) - s.idx[0]] @ act.G) for x in ((b, d) if off else (c, b))]; give = np.stack([(sash.loose[1][pt] + sash.worn[g][1][pt]) * .5, Z if pt == 0 else Z * 0])
                if s.free_arm: G1, c1 = s.easy(at[:1], (what, pin, 'clip'), off, act, give); G2, c2 = s.easy(at[1:], (what, pin, 'end'), off, act, give, G1[0]); W, c_ = (G1, G2), c1 + c2          # at the clip, then with the loose end on the chest: the hand may turn a little between the two
                else: W, c_ = s.easy(at, (what, pin), off, act, give)
                if best is None or c_ + .5 * abs(pin - pt) / 3 < best[0]: best = c_ + .5 * abs(pin - pt) / 3, W, e, pin
            _, W, e, pin = best
            if s.free_arm: (W, slack), (W2, slack2) = W; u = ease((T - (t[c] if off else t[b])) / max(1e-3, (t[d] - t[c]) if off else (t[c] - t[b]))); u = u if off else 1 - u; W = ik.slerp(np.broadcast_to(W, (len(T), 3, 3)), np.broadcast_to(W2, (len(T), 3, 3)), u); slack = slack * (1 - u)[:, None] + slack2 * u[:, None]
            else: W = W[0]
            if s.free_arm: rows[np.ix_(s.idx, range(oc, oc + 3))] += window(T, [(t[b] - .02, t[d])], .14, .14)[:, None] * slack; e = apply(C3, np.array([path_of(sash.data, rows[k])[0][pin] for k in s.idx]))          # the end is drawn a little off clothes and guitar while fingers hold it
            p.report[f'clip {what} {act.q.kind} {"off" if off else "on"}'] = ([p.report.pop(f'clip {(what, pin, q)} {act.q.kind}') for q in ('clip', 'end')] if s.free_arm and f"clip {(what, pin, 'clip')} {act.q.kind}" in p.report else p.report.pop(f'clip {(what, pin)} {act.q.kind}', None)) or p.report.get(f'clip {what} {act.q.kind} {"off" if off else "on"}'); [p.report.pop(k) for k in list(p.report) if k.startswith("clip ('")]; M = mat(np.broadcast_to(C3[:, :3, :3] @ W, (len(T), 3, 3)), np.zeros((len(T), 3))); M[:, :3, 3] = e - mv(M[:, :3, :3], np.broadcast_to(pc, (len(T), 3))); s.around(R, t[a] - .10 * s.k * (s.free_arm and off and pt == 0), t[b], M, pq, POLE['R'], np.array([-.02, -.05, 0]) * H, [(s.field(act), guitar), *other])
    def easy(s, at, what, off, act, give, near=None):
        """the hand's turn (in the chest's frame) that pinches the strap's end, at the guitar and on the clothes, without entering body or guitar and with an easy wrist. at: [(frame, the end, the guitar in the chest's frame)]; give: two ways (chest) in which the end gives, up to `slack`; near: a turn it should not be far from. Returns ((turn, how far the end is drawn), cost)"""
        p = s.p; key = (what, act.key, off)
        if key in p.eases: return p.eases[key]
        r = np.random.default_rng(5); m = 1200; pc, pq = p.pinch; K, rad = hands.points(p.rig, 'R', pq[None]); tr_ = p.tree_torso; field = s.field(act); chest = what[0] == 'horn'; wide = len(tr_.data) < .9 * len(p.cloud['torso']); seen = [(P, moved(P, 'spine03')[0], e, np.linalg.inv(G), np.linalg.inv(s.heads(np.array([k]))[0])) for P, e, G, k in ((one(p.P, k, m), e, G, k) for k, e, G in at)]
        def one_(Rr, P, C, e, ig, hd, D):
            M = mat(C[:3, :3] @ Rr, np.zeros((m, 3))); M[:, :3, 3] = e + D @ C[:3, :3].T - mv(M[:, :3, :3], np.broadcast_to(pc, (m, 3))); c, d = ease_of(P, 'R', M, POLE['R']); q = apply(np.linalg.inv(C) @ M[:, None], np.broadcast_to(K[0], (m, *K[0].shape))); dd, j = tr_.query(q); near = tr_.data[j]; ax = np.array([0, near[..., 1].mean()]); inside = np.linalg.norm(q[..., :2] - ax, axis=-1) < np.linalg.norm(near[..., :2] - ax, axis=-1); deep = np.where(inside, dd, -dd) + rad; dg = rad - field(apply(ig[None, None], q)); c = c + 40 * s.free_arm * np.maximum(0, (rad + .012 - p.solid.head(apply(hd @ C, q))).max(1)) / .02; deep = np.maximum(deep, rad - (p.solid.torso(q) if chest else np.minimum(p.solid.torso(q), p.solid.legs(q)))) if chest or s.free_arm and not wide else deep; k_, lim = (60, .002) if s.free_arm else (25, .004); return c + k_ * np.maximum(0, deep.max(1) - lim + (.006 if chest else .014) * s.free_arm) / .02 + k_ * np.maximum(0, dg.max(1) - lim) / .02, d, deep, dg
        def arm_(Rr, P, C, e, ig, hd, D):
            """how much harder it gets with the arm's own thickness"""
            M = mat(C[:3, :3] @ Rr, np.zeros((len(Rr), 3))); M[:, :3, 3] = e + D @ C[:3, :3].T - mv(M[:, :3, :3], np.broadcast_to(pc, (len(Rr), 3))); P = frames(P, np.arange(len(Rr))); S_ = P.fk('upperarm01.R')[:, :3, 3]; iC = np.linalg.inv(C); return ease_of(P, 'R', M, POLE['R'], lambda E: 6 * (arm_near(p, 'R', S_, E, M[:, :3, 3], hd, iC, [(field, ig @ iC)]) / .010) ** 1.5)[0] - ease_of(P, 'R', M, POLE['R'])[0]
        top = np.array([1., .7] if chest else [2., 0.]) * s.st.slack * p.rig.H * s.free_arm
        def cost(Rr, w):
            D = w * top @ give; c, d, deep, dg = zip(*(one_(Rr, *q, D) for q in seen)); c = sum(c) + 1.5 * w.sum(1) + (0 if near is None else 2 * (np.linalg.norm(ik.logvec(near.T @ Rr), axis=1) / 1.) ** 2)
            if s.free_arm: g = np.argsort(c)[:160]; a = np.full(len(c), 1e3); a[g] = sum(arm_(Rr[g], *q, D[g]) for q in seen); c = c + a
            return c, np.max(d, 0), np.max(deep, 0), np.max(dg, 0)
        Rr, w = ik.unquat(r.normal(size=(m, 4))), r.random((m, 2)); c, d, deep, dg = cost(Rr, w)
        for v in (.35, .15) + (.08,) * s.free_arm: o = np.argsort(c)[:12]; k = r.integers(0, 12, m - 12); best, bw = Rr[o], w[o]; Rr = np.concatenate([best, best[k] @ rotvec(r.normal(0, v, (m - 12, 3)))]); w = np.concatenate([bw, np.clip(bw[k] + r.normal(0, v, (m - 12, 2)), 0, 1)]); c, d, deep, dg = cost(Rr, w)
        b = int(np.argmin(c)); p.report[f'clip {what} {act.q.kind}'] = dict(cost=round(float(c[b]), 2), reach=round(float(d[b]), 2), in_body=round(1e3 * float(deep[b].max()), 1), in_guitar=round(1e3 * float(dg[b].max()), 1)); p.eases[key] = (Rr[b], w[b] * top @ give), float(c[b]); return p.eases[key]
    def bow(s, act, R, grab, a, b, c, away):
        """the bow into its holder, or out of it"""
        p = s.p; key = act.key + '.bow'; H0, Q0, poleb = act.b.Hu(np.zeros(1))[0], act.b.grip.Q[0], POLE['R']; q = s.quiver(act, H0, s.k_at(b)); rest = q['M'][int(act.key != p.bowers[0].key)]; over = rest.copy(); over[:3, 3] += (Z * .5 - rest[:3, 0] * .5) * .13 * p.rig.H; Rk = R
        if away: B0 = grab(act, act.bowM); tie = mixm(inv(B0) @ grab(act, act.mine['R'][0]), np.broadcast_to(H0, B0.shape), ease((R.t - a) / (b - a))); R.go(a, b, over @ H0, Q0, poleb, lift=np.array([0, -.05, 0]) * p.rig.H, open=0.); R.go(b - .10 * s.k, c, rest @ H0); s.objs[key] = R.M @ inv(tie)
        else: old = act.i, act.t; act.i, act.t = s.idx, R.t; lap = act.bow_rest(); act.i, act.t = old; go = b + s.st.grasp * s.k; R.go(a, b, rest @ H0, Q0, poleb, lift=np.array([0, -.03, .02]) * p.rig.H); R.go(go, c + .10 * s.k, over @ H0); R.go(c, s.t1, lap @ H0, lift=np.array([0, -.04, 0]) * p.rig.H); s.objs[key] = np.where((R.t >= go)[:, None, None], R.M @ np.linalg.inv(H0), rest)
    def quiver(s, act, H0, k):
        """where the bow holder stands: at the right, frog at an easy height"""
        p = s.p
        if getattr(p, 'quiv', None): return p.quiv
        rig = p.rig; L = max(a.inst.bow.meta['hair_length'] for a in p.bowers) * 1.03; n = len(p.bowers); m = 7000; r = np.random.default_rng(7); U = lambda a, b: r.uniform(a, b, m); ph, rr, al, ro, th = U(np.radians(10), np.radians(140)), U(.35, .88), U(0, 6.283), U(0, 6.283), r.choice(np.radians([10, 30, 45, 58]), m); P = one(p.P, k, m); S = P.fk('upperarm01.R')[0, :3, 3]; f = np.stack([S[0] - np.sin(ph) * rr * rig.arm, S[1] - np.cos(ph) * rr * rig.arm, np.maximum(L * np.cos(th) + .03, U(.30, .80) * S[2])], 1)
        hz = np.stack([np.cos(al), np.sin(al), 0 * al], 1); x = hz * np.sin(th)[:, None] - np.outer(np.cos(th), Z); a = nrm(np.cross(x, Z)); y = a * np.cos(ro)[:, None] + np.cross(x, a) * np.sin(ro)[:, None]; M = mat(np.stack([x, y, np.cross(x, y)], -1), f); W = M @ H0; W2 = W.copy(); W2[:, :3, 3] -= x * .10 * rig.H; c = ease_of(P, 'R', W, POLE['R'])[0] + .5 * ease_of(P, 'R', W2, POLE['R'])[0]; good = np.argsort(c)[:700]; x, f, M, hz, c, th = x[good], f[good], M[good], hz[good], c[good], th[good]
        mid = f + x * (.42 * L); foot = mid * [1, 1, 0]; c = c + sum(s.crowd([f + x * (u * L) for u in (0, .25, .5, .75, 1.)] + [foot + [0, 0, .02], foot + [0, 0, .10]], .035 * rig.H, None) for _ in (0,)) + s.elsewhere(foot) + 2 * np.maximum(0, -f[:, 1] / rig.H - .22) / .1; b = int(np.argmin(c)); o, d = f[b], x[b]; side = np.cross(-hz[b], Z); Ms = []
        for j in range(n): Mj = M[b].copy(); Mj[:3, 3] = o + side * (.055 * (2 * j - 1) if n > 1 else 0); Ms.append(Mj)
        e = o + d * L; kq = p.name + '.quiver'; p.show.prop(kq, 'quiver', float(e[2]), float(mid[b][2]), float(np.linalg.norm((mid[b] - e)[:2])), n, float(.085 * rig.H)); p.objs[kq] = p.world @ mat(np.stack([side, -hz[b], Z], -1), foot[b]); p.quiv = dict(M=Ms); p.obst.append(('quiver', o + np.outer(np.linspace(0, 1, 12), d * L))); p.report['bow holder'] = dict(cost=round(float(c[b]), 2), at=np.round(o, 2).tolist(), lean=round(float(np.degrees(th[b])))); return p.quiv
    def elsewhere(s, q):
        """not beside the riser, not at somebody else's place (q in armature space)"""
        import stage_plan as SP
        p = s.p; W = p.world[s.k_at(s.t0)]; w = apply(W[None], q); c = np.zeros(len(q)); own = [np.array(z.place['pos']) for z in p.stints if z.place]; others = np.array([v['pos'] for v in p.show.C['stations'].values() if all(np.linalg.norm(np.array(v['pos']) - o) > .1 for o in own)])
        for i, v in enumerate(w): z = SP.floor_z(v[0], v[1]); c[i] = (0 if z is not None and abs(z - W[2, 3]) < .01 else 50.) + 8 * max(0, .55 - np.linalg.norm(others - v[:2], axis=1).min()) / .1
        return c
    def crowd(s, clouds, room, own):
        """how much things at these places (list of (m,3), or (m,k,3)) come too near the player, standing or sitting, and what stands there already"""
        from scipy.spatial import cKDTree
        t = getattr(s.p, 'tree_body', None)
        if t is None: t = s.p.tree_body = cKDTree(s.p.space)
        c = 0.
        for q in clouds:
            c = c + 20 * np.maximum(0, room - t.query(q)[0]) / .03
            for o in (o for kk, o in s.p.obst if kk != own): c = c + 12 * np.maximum(0, .02 + room * .4 - cKDTree(o).query(q)[0]) / .03
        return c
    def park(s, act, side, k):
        """the stand of an instrument: near enough for that hand, facing the audience, out of everybody's way. Found once"""
        p, rig = s.p, s.p.rig; key = act.key
        if key in p.parks: return p.parks[key]
        I = act.inst; kind = act.q.kind; big = kind == 'dbass'; Hw, _ = s.hold(act, side); pts = sample(I); m0 = I.meta; back = np.radians(dict(dbass=9.).get(kind, 4.)); nut = m0.get('nut_y', m0.get('scale_length')); yk = nut * (1.0 if kind in WORN else .985) + (.0 if kind in WORN or big else .012 * I.scale); lowest = pts[:, 1].min(); zb = float(np.array(I.at('thumb', 1.))[2, 3]) if not big else float(np.array(I.at('thumb', 1.))[2, 3])
        hs = (0.,) if big else tuple(np.array((.40, .50, .60, .70, .80, .9)) * rig.meta['shoulder_z']); sg = 1 if side == 'L' else -1; g = np.array(np.meshgrid(np.radians(np.arange(25, 141, 12)), np.linspace(.30, .92, 7), np.radians(np.arange(-80, 81, 20)), hs)).reshape(4, -1).T; m = len(g); P = one(p.P, k, m); S = P.fk(f'upperarm01.{side}')[0, :3, 3]
        ps = g[:, 2]; f = np.stack([np.sin(ps), -np.cos(ps), 0 * ps], 1); y = nrm(np.cos(back) * Z - np.sin(back) * f); R = basis(y, f); gp = Hw[:3, 3]; W0 = mv(R, np.broadcast_to(gp, (m, 3))); at = np.stack([S[0] + sg * np.sin(g[:, 0]) * g[:, 1] * rig.arm, S[1] - np.cos(g[:, 0]) * g[:, 1] * rig.arm, 0 * ps], 1); low = mv(R, np.broadcast_to([0, lowest, 0.], (m, 3)))[:, 2]; o = at - W0 * [1, 1, 0]; o[:, 2] = np.maximum((g[:, 3] - W0[:, 2]) if not big else -low, -low + (.03 if not big else 0.)); M = mat(R, o); W = M @ Hw; c, d = ease_of(P, side, W, POLE[side]); W2 = W.copy(); W2[:, :3, 3] += Z * .03 * rig.H; c = c + .3 * ease_of(P, side, W2, POLE[side])[0]
        c = c + .9 * (ps / np.radians(60)) ** 2 + 3 * np.maximum(0, -at[:, 1] / rig.H - .10) / .1 + 4 * np.maximum(0, .27 - np.abs(at[:, 0]) / rig.H) / .05; good = np.argsort(c)[:260]; w = apply(M[good][:, None], np.broadcast_to(pts, (len(good), *pts.shape))); from_ = s.crowd([w.reshape(-1, 3)], .030 * rig.H, act.key).reshape(len(good), -1).max(1); foot = apply(M[good], np.broadcast_to([0, yk, zb], (len(good), 3))) * [1, 1, 0]; c2 = c[good] + from_ + s.elsewhere(foot); b = good[int(np.argmin(c2))]; Mb = M[b]; n = apply(Mb, np.array([0, yk, zb])); fr = f[b]; body = float(I.meta['body_z'][0]) if 'body_z' in I.meta else -.05; bz = apply(Mb, np.array([0, .02 * I.scale if kind in WORN else .35 * yk, body])); bk = max(.03, (n - bz) @ fr + .012); lowz = bz[2] if kind in WORN + CHIN else apply(Mb, np.array([0, .45 * yk, body]))[2]
        gap = float(m0['neck_half'](1) if kind in WORN else np.max(m0['neck_half'](1))) + .004; hk = f'{p.name}.stand-{kind}'; p.show.prop(hk, 'hanger', float(n[2]), gap, float(bk), float(lowz), (.17 if big else .14) * rig.H); root = mat(np.stack([np.cross(-fr, Z), -fr, Z], -1), n * [1, 1, 0]); p.objs[hk] = p.world @ root
        r = p.parks[key] = dict(M=Mb, front=fr); p.obst.append(('stand ' + key, apply(Mb, pts))); p.report[f'stand {kind}'] = dict(cost=round(float(c2.min()), 2), arm=round(float(c[b]), 2), reach=round(float(d[b]), 2), at=np.round(n, 2).tolist(), turn=round(float(np.degrees(ps[b])))); return r


def bout_right(act):
    """the flat of the right hand on the shoulder of a double bass"""
    rig, I = act.rig, act.inst; L = I.meta['body_length']; pts = sample(I, 6000); m = (pts[:, 1] > .72 * L + 0) & (pts[:, 1] < .80 * L); w = pts[m][:, 0].min(); r = rig.rad['R', 3]; q = np.array([w - r * .6, .76 * L, 0.]); pm = np.linalg.inv(rig.palm['R']); R = basis(np.array([.15, .35, .9]), np.array([1., 0, 0])); Q = hands.NAT * np.array([1, .35, .35, .4])[None]; return mat(R, q - R @ np.array([0, .35 * sum(rig.meta['fingers']['R'][2]), 0])) @ pm, Q


def sample(I, n=420):
    """points on an instrument as drawn, in its root's space"""
    import bpy
    bpy.context.view_layer.update(); W = I.root.matrix_world.inverted(); V = []
    for o in I.objs:
        if o.type != 'MESH' or 'strap' in o.name: continue
        m = len(o.data.vertices); a = np.empty(3 * m, 'f'); o.data.vertices.foreach_get('co', a); M = np.array(W @ o.matrix_world); V.append(a.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3])
    V = np.vstack(V); return V[np.random.default_rng(1).permutation(len(V))[:n]]


# ---------------------------------------------------------------- called by plan.Player.bake and acts.changes
# ---------------------------------------------------------------- walking from place to place
def stance(p):
    """where the feet stand by themselves (body.Body.legs), in the player's own place: {side: (4,4)}"""
    from .tracks import rng
    r = p.rig; H = r.H; o = {}
    for x, sg in (('L', 1), ('R', -1)): g = rng(p.name, 'feet'); front = 'LR'[int(g.integers(0, 2))]; yaw = np.radians(12 + 5 * g.random()) * sg; M0 = r.M[r.i[f'foot.{x}']]; o[x] = mat(rotvec(Z * yaw) @ M0[:3, :3], M0[:3, 3] + np.array([sg * .022 * H, (-.012 if x == front else .018) * H, 0]))
    return o
class Walk:
    """from one station to another: tools are laid on their perches, the feet step in turn, each standing still until it is lifted; steps are built where a riser is too high for the legs"""
    def __init__(s, p, i, qa, qb):
        s.p, s.i, s.st, s.qa, s.qb = p, i, style.of('walk'), qa, qb; st = s.st; s.a, s.b = qa.kind, qb.kind; c = p.changes[i]
        s.last = max((n['end'] if qa.kind == 'voice' else min(n['end'], n['t'] + .5) for n in qa.notes), default=c['t0']); s.next = min((n['t'] for n in qb.notes), default=c['t1'] + 1)
    def lay(s, pa, ya, pb, yb):
        """the way on the floor: [(foot, place (4,4) in the world, time from the first step)]"""
        import stage_plan as SP
        fl = lambda u: (lambda z: pa[2] if z is None else z)(SP.floor_z(*(pa[:2] + (pb - pa)[:2] * u))); z = np.array([fl(u) for u in np.linspace(0, 1, 400)]); leg = sum(s.p.rig.meta['leg']); s.steps = None
        return s.stairs(pa, ya, pb, yb, leg) if np.abs(np.diff(z)).max() > .5 * leg else s.round_about(pa, ya, pb, yb, s.st.step * leg)          # a riser too high for one step
    def stairs(s, pa, ya, pb, yb, leg):
        """between timpani and choir: straight back out of the arc of kettles, turning where there is room for the tail, up two small steps square to the riser, across to the place; or the same way down"""
        import stage_plan as SP
        st = s.st; H = s.p.rig.H; up = s.a == 'timpani'; D, yd, C, yc = (pa, ya, pb, yb) if up else (pb, yb, pa, ya); f = lambda y: np.array([np.sin(y), -np.cos(y)]); r = np.radians(st.stairs_at); n = np.array([np.sin(r), np.cos(r)]); E = np.array(SP.PODIUM) + n * SP.R2; lo, hi = float(D[2]), float(C[2]); m = int(np.ceil((hi - lo) / (st.rise * leg))) - 1; w = st.tread * H
        T = [(k * w, (k + 1) * w, (hi - lo) * (1 - (k + 1) / (m + 1))) for k in range(m)]; s.steps = dict(at=E, dir=-n, z=lo, treads=T); W = D[:2] - f(yd) * st.back_timpani * H; low = E - n * (m - .5) * w; top = E + n * st.landing * H; s.nodes = [D[:2], W, low, top, C[:2]][::1 if up else -1]
        head = lambda v: np.arctan2(v[0], -v[1]); mix = lambda a, b, u: a + ((b - a + np.pi) % (2 * np.pi) - np.pi) * u; sg = 1 if up else -1; y0, y1, y2 = head(sg * (low - W)), head(sg * n), head(sg * (C[:2] - top)); climb = [(E - n * .5 * (a + b), lo + h, 1, mix(y0, y1, .6)) for a, b, h in T[::-1]] + [(top, hi, 1, mix(y1, y2, .5))]; k_ = int(np.ceil(np.linalg.norm(C[:2] - top) / leg - .15)); on = [(top + (C[:2] - top) * k / k_, hi, 0, y2) for k in range(1, k_)]; to = lambda u, y: (D[:2] + (W - D[:2]) * u, lo, 0, y); half = (W + (low - W) * .42, lo, 0, y0)
        if up: seq = [to(.55, mix(yd, y0, .12)), to(1., mix(yd, y0, .55)), half] + climb + on
        else: seq = on[::-1] + climb[::-1] + [half, to(1., mix(y0, yd, .6)), to(.5, yd)]
        return s.tread(seq, pa, ya, pb, yb, (seq[0][3] - ya + np.pi) % (2 * np.pi) - np.pi)
    def round_about(s, pa, ya, pb, yb, L):
        """on the flat: back out of the instrument while turning, across, and in from behind"""
        import stage_plan as SP
        p, st = s.p, s.st; H = p.rig.H; back = dict(timpani=st.back_timpani, chimes=st.back_chimes); f = lambda y: np.array([np.sin(y), -np.cos(y)]); A, D = pa[:2], pb[:2]; B, C = A - f(ya) * back.get(s.a, 0.) * H, D - f(yb) * back.get(s.b, 0.) * H; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi; s.nodes = [A, B, C, D]; way = np.arctan2((C - B)[0], -(C - B)[1]); t0, t1 = wrap(way - ya), wrap(yb - way); lim = np.radians(st.pivot); n = lambda q, tn: max(1, int(np.ceil(np.linalg.norm(q) / L)), int(np.ceil(abs(tn) / lim))); n0, n1, n2 = n(B - A, t0), n(C - B, 0), n(D - C, t1)
        seq = [(A + (B - A) * k / n0, ya + t0 * k / n0) for k in range(1, n0 + 1)] + [(B + (C - B) * k / n1, way) for k in range(1, n1 + 1)] + [(C + (D - C) * k / n2, way + t1 * k / n2) for k in range(1, n2)]; return s.tread([(q, pa[2] if (z := SP.floor_z(*q)) is None else z, 0, yw) for q, yw in seq], pa, ya, pb, yb, t0)
    def tread(s, seq, pa, ya, pb, yb, t0):
        """feet in turn for the hips' places [(xy, floor, on stairs, yaw)], then both to where they stand at the end"""
        p, st = s.p, s.st; sn = stance(p); sg = dict(L=1., R=-1.); wd = {x: abs(sn[x][0, 3]) * st.narrow for x in 'LR'}; ez = sn['L'][2, 3]; yb_ = np.mean([sn[q][1, 3] for q in 'LR']); out = {x: rotvec(Z * np.radians(4.) * sg[x]) @ p.rig.M[p.rig.i[f'foot.{x}']][:3, :3] for x in 'LR'}; s.M0 = {x: mat(rotvec(Z * ya), pa) @ sn[x] for x in 'LR'}; M1 = {x: mat(rotvec(Z * yb), pb) @ sn[x] for x in 'LR'}; o = []; x = 'L' if t0 >= 0 else 'R'
        for q, z, stair, yw in seq: R = rotvec(Z * yw); o.append((x, mat(R @ out[x], np.array([*q, z]) + R @ np.array([sg[x] * wd[x], yb_, ez])), st.stair if stair else st.time, yw)); x = 'R' if x == 'L' else 'L'
        for k in range(2): o.append((x, M1[x], st.time, yb)); x = 'R' if x == 'L' else 'L'
        return o
    def plan(s, places):
        """times: hands first, then the feet, then the hands again"""
        st = s.st; pa, ya, pb, yb = places; s.F = s.lay(pa, ya, pb, yb); need = sum(q[2] for q in s.F); e = {}; r = 0.; tool = lambda k: k != 'voice'
        if tool(s.a): e['lay0'] = 0.; e['lay1'] = st.reach; e['off'] = r = st.reach + st.let_go
        e['go0'] = r + (0 if not tool(s.a) else .05); r = e['go0'] + need; e['go1'] = r
        if tool(s.b): e['take0'] = r - .30; e['take1'] = e['take0'] + st.reach; e['has'] = e['take1'] + st.grasp; e['own'] = r = e['has'] + st.ready
        else: e['own'] = r = r + .2
        room = s.next - (.25 if tool(s.b) else 1.2) - (s.last + st.after); k = min(st.brisk if s.a == 'voice' else st.stretch, room / r); at = lambda b: s.t0 + b * k; s.t0 = s.last + st.after + min(st.linger, .35 * max(0, room - r * k))
        if s.a == 'timpani' and s.b == 'voice': g = e['go0']; k = (s.next - .05 - st.leave) / (r - g); s.t0 = st.leave - g; at = lambda b: st.leave + (b - g) * (k if b > g else 1.)          # stays and listens, lays the mallets down, and goes with the cut
        s.k = k; s.t = {a: at(b) for a, b in e.items()}; s.t1 = s.t['own']; f = []; t = s.t['go0']
        for x, M, d, yw in s.F: f.append((x, M, t, t + d * k, yw)); t += d * k
        s.foot = f; s.p.report[f'walk {s.a} {s.b}'] = dict(start=round(s.t0, 2), feet=(round(s.t['go0'], 2), round(s.t['go1'], 2)), ready=round(s.t1, 2), next_note=round(s.next, 2), steps=len(f), step_s=round(st.time * k, 2), wants=round(r, 2), has=round(room, 2), treads=len(s.steps['treads']) if s.steps else 0)
    def body(s, pos, yaw):
        """the hips between the feet; and where each foot is"""
        p = s.p; T = p.T; H = p.rig.H; ez = stance(p)['L'][2, 3]; yb_ = np.mean([m[1, 3] for m in stance(p).values()]); at = {x: s.M0[x] for x in 'LR'}; mid = lambda yw: np.mean([at[x][:3, 3] for x in 'LR'], 0) - rotvec(Z * yw) @ np.array([0, yb_, 0]) - [0, 0, ez]; K = [(s.t['go0'], mid(s.p.stints[s.i].yaw))]; Y_ = [(s.t['go0'], s.p.stints[s.i].yaw)]; s.tracks = {}; zs = {x: s.M0[x][2, 3] - ez for x in 'LR'}; Zs = [(s.t['go0'], min(zs.values()))]
        for x in 'LR': s.tracks[x] = [(-9., s.M0[x], 0.)]
        for x, M, a, b, yw in s.foot: at[x] = M; zs[x] = M[2, 3] - ez; K.append((b - .04, mid(yw))); Zs.append((a + .5 * (b - a), zs['R' if x == 'L' else 'L'])); Y_.append((b, Y_[-1][1] + (yw - Y_[-1][1] + np.pi) % (2 * np.pi) - np.pi)); Zs.append((b - .02, min(zs.values()))); s.tracks[x].append((a, M, b))
        a = p.stints[s.i]; w = (T >= s.t0) & (T < s.t['go0'] - .3); pos[w], yaw[w] = a.pos, a.yaw; m = (T >= s.t['go0'] - .3) & (T <= s.t['go1'] + .3); I = lambda Q, j: np.interp(T, [q[0] for q in Q], [q[1][j] if np.ndim(q[1]) else q[1] for q in Q]); xy = np.stack([smooth(I(K, j), .10) for j in (0, 1)], 1); z = smooth(I(Zs, 0), .07); yw = smooth(I(Y_, 0), .12); pos[m, :2] = xy[m]; pos[m, 2] = z[m]; yaw[m] = yw[m]
    def feet(s, x):
        """a foot's place in the world for every frame: planted, or on its way"""
        T = s.p.T; H = s.p.rig.H; tr_ = s.tracks[x]; M = np.repeat(tr_[0][1][None], len(T), 0)
        for (a0, A, e0), (a, B, e) in zip(tr_, tr_[1:]):
            w = e - a; u = (T - a) / w; on = T >= a; v = ease(u); Q = mixm(np.broadcast_to(A, M.shape), np.broadcast_to(B, M.shape), v); far = np.linalg.norm((B - A)[:2, 3]); dz = B[2, 3] - A[2, 3]; lift = s.st.lift * H * (.6 + .8 * min(1, far / (.2 * H))); early = ease((u - .02) / .55) if dz > .05 else ease((u - .2) / .75) if dz < -.05 else v; Q[:, 2, 3] = A[2, 3] + dz * early + lift * np.sin(np.pi * np.clip(u, 0, 1)) ** 2 * (1.2 if dz > .05 else .9 if dz < -.05 else 1); Q[:, :3, :3] = Q[:, :3, :3] @ rotvec(np.outer(np.radians(s.st.toe) * np.sin(2 * np.pi * np.clip(u, 0, 1)) * np.sin(np.pi * np.clip(u, 0, 1)), X)); M[on] = Q[on]
        return M
    def rest(s, act, q):
        """where the tools lie, in the world: beside the player's place, shafts level and forward"""
        p = s.p; rig = p.rig; o = {}; W = mat(rotvec(Z * q.yaw), q.pos); st = s.st
        for x, sg in (('L', 1), ('R', -1)):
            k = act.keys[x]
            if k in p.perches: o[x] = p.perches[k]; continue
            g = act.sticks[x]; tip = np.asarray(g.tip, float); S = rig.head(f'upperarm01.{x}'); a = rig.arm; G = mat(basis(nrm(np.array([sg * .10, -1., 0])), Z), S); G = s.place_perch(act, x, sg, g, G, tip, S, a); shaft = apply(G, np.array([0, .30 * tip[1], 0])); run = .42 * tip[1]; z = float(G[2, 3]); kp = f'{p.name}.perch-{act.q.kind}-{x}'; p.show.prop(kp, 'perch', float(z - g.I.meta['grip_radius'] * .5), float(run), float(.07 * rig.H)); yw = np.arctan2(G[0, 1], -G[1, 1]); p.objs[kp] = np.repeat((W @ mat(rotvec(Z * yw), shaft * [1, 1, 0]))[None], p.n, 0); p.perches[k] = o[x] = W @ G
        return o
    def place_perch(s, act, x, sg, g, G, tip, S, a):
        """beside the player where neither the instrument nor the body is in the way and the arm is easy"""
        from scipy.spatial import cKDTree
        p, st = s.p, s.st; rig = p.rig; H = rig.H; V = sample(act.inst, 6000); F = hands.Field.of(act.inst, V.min(0) - .08, V.max(0) + .08, .028); iG = np.linalg.inv(act.G0); body = cKDTree(np.vstack([p.cloud[k][::5] for k in ('torso', 'legs', 'head')])); C = np.array([[S[0] + sg * u * a, S[1] - v * a, S[2] - w * a] for u in np.linspace(-.1, .75, 9) for v in np.linspace(-.2, .75, 10) for w in np.linspace(.35, 1.02, 9)]); m = len(C); turns = np.radians([0, 40, 80]); C = np.tile(C, (3, 1)); M = np.concatenate([np.repeat((mat(rotvec(Z * sg * -a_), np.zeros(3)) @ mat(G[:3, :3], np.zeros(3)))[None], m, 0) for a_ in turns]); m = len(C); M[:, :3, 3] = C; P = one(p.P, s.k_rest(act), m); c, far = ease_of(P, x, M @ g.H0, POLE[x]); bad = np.zeros(m)
        shaft = [(apply(M, np.array([0, u * tip[1], 0])), .012 * H) for u in (.3, .6, .9, 1.05)]; hand = [(apply(M, np.array([0, 0, 0])) + d, .045 * H) for d in np.array([[0, 0, .02], [0, 0, .07], [0, .05, .05], [0, .10, .06]]) * H]; post = [(apply(M, np.array([0, .51 * tip[1], 0])) * [1, 1, k], .02 * H) for k in (.1, .35, .6, .85)]
        for q, r in shaft + hand + post: bad = np.maximum(bad, np.maximum(r + .012 - F(apply(iG, q)), r - body.query(q)[0]))
        q_ = act.q; iW = inv(mat(rotvec(Z * q_.yaw), q_.pos)); wide = np.percentile(np.linalg.norm(p.cloud['torso'][:, :2] - np.median(p.cloud['torso'][:, :2], 0), axis=1), 99) + .03 * H          # and not where the player walks
        for w in p.walkers:
            if act.q not in (w.qa, w.qb): continue
            line = np.vstack([a_ + (b_ - a_) * u for a_, b_ in zip(w.nodes, w.nodes[1:]) for u in np.linspace(0, 1, 30)[:, None]]); line = apply(iW, np.c_[line, np.full(len(line), q_.pos[2])])[:, :2]
            for q, r in shaft + post: bad = np.maximum(bad, np.maximum(0, wide + r - np.linalg.norm(q[:, None, :2] - line[None], axis=-1).min(1)))
        cost = c + 60 * np.maximum(0, bad) / .02 + .8 * np.linalg.norm(C - S - np.array([sg * st.beside, -st.front, -st.low]) * a, axis=1) / a; j = int(np.argmin(cost)); p.report[f'perch {act.q.kind} {x}'] = dict(cost=round(float(c[j]), 2), at=np.round(C[j], 2).tolist(), reach=round(float(far[j]), 2), blocked_mm=round(1e3 * float(bad[j]), 1)); return M[j]
    def k_rest(s, act): return int(np.clip(np.searchsorted(s.p.T, s.t['off'] if act.q is s.qa else s.t['take1']), 0, s.p.n - 1))
    def run(s, A, B):
        p, st, t, rig = s.p, s.st, s.t, s.p.rig; i0, i1 = np.searchsorted(p.T, s.t0 - .02), min(p.n, np.searchsorted(p.T, s.t1) + 2); i = np.arange(i0, i1); tt = p.T[i]; P = frames(p.P, i); iw = inv(p.world[i]); grab = lambda act, V: V[np.clip(i - act.i[0], 0, len(act.i) - 1)]; idle = {k: [v[0], v[1], np.broadcast_to(v[2], (len(i), 3))] for k, v in bd.idle_hands(rig, P, p.name, tt, np.zeros(len(i))).items()}; H = rig.H
        beat = np.zeros(len(i)); go = window(tt, [(t['go0'] + .15, t['go1'] - .25)], .25, .3)
        for x, M, a, b, yw in s.foot: beat += (1 if x == 'L' else -1) * np.sin(np.pi * np.clip((tt - a) / (b - a), 0, 1)) ** 2
        beat = smooth(beat, .09) * go; s.idx = i; up_ = [(a - .45, b + .15) for x, M, a, b, yw in s.foot if s.steps and b - a > 1.1 * st.time * s.k]; climb = window(tt, join(up_, .3), .35, .4) if up_ else 0 * go; high = max((ease((st.near * H - np.linalg.norm(p.pos[i, :2] - q.pos[:2], axis=1)) / (.10 * H)) for q in (s.qa, s.qb) if q.kind == 'timpani'), key=np.sum); climb = climb * (1 - high)          # high: hands in front of the chest, above the rims
        for x, sg in (('L', 1), ('R', -1)):
            mine = lambda act: tuple(grab(act, v) for v in act.mine[x]) if x in act.mine else tuple(v[i] for v in p.H[x]); h = Hand(P, x, tt, *mine(A)); hang = idle[x][0].copy(); sw = sg * beat * st.swing * (1 - .8 * high); el = st.elbow * go + (st.balance[0] - st.elbow) * climb + (st.over[0] - st.elbow * go) * high; hang[:, 0, 3] += sg * (.05 * go + st.balance[1] * climb - st.over[1] * high) * rig.arm; hang[:, 1, 3] += (sw - .55 * el) * rig.arm; hang[:, 2, 3] += (np.maximum(-sw, 0) * .45 + np.maximum(sw, 0) * .15 + el) * rig.arm; tilt = 1.6 * el - 1.2 * sw; hang[:, :3, :3] = rotvec(np.outer(-tilt, X)) @ hang[:, :3, :3]; own = mine(B)
            if s.a != 'voice':
                R = iw @ s.rest(A, s.qa)[x]; W = R @ A.sticks[x].H0; Q0 = A.sticks[x].fingers(np.zeros(1))[0]; key = A.keys[x]; hold = grab(A, A.beat.out[x]['tool']); O = p.objs[key]; M = Track(tt, hold); M.go(t['lay0'], t['lay1'], R, lift=np.array([0, 0, .02 * H])); held = tt < t['lay1']; O[i] = np.where(held[:, None, None], p.world[i] @ M.M, s.rest(A, s.qa)[x]); G = inv(hold) @ grab(A, A.mine[x][0]); h.M = M.M @ mixm(G, np.broadcast_to(A.sticks[x].H0, G.shape), ease((tt - t['lay0']) / (t['lay1'] - t['lay0']))); h.v = h.rel(h.M); h.Q = h.Q * (1 - ease((tt - t['lay0']) / .3))[:, None, None] + Q0 * ease((tt - t['lay0']) / .3)[:, None, None]; loose = Q0.copy(); loose[:, 1:] *= .35; h.Q = h.Q * (1 - ease((tt - t['lay1']) / st.let_go))[:, None, None] + loose * ease((tt - t['lay1']) / st.let_go)[:, None, None]; h.go(t['off'] - .04, t['off'] + st.reach, hang, idle[x][1], idle[x][2], lift=np.array([sg * .05, 0., .05]) * H, open=0.)
            else: h.go(s.t0, s.t0 + st.reach * 1.3, hang, idle[x][1], idle[x][2], open=.1)
            if s.b != 'voice':
                rw = s.rest(B, s.qb)[x]; R = iw @ rw; g = B.sticks[x]; Q0 = g.fingers(np.zeros(1))[0]; key = B.keys[x]; O = p.objs[key]; M = Track(tt, R); M.go(t['has'], t['own'], grab(B, B.beat.out[x]['tool']), lift=np.array([0, 0, .06 * H])); on = tt >= t['take1']; O[i] = np.where(on[:, None, None], p.world[i] @ M.M, rw); prev = p.last_use.get(key); lo = prev if prev is not None else 0; O[lo:i[0]] = rw; loose = Q0.copy(); loose[:, 1:] *= .35; over = R @ g.H0; over[:, 2, 3] += .055 * H; h.go(t['take0'], t['take1'] - .10, over, loose, POLE[x], open=0., lift=np.array([0, 0, .05 * H])); h.go(t['take1'] - .16, t['take1'] + .02, R @ g.H0, loose, None, open=0.); h.Q = h.Q * (1 - ease((tt - t['take1']) / st.grasp))[:, None, None] + Q0 * ease((tt - t['take1']) / st.grasp)[:, None, None]
                m = tt > t['has'] - .01; G = mixm(np.broadcast_to(g.H0, (len(i), 4, 4)), inv(grab(B, B.beat.out[x]['tool'])) @ own[0], ease((tt - t['has']) / (t['own'] - t['has']))); h.M[m] = (M.M @ G)[m]; u = ease((tt - t['has']) / (t['own'] - t['has'])); h.Q = h.Q * (1 - u)[:, None, None] + own[1] * u[:, None, None]; h.pole = h.pole * (1 - u)[:, None] + own[2] * u[:, None]
            else: h.go(t['go1'] - .5, t['own'], *own, open=.1)
            if s.a != 'voice': p.last_use[A.keys[x]] = i[0] + int(np.searchsorted(tt, t['off'])); p.objs[A.keys[x]][i[-1] + 1:] = np.where(np.isnan(p.objs[A.keys[x]][i[-1] + 1:]), s.rest(A, s.qa)[x], p.objs[A.keys[x]][i[-1] + 1:])
            a = ik.swivel(P, x, h.M[:, :3, 3], h.M[:, :3, :3], POLE[x], smooth=lambda v: smooth(v, .18)); inner = window(tt, [(s.t0 + .35, s.t1 - .35)], .3)[:, None]; H_ = p.H[x]; H_[0][i], H_[1][i], H_[2][i] = h.M, h.Q, h.pole * (1 - inner) + nrm(a + (np.array([sg, .3, 0.]) - a) * high[:, None]) * inner          # elbows over the rims, too
        if s.steps and p.name + '.steps' not in p.show.I: q = s.steps; k = p.name + '.steps'; p.show.prop(k, 'steps', float(.40 * H), [float(v) for tr3 in q['treads'] for v in tr3]); yw = np.arctan2(-q['dir'][0], q['dir'][1]); p.objs[k] = np.repeat(mat(rotvec(Z * yw), np.array([*q['at'], q['z']]))[None], p.n, 0)
    def measure(s):
        """planted feet must not slide"""
        p = s.p; o = {}; T = p.T
        for x in 'LR':
            W = apply(p.world, p.P.fk(f'foot.{x}')[:, :3, 3]); m = (T > s.t['go0']) & (T < s.t['go1'] + .3)
            for a, M, b in s.tracks[x][1:]: m &= ~((T >= a - .01) & (T <= b + .01))
            v = np.linalg.norm(np.diff(W, axis=0), axis=1) * RATE; m = m[1:] & m[:-1]; o['walk', f'{s.a}-{s.b}', 'slide ' + x] = (T[1:][m][::2], 1000 * v[m][::2]); r = p.legs[x]['miss']; k = (T > s.t['go0']) & (T < s.t['go1']); o['walk', f'{s.a}-{s.b}', 'leg ' + x] = (T[k], 1000 * r[k])
        return o


def carried(k): return k in WORN + BOWED
def retime(p):
    """called by plan.Player as soon as the stints are known: each change gets its real length, from the last note to the next one, and the stints end and begin with it"""
    from .tracks import join; import stage_plan as SP
    for q in p.stints:
        if q.kind == 'timpani': d = np.array(q.place['pos']) - SP.PODIUM; q.place = dict(q.place, pos=[float(v) for v in np.array(SP.PODIUM) + d * (1 - style.of('walk').forward / np.linalg.norm(d))])          # the cast's place, a little nearer to the conductor: a reindeer has to pass between drums and riser
    p.swaps = []; p.changes = [dict(c) for c in p.changes]; p.parks, p.holds, p.eases, p.obst, p.fields = {}, {}, {}, [], {}; p.quiv = None; p.sash = None; p.guitars = []; p.bowers = []; p.walkers = []; p.perches = {}; p.last_use = {}
    for i, c in enumerate(p.changes):
        qa, qb = p.stints[i], p.stints[i + 1]
        if not (carried(qa.kind) and carried(qb.kind)):
            w = Walk(p, i, qa, qb); p.walkers.append(w); w.plan([*spot(p, qa), *spot(p, qb)]); c['t0'], c['t1'] = w.t0, w.t1; qa.b, qb.a = w.t0, w.t1; continue
        end = max(r['t1'] for r in qa.roles); n0 = len(qa.notes); qa.notes = [n for n in qa.notes if not (n['t'] > end - .05 and n['end'] > end + .1)]          # the first note after the player's last bar belongs to the partner who stays
        if len(qa.notes) < n0: p.report[f'left to the partner at {end:.2f}'] = n0 - len(qa.notes)
        qa.t1 = max(n['end'] for n in qa.notes); qa.spans = join([(n['t'], max(n['end'], n['t'] + .2)) for n in qa.notes], 1.6); w = Swap(p, i, qa, qb); p.swaps.append(w); c['t0'], c['t1'] = w.t0, w.t1; qa.b, qb.a = w.t0, w.t1
def spot(p, q):
    """a stint's place and turn in the world (as plan.Player.places)"""
    import stage_plan as SP
    k = q.place or p.info['home']; z = SP.floor_z(*k['pos']); return np.array([*k['pos'], SP.LEVEL[k['riser']] if z is None else z], float), np.arctan2(k['face'][0], -k['face'][1])
def listen(p, acting):
    """between two entries: eyes to whoever plays, the right hand on the guitar's shoulder, the left one loose round the neck"""
    import cast
    st = style.of('idle'); T = p.T; C = p.show.C; g = __import__('motion.tracks', fromlist=['rng']).rng(p.name, 'listen'); R = [(r, c['name']) for c in C['characters'] if c['name'] != p.name for r in cast.roles(C, c['name'])]; here = {c['name']: np.array(c['home']['pos'], float) for c in C['characters']}; p.rests = []
    N = getattr(p.show, 'busy', None)
    if N is None: N = p.show.busy = {c['name']: np.array(sorted((n['t'], n['end'], n['vel'] * (1.6 if r['part'] in ('lead', 'melody', 'violin1') else 1.)) for r, n in cast.notes(p.show.P, C, c['name']))).reshape(-1, 3) for c in C['characters']}
    for a in acting:
        S = a.q.spans; E = [a.q.a] + [y for _, y in S]; B_ = [x for x, _ in S] + [min(a.q.b, T[-1])]
        for x, y in zip(E, B_):
            if y - x < st.rest: continue
            p.rests.append((a, x, y)); t = x + st.wait
            while t < y - 2.2:
                pos = p.pos[min(p.n - 1, int(t * RATE))]; yaw = p.yaw[min(p.n - 1, int(t * RATE))]; L = []
                for n_, Q in N.items():
                    if n_ == p.name or not len(Q): continue
                    m = (Q[:, 0] < t + 2) & (Q[:, 1] > t); v = here[n_] - pos[:2]; d = np.hypot(*v); off = abs(ik.wrap(np.arctan2(v[0], -v[1]) - yaw))
                    if m.any() and off < np.radians(st.aside): L.append((Q[m, 2].max() / 127 * (1 + .4 * g.random()) - .05 * d, n_))
                w = st.dwell * (.7 + .8 * g.random())
                if L: p.gaze.append((t, min(t + w, y - 1.8), 'char:' + max(L)[1], .7))
                t += w + st.between * (.6 + g.random())
def rest_hands(p):
    st = style.of('idle')
    for a, x, y in getattr(p, 'rests', []):
        if a.q.kind not in WORN or y - x < st.rest: continue
        if ('rest', a.key) not in p.holds: p.holds['rest', a.key] = on_guitar(a)
        M, Q = p.holds['rest', a.key]; i = a.i[(a.t > x) & (a.t < y)]
        if not len(i): continue
        T = p.T[i]; first, last = x <= a.q.a + .01, y >= a.q.b - .01; u = ease((T - x - (st.after if not first else .5)) / st.settle) * ease((y - (st.before if not last else .0) - T) / st.settle); P = frames(p.P, i); h = p.H['R']; W0 = h[0][i]; X_ = a.X[i - a.i[0]]; H = Hand(P, 'R', T, W0, h[1][i], h[2][i]); W = X_ @ M; v = H.rel(W); pos = W0[:, :3, 3] * (1 - u)[:, None] + W[:, :3, 3] * u[:, None] + np.outer(np.sin(np.pi * u) ** 2 * st.off * p.rig.H, X_[len(i) // 2, :3, 2]); h[0][i] = mat(H.base(pos) @ rotvec(H.v * (1 - u)[:, None] + v * u[:, None]), pos); h[1][i] = h[1][i] * (1 - u)[:, None, None] + Q * u[:, None, None]
        l = p.H['L'][1]; k = 1 - st.loose * u; l[i, 1:, 1:] *= k[:, None, None]
        q = np.nonzero(u > .02)[0]
        if len(q): f = ik.swivel(frames(p.P, i[q]), 'R', h[0][i[q]][:, :3, 3], h[0][i[q]][:, :3, :3], POLE['R'], smooth=lambda v: smooth(v, .12)); h[2][i[q]] = h[2][i[q]] * (1 - u[q])[:, None] + f * u[q][:, None]
        key = a.key + '.pick'
        if key in p.objs: O = p.objs[key]; G = inv(p.world[i] @ W0) @ O[i]; ok = ~np.isnan(O[i][:, 0, 0]); O[i[ok]] = (p.world[i] @ h[0][i] @ G)[ok]
def on_guitar(a):
    """the right forearm over the lower bout, the hand flat on the top below the strings"""
    rig, I = a.rig, a.inst; F = a.f.neck.field; sc = I.scale; V = sample(I, 6000); L = I.meta['scale_length']; m = 700; r = np.random.default_rng(6); body = V[V[:, 1] < .28 * L]; x0 = body[:, 0].min(); hi = V[(np.abs(V[:, 1] - .12 * L) < .05 * L)][:, 2].max(); Q = (hands.NAT * np.array([.8, .30, .30, .35])[None]).copy(); K, rad = hands.points(rig, 'R', Q[None]); pm = np.linalg.inv(rig.palm['R']); k = a.p.show and int(np.searchsorted(a.p.T, a.q.spans[0][0] if a.q.spans else a.q.a)); P = one(a.p.P, min(k, a.p.n - 1), m); X_ = a.X[np.clip(k - a.i[0], 0, len(a.i) - 1)]
    ang = r.uniform(np.radians(-10), np.radians(100), m); y = np.stack([np.cos(ang), np.sin(ang), -.12 + 0 * ang], 1); y[:, 0] = np.abs(y[:, 0]); R = np.stack([basis(nrm(q), np.array([0, 0, -1.])) for q in y]); at = np.stack([r.uniform(x0 * .75, x0 * .30, m), r.uniform(-.02, .24, m) * L, np.full(m, hi)], 1); M = mat(R, at) @ pm; pts = apply(M[:, None], np.broadcast_to(K[0], (m, *K[0].shape))); d = (F(pts) - rad).min(1); M[:, 2, 3] -= d - .001
    for _ in range(3): pts = apply(M[:, None], np.broadcast_to(K[0], (m, *K[0].shape))); d = (F(pts) - rad).min(1); M[:, 2, 3] -= (d - .001) * .8
    c, far = ease_of(P, 'R', X_ @ M, POLE['R']); c = c + 40 * np.abs(d - .001) / .02; j = int(np.argmin(c)); a.p.report['rest hand ' + a.key] = dict(cost=round(float(c[j]), 2), gap_mm=round(1e3 * float(d[j]), 1), at=np.round(M[j, :3, 3], 2).tolist()); return M[j], Q
def walk(p, pos, yaw, c):
    """called by plan.Player.places for a change between two stations"""
    w = next(w for w in p.walkers if p.changes[w.i] is c); w.body(pos, yaw)
def on_lap(p, q): return any(w.lap and p.stints[w.i + 1] is q for w in p.swaps)
def lap_guitar(p, I, st):
    """a guitar on the right thigh of somebody who sits, as if the body stood at rest (like Guitar.G): as low as the thigh lets it"""
    from . import place
    rig = p.rig; m = rig.meta; dz = m['ankle_z'] + m['leg'][1] - m['hip_z']; hip = rig.head('upperleg01.R') + [0, 0, 0]; st_ = style.of('swap'); L = []; V = sample(I, 5000)
    for sg in (1, -1): u = np.linspace(0, 1, 24)[:, None]; h = np.array([sg * abs(hip[0]), hip[1], hip[2]]); k = h + m['leg'][0] * np.array([sg * .20, -.98, 0]); L += [h + (k - h) * u]
    kx = L[1][-1, 0]; top = hip[2] + st_.thigh * rig.H; m2 = np.abs                                                        # the lower edge rests on the end of the right thigh
    for z in np.arange(-.02, .20, .004):
        G = place.guitar(rig, I, np.vstack([p.cloud['torso'], *L]), st.neck_up, st.neck_forward, bridge=(-.075, z)); q = apply(G, V)
        if q[m2(q[:, 0] - kx) < .03 * rig.H, 2].min() > top: break
    p.report['guitar on the lap'] = round(float(z), 3); return G
def seat(p, acting):
    """something to sit on for those who play bowed instruments sitting: a round cushion as high as their seat"""
    k = p.name + '.seat'
    if k in p.show.I or not any(a.q.kind in CHIN + ('cello',) for a in acting): return
    m = p.rig.meta; h = m['seat']; hip = p.rig.head('upperleg01.L'); p.show.prop(k, 'pouf', float(.135 * p.rig.H), float(h)); p.objs[k] = p.world @ mat(np.eye(3), np.array([0, hip[1] + .02 * p.rig.H, 0]))
def seat_away(p, acting):
    """who stands in a later part does not stand before the cushion: once the player is up it goes down through the floor (while the change is out of every shot, off_camera.py)"""
    k = p.name + '.seat'; S = [a.q.kind in CHIN + ('cello',) or on_lap(p, a.q) for a in acting]
    if k not in p.objs or all(S): return
    p.objs[k] = np.array(np.broadcast_to(p.objs[k], (p.n, 4, 4))); up = 1 - p.body.sit; p.objs[k][:, 2, 3] -= ease((smooth(up, .3) - .9) / .1) * 2.5 * p.rig.meta['seat']
def get_up(p, acting):
    """who sits in one part and stands in another rises over the feet: these stay where they are, the hips come forward from the seat"""
    B, m, rig = p.body, p.rig.meta, p.rig; k = [a.q.kind in CHIN + ('cello',) or on_lap(p, a.q) for a in acting]
    if all(k) or not any(k): return
    sp = np.radians(max(4., B.spread)); hy = rig.head('upperleg01.L')[1]; fy = hy - m['leg'][0] * np.cos(sp) * .97; d = rig.M[rig.i['foot.L']][1, 3] - fy; up = 1 - B.sit; B.shift[:, 1] -= d * up; v = np.gradient(up) * RATE; B.spine[:, 0] += np.radians(style.of('swap').rise_lean) * np.clip(np.abs(v), 0, 1.5) / 1.5; plan = []
    for x, sg in (('L', 1), ('R', -1)): M0 = rig.M[rig.i[f'foot.{x}']]; hx = abs(rig.head(f'upperleg01.{x}')[0]); q = np.array([sg * (hx + m['leg'][0] * np.sin(sp)), fy, M0[2, 3]]); plan.append((np.ones(p.n), np.broadcast_to(mat(rotvec(Z * np.radians(13.) * sg) @ M0[:3, :3], q), (p.n, 4, 4))))
    p.foot_plan = plan; p.risen = d
def prepare(p, acting):
    listen(p, acting)
    for w in p.walkers:
        T, st = p.T, w.st; o = [np.ones(p.n), np.ones(p.n)]; iw = inv(p.world); w.on = (T >= w.t['go0'] - .3) & (T <= w.t['go1'] + .3); p.gaze += [(w.t['go0'] - .1, w.t['go0'] + .5 * (w.t['go1'] - w.t['go0']), 'down' if w.steps else tuple(w.qb.pos + [0, 0, .8 * p.rig.H]), 2.), (w.t['go1'] - .9, w.t['own'], 'contact' if w.b != 'voice' else 'conductor', 1.)]
        p.body.bow = p.body.bow * (1 - (1 - st.bow) * window(T, [(w.t0, w.t1)], .5, .5)); 
        if w.a != 'voice': p.gaze.append((w.t0, w.t['off'], 'down', 1.)); p.body.spine[:, 0] += np.radians(st.bend) * window(T, [(w.t['lay1'] - .1, w.t['off'])], .4, .45)
        if w.b != 'voice': p.body.spine[:, 0] += np.radians(st.bend) * window(T, [(w.t['take1'] - .1, w.t['has'])], .4, .45)
        if not getattr(p, 'foot_plan', None): p.foot_plan = [(np.zeros(p.n), np.broadcast_to(np.eye(4), (p.n, 4, 4)).copy()) for _ in 'LR']
        for k, x in enumerate('LR'): W, M = p.foot_plan[k]; W[w.on] = 1.; M[w.on] = (iw @ w.feet(x))[w.on]
        go = window(T, [(w.t['go0'], w.t['go1'])], .15); p.body.move *= 1 - .8 * go; p.body.spine[:, 0] += np.radians(st.lean) * go
        from scipy.ndimage import minimum_filter1d                       # the hips as low as the farther foot asks
        r = p.rig; leg = sum(r.meta['leg']); low = np.zeros(p.n)
        for k, x in enumerate('LR'): F = p.foot_plan[k][1][:, :3, 3]; h = r.head(f'upperleg01.{x}'); d = np.linalg.norm(F[:, :2] - h[:2] - p.body.shift[:, :2], axis=1); low = np.where(w.on, np.minimum(low, F[:, 2] + np.sqrt(np.maximum((.975 * leg) ** 2 - d * d, .1 * leg * leg)) - h[2]), low)
        p.body.shift[:, 2] += smooth(minimum_filter1d(low, 11), .06) - st.sink * r.H * go
    for w in p.swaps:
        w.A, w.B = acting[w.i], acting[w.i + 1]; w.body(); sits = CHIN + ('cello',)
        if w.a in sits and (w.b in sits or w.lap): p.body.sit = np.maximum(p.body.sit, window(p.T, [(w.A.q.b - .1, w.B.q.a + .1 if w.b in sits else w.B.q.b)], .1))
    if p.swaps:
        for a in acting:
            if a.q.kind in WORN and not on_lap(p, a.q) and not any(a.key == g.key for g in p.guitars): p.guitars.append(a)
            if a.q.kind in BOWED and not any(a.key == g.key for g in p.bowers): p.bowers.append(a)
        get_up(p, acting)


def run(p, acting):
    seat(p, acting); seat_away(p, acting); rest_hands(p)
    for w in p.walkers: w.run(acting[w.i], acting[w.i + 1])
    for w in p.walkers:                                                  # the timpani stand there once for two players: whoever is nearer in time shows them, and the mallets with them
        for a in (acting[w.i], acting[w.i + 1]):
            h = p.parts.get((a.key, 'hide'))
            if h is not None: p.parts.update({(k, 'hide'): h for k in [*a.keys.values(), *(f'{p.name}.perch-{a.q.kind}-{x}' for x in 'LR')]})
    if not p.swaps: return
    from scipy.spatial import cKDTree
    rig = p.rig; p.pinch = pinch(rig); p.tree_torso = cKDTree(trunk_(p)); sit = rig.meta['ankle_z'] + rig.meta['leg'][1] - rig.meta['hip_z']; full = np.vstack([p.cloud[k][::7] for k in ('torso', 'head', 'legs')]); p.space = np.vstack([full] + ([np.vstack([p.cloud[k][::7] for k in ('torso', 'head')]) + [0, 0, sit]] if any(a.q.kind in CHIN + ('cello',) for a in acting) else []))
    if getattr(p, 'risen', None): p.space = np.vstack([p.space, full - [0, p.risen, 0]])
    for a in acting:                                                     # what is already in the way: instruments as they are played
        if carried(a.q.kind): p.obst.append((a.key, apply(a.Gs if a.q.kind in CHIN else a.X[len(a.i) // 2], sample(a.inst))))
    if p.guitars: p.sash = Sash(p, p.guitars); p.objs[p.sash.key] = p.world @ moved(p.P, 'spine03')
    for w in p.swaps: w.free_arm = False; w.run(p.sash)
    if p.guitars:                                                        # once more, now that it is known where the head will be: the arm that opens and closes a strap crosses under a big chin
        p.seen = head_seen(p, acting); p.eases.clear(); p.sash.rows[:] = 0
        for w in p.swaps: w.free_arm = w.a in WORN or w.b in WORN; w.run(p.sash)
def head_seen(p, acting):
    """how the head will have moved from rest, every frame, with hands and eyes as they are now; nothing is kept"""
    from . import acts
    P, B = p.P, p.body; g = len(p.gaze); neck = [b for b, _ in bd.NECK]; K = {b: v.copy() for b, v in P.R.items() if b in neck or b.startswith('eye')}; acts.look(p, acting); B.head(p.world, p.look_at, getattr(p, 'head_at', None)); H = P.fk('head') @ np.linalg.inv(p.rig.M[p.rig.i['head']]); [P.R.pop(b) for b in list(P.R) if b in neck or b.startswith('eye')]; P.R.update(K); P._w = {}; del p.gaze[g:]; return H
