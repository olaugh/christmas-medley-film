"""Everything that is struck or shaken: drum kit, timpani, glockenspiel, tubular bells, bass drum, suspended cymbals, sleigh bells.
A stroke is built round its contact: at the film frame nearest to the note the tip is on the drum, with the wrist where that asks for; between contacts the whole hand glides from one
contact place to the next, the wrist turns the stick up and down (`theta`), the fingers let it bounce (`phi`) and the forearm adds height (`h`). Hands are shared out by `sticking`, feet by `feet_for`.
Numbers: style.TABLE 'drums', 'kick', 'plates', 'timpani', 'glock', 'chimes', 'cymbals', 'bassdrum', 'sleigh'. Standing instruments are set to their player by Show.stand (heights, stool, snare), stands.py, kept in the plan like Show.adjust."""
import numpy as np
from . import ik, hands, style, vary
from .ik import nrm, mv, tr, rotvec, basis, mat, inv, apply, mixm, dot
from .tracks import ease, smooth, window, join, noise, rng, RATE
from .score import chords
X, Y, Z = np.eye(3); I4 = np.eye(4); FILM = 30; POLE = np.array([.40, .70, -.58])          # elbows out, back and down
def film(t): return np.round(np.asarray(t, float) * FILM) / FILM              # the film frame that shows a contact: at most 1/60 s from the note
def M4(R=None, p=(0, 0, 0)): return mat(np.eye(3) if R is None else np.asarray(R), np.asarray(p, float))
def turn4(axis, a): a = np.asarray(a, float); return mat(rotvec(a[..., None] * np.asarray(axis, float)), np.zeros((*a.shape, 3)))


# ---------------------------------------------------------------- who strikes what
def sticking(ev, limit=2.4, cross=.10, keep=60, prefer=None, wrist=None):
    """wrist(place, side): about where the wrist is for a blow there; without it the way of the tip counts. a hand for every blow. ev: [(t, [(place (3,), key), ..at most two])]; the player's left is +x. A beam search over whole hands' paths: short ways, no crossing, no hand too soon again. -> [[side, ..]]"""
    beam = [(0., None, None, ())]                                         # cost, last (t, place, key) of L and of R, choices
    def step(last, t, p, sg, pf):
        c = pf + (max(0., -sg * p[0] - cross) / .22) ** 2 * 1.2
        if last: g = t - last[0]; way = np.linalg.norm(p - last[1]) if wrist is None else np.linalg.norm(wrist(p, sg) - wrist(last[1], sg)); v = 1.9 * way / max(.03, g - .05) if wrist is None else 1.9 * way / max(.03, g); c += (v / limit) ** 3 + (.9 * (max(0., .30 - g) / .13) ** 2 if g < .30 else 0) + (30 * ((.075 - g) / .02) if g < .075 else 0)
        return c
    for t, H in ev:
        new = {}
        for c, L, R, o in beam:
            for way in ([('L',), ('R',)] if len(H) == 1 else [('L', 'R'), ('R', 'L')]):
                k = c; l, r = L, R
                for x, (p, key) in zip(way, H):
                    sg = 1 if x == 'L' else -1; k += step(L if x == 'L' else R, t, p, sg, (prefer or {}).get((key, x), 0.))
                    if x == 'L': l = (t, p, key)
                    else: r = (t, p, key)
                if l and r and abs(l[0] - r[0]) < .4: k += 4. * max(0., r[1][0] - l[1][0] + .02) / .15 + (3. if len(H) == 2 and r[1][0] > l[1][0] else 0.)
                q = (l and (l[0], l[2]), r and (r[0], r[2]))
                if q not in new or k < new[q][0]: new[q] = (k, l, r, o + (way,))
        beam = sorted(new.values(), key=lambda b: b[0])[:keep]
    return [list(w) for w in beam[0][3]]


def feet_for(times, again=.29):
    """right foot by itself, right and left in turn when the drum comes quicker than one foot is played. -> 'R' or 'L' for each"""
    o = []; last = dict(L=-9., R=-9.); prev = None
    for i, t in enumerate(times): run = i and t - times[i - 1] < again; x = ('L' if prev == 'R' else 'R') if run else 'R'; x = x if run or t - last[x] > .2 else ('L' if x == 'R' else 'R'); o.append(x); last[x] = t; prev = x
    return o


# ---------------------------------------------------------------- the grip
class Grip:
    """a stick held in a closed hand: thumb and index pinch it, the others lie round the butt and open when it bounces. All in the stick's frame: y to the tip, z away from the struck face"""
    PHI = np.radians(np.arange(-20, 41, 5.))
    def __init__(s, rig, side, I, roll=0., upright=False):
        sg = 1 if side == 'R' else -1; r = I.meta['grip_radius']; rad = [rig.rad[side, f] for f in range(1, 6)]; k = rig.meta['fingers'][side][2]; L = sum(k); goal = np.zeros((1, 5, 3)); out = np.zeros((1, 5, 3)); y = .004; tip = np.array(I.at('tip'))[:3, 3]; butt = np.array(I.at('butt'))[1, 3]
        an = np.radians([188, -28, -52, -66, -78]); ys = [.10 * L]                                                    # where round the stick each fingertip lies: 0 = the outer side, -90 = below
        for f in range(1, 5): ys.append((ys[-1] if f > 1 else .05 * L) - (0 if f == 1 else 1.02 * (rad[f - 1] + rad[f])))
        for f in range(5): d = np.array([sg * np.cos(an[f]), 0, np.sin(an[f])]); out[0, f] = d; goal[0, f] = d * (r + rad[f] * .95) + [0, ys[f], 0]
        nat = hands.NAT.copy(); nat[0] = np.radians([12, 14, 16, 26]); nat[1:, 1:] = np.radians([[42, 62, 38], [52, 66, 40], [56, 66, 40], [54, 62, 38]])
        R0 = basis(nrm(np.array([sg * .42, .88, -.22])), nrm(np.array([-sg * .20, -.10, -1.]))); t0 = np.array([sg * .16 * L, -.62 * L, .30 * L]); s.fit = F = hands.fit(rig, side, goal, np.array([[1., 1., .9, .8, .7]]), R0[None], t0[None], nat=nat, field=hands.capsule((0, butt, 0), (0, tip[1], 0), r), out=out, outw=.10, pull=(.22, .10), prior=.08)
        s.side, s.I, s.tip, s.L = side, I, tip, L; s.hand = F.M[0]; s.H0 = np.linalg.inv(F.M[0])                     # the stick in the wrist's frame
        s.rig, s.goal = rig, goal[0]; s.open(0.)
    def open(s, rho):
        """finger angles for every step of PHI, the stick lying rolled by rho in the hand"""
        n = len(s.PHI); G = s.H0 @ turn4(Y, -rho) @ turn4(X, s.PHI) @ turn4(Y, rho); s.Q = np.zeros((n, 5, 4)); s.err = np.zeros((n, 5))
        for f in range(5): s.Q[:, f], s.err[:, f] = ik.solve_finger(s.rig, s.side, f + 1, apply(G, np.broadcast_to(s.goal[f], (n, 3))), np.full(n, 1. if f < 2 else .55), np.repeat(s.fit.Q[:1, f], n, 0), iters=14)
    def fingers(s, phi):
        x = np.clip((phi - s.PHI[0]) / (s.PHI[1] - s.PHI[0]), 0, len(s.PHI) - 1.001); i = x.astype(int); u = (x - i)[:, None, None]; return s.Q[i] * (1 - u) + s.Q[i + 1] * u


class Trunk:
    """how far points are inside the trunk (clothes and all), which turns with the chest"""
    def __init__(s, cloud, margin):
        T = cloud['torso']; s.z0, s.z1 = T[:, 2].min(), T[:, 2].max(); s.c = np.array([0, np.median(T[:, 1])]); a = np.arctan2(T[:, 1] - s.c[1], T[:, 0]); r = np.hypot(T[:, 0], T[:, 1] - s.c[1]); s.na, s.nz = 24, 16; i = ((a + np.pi) / (2 * np.pi) * s.na).astype(int) % s.na; j = np.clip(((T[:, 2] - s.z0) / (s.z1 - s.z0) * s.nz).astype(int), 0, s.nz - 1); s.r = np.zeros((s.na, s.nz)); np.maximum.at(s.r, (i, j), r); s.margin = margin
        from scipy.ndimage import maximum_filter; m = maximum_filter(s.r, (3, 3), mode=('wrap', 'nearest')); s.r = np.where(s.r > 0, s.r, m)
    def __call__(s, p):
        a = np.arctan2(p[..., 1] - s.c[1], p[..., 0]); r = np.hypot(p[..., 0], p[..., 1] - s.c[1]); i = ((a + np.pi) / (2 * np.pi) * s.na).astype(int) % s.na; z = (p[..., 2] - s.z0) / (s.z1 - s.z0) * s.nz; j = np.clip(z.astype(int), 0, s.nz - 1); return np.where((z > -.5) & (z < s.nz + .5), np.maximum(0, s.r[i, j] + s.margin - r), 0)


class Head:
    """how far points are inside the head as drawn, hair, fur, ears and antlers too: > 0 inside, < 0 the gap (up to .16 m); off() also says which way is out. A grid of 1.2 cm, read between its points"""
    H = .012; MADE = {}
    def __init__(s, cloud, margin=0.):
        from scipy.spatial import cKDTree
        F, H = cloud['face'], cloud['head']; s.F, s.margin = F, margin; key = id(cloud['face']); s.lo = np.minimum(F.min(0), H.min(0)) - .17
        if key not in s.MADE:
            n = np.ceil((np.maximum(F.max(0), H.max(0)) + .17 - s.lo) / s.H).astype(int) + 1; q = s.lo + np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3) * s.H; d, i = cKDTree(F).query(q, distance_upper_bound=.18); i = np.minimum(i, len(F) - 1); v = q - F[i]; inn = (dot(v, cloud['face_n'][i])[:, 0] < 0) & (d < .12); H = H[::max(1, len(H) // 40000)]; e, _ = cKDTree(H).query(q, distance_upper_bound=.18); s.MADE[key] = np.where(inn, d, -np.minimum(np.minimum(d, e), .18)).reshape(n).astype('f4')
        s.G = s.MADE[key]
    def __call__(s, p):
        from scipy.ndimage import map_coordinates
        x = (p.reshape(-1, 3) - s.lo) / s.H; return map_coordinates(s.G, x.T, order=1, mode='nearest').reshape(p.shape[:-1]) + s.margin
    def off(s, p): e = .012; g = np.stack([s(p + e * v) - s(p - e * v) for v in np.eye(3)], -1); return s(p), -g / np.maximum(1e-6, np.linalg.norm(g, axis=-1, keepdims=True))


def elbows(P, x, target, R_end, pole, avoid, calm, sm=.04, span=1.5, k=41):
    """like ik.swivel, but the cheapest way through all frames: an easy wrist, and an elbow that is never whipped round. calm: metres of elbow travel in one step that cost as much as a wrist bent by 45 degrees"""
    n = P.n; pole = np.broadcast_to(pole, (n, 3)); an = np.linspace(-span, span, k); c = np.concatenate([ik.arm_cost(P, x, target, R_end, pole, an[i:i + 8], avoid) for i in range(0, k, 8)], 1); S = P.fk(f'upperarm01.{x}')[:, :3, 3]; H = [P.rig.head(q) for q in (f'upperarm01.{x}', f'lowerarm01.{x}', f'wrist.{x}')]; l1, l2 = np.linalg.norm(H[1] - H[0]), np.linalg.norm(H[2] - H[1]); d = target - S; D = np.clip(np.linalg.norm(d, axis=1), .05 * (l1 + l2), (l1 + l2) * .998); u = nrm(d); pp = nrm(pole - u * dot(pole, u)); ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); sa = np.sqrt(np.maximum(0, 1 - ca * ca)); E = S[:, None] + (u * (l1 * ca)[:, None])[:, None] + np.stack([mv(rotvec(u * a), pp) for a in an], 1) * (l1 * sa)[:, None, None]
    v = c[0]; back = np.zeros((n, k), int)
    for i in range(1, n): w = v[None] + (((E[i][:, None] - E[i - 1][None]) / calm) ** 2).sum(-1); j = w.argmin(1); back[i] = j; v = w[np.arange(k), j] + c[i]
    j = int(v.argmin()); a = np.zeros(n)
    for i in range(n - 1, -1, -1): a[i] = an[j]; j = back[i, j]
    a = smooth(a, sm); return mv(rotvec(u * a[:, None]), pp)


# ---------------------------------------------------------------- strokes
def glide(T, keys):
    """a matrix for every time: rests at each key (t, M) and goes to the next on a minimum-jerk path; a very quick way is taken at an even speed, which keeps its peak low"""
    t = np.maximum.accumulate(np.array([k[0] for k in keys], float) + np.arange(len(keys)) * 1e-9); A = np.array([k[1] for k in keys]); i = np.clip(np.searchsorted(t, T, 'right') - 1, 0, len(t) - 1); j = np.minimum(i + 1, len(t) - 1); dt = np.maximum(1e-9, t[j] - t[i]); x = np.clip((T - t[i]) / dt, 0, 1); a = .25; y = np.minimum(x, 1 - x); e = np.where(y < a, y * y / (2 * a * (1 - a)), (y - a / 2) / (1 - a)); e = np.where(x > .5, 1 - e, e)
    q = np.clip((np.linalg.norm(A[j][:, :3, 3] - A[i][:, :3, 3], axis=1) / dt - 1.2) / 1., 0, 1); return mixm(A[i], A[j], ease(x) * (1 - q) + e * q)


def bounce(T, hits, st, peak, hover, lever, own=None):
    """the stick's angle over its contact pose (radians) and the arm's height over it (metres). hits [(t, travel of the tip in metres)]; 0 exactly at each contact. own: Own, how each stroke differs from the last"""
    n = len(T); th, h = np.full(n, hover[0], float), np.full(n, hover[1], float)
    if not hits: return th, h
    t = np.array([q[0] for q in hits]); N = len(t)
    def parts(k, g):
        u = own.high[k] if own else 1.; a = hits[k][1] * u; room = max(0., g - .045) * min(u, 1.08); A = min(np.radians(st.steep) * min(u, 1.1), (1 - st.arm) * a / lever, peak * room); return A, min(st.arm * a, .55 * room * lever * peak)
    for k in range(N + 1):
        t0 = t[k - 1] if k else T[0] - 9.; t1 = t[k] if k < N else T[-1] + 9.; g = t1 - t0; m = (T >= t0 - 1e-6) & (T < t1 - 1e-6); x = T[m] - t0; y = t1 - T[m]
        if not m.any(): continue
        A, H = parts(k, g) if k < N else (hover[0], hover[1]); slow = np.clip((g - .5) / 1., 0, 1); d = min(st.down + (st.down_slow - st.down) * slow, .45 * g); dh = min(d * 1.7, .5 * g)
        if g < st.join:                                                   # one arc from contact to contact
            up = lambda v, top, d_: np.where(y > d_, top * (1 - (1 - np.clip(x / max(1e-6, g - d_), 0, 1)) ** 2), v)
            th[m] = up(A * (1 - np.clip((d - y) / d, 0, 1) ** 2), A, d); h[m] = up(H * (1 - ease((dh - y) / dh)), H, dh)
        else:                                                             # bounce to a waiting height, lift, strike
            e, f = (own.wait[min(k, N - 1)], own.early[min(k, N - 1)]) if own else (1., 1.); r = min(st.rebound * f, .3 * g); pre = min(max(st.prepare * f, dh + .12), .72 * g); wl, wh_ = (hover[0], hover[1]) if k in (0, N) else (hover[0] * e, hover[1] * e); lo, lh = (wl, wh_) if g > .9 else (min(wl, A * .6 + .02), min(wh_, H * .5)); wait = lo * (1 - (1 - np.clip(x / r, 0, 1)) ** 2) if k else np.full(m.sum(), lo); wh = lh * ease(x / (r * 1.6)) if k else np.full(m.sum(), lh)
            A, H = max(A, lo), max(H, lh); rise = lambda a, b, d_: a + (b - a) * ease((pre - y) / max(1e-6, pre - d_)); th[m] = np.where(y > d, rise(wait, A, d), A * (1 - np.clip((d - y) / d, 0, 1) ** 2)); h[m] = np.where(y > dh, rise(wh, H, dh), H * (1 - ease((dh - y) / dh)))
    return th, h


class Own:
    """what is different about every blow of one hand from the same blow a bar or a phrase before (OWNER 20:10): one value a bar, a slow drift and a little of its own for each stroke. The contact stays: time, drum, hand and tip.
    high: size of the stroke; wait, early: how high the stick waits and when it is lifted; turn, lift: the stick turned round its contact point (radians), which takes wrist, elbow and shoulder along; stray: where the hand swings out to between two blows (metres); leave, come: shares of the gap it lingers on the drum or is there early"""
    def __init__(s, act, x, B):
        st = s.st = style.of('strikes'); v = vary.of(act.p); n = len(B); c = np.array([b['c'] for b in B]); sg = 1 if x == 'L' else -1; k = np.clip(np.searchsorted(v.bars, c + .06, 'right') - 1, 0, len(v.bars) - 2); mid = np.minimum(.5 * (v.bars[k] + v.bars[k + 1]), c + 2.); gap = np.diff(c, prepend=c[0] - 9.) if n else c; quick = np.clip((gap - .06) / .24, 0, 1); key = f'{act.q.kind} {act.q.t0:.0f} {x}'; m = [np.nonzero(k == q)[0][0] for q in k]; down = (np.arange(n) == m) & (np.abs(c - v.bars[k]) < .07)
        bar = lambda ch: np.interp(mid, v.T, v.bar(f'{x} {ch}')); slow = lambda ch: np.interp(c, v.T, v.long(f'{x} {ch}')); one = lambda ch: rng(act.p.name, 'blow', key, ch).normal(0, .55, n).clip(-1, 1) * quick; mix = lambda ch, a=.6, b=.35, d=.35: a * bar(ch) + b * slow(ch) + d * one(ch); grow = np.interp(c, v.T, v.grow)
        big, out, fwd = mix('big'), mix('open'), mix('fwd', .5, .3, .4); s.high = np.clip(1 + st.high * big + st.first * down + st.grow * grow, .55, 1.4); s.wait = np.clip(1 + st.wait * (.6 * big + .7 * mix('wait')), .35, 2.); s.early = np.clip(1 + st.early * mix('early'), .6, 1.4)
        s.turn = np.radians(st.turn) * out * -sg
        for i in range(1, n): s.turn[i] = s.turn[i - 1] + np.clip(s.turn[i] - s.turn[i - 1], -.9 * gap[i], .9 * gap[i])          # in a run the arm keeps its way
        s.lift = np.radians(st.lift) * np.clip(.4 + .8 * big, -.2, 1.1); room = np.clip((gap - .14) / .7, 0, 1); s.stray = act.rig.arm * room[:, None] * np.stack([sg * st.stray[0] * (out + .25), -st.stray[1] * fwd, st.stray[2] * (big + .2)], 1); s.leave, s.come = (np.clip(st.linger * (.5 + .7 * mix(q)), 0, st.linger) * np.clip((gap - .35) / .5, 0, 1) for q in ('leave', 'come')); s.spot = np.stack([mix('spot x', .5, .3, .5), mix('spot y', .5, .3, .5)], 1).clip(-1, 1) * st.spot; s.yaw = np.radians(st.home) * mix('home') * sg; s.arc = np.clip(1 + .5 * big, .5, 1.5)
        if act.close: s.high = np.minimum(s.high, 1.04) - .10; s.yaw = s.yaw * 0; s.stray = s.stray * [1, 0, 1]          # between drum and belly there is no room to swing wider or to turn


class Beating:
    """both hands of one player at one instrument for a list of blows.
    blow: dict(t, side 'L'|'R', key, at (4,4) in armature space with z = the way off the struck face, travel, dir=None or a direction the stick should point)"""
    def __init__(s, act, blows, grips, st, home, peak=4.2, lift=(8, 14, 20), only=None, wide=None, discs=()):
        s.a, s.st, s.grips, s.blows = act, st, grips, blows; rig, t = act.rig, act.t; s.trunk = Trunk(act.p.cloud, .035 * rig.H); s.C = act.frame('spine03'); s.head = Head(act.p.cloud, 0.); s.iH = inv(act.head_seen()); s.out = {}; s.report = {}; s.lift = lift; s.wide = wide; s.discs = discs
        for x in only or grips:
            g = grips[x]; B = [b for b in blows if b['side'] == x]; W = s.places(x, B, home[x], lift); lever = float(np.linalg.norm(g.tip - g.hand[:3, 3])); own = Own(act, x, B); stray = np.zeros((len(t), 3)); keys = []; rho = s.roll[x]; hv = (np.radians(st.hover), st.hover_up * rig.H); th, h = bounce(t, [(b['c'], b['travel']) for b in B], st, peak, hv, lever, own); go = np.zeros(len(t)); Wh = W['home']; keys = [(t[0] - 9, Wh)]
            for k, b in enumerate(B):
                t0 = B[k - 1]['c'] if k else -99.; gap = b['c'] - t0; w = s.own_way(x, b, W[b['key']], own, k); home_ = Wh; Wh = Wh.copy(); Wh[:3, :3] = rotvec(Z * own.yaw[k]) @ Wh[:3, :3]; Wh[:3, 3] += own.stray[k] * 1.2
                crossed = k and gap > .5 and (1 if x == 'L' else -1) * B[k - 1]['at'][0, 3] < -.10 * rig.H          # a hand that reached across the body does not wait there under the chin
                if crossed and gap <= st.home_after: a, b_ = min(.40, .36 * gap), min(.50, .42 * gap); keys += [(t0 + .07, keys[-1][1]), (t0 + .07 + a, Wh), (b['c'] - b_, Wh)]; lead = min(.12, .15 * gap)
                elif gap > st.home_after: keys += [(t0 + .22, keys[-1][1]), (t0 + .22 + min(.7, .3 * gap), Wh), (b['c'] - min(.95, .42 * gap), Wh)] if k else [(b['c'] - .95, Wh)]; lead = .16
                else: fast = np.clip(np.linalg.norm(w[:3, 3] - keys[-1][1][:3, 3]) / gap / 1.2, 0, 1); slack = max(0., 1 - 1.4 * fast) * gap; lead = min(.05, .20 * gap) * (1 - .8 * fast) + own.come[k] * slack; keys += [(t0 + min(.045, .16 * gap) * (1 - .9 * fast) + own.leave[k] * slack, keys[-1][1])]
                far_ = np.linalg.norm((keys[-1][1] @ g.H0 @ np.r_[g.tip, 1] - w @ g.H0 @ np.r_[g.tip, 1])[:3]); a, z = keys[-1][0], b['c'] - lead; m = (t > a) & (t < z); u = (t[m] - a) / max(1e-6, z - a); go[m] = np.maximum(go[m], st.clear * own.arc[k] * min(far_, .5) * np.sin(np.pi * u) ** 2); keys += [(z, w), (b['c'] + 1e-4, w)]; Wh = home_
                if k: a, z = t0 + min(.04, .15 * gap), b['c'] - min(.06, .2 * gap); m = (t > a) & (t < z); stray[m] = own.stray[k] * (np.sin(np.pi * (t[m] - a) / (z - a)) ** 2)[:, None]
            if B: keys += [(B[-1]['c'] + .25, keys[-1][1]), (B[-1]['c'] + 1.1, Wh)]
            base = glide(t, keys); base[:, :3, 3] += stray; s.finish(x, base, th, h + go, rho)
    def own_way(s, x, b, W, own, k):
        """the wrist for this blow: the pose found for the place, turned a little round the contact point as far as the arm likes it, and the point itself a little elsewhere on a skin"""
        r = s.a.zone(b['key'])
        if r: d = b['at'][:3, :2] @ own.spot[k] * r; b['at'] = b['at'].copy(); b['at'][:3, 3] += d; W = M4(None, d) @ W
        D = b.get('delta', I4); W = D @ W; A = D @ b['at']; p, n = A[:3, 3], nrm(A[:3, 2]); lo, hi, up = s.free[x, b['key']]; a = float(np.clip(own.turn[k], lo, hi)); d = p - W[:3, 3]; q = nrm(np.cross(n, d)); R = rotvec(n * a) @ rotvec(q * min(own.lift[k], up)); return M4(R, p - R @ p) @ W
    def finish(s, x, base, th, h, rho, post=None):
        """wrist, fingers and stick from the contact pose, the stick's angle and the arm's height"""
        g = s.grips[x]; st = s.st; aside = X * (1 if x == 'L' else -1) * getattr(st, 'aside', 0.) * float(np.linalg.norm(g.tip - g.hand[:3, 3])); tool = base @ g.H0 @ turn4(Y, -rho); R = tool[:, :3, :3]; pv = base[:, :3, 3]
        def raised(k): w = rotvec(R[:, :, 0] * (th * k)[:, None]); return mat(w @ R, pv + mv(w, tool[:, :3, 3] - pv) + R[:, :, 2] * (h * k)[:, None] + aside * np.sin(np.clip(th * k, 0, 1.2))[:, None])
        from scipy.ndimage import minimum_filter1d
        room = np.zeros(len(th)); r0 = .045 * s.a.rig.H                    # under the snout there is less room to swing: lift only as far as hand and stick stay clear of the head
        for k in (.2, .35, .5, .65, .8, 1.):
            T = raised(np.full(len(th), k)); Q = [(apply(T, np.broadcast_to(g.tip * u, (len(th), 3))), q) for u, q in ((0., r0), (.35, .02), (.7, .015), (1., .015))] + [(apply(T @ np.linalg.inv(g.H0), np.zeros((len(th), 3))), r0)]; room = np.where(np.max([s.head(apply(s.iH, p)) + q for p, q in Q], 0) < 0, k, room)
        room = np.maximum(room, .12); room = smooth(minimum_filter1d(room, 5), .035); s.low = getattr(s, 'low', {}); s.low[x] = room; T = raised(room); th = th * room; h = h * room
        T = T.copy(); T[:, :3, 3] += s.apart(x, T, g); phi = th - smooth(th * st.wrist, st.lag); phi = np.clip(phi, g.PHI[0], g.PHI[-1]); W = T @ turn4(X, -phi) @ turn4(Y, rho) @ np.linalg.inv(g.H0)
        s.out[x] = dict(W=W, tool=T, phi=phi, theta=th, h=h, Q=g.fingers(phi), base=base)
    def apart(s, x, T, g, need=None, win=(.015, .085)):
        """between the blows hand and stick keep a hand's breadth from the face: moved forward and to their own side, never up or into the drums"""
        rig = s.a.rig; t = s.a.t; n = len(t); need = getattr(s.st, 'face', .035) * rig.H if need is None else need; sg = 1 if x == 'L' else -1; K, r = hands.points(rig, x, g.fingers(np.zeros(1))); K = apply(np.linalg.inv(g.H0), K[0]); P = np.vstack([K, [g.tip * u for u in (.3, .45, .6, .75, .9, 1.)]]); r = np.r_[r, np.full(6, .008)]; c = np.sort([b['c'] for b in s.blows if b['side'] == x]); k = np.searchsorted(c, t); near = np.full(n, 9.)
        if len(c): near = np.minimum(np.abs(t - c[np.minimum(k, len(c) - 1)]), np.abs(t - c[np.maximum(k - 1, 0)]))
        free = ease((near - win[0]) / win[1]); D = np.zeros((n, 3)); R = s.iH[:, :3, :3]
        for _ in range(4):
            q = apply(T[:, None], P[None]) + D[:, None]; i = np.nonzero(np.linalg.norm(apply(s.iH, q[:, 0]) - s.head.F.mean(0), axis=1) < .75 * rig.H)[0]
            if not len(i): break
            d, u = s.head.off(apply(s.iH[i][:, None], q[i])); v = d + r + need; j = v.argmax(1); m = np.arange(len(i)); push = np.maximum(0, v[m, j]); u = mv(tr(R[i]), u[m, j]); w = nrm(u * [1, 1, .4] + np.array([sg * .35, -.35, 0])); w[:, 2] = np.minimum(w[:, 2], 0); E = np.zeros((n, 3)); E[i] = nrm(w) * np.minimum(push / np.maximum(.45, dot(nrm(w), u)[:, 0]), .12)[:, None]; from scipy.ndimage import maximum_filter1d; A = np.linalg.norm(E, axis=1); B = maximum_filter1d(A, 5); E = smooth(E, .035) * np.minimum(1.6, B / np.maximum(1e-6, np.linalg.norm(smooth(E, .035), axis=1)))[:, None] * (B > 1e-4)[:, None]; D = D + smooth(E, .02)
        return D * free[:, None]
    def natural(s, x):
        """where the elbow is when the arm hangs ready: the stick points from there"""
        sg = 1 if x == 'L' else -1; r = s.a.rig; a = r.arm; return r.head(f'upperarm01.{x}') + a * np.array([sg * .24, -.04, -.45])
    def places(s, x, B, home, lifts):
        """the wrist for every struck place, chosen among many turns of the stick for an easy arm that stays outside the trunk; one roll of the stick in the hand for all"""
        a = s.a; rig = a.rig; g = s.grips[x]; sg = 1 if x == 'L' else -1; U = {}
        for b in B: U.setdefault(b['key'], []).append(b)
        items = [(k, v[0]['at'], v[0].get('dir'), len(v), int(np.clip(np.searchsorted(a.t, np.median([b['c'] for b in v])), 0, len(a.t) - 1)), v[0].get('lifts')) for k, v in U.items()] + [('home', home[0], home[1], 3, len(a.t) // 2, None)]; seen = {k: np.clip(np.searchsorted(a.t, np.quantile([b['c'] for b in v], (.1, .3, .5, .7, .9))), 0, len(a.t) - 1) for k, v in U.items()}; seen['home'] = np.unique(np.concatenate(list(seen.values())))[::max(1, len(U))][:12]
        az = np.radians(np.arange(-50, 51, 10.)); rolls = np.radians(np.arange(-60, 61, 15.)) if s.wide is None else np.radians(np.arange(-s.wide, s.wide + 1, 20.)); li = np.radians(np.array(lifts, float)); A, L = (q.ravel() for q in np.meshgrid(az, li, indexing='ij')); li0, L0 = li, L; m = len(A); cost = np.zeros((len(items), len(rolls), m)); WW = np.zeros((len(items), len(rolls), m, 4, 4)); pole = POLE * [sg, 1, 1]
        for i, (k, at, d, cnt, j, own) in enumerate(items):
            li, L = (li0, L0) if own is None else (np.radians(np.array(own, float)), np.meshgrid(az, np.radians(np.array(own, float)), indexing='ij')[1].ravel())
            n = at[:3, 2]; p = at[:3, 3]; d = p - s.natural(x) if d is None else d; d = nrm(d - n * (d @ n)); D = mv(rotvec(n * A[:, None]), np.broadcast_to(d, (m, 3))); R = basis(D, np.broadcast_to(n, (m, 3))) @ ik.rx(-L); T = mat(R, p - R @ g.tip); P = ik.Pose(rig, m); P.loc = np.broadcast_to(a.sub().loc[j], (m, 3)).copy(); P.R = {b: np.broadcast_to(v[j], (m, 3, 3)) for b, v in a.sub().R.items()}; C = s.C[j]; rh = .045 * rig.H
            for q, rho in enumerate(rolls):
                W = T @ turn4(Y, rho) @ np.linalg.inv(g.H0); WW[i, q] = W; S = P.fk(f'upperarm01.{x}')[:, :3, 3]; D_ = np.linalg.norm(W[:, :3, 3] - S, axis=1) / rig.arm; c = ik.arm_cost(P, x, W[:, :3, 3], W[:, :3, :3], pole, np.linspace(-1.2, 1.2, 9), s.clear(S, W[:, :3, 3], C)).min(1); cost[i, q] = c + 60 * np.maximum(0, D_ - .93) + 400 * np.maximum(0, D_ - 1.0) + 20 * np.maximum(0, .40 - D_) + (A / .9) ** 2 * .35 + (L - li[len(li) // 2]) ** 2 * 6 + (rho / 1.2) ** 2 * .4; palm = apply(W, np.broadcast_to(rig.palm[x][:3, 3], (m, 3))); cost[i, q] += .8 * (np.maximum(0, rh + .012 - (palm - p) @ n) / .02) ** 2 + 1.2 * sum((np.maximum(0, np.max([s.head(apply(s.iH[y], v)) for y in seen[k]], 0) + e) / .04) ** 2 for v, e in ((palm, rh + .06), (W[:, :3, 3], rh + .05), (T[:, :3, 3], .07), (apply(T, np.broadcast_to(g.tip * .5, (m, 3))), .05))) + sum(s.over(v, rh * u) for v, u in ((palm, 1.), (W[:, :3, 3], .8)))
        w = np.array([min(6., i[3]) for i in items]); tot = (cost.min(2) * w[:, None]).sum(0); q = int(tot.argmin()); s.roll = getattr(s, 'roll', {}); s.roll[x] = rolls[q]; g.open(rolls[q]); o = {}
        for i, it in enumerate(items): b = int(cost[i, q].argmin()); L = L0 if it[5] is None else np.meshgrid(az, np.radians(np.array(it[5], float)), indexing='ij')[1].ravel(); o[it[0]] = WW[i, q, b]; ways = [(j, A[j] - A[b], L[j] - L[b]) for j in range(m) if cost[i, q, j] < cost[i, q, b] + .3]; side = [w for j, w, l in ways if abs(l) < 1e-3]; s.free = getattr(s, 'free', {}); near = np.radians(2.); s.free[x, it[0]] = (min(-near, max([w for w in side if w < -1e-3], default=-near)), max(near, min([w for w in side if w > 1e-3], default=near)), max([min(l, .10) for j, w, l in ways if abs(w) < 1e-3 and l > 1e-3], default=.02)); s.report[x, it[0]] = (round(float(cost[i, q, b]), 2), int(np.degrees(A[b])), int(np.degrees(L[b])))
        s.report[x, 'roll'] = int(np.degrees(rolls[q])); return o
    def over(s, p, r):
        """a cost for a hand in or close over a plate or drum: it belongs beside them. discs: (middle, normal, radius)"""
        c = 0.
        for m, n, R in s.discs: d = p - m; h = d @ n; c = c + .7 * (np.maximum(0, R + .5 * r - np.linalg.norm(d - h[:, None] * n, axis=1)) / .03).clip(0, 1.5) * np.clip((r + .035 - np.abs(h)) / .02, 0, 3)
        return c
    def clear(s, S, W, C):
        """a cost for elbows whose arm would go through the trunk. C: how the chest has moved"""
        iC = np.linalg.inv(C)
        def f(E):
            c = 0.
            for a, b, us in ((S, E, (.55, .8, 1.)), (E, W, (.3, .6, .9))):
                for u in us: c = c + (s.trunk(apply(iC, a * (1 - u) + b * u)) / .03) ** 2
            return c
        return f
    def settle(s, keys):
        """hand the result to the act: arms, fingers, sticks"""
        a = s.a
        for x, o in s.out.items():
            sg = 1 if x == 'L' else -1; W = o['W']; P = a.sub(); S = P.fk(f'upperarm01.{x}')[:, :3, 3]; d = W[:, :3, 3] - S; far = np.linalg.norm(d, axis=1); c = np.array([b['c'] for b in s.blows if b['side'] == x] or [-99.]); near = np.abs(a.t[:, None] - c[None]).min(1); pull = (-d / far[:, None]) * (smooth(np.maximum(0, far - .955 * a.rig.arm), .06) * ease((near - .02) / .12))[:, None]; W[:, :3, 3] += pull; o['tool'] = o['tool'].copy(); o['tool'][:, :3, 3] += pull; C = a.frame('spine03'); a.set(x, W, o['Q'], elbows(P, x, W[:, :3, 3], W[:, :3, :3], s.poles[x] if hasattr(s, 'poles') else POLE * [sg, 1, 1], s.clear(S, W[:, :3, 3], C), style.of('plates').elbow_calm)); a.carry(keys[x], o['tool'])


class Rock(Beating):
    """a drummer who means it (OWNER 21:45, 21:49). Every blow comes from a top of its own, found beside the big head as it is just then; the hand comes down first, the stick last and fastest. After a blow that rings the arm flies up and out and shows it.
    blow: as for Beating, with power 0..1 (share of the full stroke), vel and accent instead of travel"""
    def __init__(s, act, blows, grips, st, home, lift, discs=()):
        s.a, s.st, s.grips, s.blows = act, st, grips, blows; rig, t = act.rig, act.t; s.trunk = Trunk(act.p.cloud, .035 * rig.H); s.C = act.frame('spine03'); s.head = Head(act.p.cloud, 0.); s.iH = inv(act.head_seen()); s.out = {}; s.report = {}; s.lift = lift; s.wide = None; s.discs = discs; s.poles = {}; s.hand = {}; s.S = {x: act.sub().fk(f'upperarm01.{x}')[:, :3, 3] for x in 'LR'}
        for x in 'LR':
            g = grips[x]; B = [b for b in blows if b['side'] == x]; W = s.places(x, B, home[x], lift); own = Own(act, x, B); Rel = g.H0 @ turn4(Y, -s.roll[x]); C = [s.own_way(x, b, W[b['key']], own, k) for k, b in enumerate(B)]; tops = []; last = {}; end = -99.
            for k, b in enumerate(B):
                p = float(np.clip(b['power'] * own.high[k], .08, 1.08)); gap = b['c'] - end; end = b['c']; b['p'] = p
                if b['key'] not in last or p > .45 and gap > .26: q = own.stray[k] / rig.arm; last[b['key']] = s.seek(x, [b['c'] - .15, b['c'] - .10], np.array(st.top[0]) + [(1 if x == 'L' else -1) * q[0], q[1], q[2]], st.top[1], Rel, C[k], b['c'])
                tops.append(last[b['key']])
            s.hand[x] = dict(B=B, C=C, A=tops, own=own, home=W['home'], Rel=Rel)
        s.shows(); s.report['rings'] = s.rings
        for x in 'LR': s.drive(x)
    def f(s, t): return np.clip(np.rint((np.asarray(t) - s.a.t[0]) * RATE).astype(int), 0, len(s.a.t) - 1)
    def seek(s, x, times, want, toward, Rel, C=None, c0=0.):
        """a pose of the wrist near `want` (outward, back, up from the shoulder, in arms) with the stick near `toward`, clear of head, ears, antlers, plates and trunk at these times and on the way down to C (at c0) and up again"""
        a = s.a; rig = a.rig; sg = 1 if x == 'L' else -1; g = s.grips[x]; J = s.f(times); S0 = s.S[x][J[0]]; m3 = np.array([sg, 1, 1]); o = np.linspace(-.28, .28, 5); D = np.stack(np.meshgrid(o, o, o, indexing='ij'), -1).reshape(-1, 3); d0 = nrm(np.array(toward) * m3); e1 = nrm(np.cross(d0, Y + .01)); e2 = np.cross(d0, e1); V = nrm(np.array([d0] + [d0 + .42 * (np.cos(q) * e1 + np.sin(q) * e2) for q in np.arange(6) * np.pi / 3])); rolls = np.radians([-70, -35, 0, 35, 70])
        i, j, k = (q.ravel() for q in np.meshgrid(np.arange(len(D)), np.arange(len(V)), np.arange(len(rolls)), indexing='ij')); pos = S0 + rig.arm * (np.array(want) * m3 + D[i]); L = np.linalg.norm(pos - S0, axis=1) / rig.arm; d = V[j]; z0 = nrm(np.array([sg * .35, .9, .25]) + 0 * d); z0 = nrm(z0 - d * dot(z0, d)); z = mv(rotvec(d * rolls[k][:, None]), z0); R = basis(d, z) @ Rel[:3, :3].T; W = mat(R, pos); c = 9 * (D[i] ** 2).sum(1) + 1.1 * (V[j] @ d0 < .999) + 60 * np.maximum(0, L - .93) ** 1 + 20 * np.maximum(0, .42 - L); keep = np.argsort(c + 0 * L)[:]; T = W @ Rel; r = .045 * rig.H; need = .022
        palm_ = np.broadcast_to(rig.palm[x][:3, 3], (len(W), 3)); P = lambda W_: [(W_[:, :3, 3], r * .9), (apply(W_, palm_), r)] + [(apply(W_ @ Rel, np.broadcast_to(g.tip * u, (len(W_), 3))), .010) for u in (.35, .7, 1.)]
        for q in J: c = c + 9 * sum((np.maximum(0, s.head(apply(s.iH[q], p)) + e + need) / .03) ** 2 for p, e in P(W))
        butt = np.array(g.I.at('butt'))[:3, 3]; U = lambda W_: s.over(apply(W_ @ Rel, np.broadcast_to(butt, (len(W_), 3))), .012)        # the back end of the stick, against plates and drums
        c = c + sum(s.over(p, e) for p, e in P(W)) + U(W); b = np.argsort(c)[:260]; W, c = W[b], c[b]; palm_ = palm_[b]; q = J[-1]
        if C is not None:
            an = np.linalg.norm(ik.logvec(tr(np.broadcast_to(C[:3, :3], (len(W), 3, 3))) @ W[:, :3, :3]), axis=1); c = c + .5 * (np.maximum(0, an - 1.9) / .3) ** 2
            for v, kp, kr in ((-.10, .86, .91), (-.07, .62, .73), (-.035, .28, .46), (.05, .25, .33), (.12, .45, .52)): q = s.f([c0 + v])[0]; M = mixm(np.broadcast_to(C, W.shape), W, np.full(len(W), kr)); M[:, :3, 3] = C[:3, 3] * (1 - kp) + W[:, :3, 3] * kp; c = c + sum(9 * (np.maximum(0, s.head(apply(s.iH[q], p)) + e + .015) / .03) ** 2 + (s.over(p, e) if kp > .5 else 0) for p, e in P(M)) + (U(M) if kp > .4 else 0)
        b = np.argsort(c)[:60]; W, c = W[b], c[b]; m = len(W); Q = ik.Pose(rig, m); sub = a.sub(); Q.loc = np.broadcast_to(sub.loc[J[0]], (m, 3)).copy(); Q.R = {n: np.broadcast_to(v[J[0]], (m, 3, 3)) for n, v in sub.R.items()}; f0 = s.clear(s.S[x][J[0]], W[:, :3, 3], s.C[J[0]])
        def avoid(E): return f0(E) + sum((np.maximum(0, s.head(apply(s.iH[q], E * (1 - u) + W[:, :3, 3] * u)) + .035 * rig.H) / .03) ** 2 for u in (0., .35, .7))
        c = c + 1.6 * ik.arm_cost(Q, x, W[:, :3, 3], W[:, :3, :3], s.up_pole(sg), np.linspace(-1.2, 1.2, 9), avoid).min(1); return W[int(np.argmin(c))]
    def clear(s, S, W, C):
        f = super().clear(S, W, C)
        def plates(E):                                                    # the sleeve stays out of the plates, the hi-hat most of all: the left elbow is right over it
            c = 0.
            for p in [S * (1 - u) + E * u for u in (.7, .85)] + [E * (1 - u) + W * u for u in (0., .15, .3, .45, .6)]:
                for m, n, R in s.discs[:4]: d = p - m; h = d @ n; c = c + (np.maximum(0, .062 - np.hypot(h, np.maximum(0, np.linalg.norm(d - h[:, None] * n, axis=1) - R))) / .022) ** 2
            return c
        return f if np.ndim(C) < 3 else lambda E: f(E) + plates(E) + sum((np.maximum(0, s.head(apply(s.iH, E * (1 - u) + W * u)) + .035 * s.a.rig.H) / .03) ** 2 for u in (0., .3, .6))
    def up_pole(s, sg): return np.array([sg * .80, .58, -.12])           # the elbow lifts and leads
    def shows(s):
        """what the arms do after blows that ring on: chosen by the time each hand is free, seeded, never the same twice running. s.fl[side][k]: after the k-th blow of that hand"""
        H = s.hand; s.fl = dict(L={}, R={}); s.rings = []; allc = np.array(sorted({b['c'] for b in s.blows})); used = None; since = {'L': -9., 'R': -9.}; end = s.a.T[-1]; KIND = dict(high=((.62, -.34, .56), (.25, .0, 1.)), arc=((.86, -.28, .26), (.70, -.20, .70)), point=((.40, -.62, .62), (.10, -.55, .85)), sky=((.50, -.30, .78), (.12, -.05, 1.)), vee=((.66, -.24, .66), (.42, -.05, .92)), aim=((.42, -.82, .30), (.02, -1., .42)))
        ev = sorted([(b['c'], x, k) for x in 'LR' for k, b in enumerate(H[x]['B'])])
        for c, x, k in ev:
            B = H[x]['B']; b = B[k]; nx = B[k + 1]['c'] if k + 1 < len(B) else end + 1.; free = nx - c; j = np.searchsorted(allc, c + .01); rest = (allc[j] if j < len(allc) else end + 1.) - c; crash = b['key'].startswith('crash'); g = rng('ring', x, round(c, 2)); other = 'R' if x == 'L' else 'L'
            if free < .60 or c < since[x] + .05: continue
            alone = rest > .95; loud = crash or b['p'] > .8
            if not (crash or alone and b['p'] > .5 and (b['vel'] >= 100 or g.random() < .25) or loud and free > 1.3 and g.random() < .34): continue
            both = rest > 2.
            if both: kind = 'vee'
            elif free < 1.0: kind = ['high', 'arc'][int(g.integers(2))]
            elif alone: kind = ['twirl', 'sky', 'arc', 'high', 'twirl', 'aim'][int(g.integers(6))]
            else: kind = ['arc', 'twirl', 'sky', 'point', 'high'][int(g.integers(5))]
            if kind == used: kind = dict(high='arc', arc='twirl', twirl='sky', sky='arc', point='high', aim='sky', vee='vee')[kind]
            if free < 1.0 and kind in ('twirl', 'sky', 'aim'): kind = 'high' if used != 'high' else 'arc'
            used = kind; back = min(1.1, .30 + .32 * free); hold = min(nx - back - .10, c + 4.4 if nx < end else end + 1); s.rings.append((round(c, 2), x, b['key'], round(free, 2), round(rest, 2), kind)); since[x] = c
            for y in (x, other) if both else (x,):
                h = H[y]; ky = k if y == x else max([q for q, v in enumerate(h['B']) if v['c'] <= c + .04], default=None)
                if ky is None: continue
                want, to = KIND['high' if kind == 'twirl' else kind]; want = np.array(want) + g.uniform(-.05, .05, 3); up = c + (.37 if free < 1 else .42); seq = [(up, s.seek(y, [up, .5 * (up + hold)], want, to, h['Rel']))]
                if hold - up > .5: seq.append((hold, s.seek(y, [hold, .5 * (up + hold)], want + g.uniform(-.06, .06, 3) + [.03, 0, -.03], np.array(to) + g.uniform(-.12, .12, 3), h['Rel'])))
                else: seq.append((max(hold, up + .03), seq[0][1]))
                spin = None
                if kind == 'twirl': spin = (up - .10, 2 if free > 1.7 else 1)
                if both and hold - up > 1.3: spin = (up + (.55 if y == 'L' else .95), 2)
                s.fl[y][ky] = dict(t=c, seq=seq, spin=spin, back=back); since[y] = c
    def drive(s, x):
        """the whole way of one hand: contact, spring back, wait, lift, top, down"""
        h = s.hand[x]; B, C, A, own, home, Rel = (h[q] for q in ('B', 'C', 'A', 'own', 'home', 'Rel')); g = s.grips[x]; st = s.st; t = s.a.t; n = len(t); sg = 1 if x == 'L' else -1; arm = s.a.rig.arm; pos = np.zeros((n, 3)) + home[:3, 3]; rot = np.zeros((n, 3, 3)) + home[:3, :3]; phi = np.zeros(n); high = np.zeros(n); s.spins = getattr(s, 'spins', {}); s.spins[x] = []; fl = np.radians(st.fling)
        def part(P, Q, kp, kr): return mat(slerp1(P[:3, :3], Q[:3, :3], kr), P[:3, 3] * (1 - kp) + Q[:3, 3] * kp)
        def slerp1(P, Q, u): return ik.slerp(P[None], Q[None], np.array([u]))[0]
        def go(a, b, P, Q, up, ur, hp=0., hq=0., over=0.):
            """fill the frames in [a, b) on the way from P to Q; up, ur: how the hand and the stick's direction get there"""
            m = (t >= a - 1e-6) & (t < b - 1e-6)
            if not m.any(): return m, None
            u = np.clip((t[m] - a) / max(1e-6, b - a), 0, 1); p = up(u)[:, None]; pos[m] = P[:3, 3] * (1 - p) + Q[:3, 3] * p + Z * (over * np.sin(np.pi * p)); rot[m] = ik.slerp(np.broadcast_to(P[:3, :3], (len(u), 3, 3)), np.broadcast_to(Q[:3, :3], (len(u), 3, 3)), ur(u)); high[m] = hp + (hq - hp) * up(u); return m, u
        spring = lambda u: 1 - (1 - u) ** 1.7; snap = lambda u: 1 - (1 - u) ** 2.4; fall = lambda u: 1 - (1 - u ** 1.5) ** 1.5; whip = lambda u: u ** st.whip; even = lambda u: np.where(u < .5, np.where(np.minimum(u, 1 - u) < .25, np.minimum(u, 1 - u) ** 2 / .375, (np.minimum(u, 1 - u) - .125) / .75), 1 - np.where(np.minimum(u, 1 - u) < .25, np.minimum(u, 1 - u) ** 2 / .375, (np.minimum(u, 1 - u) - .125) / .75))
        if not B: return s.done(x, mat(rot, pos), phi, high, Rel)
        def size(k):
            """the top of blow k, as far as the gap allows"""
            p = B[k]['p']; gap = B[k]['c'] - (B[k - 1]['c'] if k else -99.); an = float(np.linalg.norm(ik.logvec((C[k][:3, :3].T @ A[k][:3, :3])[None]))); far = float(np.linalg.norm(A[k][:3, 3] - C[k][:3, 3])); over = float(np.linalg.norm(C[k][:3, 3] - C[k - 1][:3, 3])) if k else 0.; pr = min(p, st.rate * max(.02, gap - .04) / an); pp = min(p, max(.05, st.way * max(.01, gap - .03) / 1.7 - over) / 2 / far); return part(C[k], A[k], pp, pr), pp, pr
        top, pp, pr = size(0); d = st.down[0] + (st.down[1] - st.down[0]) * min(1, pp); c = B[0]['c']; go(t[0] - 1, c - 1.2, home, home, ease, ease); go(c - 1.2, c - d - st.hang, home, top, ease, ease, 0, pp); go(c - d - st.hang, c - d, top, top, ease, ease, pp, pp); m, u = go(c - d, c, top, C[0], fall, whip, pp, 0); phi[m] = fl * pr * 1.0 * (1 - u ** 3) * ease(u * 3)
        for k in range(len(B)):
            t0 = B[k]['c']; P = C[k]; ppk, prk = pp, pr; last = k + 1 == len(B); show = s.fl[x].get(k); Ak = A[k]
            if last: t1 = t[-1] + 9.; gap = t1 - t0
            else: t1 = B[k + 1]['c']; gap = t1 - t0; top, pp, pr = size(k + 1); d = min(st.down[0] + (st.down[1] - st.down[0]) * min(1, pp), (.46 - .28 * min(1., float(np.linalg.norm(C[k + 1][:3, 3] - P[:3, 3])) / .3) * np.clip((.27 - gap) / .1, 0, 1)) * gap); hang = min(st.hang, .08 * gap)
            tz = t1 - (d + hang if not last else 1.)                       # the top is reached
            if show:
                if show['t'] > t0 + .02: F = part(P, Ak, .3, .35); go(t0, t0 + .16, P, F, spring, snap, 0, .3); cur, now, hh = F, max(show['t'], t0 + .16), .3; go(t0 + .16, now, F, F, ease, ease, .3, .3); fast = (ease, ease)
                else: cur, now, hh, fast = P, t0, 0., (lambda u: 1 - (1 - u) ** 1.7, lambda u: 1 - (1 - u) ** 2.6)
                for q, (tb, M) in enumerate(show['seq']): e = fast if q == 0 else (lambda u: u, lambda u: u); go(now, tb, cur, M, *e, hh, 1., over=.09 * arm * (q == 0 and B[k]['key'] == ('crash2' if x == 'L' else 'crash1'))); cur, now, hh = M, tb, 1.
                if show['spin']: s.spins[x].append(show['spin'])
                if last: go(now, t[-1] + 1, cur, home if now < t[-1] - 2 else cur, lambda u, L=t[-1] + 1 - now: ease(u * L / 1.4), lambda u, L=t[-1] + 1 - now: ease(u * L / 1.4), 1, 0)
                elif t1 - now > 1.6: w = now + .95; go(now, w, cur, home, ease, ease, 1, 0); go(w, tz - .75, home, home, ease, ease); go(max(w, tz - .75), tz, home, top, ease, ease, 0, pp)
                else: go(now, tz, cur, top, ease, ease, 1, pp)
            elif last: F = part(P, Ak, .5 * ppk, .55 * prk); go(t0, t0 + .22, P, F, spring, snap, 0, .5 * ppk); go(t0 + .22, t0 + 1.2, F, home, ease, ease, .5 * ppk, 0); go(t0 + 1.2, t[-1] + 9, home, home, ease, ease)
            elif gap <= .5: go(t0, tz, P, top, spring if np.linalg.norm(top[:3, 3] - P[:3, 3]) / (tz - t0) < 1.5 else even, snap, 0, pp)
            else:
                w = st.follow * (.75 + .35 * own.arc[k]); F = part(P, Ak, w * ppk, w * prk); a = t0 + .19; crossed = sg * B[k]['at'][0, 3] < -.10 * s.a.rig.H; prep = min(st.prepare * own.early[k + 1], .45 * gap); go(t0, a, P, F, spring, snap, 0, w * ppk)
                if tz - prep - a < .10: go(a, tz, F, top, ease, ease, w * ppk, pp)
                else:
                    e = own.wait[k + 1]
                    if gap > st.home_after or crossed and gap > .9: N = home.copy(); N[:3, :3] = rotvec(Z * own.yaw[k + 1]) @ N[:3, :3]; N[:3, 3] += own.stray[k + 1] * 1.2; hw = .1
                    else: N = part(C[k + 1], A[k + 1], .16 * e, .22 * e); N[:3, 3] += own.stray[k + 1] * .8; hw = .16 * e
                    pts = apply(np.broadcast_to(Rel, (24, 4, 4)), np.linspace(np.array(g.I.at('butt'))[:3, 3], g.tip, 24))
                    for _ in range(10):                                   # the stick waits over the plates, not in them
                        if s.over(apply(np.broadcast_to(N, (24, 4, 4)), pts), -.010).max() <= 0: break
                        N[2, 3] += .012
                    b = min(tz - prep, a + .5); go(a, b, F, N, ease, ease, w * ppk, hw); go(b, tz - prep, N, N, ease, ease, hw, hw); go(tz - prep, tz, N, top, ease, ease, hw, pp)
            m = (t > t0 + 1e-6) & (t < t0 + min(.20, .5 * gap)); u = (t[m] - t0) / min(.20, .5 * gap); phi[m] = fl * max(prk, .3) * np.sin(np.pi * u ** .6)
            if not last: go(tz, t1 - d, top, top, ease, ease, pp, pp); m, u = go(t1 - d, t1, top, C[k + 1], fall, whip, pp, 0, over=.10 * arm * (B[k + 1]['key'] == ('crash2' if x == 'L' else 'crash1'))); phi[m] = np.maximum(phi[m], fl * pr * (1 - u ** 3) * ease(u * 3)) if u is not None else phi[m]
        m = t >= B[-1]['c']; s.done(x, mat(rot, pos), phi, high, Rel)
    def done(s, x, base, phi, high, Rel):
        """soften the corners between contacts, keep off the face, give way in the fingers, spin the stick"""
        g = s.grips[x]; t = s.a.t; n = len(t); sg = 1 if x == 'L' else -1; c = np.array([b['c'] for b in s.hand[x]['B']] or [-99.]); k = np.searchsorted(c, t); near = np.minimum(np.abs(t - c[np.minimum(k, len(c) - 1)]), np.abs(t - c[np.maximum(k - 1, 0)])); w = ease((near - .05) / .10); v = ik.logvec(base[:, :3, :3] @ base[0, :3, :3].T); q = ik.quat(base[:, :3, :3]); q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1., 1.))[:, None]; q = q + (smooth(q, .030) - q) * w[:, None]; R = ik.unquat(q); p = base[:, :3, 3]; p = p + (smooth(p, .030) - p) * w[:, None]; p = p + s.a.rig.arm * .012 * w[:, None] * np.stack([noise(t, 1.3, s.a.p.name, 'hang', x, i) for i in range(3)], 1); base = mat(R, p)
        T = base @ Rel; T[:, :3, 3] += s.apart(x, T, g); T[:, :3, 3] += s.apart(x, T, g, .012, (.005, .035)); W = T @ turn4(X, -phi) @ np.linalg.inv(Rel); Q = g.fingers(phi); tool = T
        for a, turns in s.spins.get(x, []):                               # the stick goes round once or twice between thumb and fingers, clear of the palm
            L = .44 * turns; m = (t >= a - .12) & (t <= a + L + .12); u = np.clip((t[m] - a) / L, 0, 1); b = window(t[m], [(a, a + L)], .12); an = 2 * np.pi * turns * (.85 * u + .15 * ease(u)); nrm_ = s.a.rig.palm[x][:3, 2]; ax = Rel[:3, :3].T @ nrm_; off = .55 * s.a.rig.pad[x][0][1]
            tool = tool.copy(); M = T[m] @ turn4(ax, -sg * an); M[:, :3, 3] += mv(W[m][:, :3, :3], np.broadcast_to(nrm_, (m.sum(), 3))) * (off * b)[:, None]; tool[m] = M; open_ = hands.NAT * np.array([.8, .45, .5, .6])[None]; Q[m] = Q[m] * (1 - .85 * b[:, None, None]) + open_ * (.85 * b)[:, None, None]
        low = POLE * [sg, 1, 1]; e = smooth(np.clip(high, 0, 1), .08)[:, None]; s.poles[x] = nrm(low * (1 - e) + s.up_pole(sg) * e); s.out[x] = dict(W=W, tool=tool, phi=phi, Q=Q, base=base)


# ---------------------------------------------------------------- acts
from .acts import Act, full, put, hand_size                                # noqa: E402  (acts.py imports this module at its end)


class Struck(Act):
    sees = True                                                           # hands() again once the head's movement is known (plan.bake)
    def zone(s, key): return 0.                                          # metres round the middle of a skin in which a blow may fall
    def head_seen(s): return s.frame('head') if getattr(s, 'head_now', None) is None else s.head_now
    """what the percussion acts share"""
    tech = 'mallets'; close = False
    def tools(s, kind, scale, variant=0, sides='LR', base=0.):
        s.sticks = {}; s.keys = {}
        for x in sides: k = f'{s.key}.stick{x}'; I = s.p.show.tool(k, kind, variant, scale); s.keys[x] = k; s.sticks[x] = Grip(s.rig, x, I)
    def stand(s, key, how, **k):
        s.p.show.stand(key, how, k)
    def root(s, key, G):
        """a standing instrument at G in the player's place, there all the time"""
        s.p.objs[key] = np.repeat((mat(rotvec(Z * s.q.yaw), s.q.pos) @ np.asarray(G, float))[None], s.p.n, 0); s.G = np.asarray(G, float)
    def hit(s, what, side=0, I=None, G=None): return (s.G if G is None else G) @ np.array((I or s.inst).at('hit', what, side))
    def travel(s, vel, st): return float(np.interp(vel / 127, [0, .25, .7, 1.], [st.soft, st.soft * 1.6, .5 * (st.soft * 1.6 + st.loud), st.loud])) * s.rig.meta['arm'][1]
    def shine(s, key, name, hits, tau, top=1.):
        a = s.p.parts.get((key, 'flash', name), np.zeros(s.p.n, 'f4'))
        for t, v in hits: m = s.T >= t - 1e-4; a[m] = np.maximum(a[m], top * v * np.exp(-(s.T[m] - t) / tau))
        s.p.parts[key, 'flash', name] = a.astype('f4')
    def rock(s, hits, amp, hz, tau, T=None):
        """a plate or tube set swinging: degrees, positive = the struck side has gone away from the stick"""
        T = s.T if T is None else np.asarray(T, float); a = np.zeros(len(T))
        for t, v in hits: x = np.clip(T - t, 0, None); a += amp * v * np.exp(-x / tau) * np.sin(2 * np.pi * hz * x)
        return a
    def measure(s):
        """distance of the stick's tip, on the finished arm, from its place at each contact"""
        o = {}; b = s.beat
        for x, q in b.out.items():
            B = [h for h in b.blows if h['side'] == x]
            if not B: continue
            g = b.grips[x]; W = s.p.P.fk(f'wrist.{x}')[s.i]; real = W @ np.linalg.inv(q['W']) @ q['tool']; tip = apply(real, np.broadcast_to(g.tip, (len(s.i), 3))); th = np.array([h['c'] for h in B]); goal = np.array([(h['delta'] @ h['at'] if 'delta' in h else h['at'])[:3, 3] for h in B]); o['tip ' + x] = (th, np.linalg.norm(s.at(tip, th) - goal, axis=1)); w = np.linalg.norm(np.diff(tip[::2], axis=0), axis=1) * FILM; o['tip speed ' + x] = (s.t[2::2][:len(w)], w); o['early ' + x] = (th, np.abs(np.array([h['c'] - h['t'] for h in B])))
        two = [o.pop('tip ' + x) for x in 'LR' if 'tip ' + x in o]
        if two: o['tip'] = tuple(np.concatenate(v) for v in zip(*two))
        return o
    def show(s, blows):
        """the points the cameras use"""
        p = s.p; o = s.beat.out; w = p.world[s.i]
        for x in o: p.extra['tip_' + x.lower()] = put(p, 'tip_' + x.lower(), s.i, apply(w @ o[x]['tool'], np.broadcast_to(s.sticks[x].tip, (len(s.i), 3))))
        if blows: t = np.array([b['c'] for b in blows]); k = np.clip(np.searchsorted(t, s.t) - 1, 0, len(t) - 1); c = np.array([b['at'][:3, 3] for b in blows])[k]; on = (s.t > t[0] - .5) & (s.t < t[-1] + .8); c = apply(w, c); c[~on] = np.nan; old = p.contact[s.i]; p.contact[s.i] = np.where(np.isnan(c), old, c)


class Kit(Struck):
    """the drum kit: both hands, two kick feet, the left one on the hi-hat between the runs"""
    def __init__(s, p, q):
        super().__init__(p, q); rig = s.rig; m = rig.meta; st = s.st = style.of('drums'); kk = s.kk = style.of('kick'); s.size = z = float(np.clip(st.size * rig.arm, .5, 1.)); leg = sum(m['leg']); I = s.inst = p.show.instrument(s.key, 'drumkit', 0, z)
        # the stool: where both kick pedals and the hi-hat's are in reach of these legs, the snare in front of this belly
        c = p.cloud['legs']; sole = c[(c[:, 2] < .25 * m['ankle_z']) & (c[:, 0] > 0)]; an = rig.head('foot.L'); s.foot = float(np.ptp(sole[:, 1])); s.toe = np.array([an[0], sole[:, 1].min() + .32 * s.foot, 0.]); d = an[1] - s.toe[1]; up = m['ankle_z'] + .05 * z + .5 * kk.heel * s.foot
        f = lambda w: np.array(I.at('foot', w, .5))[:3, 3]; rk, lk, lh = f('kick'), f('kick2'), f('hat'); hx = abs(rig.head('upperleg01.L')[0]); best = None
        for hz in np.linspace(.45, .8, 15) * leg:
            for by in np.linspace(.3, 1.0, 36):
                for bx in np.linspace(-.05, .15, 11):
                    D = [np.linalg.norm(np.array([bx + sg * hx, by, hz + up]) - np.array([t[0], t[1] + d, up])) / leg for sg, t in ((-1, rk), (1, lk), (1, lh))]; e = sum(max(0, q - .925) * 60 for q in D) - .9 * by - .5 * hz + abs(bx) * .3 + 3 * max(0, .60 - min(D))
                    if best is None or e < best[0]: best = (e, bx, by, hz + up, D)
        _, bx, by, hip, D = best; seat = hip - (m['ankle_z'] + m['leg'][1]) + m['seat']; T = p.cloud['torso']; low = T[abs(T[:, 2] - (m['hip_z'] + .06 * rig.H)) < .05 * rig.H]; belly = np.hypot(low[:, 0], low[:, 1])[low[:, 1] < 0].max(); sx = .185 + .05; y = by - np.sqrt(max(.01, (belly + .170 * z + .012) ** 2 - (sx * z - bx) ** 2)); s.report = dict(size=round(z, 3), stool=[round(v, 3) for v in (bx, by, seat)], legs=np.round(D, 3).tolist(), snare_y=round(y / z, 3)); print('   ', s.key, s.report, flush=True)
        s.stand(s.key, 'kit', stool=[float(bx / z), float(by / z), float(seat / z)], snare=[.05, float(np.clip(y / z - .40, -.16, .05)), .715, .6], hat=float(st.hat)); s.seat = seat; s.G0 = M4(None, (-bx, -by, 0))
        for n in q.notes: n['c'] = float(film(n['t']))
        H = [n for n in q.notes if n['what'] != 'kick']; s.hands_ = chords(H, .02); kt = []
        for n in q.notes:
            if n['what'] == 'kick' and not (kt and n['c'] - kt[-1][0] < .06): kt.append((n['c'], n['vel'] / 127))
        s.kicks = [(t, v, x) for (t, v), x in zip(kt, feet_for([k[0] for k in kt], kk.again))]
    def body(s):
        B, q, T = s.p.body, s.q, s.T; w = window(T, [(q.a, q.b)], .9); B.seat = np.where(w > 0, s.seat, B.seat); B.spread = max(B.spread, 24.); s.p.groove = .7; B.bow = 1 - (1 - s.st.bow) * window(T, [(q.a, q.b)], .9); pl = window(T, q.spans, .5, .8); B.spine[:, 0] += np.radians(s.st.lean) * w; B.neck[:, 0] += np.radians(s.st.look) * pl; x = np.zeros(s.p.n); W = np.zeros(s.p.n) + .15; s.G = s.G0
        for g in s.hands_:                                                # the chest turns a little toward what is struck next
            e = np.exp(-((T - g[0]['c'] + .05) / .22) ** 2); a = np.mean([np.arctan2(self_at(s, n['what'])[0], -self_at(s, n['what'])[1]) for n in g]); x += e * a; W += e
        o = style.of('strikes'); v = vary.of(s.p); tw = smooth(x / W, .12) * (1 + o.twist * (.7 * v.bar('open') + .4 * v.long('open'))); B.spine[:, 2] += tw * s.st.twist; B.neck[:, 2] += tw * .5
        s.drive()
    def power(s, n):
        """how hard a note is struck, 0..1: velocity, what is struck, and how loud the band is just then"""
        w, st = n['what'], s.st; loud = float(np.interp(n['c'], s.T, s.p.show.loud)); v = float(np.interp(n['vel'], *st.power)); return v * (st.keep + (st.keep_loud - st.keep) * loud if w in ('hat', 'ride') else 1.) * (st.quiet + (1 - st.quiet) * min(1., loud / .8)) if not w.startswith('crash') else max(v, .92)
    def drive(s):
        """the body behind the strokes: it rises with the arm and drops into the blow, the shoulders go up and down with it, the head marks the loud ones; after a blow that rings on, chest and head open up. The seat stays"""
        B, T, st = s.p.body, s.T, s.st; n = len(T); up, dn, roll, back, side = (np.zeros(n) for _ in range(5)); o = style.of('strikes'); last = -9.; R = np.radians; c = np.array([g[0]['c'] for g in s.hands_]); s.joy = np.zeros(n); s.care = np.zeros(n)
        for i, g in enumerate(s.hands_):
            a = max(s.power(m) for m in g) * (1 + o.dig * .5 * rng(s.p.name, 'dig', round(c[i], 2)).uniform(-1, 1)); free = (c[i + 1] if i + 1 < len(c) else 1e9) - c[i]; big = np.clip((a - .5) / .4, 0, 1.2)
            if big <= 0: continue
            gap = c[i] - last; last = c[i]; k = big * np.clip((gap - .05) / .45, .22, 1.); d = T - c[i]; u = min(.42, .6 * gap); up = np.maximum(up, k * ease((d + u) / (.62 * u)) * (1 - ease((d + .10) / .11))); dn = np.maximum(dn, k * ease((d + .08) / .09) * np.exp(-np.clip(d - .02, 0, None) / .15))
            sg = 1 if self_at(s, g[0]['what'])[0] > 0 else -1; roll += sg * k * ease((d + u) / (.62 * u)) * (1 - ease((d + .10) / .14)) * min(1., gap / .5)
            if gap < .22: s.care = np.maximum(s.care, np.exp(-(d / .30) ** 2))
            if free > .55 and (free > 1.5 or any(m['what'].startswith('crash') for m in g)): L = min(free * .62, 2.6); w = window(T, [(c[i] + .22, c[i] + L)], .22, min(.8, .3 * free)); q = np.clip(.45 + .4 * free, 0, 1.4) if free > 1.5 else .6; back = np.maximum(back, q * w); side += rng(s.p.name, 'ring', round(c[i], 2)).choice([-1, 1]) * w * min(1., free / 1.5); s.joy = np.maximum(s.joy, w * min(1., .6 + .3 * free))
            elif any(m['what'].startswith('crash') for m in g): s.joy = np.maximum(s.joy, .55 * window(T, [(c[i] + .12, c[i] + .55)], .18, .35))
        up, dn, roll, side = (smooth(q, .022) for q in (up, dn, np.clip(roll, -1.2, 1.2), side)); B.spine[:, 0] += R(st.dig) * dn - R(st.rise) * up - R(st.open) * back; B.neck[:, 0] += R(st.nod) * dn - R(st.chin) * up - R(st.back) * back; B.spine[:, 1] += R(st.roll) * roll; B.neck[:, 1] += R(st.tilt) * side; B.shrug += R(st.shrug) * (up + .9 * back - .5 * dn)[:, None] + R(st.shrug * .5) * np.stack([roll, -roll], 1)
        p = s.p; M = np.zeros((n, 5)); j = s.joy * (1 - s.care); M[:, 0] = st.laugh * j; M[:, 1] = .3 * j; M[:, 3] = .30 * j - .22 * s.care; p.mouth = M; z = np.zeros(n); p.act_face = dict(w=z, lids=z, up=z, inner=z, frown=z, squint=.55 * j)
    def hands(s):
        p, I, rig, st = s.p, s.inst, s.rig, s.st; s.root(s.key, s.G0); s.tools('stick', float(np.clip(rig.arm / .53, .7, 1.1)))
        plate = {}; name = dict(crash1='crash', crash2='crash2', ride='ride'); pl = style.of('plates'); ax = {}
        for w, part in name.items():
            h = sorted((n['c'], n['vel'] / 127) for n in s.q.notes if n['what'] == w); rest = np.array(I.rest[part]); L = np.linalg.inv(rest) @ np.array(I.at('hit', w)) @ np.r_[0, 0, 0, 1] if I.scale == 1 else np.linalg.inv(rest) @ np.r_[np.array(I.at('hit', w))[:3, 3] / I.scale, 1]; a = np.arctan2(L[1], L[0]); ax[w] = (float(-np.sin(a)), float(np.cos(a)), 0.); amp = st.swing[w == 'ride']; plate[w] = lambda T, h=h, amp=amp: s.rock(h, amp, pl.hz, pl.ring, T); p.parts[s.key, 'swing', part, ax[w]] = plate[w](s.T).astype('f4')
        def delta(w, t):
            """where a swinging plate has carried the struck point at time t"""
            part = name[w]; r = np.array(I.rest[part]); r = M4(r[:3, :3], r[:3, 3] * I.scale); return s.G0 @ r @ turn4(np.array(ax[w]), np.radians(plate[w]([t])[0])) @ np.linalg.inv(r) @ np.linalg.inv(s.G0)
        ev = [(g[0]['c'], [(s.hit(n['what'])[:3, 3], n['what']) for n in g[:2]]) for g in s.hands_]; lv = .85 * float(np.linalg.norm(s.sticks['L'].tip)) + .4 * hand_size(rig); at_rest = {sg: s.shoulder_(x) + rig.arm * np.array([sg * .24, -.04, -.45]) for x, sg in (('L', 1), ('R', -1))}; way = sticking(ev, st.speed, wrist=lambda p, sg: p + lv * nrm((at_rest[sg] - p) @ rotvec(Z * np.radians(35 * sg))), prefer={('ride', 'L'): 1.5, ('floor', 'L'): .8, ('hat', 'R'): 1.6, ('crash2', 'L'): 2., ('crash1', 'R'): 3.}); B = []
        for i in range(1, len(way)):                                      # a quick run on the floor tom goes from hand to hand, so that every blow has room to be a big one
            a, b = s.hands_[i - 1], s.hands_[i]
            if len(a) == len(b) == 1 and a[0]['what'] == 'floor' and b[0]['what'] in ('floor', 'snare') and b[0]['c'] - a[0]['c'] < .25: way[i] = ['L' if way[i - 1][0] == 'R' else 'R']
        for g, W in zip(s.hands_, way):
            for n, x in zip(g, W):
                w = n['what']; at = s.hit(w); sg = 1 if x == 'L' else -1; at = at @ M4(None, (0, 0, 0)) if w in name else at.copy()
                if w not in name: at[:3, 3] += nrm(np.cross(at[:3, 2], [0, -1., 0])) * (sg * st.apart + (st.snare if w == 'snare' else 0)) * I.scale         # two sticks on one drum lie side by side
                b = dict(t=n['t'], c=n['c'], side=x, key=w, at=at, vel=n['vel'], accent=bool(n.get('accent')), power=s.power(n))
                if w in name: b['delta'] = delta(w, n['c'])
                B.append(b)
        s.way = [(b['c'], b['key'], b['side']) for b in B]; sn = s.hit('snare'); home = {x: (sn @ M4(None, (0, 0, .05 * I.scale)) + np.array([[0, 0, 0, sg * .07], [0] * 4, [0] * 4, [0] * 4]) * I.scale, None) for x, sg in (('L', 1), ('R', -1))}; home['R'][0][0, 3] -= .06; s.beat = Rock(s, B, s.sticks, st, home, lift=(6, 12, 18, 26), discs=s.discs()); s.beat.settle(s.keys); s.show(B); s.feet(); p.report[s.key] = dict(s.report, **{str(k): v for k, v in s.beat.report.items()}); s.gaze()
    def zone(s, key): return .022 * s.inst.scale if key in ('snare', 'tom1', 'tom2', 'floor') else 0.
    def shoulder_(s, x): return s.rig.head(f'upperarm01.{x}') + s.sub().loc.mean(0)
    def discs(s):
        """the plates and drums as discs in the player's space"""
        I = s.inst; z = I.scale; o = []
        for k, r in (('crash', 'r_crash'), ('crash2', 'r_crash2'), ('ride', 'r_ride'), ('hat', None)): M = s.G0 @ np.array(M4(None, np.array(I.rest[k])[:3, 3] * z)); n = np.array(I.rest[k])[:3, 2]; o.append((M[:3, 3] + n * .02 * z, nrm(n), I.meta[r] if r else .178 * z))
        for k, r in (('snare', 'r_snare'), ('tom1', 'r_tom1'), ('tom2', 'r_tom2'), ('floor', 'r_tom3')): M = s.hit(k); o.append((M[:3, 3] + (.30 if k != 'snare' else .22) * I.meta[r] * M[:3, 1], M[:3, 2], I.meta[r]))
        return o
    def gaze(s):
        for a, b in s.q.spans: s.p.gaze.append((a - .6, a + .8, 'contact', .3))
        for g in s.hands_:
            if any(n['what'].startswith('crash') for n in g): s.p.gaze.append((g[0]['c'] - .25, g[0]['c'] + .30, 'contact', .56))
        for j, (c, x, key, free, rest, kind) in enumerate(s.beat.rings):  # while it rings: up from the drum, to the people
            if rest > .95: s.p.gaze.append((c + (.75 if rest > 2 else .22), c + min(.70 * rest, 3.4), 'audience' if rest > 2 or j % 2 else 'conductor', .62))
        v = vary.of(s.p); g0 = rng(s.p.name, 'out'); on = lambda t: any(a < t < b for a, b in s.q.spans)
        for a, b in zip(v.bars, v.bars[1:]):                              # who knows his kit looks out over it while he keeps time: every other bar or so, the face is there to be seen
            if on(a + .2) and b - a < 4 and (g0.random() < .6) | any(p < a + .3 and a < q - .3 for p, q in s.st.seen): s.p.gaze.append((a + .12, a + max(.8 * (b - a), .7), 'audience', .54 + .04 * any(p < a + .3 and a < q - .3 for p, q in s.st.seen)))
        run = []
        for g in s.hands_ + [None]:                                       # a long run on one drum needs no eyes
            if g and g[0]['what'] == 'floor' and (not run or g[0]['c'] - run[-1] < .5): run.append(g[0]['c']); continue
            if len(run) > 5: s.p.gaze.append((run[0] + .35, run[-1] - .15, 'audience', .60))
            if len(run) > 5 and any(p < run[-1] and run[0] < q for p, q in s.st.seen): s.p.gaze.append((run[0] - .95, run[-1] - .15, 'audience', .61))         # in his own shot the face is up before the cut
            run = [g[0]['c']] if g and g[0]['what'] == 'floor' else []
        last = -9.
        for g, h in zip(s.hands_, s.hands_[1:]):                          # now and then a look at the drum that comes next, not in every bar at the same place
            if h[0]['what'] in ('tom1', 'tom2', 'floor', 'ride') and g[0]['what'] != h[0]['what'] and h[0]['c'] - last > 1.6 and rng(s.p.name, 'look', round(h[0]['c'], 2)).random() < style.of('strikes').look: last = h[0]['c']; s.p.gaze += [(last - .30, last + .25, 'contact', .55)] * (not any(p - .5 < last < q for p, q in s.st.seen))
    def feet(s):
        """two feet on their boards: the forefoot stays with the board, the heel trades height; between the runs the left one keeps the hi-hat shut"""
        p, I, rig, k = s.p, s.inst, s.rig, s.kk; T = s.T; z = I.scale; hold = window(T, [(s.q.a, s.q.b)], .3); places = {}; an = {x: rig.M[rig.i[f'foot.{x}']] for x in 'LR'}; tr_ = {}
        for x, which, f in (('R', 'kick', 1), ('L', 'kick2', 2)):
            h = [(t, v) for t, v, y in s.kicks if y == x]; o = style.of('strikes'); w_ = vary.of(p); own = 1 + o.heel * np.clip(.6 * np.interp([t for t, _ in h], T, w_.bar('heel ' + x)) + .5 * rng(p.name, 'heel', x).normal(0, .6, len(h)) - .8, -1.6, 0); v, heel = np.full(p.n, k.rest), np.zeros(p.n) + k.idle; t = [q[0] for q in h]
            for i, (c, vel) in enumerate(h):
                g0 = c - (t[i - 1] if i else -9); g1 = (t[i + 1] if i + 1 < len(t) else 1e9) - c; d = min(k.down, .42 * g0); b = min(.22, .5 * g0); r = min(.16, .45 * g1); m = (T >= c - b) & (T <= c); y = c - T[m]; back = k.rest * (1 - .8 * ease((b - y) / max(1e-6, b - d))); v[m] = np.where(y > d, back, back + (1 - back) * np.clip((d - y) / d, 0, 1) ** 2); m = (T > c) & (T < c + r); v[m] = 1 - (1 - k.rest) * (1 - (1 - (T[m] - c) / r) ** 2)
                rise = k.heel * (.65 + .35 * vel) * own[i]; u = min(k.lead * (.5 + .5 * own[i]), .5 * g0); m = (T >= c - u - min(.2, .5 * g0)) & (T < c - u); lo = k.low; a0 = c - u - min(.2, .5 * g0); heel[m] = np.maximum(lo if g0 < .6 else k.idle, 0) + (rise - (lo if g0 < .6 else k.idle)) * ease((T[m] - a0) / max(1e-6, c - u - a0)); m = (T >= c - u) & (T < c + .02); heel[m] = lo + (rise - lo) * (1 - ease((T[m] - c + u) / (u + .02))); e = min(.35, .5 * g1); m = (T >= c + .02) & (T < c + e)
                if g1 > .6: heel[m] = lo + (k.idle - lo) * ease((T[m] - c - .02) / (e - .02))
                else: heel[m] = lo
            tr_[x] = (v, smooth(heel, .012)); p.parts[s.key, 'beat', f] = v.astype('f4'); p.parts[s.key, 'step', which] = v.astype('f4')
        def foot(x, which, v, heel):
            A = np.array([np.array(I.at('foot', which, u)) for u in (0., .5, 1.)]); u = np.clip(v * 2, 0, 1.999); i = u.astype(int); A = s.G0 @ mixm(A[i], A[i + 1], u - i); f = np.array(A[:, :3, :3]); M0 = an[x]; sg = 1 if x == 'L' else -1; toe = s.toe * [sg, 1, 1]; B0 = np.stack([-X, -Y, Z], 1); a = np.arcsin(np.clip(heel * s.foot / (.66 * s.foot), 0, .7)); R = f @ ik.rx(-a) @ B0.T; q = A[:, :3, 3] + f[:, :, 2] * .002; return mat(R @ M0[:3, :3], q + mv(R, np.broadcast_to(M0[:3, 3] - toe, (len(v), 3))))
        R = foot('R', 'kick', *tr_['R']); L2 = foot('L', 'kick2', *tr_['L']); runs = join([(t, t) for t, _, x in s.kicks if x == 'L'], k.stay); w = window(T, [(a - .30, b + .25) for a, b in runs], .32, .36)
        bob = s.p.show.pulse.bob() * window(T, s.q.spans, .6) * (1 - w) * (1 + .7 * vary.of(p).bar('hat')); LH = foot('L', 'hat', np.ones(p.n), k.low + k.tap * bob); L = mixm(LH, L2, w); L[:, 2, 3] += k.over * z * 4 * w * (1 - w); p.parts[s.key, 'step', 'hat'] = np.where(w < .02, 1., 1 - w).astype('f4'); p.parts[s.key, 'hat'] = np.zeros(p.n, 'f4'); p.foot_plan = [(np.ones(p.n), L), (np.ones(p.n), R)]; s.foot_goal = dict(L=L, R=R); s.on_kick2 = w
    def measure(s):
        o = super().measure()
        o['foot'] = (np.tile(s.T[::2], 2), np.concatenate([np.linalg.norm(s.p.P.fk(f'foot.{x}')[::2, :3, 3] - s.foot_goal[x][::2, :3, 3], axis=1) for x in 'LR']))
        return o
def self_at(s, what): return (s.G0 @ np.array(s.inst.at('hit', what)))[:3, 3]


class Mallets(Struck):
    """timpani, glockenspiel, tubular bells, suspended cymbals: standing, a mallet in each hand"""
    TOOL = dict(timpani='mallet_timpani', glock='mallet_glock', chimes='hammer_chime', cymbals='mallet_timpani')
    def __init__(s, p, q):
        super().__init__(p, q); rig = s.rig; m = rig.meta; k = q.kind; st = s.st = style.of(k); big = rig.arm / .53; sz = m['shoulder_z']; belly = -min(m['belly_front'], -.1 * rig.H); s.felt = 0.
        if k == 'timpani': z = float(np.clip(np.round(sz / st.high * 20) / 20, .5, 1.)); off = np.array([0, .72 * z]); drop = None                       # one set for two players: a round size, not either one's own
        elif k == 'chimes': z = float(np.clip((sz + st.high * rig.arm) / 1.685, .4, 1.)); off = np.array([0, -m['nose'][1] + st.off * rig.arm]); drop = None
        elif k == 'glock': z = float(np.clip(st.size * big, .5, 1.)); drop = (.80, .909 - (sz - st.high * rig.arm) / z); off = np.array([0, belly + .235 * z + st.off * rig.arm])
        else: z = float(np.clip(st.size * big, .5, 1.)); drop = (.62, 1. - (sz - st.high * rig.arm) / z); off = np.array([0, belly + .235 * z + st.off * rig.arm])
        s.inst = p.show.instrument(s.key, k, 0, z)
        if drop: s.stand(s.key, 'height', above=float(drop[0]), drop=float(np.clip(drop[1], 0, drop[0] * .8)))
        s.G0 = s.G = M4(None, (-off[0], -off[1], 0)); s.second = None
        for n in q.notes: n['c'] = float(film(n['t']))
        if k == 'cymbals' and any(n.get('what') for n in q.notes): s.second = p.show.instrument(s.key + '.crash', 'cymbals', 0, z * .9); s.stand(s.key + '.crash', 'height', above=float(drop[0]), drop=float(np.clip(drop[1] - .06, 0, drop[0] * .8))); s.G2 = M4(rotvec(Z * np.radians(40)), (-st.beside * rig.arm, -belly - .235 * z * .55, 0))
        s.ev = s.events()
    def events(s):
        """[(film frame, [(note, what is struck, place on it)])]"""
        k = s.q.kind; o = []
        if k != 'cymbals': return [(g[0]['c'], [(n, n['midi'], 0) for n in g[:2]]) for g in chords(s.q.notes, .02)]
        st = s.st; R = [n for n in s.q.notes if not n.get('what')]; W = [n for n in s.q.notes if n.get('what')]
        for n in R:                                                       # a roll: strokes counted back from its end, louder and higher as it grows; the last one falls on the end
            cnt = int((n['end'] - n['t']) * st.roll_hz); w = [x for x in W if abs(x['t'] - n['end']) < .1]
            for i in range(cnt, -1, -1):
                t = n['end'] - i / st.roll_hz; u = 1 - i / max(1, cnt)
                if w and i % 2 and i / st.roll_hz < .42: continue         # the right hand has left for the other cymbal
                o.append((float(film(t)), [(dict(n, t=t, c=float(film(t)), vel=n['vel'] * (.12 + .88 * u ** 1.4), hand='L' if i % 2 == 0 else 'R'), 'roll', 1 if i % 2 == 0 else -1)]))
        o += [(n['c'], [(dict(n, hand='R'), 'crash', 0)]) for n in W]; return sorted(o, key=lambda e: e[0])
    def zone(s, key): return .030 * s.inst.scale if s.q.kind == 'timpani' else 0.
    def at_(s, what, side): return s.hit('cymbal', side, s.second, s.G2) if what == 'crash' else s.hit('cymbal' if what == 'roll' else what, side)
    def body(s):
        B, q, T, st = s.p.body, s.q, s.T, s.st; w = window(T, [(q.a, q.b)], .6); pl = window(T, q.spans, .6, .9); s.p.groove = .8; B.bow = B.bow * (1 - w) + st.bow * w; B.spine[:, 0] += np.radians(st.lean) * w; B.neck[:, 0] += np.radians(st.look) * pl; x = np.zeros(s.p.n); W = np.zeros(s.p.n) + .15
        for c, L in s.ev: e = np.exp(-((T - c + .06) / .28) ** 2); a = np.mean([np.arctan2(m[0], -m[1]) for m in (s.at_(k, 0)[:3, 3] for _, k, _ in L)]); x += e * a; W += e
        if q.kind == 'timpani': B.close = np.maximum(B.close, st.close * w)      # the kettles touch the clothes when the weight drifts over them
        o = style.of('strikes'); v = vary.of(s.p); tw = smooth(x / W, .16) * (1 + o.twist * (.7 * v.bar('open') + .4 * v.long('open'))); B.spine[:, 2] += tw * st.twist; B.neck[:, 2] += tw * .4; s.lead = tw
        for c, L in s.ev:
            if L[0][0]['vel'] > 90 and not L[0][0].get('roll') and L[0][1] != 'roll': d = T - c; e = np.exp(-np.clip(d, 0, None) / .22) * ease((d + .16) / .16); B.spine[:, 0] += np.radians(2.) * e; B.shift[:, 2] -= .004 * s.rig.H * e
    def blows(s):
        k = s.q.kind; st = s.st; ev = s.ev; roll = lambda n: n.get('roll') or 'hand' in n; B = []
        if k == 'cymbals': way = [[n['hand'] for n, _, _ in L] for _, L in ev]
        else: way = sticking([(c, [(s.at_(w, 0)[:3, 3], w) for _, w, _ in L]) for c, L in ev], st.speed, cross=st.cross)
        for (c, L), W in zip(ev, way):
            for (n, w, side), x in zip(L, W):
                sg = 1 if x == 'L' else -1; key = (w, side); at = s.at_(w, side)
                if k == 'timpani' and roll(n): at = s.at_(w, -sg).copy(); at[:3, 3] += X * sg * st.apart * s.felt; key = (w, x)
                elif k == 'glock': at = at.copy(); at[:3, 3] += at[:3, 1] * -sg * .012 * s.inst.scale; key = (w, x)            # two heads on one bar: one a little nearer
                tr_ = (np.interp(n['vel'] / 127, [.12, .80], [st.felt_soft, st.felt_loud]) * s.felt if roll(n) and k != 'chimes' else s.travel(n['vel'], st)); b = dict(t=n['t'], c=c, side=x, key=key, at=at, travel=float(tr_))
                if k == 'chimes':
                    b['dir'] = np.array([-sg * .30, 0, 1.])
                    if w % 12 in (1, 3, 6, 8, 10): b['dir'] = np.array([-sg * .5, 0, -1.]); b['lifts'] = tuple(np.linspace(8, 48, len(st.lifts)))       # the back row: from above, over the front rail
                B.append(b)
        return B
    def hands(s):
        p, I, rig, st, k = s.p, s.inst, s.rig, s.st, s.q.kind; s.root(s.key, s.G0); G = s.G; sc = float(np.clip(rig.arm / .53, .6, 1.1))
        if s.second: s.root(s.key + '.crash', s.G2); s.G = G
        s.tools(s.TOOL[k], sc); s.felt = 2 * abs(s.sticks['L'].tip[2]); B = s.blows(); s.way = [(b['c'], b['key'], b['side']) for b in B]; mid = np.mean([b['at'][:3, 3] for b in B], 0); home = {}
        for x, sg in (('L', 1), ('R', -1)):
            if k == 'chimes': home[x] = (M4(basis(Y * 0 + Z, Y), [sg * .20 * rig.arm, mid[1] + .10 * rig.arm, rig.meta['shoulder_z'] - .30 * rig.arm]), np.array([-sg * .15, -.25, 1.]))
            else: home[x] = (M4(basis(-Y, Z), [sg * (.36 if k == 'timpani' else .20) * rig.arm + .35 * mid[0], .55 * mid[1] - .12 * rig.arm if k != 'glock' else mid[1], mid[2] + .05 * rig.arm]), None)
        s.beat = Beating(s, B, s.sticks, st, home, peak=st.rate, lift=st.lifts)
        if k == 'timpani': s.mute(B)
        s.beat.settle(s.keys); s.show(B); s.answers(B); p.report[s.key] = {str(a): b for a, b in s.beat.report.items()}; [p.gaze.append((a - .7, min(b, a + 1.6), 'contact', .3)) for a, b in s.q.spans]
    def mute(s, B):
        """the end of a timpani phrase: the left fingers come down near the rim, mallet still in the hand"""
        st = s.st; b = s.beat; g = b.grips['L']; o = b.out['L']; rig = s.rig; t = s.t; C = [x['c'] for x in B]; s.mutes = []
        for i, c in enumerate(C):
            nx = min(C[i + 1] if i + 1 < len(C) else 1e9, s.q.b)
            if nx - c < st.mute + st.mute_hold + 1.: continue
            M = s.at_(B[i]['key'][0], 0); r = np.array([x for x in s.inst.meta['radii']])[s.inst.meta['drum_for'](B[i]['key'][0]) - 1]; skin = M[:3, 3] - M[:3, 1] * r * .12 + np.cross(M[:3, 1], M[:3, 2]) * -.16 * r; Q = g.fingers(np.zeros(1))[0].copy(); Q[2:, 1:] = np.radians([[34, 26, 14], [36, 26, 14], [36, 24, 12]]); Q[2:, 0] *= .3
            tips = [ik.finger_fk(rig, 'L', f, Q[None, f - 1])[0][0, 3] for f in (3, 4)]; d = skin - b.natural('L'); d[2] = 0; d = nrm(d); R = basis(nrm(d * .86 - Z * .50), nrm(-d * .50 - Z * .86)) @ np.linalg.inv(rig.palm['L'])[:3, :3]; W = M4(R, skin + Z * rig.rad['L', 4] - R @ np.mean(tips, 0)); a = c + st.mute; e = a + st.mute_hold; w = ease((t - a + st.mute_way) / st.mute_way) * (1 - ease((t - e) / st.mute_way)); s.mutes.append((a, e, skin))
            u = np.maximum(w, 0); N = mixm(o['W'], np.broadcast_to(W, o['W'].shape), u); N[:, 2, 3] += st.mute_arc * rig.arm * 4 * u * (1 - u); o['tool'] = N @ np.linalg.inv(o['W']) @ o['tool']; o['W'] = N; o['Q'] = o['Q'] * (1 - u)[:, None, None] + Q * u[:, None, None]
            if 'R' in b.out:                                              # the other mallet makes room
                v = window(t, [(a - st.mute_way, e + st.mute_way)], .45); mv_ = np.array([-.24, .06, .02]) * rig.arm
                for y in ('W', 'tool'): b.out['R'][y] = b.out['R'][y].copy(); b.out['R'][y][:, :3, 3] += v[:, None] * mv_
    def answers(s, B):
        """what the instrument does when it is struck"""
        p, I, k = s.p, s.inst, s.q.kind; pl = style.of('plates'); f = I.meta.get('bar_for'); vel = lambda b: next((n['vel'] for c, L in s.ev if c == b['c'] for n, w, _ in L if w == b['key'][0]), 80) / 127
        if k in ('glock', 'chimes'):
            by = {}; [by.setdefault(f(b['key'][0]), []).append((b['c'], vel(b))) for b in B]
            for nm, h in by.items():
                s.shine(s.key, nm, h, .35 if k == 'glock' else 1.1, .8)
                if k == 'chimes': p.parts[s.key, 'swing', nm, (1., 0., 0.)] = s.rock([(t, max(.3, v)) for t, v in h], pl.tube, pl.tube_hz, pl.tube_ring).astype('f4')
        elif k == 'timpani':
            by = {}; [by.setdefault(I.meta['drum_for'](b['key'][0]), []).append((b['c'], vel(b))) for b in B]
            for d, h in by.items():
                a = np.zeros(p.n)
                for t, v in h: x = s.T - t; a = np.maximum(a, np.where(x > .5 / RATE, pl.head * v * np.exp(-np.clip(x, 0, None) / .05), 0))
                p.parts[s.key, 'slide', f'head{d}'] = -a.astype('f4')
            other = [(r['t0'], r['t1']) for r in p.show.C['roles'] if r['instrument'] == 'timpani' and r['char'] != p.name]      # the same set drawn for each of its players: only the nearer one's is seen
            if other: near = lambda S: np.min([np.maximum(0, np.maximum(a - s.T, s.T - b)) for a, b in S], 0); mine = [(r['t0'], r['t1']) for r in p.show.C['roles'] if r['instrument'] == 'timpani' and r['char'] == p.name]; p.parts[s.key, 'hide'] = (near(other) < near(mine)).astype('f4')
        elif k == 'cymbals':
            for key, w, inst, amp in ((s.key, 'roll', I, pl.crash * .16), (s.key + '.crash', 'crash', s.second, pl.crash)):
                if inst: h = [(b['c'], vel(b) * (1 if b['key'][1] >= 0 else -1)) for b in B if b['key'][0] == w]; p.parts[key, 'swing', 'cymbal', (0., 1., 0.) if w == 'roll' else (-1., 0., 0.)] = s.rock(h, amp, pl.hz, pl.ring if w != 'roll' else .35).astype('f4')


class Bells(Struck):
    """sleigh bells in the left hand, the bass drum's beater in the right"""
    close = True
    def __init__(s, p, q):
        super().__init__(p, q); rig = s.rig; m = rig.meta; s.st = style.of('bassdrum'); s.sh = style.of('sleigh')
        for n in q.notes: n['c'] = float(film(n['t']))
        s.D = s.notes('bassdrum'); s.S = s.notes('sleigh'); s.key = f'{p.name}.{q.kind}.{q.look}'; z = float(np.clip(s.st.high * m['chin'][2] / 1.10, .4, 1.)); s.inst = None; s.beat = None
        if s.D: s.dk = f'{p.name}.bassdrum.0'; s.inst = p.show.instrument(s.dk, 'bassdrum', 0, z); h = np.array(s.inst.at('hit'))[:3, 3]; s.G0 = s.G = M4(None, (rig.head('upperarm01.R')[0] * s.st.beside - h[0], m['belly_front'] - s.st.off * rig.arm - h[1], 0))
    def body(s):
        B, q, T = s.p.body, s.q, s.T; s.p.groove = .8
        v = vary.of(s.p); wind = 1 + style.of('strikes').wind * np.interp([n['c'] - .1 for n in s.D], T, .8 * v.bar('wind') + .4 * v.long('wind')) if s.D else []
        for n, w in zip(s.D, wind): d = T - n['c']; e = np.exp(-np.clip(d, 0, None) / .25) * ease((d + .22) / .22); B.spine[:, 2] -= np.radians(s.st.turn) * w * ease((d + .7) / .5) * (1 - ease((d - .02) / .5)); B.spine[:, 0] += np.radians(3.) * e; B.shift[:, 2] -= .006 * s.rig.H * e
    def hands(s):
        p, rig = s.p, s.rig; sc = float(np.clip(rig.arm / .53, .6, 1.1)); s.beat = b = None
        if s.D:
            st = s.st; s.root(s.dk, s.G0); s.tools('mallet_bassdrum', sc, sides='R'); at = s.hit('bassdrum'); B = [dict(t=n['t'], c=n['c'], side='R', key='drum', at=at, travel=s.travel(n['vel'], st), dir=np.array([.55, 0, .85])) for n in s.D]
            home = dict(R=(M4(at[:3, :3], at[:3, 3] + at[:3, 2] * .20 * rig.arm - X * .22 * rig.arm - Z * .10 * rig.arm), np.array([.35, 0, .9]))); s.beat = b = Beating(s, B, s.sticks, st, home, peak=st.rate, lift=st.lifts, only='R', wide=120); b.settle(s.keys); s.show(B); p.report[s.dk] = {str(k): v for k, v in b.report.items()}
        if s.S: s.shake(sc)
    def shake(s, sc):
        """the bells jerk down on the strong notes and turn at the top on the ones between: one direction a note"""
        p, rig, st, t = s.p, s.rig, s.sh, s.t; k = f'{p.name}.sleigh.0.bells'; I = p.show.tool(k, 'sleigh', 0, sc * st.size); C = s.frame('spine03'); a = rig.arm; r = I.meta['grip_radius']; rad = [rig.rad['L', f] for f in range(1, 6)]; w_ = sum(rad[1:]) / 2; G = np.zeros((1, 5, 3)); out = np.zeros((1, 5, 3)); y = w_ * .9
        for f in range(1, 5):
            d = nrm(np.array([1., 0, .25])); G[0, f] = d * (r + rad[f] * .95) + [0, y, 0]; out[0, f] = d; y -= (rad[f] + rad[min(4, f + 1)]) * 1.02
        d = nrm(np.array([.75, 0, -.66])); G[0, 0] = d * (r + rad[0] * .95) + [0, w_ * 1.15, 0]; out[0, 0] = d; L = sum(rig.meta['fingers']['L'][2]); nat = hands.NAT.copy(); nat[1:, 1:] = np.radians([60, 72, 42]); F = hands.fit(rig, 'L', G, np.array([[.6, .8, .8, .8, .7]]), basis(np.array([-.10, .10, -1.]), X)[None], np.array([[-r - .10 * L, 0, .50 * L]]), nat=nat, field=hands.capsule((0, -.085 * I.scale, 0), (0, .06 * I.scale, 0), r), out=out, outw=.08, pull=(.6, .15), prior=.05); s.bellfit = F
        H = np.linalg.inv(F.M[0]); down = []; g = []
        for n in s.S:                                                     # groups without a rest; in each, the louder half of the notes goes down
            if g and n['t'] - g[-1][-1]['t'] < .30: g[-1].append(n)
            else: g.append([n])
        for q in g: e = [sum(n['vel'] for n in q[i::2]) / max(1, len(q[i::2])) for i in (0, 1)]; down += q[int(len(q) > 1 and e[1] > e[0] * 1.05)::2]
        s.down = down; F_ = rig.meta['arm'][1]; tv = [(n['c'], F_ * float(np.interp(n['vel'] / 127, [.2, .9], [st.soft, st.loud]))) for n in down]; o = style.of('strikes'); v = vary.of(p); f = lambda q, c: np.interp(c, v.T, q); c_ = np.array([c for c, _ in tv]); big, side, fwd = (.6 * v.bar('bells ' + q) + .45 * v.long('bells ' + q) for q in ('big', 'side', 'fwd')); amp = np.clip(1 + o.bells * (f(big, c_ + .1) + .45 * rng(p.name, 'bells').normal(0, .55, len(tv)).clip(-1, 1)) + o.grow * f(v.grow, c_), .55, 1.5); tv = [(c, a * k) for (c, a), k in zip(tv, amp)]; lever = .16; th, h = bounce(t, tv, st, st.rate, (0., 0.), lever); on = window(t, [(x - .7, y_ + .5) for x, y_ in join([(n['t'], n['t']) for n in s.S], 2.2)], .8, .9)
        sh = rig.head('upperarm01.L'); p0 = sh + a * np.array([.42, -.50, -.22]); p1 = sh + a * np.array([.34, -.36, -.66]); R0 = basis(np.array([-.20, -.42, 1.]), np.array([.15, 1., .3])); R1 = basis(np.array([-.05, -.75, .75]), np.array([.1, 1., .7])); R0, R1 = s.turned(R0, p0, H), s.turned(R1, p1, H); M = mixm(np.broadcast_to(M4(R1, p1), (len(t), 4, 4)), np.broadcast_to(M4(R0, p0), (len(t), 4, 4)), on); M[:, :3, 3] += on[:, None] * a * ((np.stack([side, -fwd, .8 * big], 1)[s.i] * o.hold + np.array(o.away))); M[:, :3, :3] = rotvec((np.stack([.5 * fwd, .8 * side, .5 * side], 1)[s.i] * np.radians(o.tilt) + [0, np.radians(o.lean), 0]) * on[:, None]) @ M[:, :3, :3]; M = C @ M; X_ = M[:, :3, 0]; pv = mv(M[:, :3, :3], np.array([0, 0, .5 * L])) + M[:, :3, 3]; W_ = rotvec(X_ * (th * .9)[:, None]); T = mat(W_ @ M[:, :3, :3], pv + mv(W_, M[:, :3, 3] - pv) + np.outer(h, Z)); W = T @ np.linalg.inv(H); Q = np.repeat(F.Q, len(t), 0)
        s.set('L', W, Q, s.swivel('L', W, POLE)); s.carry(k, T); s.bell = dict(T=T, k=k, h=h, th=th, tv=tv); p.extra['tip_l'] = put(p, 'tip_l', s.i, apply(p.world[s.i] @ T, np.broadcast_to([0, .19 * I.scale, 0], (len(t), 3))))
        if not s.D: p.contact[s.i] = p.extra['tip_l'][s.i]
    def turned(s, R, p, H):
        """the bells are round: turned about their own handle until the wrist is straight"""
        a = np.radians(np.arange(0, 360, 10.)); n = len(a); T = mat(R @ rotvec(a[:, None] * Y), np.broadcast_to(p, (n, 3))); W = T @ np.linalg.inv(H); P = ik.Pose(s.rig, n); c = ik.arm_cost(P, 'L', W[:, :3, 3], W[:, :3, :3], POLE, np.linspace(-1.2, 1.2, 9)).min(1); s.straight = float(c.min()); return T[int(c.argmin()), :3, :3]
    def measure(s):
        o = super().measure() if s.beat else {}
        if s.S: T = s.bell['T']; z = apply(T, np.broadcast_to([0, .15, 0], (len(s.t), 3)))[:, 2]; c = np.array([x for x, _ in s.bell['tv']]); k = np.clip(np.rint(c * RATE).astype(int) - s.i[0], 3, len(z) - 4); o['bells low'] = (c, np.maximum(0, z[k] - np.minimum(z[k - 2], z[k + 2])))
        return o
KINDS = dict(drumkit=Kit, timpani=Mallets, glock=Mallets, chimes=Mallets, cymbals=Mallets, sleigh=Bells, bassdrum=Bells)
