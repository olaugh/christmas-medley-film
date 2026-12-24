"""Piano and organ: which finger on which key, where the hands go and how they get there, the moving keys, both feet, and the seat that fits the player.
    Board(I, manual)      the keyboard as formulas: x of a key, its surface at any depth, and what a hand may not enter
    Hand(...)             one hand's part over the frames: wrist matrices and finger angles in the instrument's space, key depths
    Keys(Act)             PLAY['piano'], PLAY['organ']
Keys are moved by the fingertip that lies on them, never the other way round; a note's key is at the bottom when it sounds."""
import itertools
import numpy as np
from . import ik, hands, style, acts
from .acts import Act
from .ik import nrm, mv, tr, rotvec, basis, mat, inv, apply, mixm
from .tracks import ease, path, smooth, window, join, noise, rng, RATE
JUMP = 2.                                                          # what it costs to play two different keys in a row with one finger
BLACK = {1, 3, 6, 8, 10}; WHITE = [0, .5, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6]
def white(m): return m // 12 * 7 + WHITE[m % 12]
def lerp(ab, u): return ab[0] + (ab[1] - ab[0]) * u


class Board:
    def __init__(s, I, manual=1):
        kw = dict(manual=manual) if I.kind == 'organ' else {}; s.sc = c = I.scale; lo, hi = I.meta['range']; P = {m: np.array(I.at('key', m, inset=.080 * c, **kw))[:3, 3] for m in range(lo, hi + 1)}; w = P[next(m for m in P if m % 12 not in BLACK)]
        s.x = {m: float(p[0]) for m, p in P.items()}; s.z = float(w[2]); s.front = float(w[1] + .080 * c); s.up = .0125 * c; s.pivot = .24 * c; s.ang = np.radians(I.meta['key_deg']); s.manual = manual; s.pitch = .0235 * c; s.free = .050 * c       # free: the length of the white keys in front of the black ones
        s.over = (I.at('key', 60, manual=2)[1][3] + .034 * c + .004 * c, I.at('key', 60, manual=2)[2][3]) if I.kind == 'organ' and manual == 1 else (s.front - (.116 if I.kind == 'organ' else .148) * c, s.z + .12 * c)       # where the upper manual or the fallboard begins, and its height
    def surface(s, m, inset, v=1.):
        """the point under a fingertip, `inset` behind the white keys' front, the key pressed by v"""
        L = s.pivot - inset; a = s.ang * v; h = s.up if m % 12 in BLACK else 0.; v = np.asarray(v, float); return np.stack([np.full(v.shape, s.x[m]), s.front - s.pivot + L * np.cos(a) + h * np.sin(a), s.z - L * np.sin(a) + h * np.cos(a)], -1)
    def inset(s, m, f, r):
        """how far in finger f (1 thumb .. 5) lands"""
        if m % 12 in BLACK: return s.free + .08 * r if s.over[0] > s.front - .13 * s.sc else max(s.free + .55 * r, (.060 if f == 1 else .066) * s.sc)       # an organ's keys are short
        return float(np.clip((.008, .036, .040, .036, .026)[f - 1] * s.sc, .45 * r if f == 1 else .8 * r, s.free - r * (.96 if f == 1 else .85)))
    def travel(s, inset): return (s.pivot - inset) * np.sin(s.ang)
    def field(s, down=1.):
        """what a hand may not enter: the white keys at the depth `down`, the black ones, and what stands behind them"""
        def box(p, y1, z1): dy, dz = p[..., 1] - y1, p[..., 2] - z1; return np.where((dy < 0) & (dz < 0), np.maximum(dy, dz), np.hypot(np.maximum(dy, 0), np.maximum(dz, 0)))
        low = s.travel(s.free * .6) * down
        return lambda p: np.minimum.reduce([box(p, s.front, s.z - low), box(p, s.front - s.free, s.z + s.up - low), box(p, *s.over)])


# ---------------------------------------------------------------- fingering
def states(notes, st, wide, pedal):
    """what is down at each onset: [{t, new [note], down [note]}]; a key is let go before its end when the hand has to be elsewhere"""
    ev = []
    for n in sorted(notes, key=lambda n: (n['t'], n['midi'])):
        if ev and n['t'] - ev[-1]['t'] < .03: ev[-1]['new'].append(n)
        else: ev.append(dict(t=n['t'], new=[n]))
    held = []
    for e in ev:
        for n in e['new']: n['off'] = n['end']
        keep = []
        for h in held:
            if h['off'] <= e['t'] + .045: continue
            same = any(h['midi'] == n['midi'] for n in e['new']); w = [white(n['midi']) for n in e['new']] + [white(h['midi'])]
            if same or max(w) - min(w) > wide or len(e['new']) + len(keep) >= 5: h['off'] = e['t']; h['cut'] = h['end'] - e['t']
            else: keep.append(h)
        held = keep + e['new']; e['down'] = sorted(held, key=lambda n: n['midi'])
    return ev


def finger(ev, side, natural):
    """Viterbi over the ways to finger each state; natural: white keys between two neighbouring fingers of this hand at rest"""
    sg = 1 if side == 'R' else -1; off = np.array([0, 1.25, 2.25, 3.2, 4.1]) * natural; C = []
    for e in ev:
        N = sorted(e['down'], key=lambda n: sg * n['midi']); u = np.array([sg * white(n['midi']) for n in N]); c = []
        for F in itertools.combinations(range(1, 6), len(N)):
            k = 0.
            for (i, a), (j, b) in itertools.combinations(enumerate(F), 2):
                d = u[j] - u[i]; w = off[b - 1] - off[a - 1]; free = 1.6 if a == 1 else .45; lo = .8 * (b - a) if a > 1 else .5; k += (max(0, abs(d - w) - free) / (1.8 if a == 1 else .8)) ** 2 + (6. if d < lo else 0) * (len(N) < 4)
            for n, f in zip(N, F): b = n['midi'] % 12 in BLACK; k += (.9 if f == 1 else .5 if f == 5 else 0) * b * (.25 if len(N) > 1 else 1) + .12 * (f == 4) + (.35 if (n.get('fing') or {}).get('finger') not in (f, None) else 0)
            c.append((dict(zip((id(n) for n in N), F)), float(np.mean(u - off[np.array(F) - 1])), k))
        C.append(c)
    best = [np.array([c[2] for c in C[0]])]; back = []
    for i in range(1, len(ev)):
        gap = max(.1, ev[i]['t'] - ev[i - 1]['t']); v, bk = [], []
        for g, p, k in C[i]:
            q = []
            for (g0, p0, _), b0 in zip(C[i - 1], best[-1]):
                m = min(5., abs(p - p0)) * (.35 + .12 / gap) + sum(12. for a, f in g.items() if a in g0 and g0[a] != f); K = {n['midi']: g0.get(id(n)) for n in ev[i - 1]['down']}
                for n in ev[i]['new']:                                    # one finger on two different keys in a row can only jump
                    f = g[id(n)]; m += sum(JUMP * min(1, .25 / gap) for a, h in K.items() if h == f and a != n['midi'] and len(ev[i]['new']) < 2)
                q.append(b0 + m)
            j = int(np.argmin(q)); v.append(q[j] + k); bk.append(j)
        best.append(np.array(v)); back.append(bk)
    j = int(np.argmin(best[-1]))
    for i in range(len(ev) - 1, -1, -1):
        g = C[i][j][0]; ev[i]['fing'] = {g[id(n)]: n for n in ev[i]['down']}
        for n in ev[i]['new']: n['f'] = g[id(n)]
        if i: j = back[i - 1][j]
    return ev


def groups(ev, side, natural, st, other=(), alone=False):
    """runs: notes that follow each other quickly, one key at a time and never the same key twice in a row -> [(first, last)]: played by the fingers, one gesture of the arm for several notes.
    places: stretches of a run that lie under one hand -> [(first, last, {finger: key})]; every key there gets a finger of its own, so nothing has to move but the fingers"""
    sg = 1 if side == 'R' else -1; off = np.array([0, 1.25, 2.25, 3.2, 4.1]) * natural; one = lambda i: len(ev[i]['new']) == 1; key = lambda i: ev[i]['new'][0]['midi']; runs, places, a = [], [], 0
    for i in range(1, len(ev) + 1):
        if i < len(ev) and one(i) and one(i - 1) and key(i) != key(i - 1) and ev[i]['t'] - ev[i - 1]['t'] < st.run and len(ev[a]['down']) == 1 and (len(ev[i]['down']) == 1 if alone else all(n['t'] > ev[a]['t'] - .01 for n in ev[i]['down'])): continue            # a hand that holds something from before is no run
        if i - a >= 3: runs.append((a, i - 1))
        a = i
    def assign(a, b):
        """the easiest fingers for all keys between a and b at once, None when they don't lie under one hand"""
        K = sorted({n['midi'] for e in ev[a:b + 1] for n in e['down']}, key=lambda k: sg * k); best = (1.5 * len(K), None); u = [sg * white(k) for k in K]
        close = [sg * white(q['midi']) for q in other if q['t'] < ev[b]['t'] + .2 and q['end'] > ev[a]['t'] + .15 and sg * white(q['midi']) < u[0]] if side == 'R' else []; gap = u[0] - max(close) if close else 99.            # white keys to the other hand: the right hand makes room and plays from the thumb when a free one would meet the left one's
        if len(K) > 5 or u[-1] - u[0] > off[4] + .5: return None
        for F in itertools.combinations(range(1, 6), len(K)):
            k = sum((max(0, abs((u[j] - u[i]) - (off[F[j] - 1] - off[F[i] - 1])) - (1.6 if F[i] == 1 else .45)) / (1.8 if F[i] == 1 else .8)) ** 2 for i, j in itertools.combinations(range(len(K)), 2)) + sum((4. if f == 1 else .6 if f == 5 else 0) * (m % 12 in BLACK) + 1.3 * (f == 1) + 1.6 * (f == 5) for m, f in zip(K, F)) + 1.2 * max(0, st.apart + off[F[0] - 1] + off[1] - gap)
            if k < best[0]: best = (k, dict(zip(F, K)))
        return best[1]
    for a, b in runs:
        while a < b:
            e, g = a + 1, None
            while e <= b and (h := assign(a, e)): g = h; e += 1
            if g and e - a >= 3:
                places.append((a, e - 1, g)); at = {k: f for f, k in g.items()}
                for i in range(a, e): ev[i]['fing'] = {at[n['midi']]: n for n in ev[i]['down']}; [n.__setitem__('f', at[n['midi']]) for n in ev[i]['down']]
                a = e
            else: a += 1
    return runs, places


NAT = np.radians(np.array([[0, 2, 8, 10], [0, 16, 30, 18], [0, 20, 32, 20], [0, 20, 32, 20], [0, 16, 28, 16]], float))       # a gently rounded, open hand


class Hand:
    def __init__(s, rig, side, board, notes, T, st, shoulder, pole, pedal, key, organ=False, bars=None, other=()):
        s.rig, s.side, s.b, s.T, s.st = rig, side, board, T, st; sg = 1 if side == 'R' else -1; n = len(T); F = rig.meta['arm'][1]; s.r = r = [rig.rad[side, f] for f in range(1, 6)]; L = rig.meta['fingers'][side]; Z = np.array([0, 0, 1.])
        q0 = np.array([ik.finger_fk(rig, side, f, NAT[None, f - 1])[0][0, 3] for f in (2, 5)]); fan = np.linalg.norm(q0[0] - q0[1]); natural = max(1., fan / 3 / board.pitch); s.wide = max(7., 1.02 * (np.linalg.norm(ik.finger_fk(rig, side, 1, np.radians([[0, 0, 10, 10.]]))[0][0, 3] - q0[1]) * 1.25) / board.pitch)
        s.notes = notes; ev = s.ev = finger(states(notes, st, s.wide, pedal), side, natural); t = np.array([e['t'] for e in ev]); m = len(ev); s.loud = np.array([np.clip((max(q['vel'] for q in e['new']) - st.vel_quiet) / (st.vel_full - st.vel_quiet), 0, 1) for e in ev])
        s.runs, s.places = groups(ev, side, natural, st, other, organ); spot = {i: g for a, b, g in s.places for i in range(a, b + 1)}; run = np.full(m, -1); [run.__setitem__(slice(a, b + 1), k) for k, (a, b) in enumerate(s.runs)]
        # one posture for every different set of fingers on keys, the idle ones over the keys they play before or after
        spec, post = {}, []
        for i, e in enumerate(ev):
            if i in spot: post.append(spec.setdefault((tuple(sorted(spot[i].items())), ()), len(spec))); continue            # one place of the hand for all of them
            g = {f: q['midi'] for f, q in e['fing'].items()}; idle = {}; U = {f: sg * white(k) for f, k in g.items()}
            for j in sorted(range(max(0, i - 6), min(m, i + 7)), key=lambda j: (abs(ev[j]['t'] - e['t']), j)):
                if abs(ev[j]['t'] - e['t']) > .75: break
                for f, q in ev[j]['fing'].items():
                    u = sg * white(q['midi'])
                    if f not in g and f not in idle and all((u - v) * (f - h) >= .5 * abs(f - h) and abs(u - v) < 1.9 * natural * abs(f - h) + (1.2 if 1 in (f, h) else 0) for h, v in [*U.items(), *((h, sg * white(k)) for h, k in idle.items())]): idle[f] = q['midi']
            post.append(spec.setdefault((tuple(sorted(g.items())), tuple(sorted(idle.items()))), len(spec)))
        s.specs = list(spec); post = np.array(post); k = len(spec); goal, w, out = np.zeros((k, 5, 3)), np.zeros((k, 5)), np.broadcast_to(Z, (k, 5, 3)).copy(); R0, t0 = np.zeros((k, 3, 3)), np.zeros((k, 3)); off = sg * np.array([0, 1.25, 2.25, 3.2, 4.1]) * natural * board.pitch * -1      # the low end lies at +x
        lead = float(np.linalg.norm(rig.palm[side][:3, 3])) + sum(L[2])
        for i, (g, idle) in enumerate(s.specs):
            g, idle = dict(g), dict(idle); x0 = np.mean([board.x[q] - off[f - 1] for f, q in g.items()])
            for f in range(1, 6):
                if f in g: goal[i, f - 1] = board.surface(g[f], board.inset(g[f], f, r[f - 1]), 1.) + Z * (r[f - 1] - .0008); w[i, f - 1] = 1.
                elif f in idle: goal[i, f - 1] = board.surface(idle[f], board.inset(idle[f], f, r[f - 1]), 0.) + Z * (r[f - 1] + st.hover * board.sc); w[i, f - 1] = .14
                else: goal[i, f - 1] = [x0 + off[f - 1], board.front - board.inset(60, f, r[f - 1]), board.z + r[f - 1] + st.hover * board.sc]; w[i, f - 1] = .05
            c = goal[i][w[i] > .9].mean(0); xm = x0 + off[1:4].mean(); d = np.array([xm, c[1], 0]) - [shoulder[0], shoulder[1], 0]; d = nrm(d * [.55, 1, 1]); R0[i] = basis(d + [0, 0, -.16], -Z); t0[i] = [xm, board.front - .02 * board.sc, board.z] - d * sum(L[2]) * .80 + Z * (.40 * sum(L[2]))
        kr = hands.points(rig, side, np.zeros((1, 5, 4)))[1]; want = st.reach_out * sum(L[2])
        def ahead(p, i): d = np.full(p.shape[:2], 9.); d[:, 30:34] = kr[30:34] + st.reach_firm * (p[:, 30:34, 1] - p[:, [11, 17, 23, 29], 1] - want); return d      # the fingers reach forward: the knuckles stay on the player's side of the tips as far as the thumb allows
        s.goal = goal; f_ = s.fit = hands.fit(rig, side, goal, w, R0, t0, nat=NAT, field=board.field(), out=out, outw=.35, shoulder=shoulder, pole=pole, bend=.45, pull=(.22, .10), prior=.14, starts=6, body=ahead)
        alike = np.zeros((k, k))                                          # postures that follow each other quickly should look alike: fit again, each drawn toward its neighbours in time
        for i in range(m - 1): g_ = t[i + 1] - t[i]; q = np.exp(-(g_ / .35) ** 2); alike[post[i], post[i + 1]] += q; alike[post[i + 1], post[i]] += q
        np.fill_diagonal(alike, 0); own_ = alike.sum(1); share = alike / np.maximum(own_, 1e-9)[:, None]; u = np.minimum(1, own_) * st.alike; on_ = w > .9; mid_ = (goal * on_[..., None]).sum(1) / on_.sum(1)[:, None]; pm = rig.palm[side]
        for turn in range(2):
            q_ = ik.quat(f_.M[:, :3, :3]); q_ = q_ * np.where(q_ @ q_[0] < 0, -1., 1.)[:, None]; q2 = q_ * (1 - .5 * u)[:, None] + share @ q_ * (.5 * u)[:, None]; d_ = f_.M[:, :3, 3] - mid_; d2 = d_ * (1 - .5 * u)[:, None] + share @ d_ * (.5 * u)[:, None]; G_ = mat(ik.unquat(nrm(q2)), mid_ + d2) @ pm
            nat2 = NAT * (1 - u)[:, None, None] + (f_.Q * (1 - .5 * u)[:, None, None] + (share @ f_.Q.reshape(k, -1)).reshape(k, 5, 4) * (.5 * u)[:, None, None]) * u[:, None, None]
            f2 = hands.fit(rig, side, goal, w, G_[:, :3, :3], G_[:, :3, 3], nat=nat2, field=board.field(), out=out, outw=.35, shoulder=shoulder, pole=pole, bend=.45, pull=(.3, .3), prior=.24, starts=4, body=ahead); ok = (own_ > .05) & ((f2.err * on_).max(1) < np.maximum(.0012, (f_.err * on_).max(1) + .0004)) & (f2.depth < np.maximum(.0012, f_.depth + .0003))
            for a_ in ('M', 'Q', 'err', 'depth'): v = getattr(f_, a_); v[ok] = getattr(f2, a_)[ok]
        hit = w > .9; s.report = dict(states=k, natural=round(natural, 2), wide=round(s.wide, 1), fit_mm=(round(1e3 * float(np.median(f_.err[hit])), 2), round(1e3 * float(f_.err[hit].max()), 2)), depth_mm=round(1e3 * float(f_.depth.max()), 1))
        [q.__setitem__('on', i) for i, e in enumerate(ev) for q in e['new']]
        # when the hand leaves a state and when it stands on the next one
        tips = np.stack([apply(f_.M, ik.finger_fk(rig, side, f, f_.Q[:, f - 1])[0][:, 3]) for f in range(1, 6)], 1); C = (tips * (w > .9)[..., None]).sum(1) / (w > .9).sum(1)[:, None]; pos = f_.M[post, :3, 3]; dist = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1)]; gap = np.r_[9., np.diff(t)]; dur = np.minimum(np.maximum(st.shift_base + st.shift_per_m * dist, .05), st.shift_max * gap); off_ = np.zeros(m); arr = t - st.arrive
        for i in range(m):
            nx = i + 1 if i + 1 < m else None; on = [q for q in ev[i]['fing'].values()]; e1 = max(q['off'] for q in on)
            if nx is None: off_[i] = e1; continue
            stay = [q for q in on if any(q is z for z in ev[nx]['fing'].values())]; far = dist[nx] > .2 * board.pitch or any(q['midi'] == z['midi'] for q in on for z in ev[nx]['new'])
            lim = t[nx] - st.arrive - dur[nx] * (.92 if dist[nx] > .35 * board.pitch else .55)
            for q in on:
                if any(q is z for z in stay): continue
                same = q['f'] in ev[nx]['fing'] or any(q['midi'] == z['midi'] for z in ev[nx]['new']); l = lim if far or same else t[nx] - .005
                if q['off'] > l: q['off'] = max(q['t'] + .42 * (t[nx] - q['t']), l)
            off_[i] = t[nx] if stay else max(q['off'] for q in on)
            if t[nx] - off_[i] > dur[nx] * 1.35 + .22: arr[nx] = off_[i] + .10 + dur[nx] * 1.25 if t[nx] - off_[i] < st.rest else max(off_[i] + dur[nx] + .5 * (t[nx] - off_[i]), t[nx] - st.ready - .6 * st.come)      # time to spare: the hand is ready early; before a rest in the lap it leaves as it is and takes the next posture on its way back
        # the other hand takes over these keys at once: let go a little early and make room, outward and low
        room = {}
        for i in range(m):
            z_ = [q for q in other if 0 < q['t'] - t[i] and -.02 < q['t'] - off_[i] < .30 and min(abs(white(q['midi']) - white(k['midi'])) for k in ev[i]['fing'].values()) < 5]
            if z_ and (i + 1 == m or t[i + 1] - z_[0]['t'] > .8):
                l = max(t[i] + .25 * (z_[0]['t'] - t[i]), min(off_[i], z_[0]['t'] - st.make_room)); room[i] = l; off_[i] = l
                for q in ev[i]['fing'].values(): q['off'] = min(q['off'], l)
        s.off = off_; s.room = {round(float(l), 3) for l in room.values()}; j = np.clip(np.searchsorted(arr - dur, T, 'right') - 1, 0, m - 1); u = ease((T - (arr[j] - dur[j])) / dur[j]); a, b = post[np.maximum(j - 1, 0)], post[j]; W = mixm(f_.M[a], f_.M[b], u); Q = f_.Q[a] * (1 - u)[:, None, None] + f_.Q[b] * u[:, None, None]; c = C[a] * (1 - u)[:, None] + C[b] * u[:, None]; W = mat(ik.unquat(smooth(ik.quat(W[:, :3, :3]) * np.where((ik.quat(W[:, :3, :3]) * ik.quat(W[:1, :3, :3])).sum(-1, keepdims=True) < 0, -1., 1.), .013)), smooth(W[:, :3, 3], .013))
        # the arm: weight after the attack, the wrist floating over held keys (both turn the hand about the tips that press), rebound, and the lift that prepares the next one
        W0 = W; gentle = st.organ_arm if organ else 1.; first = st.wrist_first * (.3 + .7 * gentle); kh, kl = [(-9., 0.)], [(-9., 0.)]; s.lift = []; spans = s.spans = join([(e['t'], o) for e, o in zip(ev, off_)], st.rest); ends = [b for _, b in spans]
        bars = np.asarray(bars if bars is not None else np.arange(0, T[-1] + 2, 2.)); nb = np.clip(np.searchsorted(bars, t + .03) - 1, 0, len(bars) - 2); at_ = (t - bars[nb]) / (bars[nb + 1] - bars[nb]) % 1; at_ = np.minimum(at_, 1 - at_ + 1e-9 * (at_ < .97)); metre = np.select([(t - bars[nb]) < .03, np.abs(at_ - .5) < .03, np.abs(at_ - .25) < .03], st.metre[:3], st.metre[3]); quick = 1 - ease((np.minimum(np.r_[9., np.diff(t)], np.r_[np.diff(t), 9.]) - .40) / .35); vary = (1 + (metre - 1) * quick) * (1.06 * (st.phrase4[0] + st.phrase4[1] * (nb % 4 == 2) - st.phrase4[1] * (nb % 4 == 3))) * np.array([np.clip(1 + st.vary * rng(key, side, 'note', i).normal(), .6, 1.45) for i in range(m)]); vary = 1 + (vary - 1) * gentle       # weight goes to the strong beats, no two alike
        for i in range(m):
            v = s.loud[i]; chord = len(ev[i]['new']) > 1; sink = vary[i] * gentle * lerp(st.sink, v) * F * (1. if chord else .6); nx = t[i + 1] if i + 1 < m else 1e9; free = max(1e-3, nx - off_[i]); long = off_[i] - t[i]; rise = vary[i] * gentle * lerp(st.float_, v) * F * min(1., long / .5) if long > .42 else -.4 * sink
            if run[i] >= 0:
                a0, b0 = s.runs[run[i]]
                if i == a0: kh.append((t[i] - .02, 0.))
                kl += [(t[i] - .008, 0.), (off_[i], 0.)]
                if i < b0:                                                                                              # inside a run nothing hops; on the way to another place just enough to clear the keys
                    if dist[i + 1] > .2 * board.pitch: H = min(st.clear * F + st.arc * dist[i + 1], .5 * st.accel * (free / 2) ** 2); s.lift.append((off_[i], H)); kl += [(off_[i] + .5 * free, H)] if free > .02 else []
                    continue
                kh.append((off_[i] - .01, 0.))
            else: kh += [(t[i] - .02, 0.), (t[i] + st.settle, -sink)] + ([(t[i] + .26, -.35 * sink)] if long > .42 else []) + [(max(t[i] + st.settle + .01, off_[i] - .01), rise)]; kl += [(t[i] - .008, 0.), (off_[i], 0.)]
            if any(abs(off_[i] - b) < 1e-6 for b in ends):                                                              # leaving the keyboard
                H = (.5 + .5 * gentle) * lerp(st.release, v) * F * (1 if chord else .7) * (st.room_low if i in room else 1.); t1 = off_[i] + st.release_peak; s.lift.append((off_[i], H)); kh.append((off_[i] + .5, 0.)); kl += [(t1, H), (t1 + .26, .62 * H)] + ([(max(nx - .55, t1 + .5), .30 * H), (max(nx - st.drop, t1 + .55), .20 * F)] if nx < 1e8 else [(t1 + 1.2, .3 * H)]); continue
            H = (1. if organ else lerp((st.quick_lift, 1.), ease((nx - t[i] - .20) / .22))) * min(vary[i] * (.5 + .5 * gentle) * lerp(st.lift, v) * F * (1. if chord else .45), .5 * st.accel * (free / 2) ** 2); drop = min(st.drop, .55 * free); s.lift.append((off_[i], H))
            if free > .02: kl += [(off_[i] + st.release_peak, H), (nx - drop, .8 * H)] if free > .55 else [(max(off_[i] + .45 * free, nx - drop), H)]
        zh, zl = (smooth(path(T, sorted(k, key=lambda q: q[0])), .008) for k in (kh, kl)); hold = window(T, spans, .3, .3)
        # one gesture for a group of notes: the arm drops into its first, floats up through the others; larger and smaller with the place in the phrase
        kg, kx_, soft = [(-9., 0.)], [(-9., 0.)], .4 + .6 * gentle; fixed = {a for a, b in s.runs if all(i in spot for i in range(a, b + 1))}
        for k, (a, b) in enumerate(s.runs):
            G_ = [a]; first_bar = nb[a]
            for i in range(a + 1, b + 1):
                d_ = bars[nb[i] + 1] - bars[nb[i]]; part = d_ / np.ceil(d_ / st.group); cell = lambda q: int((t[q] + .03 - bars[nb[q]]) / part) + 100 * nb[q]
                if cell(i) != cell(i - 1) and i - G_[-1] >= 2: G_.append(i)
            kg.append((t[a] - .16, 0.))
            for j_, i in enumerate(G_):
                g_ = rng(key, side, 'gesture', round(float(t[i]), 2)); end = t[G_[j_ + 1]] if j_ + 1 < len(G_) else off_[b]; w_ = (st.phrase[j_ % 4] if len(G_) > 2 else 1.) * np.clip(1 + 1.4 * st.vary * g_.normal(), .55, 1.5); A = soft * lerp(st.gesture, s.loud[i]) * F * w_; low = t[i] + min(st.settle * (1.1 + .5 * g_.random()), .3 * (end - t[i])); top = t[i] + (end - t[i]) * (.48 + .32 * g_.random())
                kg += [(low, -A * (.55 if j_ % 2 == 0 else .10 + .30 * g_.random())), (top, A * (.35 + .3 * g_.random()))]; z_ = (G_[j_ + 1] if j_ + 1 < len(G_) else b + 1) - 1
                if g_.random() < st.third and z_ - i >= 3: k_ = t[i + 2]; kg[-2:] = [(low, -.22 * A), (k_ + .06, -.62 * A), (k_ + .06 + .6 * (end - k_ - .06), A * (.30 + .3 * g_.random()))]; continue            # or falls into the third note
                if g_.random() < st.second and z_ - i >= 2 and end - t[z_] > .26: kg[-1] = (t[z_] - .05, kg[-1][1]); kg += [(t[z_] + .07, -.05 * A), (t[z_] + .62 * (end - t[z_]), .28 * A)]            # now and then the last long note gets a little weight of its own
            kg.append((off_[b] + .05, 0.))
            c_ = c[np.clip(((t[a:b + 1] - T[0]) * RATE).astype(int) + 1, 0, n - 1), 0]; kx_ += [] if a not in fixed else [(t[a] - .10, 0.)] + [(q, float(np.clip(board.x[ev[i]['new'][0]['midi']] - x_, -2.5 * board.pitch, 2.5 * board.pitch))) for i, x_ in zip(range(a, b + 1), c_) for q in (t[i],)] + [(off_[b] + .12, 0.)]
        zg = smooth(path(T, sorted(kg, key=lambda q: q[0])), .035); xg = smooth(path(T, sorted(kx_, key=lambda q: q[0])), .075); s.zg = zg; s.xg = xg; out_ = path(T, [(-9., 0.)] + [q for i, l in sorted(room.items()) for q in ((l - .02, 0.), (l + st.room_time, -sg * st.room_x * F), (l + 1.2, -sg * st.room_x * F), ((t[i + 1] if i + 1 < m else 1e9) - .3, 0.)) if q[0] < 1e8]); calm = window(T, [(t[a] - .1, off_[b]) for a, b in s.runs], .3, .25); hold = hold * (1 - .65 * calm)
        zh = zh + zg + hold * st.drift * gentle ** 2 * F * noise(T, 2.3, key, side, 'float'); s.zw = zh + zl; lim_ = st.run_low * F; mid_h = np.where(zh < 0, -lim_ * np.tanh(-zh / lim_), st.run_high * F * np.tanh(zh / (st.run_high * F))); zh = zh * (1 - calm) + mid_h * calm; lh = np.linalg.norm(W[:, :3, 3] - c, axis=1); a_ = s.a_ = np.clip((zh + first * zl) / lh, -.30, .36); roll = np.radians(st.roll) * xg / board.pitch; R = rotvec(np.stack([a_, roll, 0 * a_], 1)); W = mat(R @ W[:, :3, :3], c + mv(R, W[:, :3, 3] - c) + Z * ((1 - first) * zl)[:, None] + np.stack([st.follow_x * xg + out_, -st.circle * smooth(np.roll(zg, 4), .05), 0 * xg], 1))      # the forearm turns a little toward the finger that plays, the wrist goes in as it rises: a small circle
        K, kr = hands.points(rig, side, Q); K = apply(W[:, None], K); back = np.where(K[..., 2] < board.over[1], board.over[0] + .95 * kr - K[..., 1], 0).max(1).clip(0, .02); push = smooth(np.maximum.reduce([np.roll(back, k) for k in range(-9, 10)]), .05)[:, None] * [0, 1., 0]; W = mat(W[:, :3, :3], W[:, :3, 3] + push); W0 = mat(W0[:, :3, :3], W0[:, :3, 3] + push); s.W = W      # the knuckles stay out of the fallboard
        # the fingers: idle tips stay where they are while the wrist moves; the others go down with the key, on it for as long as it is held, up again
        fix = np.zeros((n, 3)); W1st, Q1st = W, Q
        for turn in range(3):                                             # where a finger ends short of its key the wrist goes the last millimetres
            W = s.W = mat(W1st[:, :3, :3], W1st[:, :3, 3] + fix); Q = Q1st.copy(); short = {}
            Qo = Q.copy(); iW = inv(W); up = np.outer(np.maximum(0, (1 - first) * zl), Z); still = [apply(W0, ik.finger_fk(rig, side, f, Q[:, f - 1])[0][:, 3]) + up for f in range(1, 6)]; s.press = []; s.err = {}; tip0 = [apply(W, ik.finger_fk(rig, side, f, Q[:, f - 1])[0][:, 3]) for f in range(1, 6)]
            for f in range(1, 6):
                N = sorted((q for q in notes if q['f'] == f), key=lambda q: q['t']); kx, hz = [], [(-9., 1.)]; sp = []; S0 = np.zeros((n, 3))
                for i, q in enumerate(N):
                    ins_ = q['ins'] = board.inset(q['midi'], f, r[f - 1]); dn = lerp(st.down, np.clip((q['vel'] - 28) / 90, 0, 1)); a, b = q['t'], max(q['off'], q['t'] + .05); p1 = N[i - 1] if i else None; before = min(.12, .5 * (a - p1['off'])) if p1 else .12; dn = min(dn, .9 * before); q['dn'] = dn
                    kx += [(a - before, (board.x[q['midi']], ins_)), (b + .02, (board.x[q['midi']], ins_))]; hz += [(a - dn - min(.035, .4 * before), 1.), (a, 0.), (b, 0.), (b + min(st.up, .45 * ((N[i + 1]['t'] if i + 1 < len(N) else 1e9) - b)), 1.)]; sp.append((a - min(dn, before), b + .015))
                if not N: N = []; kx, hz = [(-9., (0., .03))], [(-9., 1.)]
                up_ = st.raise_ + (st.knuckle - st.raise_) * window(T, [(t[a] - .1, off_[b]) for a, b, _ in s.places], .05); k2 = path(T, [(a, np.array(v)) for a, v in kx]); h = path(T, hz); W1 = window(T, sp, *((.05, .06) if organ else (st.close, st.open_))) if sp else np.zeros(n); blk = np.zeros(n)
                for q in N: m_ = (T > q['t'] - .09) & (T < q['off'] + .09); blk[m_] = q['midi'] % 12 in BLACK
                depth = board.travel(k2[:, 1]); rise = (depth + up_ * board.sc) * h - depth; g = np.stack([k2[:, 0], board.front - k2[:, 1], board.z + blk * board.up + rise + r[f - 1] - .0008], -1)
                low = board.z + r[f - 1] + (.003 + 0 * T) * board.sc + board.up * (np.where(W1 > .5, g[:, 1], tip0[f - 1][:, 1]) < board.front - board.free + r[f - 1] * .8); low = np.where(W1 > .02, np.minimum(low, g[:, 2] - .0005), low); hang = still[f - 1].copy(); hang[:, 2] = np.maximum(hang[:, 2], low); g = g * W1[:, None] + hang * (1 - W1)[:, None]; w_ = np.maximum(W1, .45); c0 = np.zeros((n, 3)); c0[:, 2] = low; c0[:, 1] = board.front
                Q[:, f - 1], e = ik.solve_finger(rig, side, f, apply(iW, g), w_, Qo[:, f - 1], clear=(apply(iW, c0), mv(iW[:, :3, :3], Z), np.zeros(n)), wc=1.5, iters=14); free = 1 - ease(np.clip(1.25 * W1 - .25, 0, 1))[:, None]; Q[:, f - 1] = Q[:, f - 1] * (1 - free) + smooth(Q[:, f - 1], .030) * free; s.err[f] = np.where(W1 > .999, e, 0); s.press += [(q, f) for q in N]
                tip_ = apply(W, ik.finger_fk(rig, side, f, Q[:, f - 1])[0][:, 3])
                for q in N: i_ = int(np.ceil((q['t'] - T[0]) * RATE)); z_ = slice(i_ - 1, max(i_ + 1, min(i_ + 5, int((q['off'] - T[0]) * RATE)))); d_ = (g - tip_)[z_]; short.setdefault(q['on'], []).append(d_[np.argmax(np.linalg.norm(d_, axis=1))])
            v_ = {i: np.clip(1.1 * np.mean(d, 0), -.006, .006) * (np.linalg.norm(np.mean(d, 0)) > .0004) for i, d in short.items()}; kf = [(-9., np.zeros(3))]
            for i in range(m): kf += [(t[i] - .025, v_.get(i, np.zeros(3))), (max(t[i] + .03, min(off_[i], t[i] + .5)), v_.get(i, np.zeros(3)))] + ([(off_[i] + .3, np.zeros(3))] if i + 1 == m or t[i + 1] - off_[i] > .7 else [])
            if turn < 2: fix = fix + smooth(path(T, sorted(kf, key=lambda q: q[0])), .012)
        s.fix = fix
        s.Q = Q; s.t = t; s.centre = c
    def depths(s, ball, into):
        """how far each key is down: as far as the fingertip lying on it has pushed it. ball(f) -> (n, 3) in the instrument's space as finally posed"""
        T, b = s.T, s.b; B = {}
        for q, f in s.press:
            if f not in B: B[f] = ball(f)
            i = np.nonzero((T > q['t'] - .12) & (T < q['off'] + .16))[0]; p = B[f][i]; top = b.z + (b.up if q['midi'] % 12 in BLACK else 0) + s.r[f - 1] - .0008; v = np.clip((top - p[:, 2]) / b.travel(q['ins']), 0, 1) * (np.abs(p[:, 0] - b.x[q['midi']]) < b.pitch * .9); d = into.setdefault((q['midi'], b.manual), np.zeros(len(T))); d[i] = np.maximum(d[i], v)
        return into


class Feet:
    """both feet on an organ's pedals: the ball of the foot on the key, the ankle moving, one lift from key to key"""
    def __init__(s, I, notes, T, st, hipx, geo, shift):
        s.T = T; s.I = I; c = I.scale; s.at = {}; n = len(T); s.v = {}; s.press = []; M, v_ = {}, {}
        x = lambda m: float(I.at('pedal', m)[0][3]); s.y = geo['y']; s.sharp = lambda m: m % 12 in BLACK; piv = float(np.array(I.at('pedal', 40))[1, 3]) - .40 * c; ang = np.radians(1.8); zt = float(np.array(I.at('pedal', 40))[2, 3]); s.piv, s.ang, s.zt = piv, ang, zt; ev = {'L': [], 'R': []}
        for q in sorted(notes, key=lambda q: q['t']): f = q['fing']['finger']; f = f if f in ('L', 'R') else ('L' if x(q['midi']) > 0 else 'R'); o = 'R' if f == 'L' else 'L'; far = lambda k: abs(x(q['midi']) - (hipx if k == 'L' else -hipx)); f = o if far(f) > .62 * geo['leg'] and far(o) < far(f) and not any(z is not q and abs(z['t'] - q['t']) < .1 for z in notes) else f; q['foot'] = f; q['off'] = q['end']; ev[f].append(q)
        for f, sg in (('L', 1), ('R', -1)):
            E = ev[f]; oth = ev['R' if f == 'L' else 'L']; ky, hz = [], []; home = x(38 if f == 'L' else 43); apart = geo['wide'] * 1.12
            way = lambda d: min(st.foot_move, .11 + .9 * abs(d))
            def clear(x0, a, b):
                """where an idle foot may stand while the other plays between a and b"""
                X_ = [x(q['midi']) for q in oth if q['t'] - .3 < b and q['end'] + .1 > a]; return max([x0] + [v + apart for v in X_]) if sg > 0 else min([x0] + [v - apart for v in X_])
            first = E[0]['t'] if E else 1e9; ky.append((-9., clear(home, first - 3, first))); hz.append((-9., 0.)); last = -9.
            for i, q in enumerate(E):
                nx = E[i + 1]['t'] if i + 1 < len(E) else 1e9; X0 = x(q['midi']); go = min(way(X0 - ky[-1][1]), .55 * (q['t'] - last)); far = abs(ky[-1][1] - X0) > .2 * .06 * c; a = q['t'] - .05
                if far: ky += [(a - go, ky[-1][1]), (a, X0)]; hz += [(a - go, 0.), (a - .5 * go, 1.), (a + .01, 0.)]
                else: ky.append((a, X0))
                same = i + 1 < len(E) and E[i + 1]['midi'] == q['midi']; q['off'] = min(q['end'], nx - (.10 if same else .06 + min(way(x(E[i + 1]['midi']) - X0), .30 * (nx - q['t'])) if nx < 1e8 else 0)); ky.append((q['off'] + .03, X0)); last = q['off'] + .03
                stop = nx - .05 - st.foot_move
                t0 = q['off'] + .05
                while stop - t0 > .5:                                       # idle: stay clear of the other foot, a second at a time
                    t1 = min(stop, t0 + 1.); w = clear(ky[-1][1], t0, t1 + .1)
                    if nx > 1e8 or nx - t0 > 6: w = clear(home, t0, t1 + 2.) if t0 > q['off'] + 1 else w
                    if abs(w - ky[-1][1]) > .004: ky += [(t0, ky[-1][1]), (t0 + .34, w)]; hz += [(t0, 0.), (t0 + .17, .8), (t0 + .34, 0.)]; last = t0 + .34
                    t0 = t1
                    if t0 > T[-1]: break
            X1 = path(T, ky); h = path(T, sorted(hz, key=lambda q: q[0])); depth = np.zeros(n)
            for q in E: v = ease((T - q['t'] + st.foot_down) / st.foot_down) * (1 - ease((T - q['off']) / .07)); s.v[q['midi']] = np.maximum(s.v.get(q['midi'], 0), v); depth = np.maximum(depth, v); s.press.append((q, f))
            L = s.y - piv; yaw = np.clip((X1 - sg * hipx - shift) * 3., -.5, .75) if sg > 0 else np.clip((X1 - sg * hipx - shift) * 3., -.75, .5); B = np.stack([X1, np.full(n, s.y), zt - L * np.sin(ang * depth) + st.foot_lift * geo['H'] * h], -1); pitch = np.radians(st.foot_pitch) * (.35 + .65 * depth) + np.radians(9.) * h; s.at[f] = (B, yaw, pitch)


def sole(p, x):
    """the foot as drawn: the ball, heel and width of its sole, in armature space at rest"""
    g = p.cloud['legs']; sg = 1 if x == 'L' else -1; b = p.rig.head(f'foot.{x}'); q = g[(g[:, 0] * sg > 0) & (g[:, 2] < b[2])]; q = q[np.abs(q[:, 0] - b[0]) < .09 * p.rig.H]; low = q[q[:, 2] < np.percentile(q[:, 2], 1) + .012 * p.rig.H]; y0, y1 = np.percentile(low[:, 1], [1, 99]); z = float(np.percentile(low[:, 2], 2)); cx = float(np.median(low[:, 0])); return dict(ball=np.array([cx, y0 + .26 * (y1 - y0), z]), heel=np.array([cx, y1 - .12 * (y1 - y0), z]), length=float(y1 - y0), wide=float(np.ptp(np.percentile(low[:, 0], [4, 96]))), H=p.rig.H)
def stand(rig, x, at, yaw, pitch, about):
    """the foot bone's matrices when the point `about` of the sole lies at `at` (n, 3), turned out by yaw and toe down by pitch"""
    M0 = rig.M[rig.i[f'foot.{x}']]; n = len(at); o = np.zeros(n); R = rotvec(np.stack([o, o, yaw], 1)) @ rotvec(np.stack([pitch, o, o], 1)); return mat(R @ M0[:3, :3], at + mv(R, np.broadcast_to(M0[:3, 3] - about, (n, 3))))


class Keys(Act):
    def __init__(s, p, q):
        super().__init__(p, q); st = s.st = style.of('keys'); rig, m = s.rig, s.rig.meta; s.organ = q.kind == 'organ'; s.N = [n for n in q.notes if not n.get('skip')]; H = rig.H; s.foot = {x: sole(p, x) for x in 'LR'}; leg = sum(m['leg']); ankle = m['ankle_z'] - s.foot['R']['ball'][2]; rise = m['ankle_z'] + m['leg'][1] - m['seat']                  # hip joint above the seat
        # how large an instrument: octaves in the hand, arms that reach the ends, legs that reach the pedals
        span = max(np.linalg.norm(ik.finger_fk(rig, x, 1, np.radians([[z * 30, -5, 5, 10.]]))[0][0, 3] - ik.finger_fk(rig, x, 5, np.radians([[-z * 18, 20, 20, 10.]]))[0][0, 3]) for x in 'LR' for z in (1, -1)); s.scale = c = float(np.clip(min(span / (7 * .0235) * st.octave, rig.arm / (.53 if s.organ else .56), leg / .42 if s.organ else 9), .55, 1.)); I = s.inst = p.show.instrument(s.key, q.kind, 0, c)
        b1 = Board(I, 1); torso = p.cloud['torso']; mid = torso[np.abs(torso[:, 0]) < .10 * H]; belly = -float(np.percentile(mid[:, 1], 1.)); shz = rig.head('upperarm01.L')[2] - m['hip_z']; ua, fa = m['arm']
        s.back = belly + st.room * H + .028 * c
        if s.organ: hip = float(np.array(I.at('pedal', 40))[2, 3]) + ankle + st.knee * leg; s.seat = hip - rise
        else: s.seat = b1.z + st.wrist * sum(m['fingers']['R'][2]) + ua * np.cos(np.radians(38)) - shz - rise; hip = s.seat + rise
        s.hip = hip; s.G = mat(np.eye(3), np.array([0, -s.back, 0])); bench = np.array(I.at('bench'))[:3, 3]; k = (s.seat / c) / (bench[2] / c); yb = (s.back + st.sit_back * H - bench[1]) / c; p.show.adjust(s.key, 'bench', [1, 0, 0, 0, 0, 1, 0, yb, 0, 0, k, 0, 0, 0, 0, 1])
        s.report = dict(scale=round(c, 3), seat=round(s.seat, 3), back=round(s.back, 3), bench=round(k, 2)); s.shoulder = {x: rig.head(f'upperarm01.{x}') + [0, s.back, hip - m['hip_z']] for x in 'LR'}; s.b = {'L': b1, 'R': Board(I, 2) if s.organ else b1}
        if not s.organ:                                                   # a box so high that the thighs slope a little, with an extension to the pedal
            fo = s.foot['R']; a = np.radians(st.thigh_down); knee = hip - m['leg'][0] * np.sin(a); h = knee - m['leg'][1] * np.cos(np.radians(8)) - ankle; y = s.back + rig.head('upperleg01.R')[1] - m['leg'][0] * np.cos(a) + m['leg'][1] * np.sin(np.radians(-8)); s.box = h > .035; d = fo['length'] * .86; pl = np.array(I.at('pedal'))[:3, 3]; s.fx = abs(rig.head('foot.R')[0]) * 1.05
            if s.box: heel = y + (fo['heel'][1] - rig.head('foot.R')[1]); s.hinge = np.array([-s.fx, heel, h]); plate = fo['length'] * .92; s.boxat = dict(w=2 * s.fx + 1.6 * fo['wide'], d=d, h=h, y=heel - d / 2 + .022, heel=heel, plate=plate, pedal=pl)
    def body(s):
        """seat, slope of the trunk with the loudness, weight toward the side where the hands are"""
        B, q, T, st, rig = s.p.body, s.q, s.T, s.st, s.rig; on = window(T, [(q.a, q.b)], .8); B.seat = B.seat * (1 - on) + s.seat * on; s.p.groove = .8
        N = [n for n in s.N if n['hand'] != 'P']; v = np.zeros(len(T)); wt = np.full(len(T), 1e-6); cx = np.zeros(len(T))
        for n in N: m = (T >= n['t'] - .15) & (T < n['end'] + .1); v[m] += n['vel']; cx[m] += s.b[n['hand']].x[n['midi']]; wt[m] += 1
        v = smooth(v, .55) / np.maximum(smooth(wt, .55), 1e-3); play = window(T, join([(n['t'] - .3, n['end'] + .2) for n in N], 2.), .7, .9); s.play = play; full = np.clip((v - st.vel_quiet) / (st.vel_full - st.vel_quiet), 0, 1); s.full = full; want = np.radians(lerp((st.lean_quiet, st.lean_full), full) + st.lean_vary * noise(T, 3.3, s.key, 'lean')) * play
        P = ik.Pose(rig, 2)                                               # how much the line from hip to shoulder turns when the spine turns by one unit
        for b in ('spine04', 'spine03', 'spine02', 'spine01'): P.turn(b, rotvec(np.array([[0, 0, 0], [.2, 0, 0]]) / 4))
        lean = lambda P: (lambda a: np.arctan2(-a[:, 1], a[:, 2]))(.5 * (P.fk('upperarm01.L') + P.fk('upperarm01.R'))[:, :3, 3] - .5 * (P.fk('upperleg01.L') + P.fk('upperleg01.R'))[:, :3, 3]); l0, l1 = lean(P); s.lean = lean; B.spine[:, 0] += (want - l0 * on) / ((l1 - l0) / .2)
        if s.organ: I = s.inst; f = s.feet = Feet(I, [n for n in s.N if n['hand'] == 'P'], T, st, abs(rig.head('upperleg01.L')[0]), dict(y=float(np.clip(s.back + rig.head('upperleg01.L')[1] - rig.meta['leg'][0] * .80 + s.foot['L']['ball'][1] - rig.head('foot.L')[1], -.24 * I.scale, .18 * I.scale)), wide=s.foot['L']['wide'], H=rig.H, leg=sum(rig.meta['leg'])), 0.); on2 = smooth(window(T, join([(q['t'], q['end']) for q, _ in f.press], 1.2), .4, 1.8), .15); B.shift[:, 0] += st.foot_follow * .5 * (f.at['L'][0][:, 0] + f.at['R'][0][:, 0]) * on2
        cx = smooth(cx, .45) / np.maximum(smooth(wt, .45), 1e-3) * play; s.cx = cx; B.shift[:, 0] += st.follow * .4 * cx; B.spine[:, 1] += st.follow * .6 * cx / (.30 * rig.H)
    def hands(s):
        p, I, rig, t, st = s.p, s.inst, s.rig, s.t, s.st; s.X = np.broadcast_to(s.G, (len(t), 4, 4)); s.carry(s.key, s.X); G = s.G; s.h = {}; ped = p.show.P.get('piano_pedal', []); C = s.sub().fk('spine01'); tip = {}
        for x, sg in (('L', 1), ('R', -1)):
            N = [n for n in s.N if n['hand'] == x]
            if not N: continue
            pole = np.array([sg * st.elbow_out, .55, -.80]); sh = s.shoulder[x] + [0, -.03 * rig.H, 0]; h = s.h[x] = Hand(rig, x, s.b[x], N, t, st, sh, pole, ped, s.key, s.organ, p.show.pulse.bars, () if s.organ else [n for n in s.N if n['hand'] not in (x, 'P')]); s.report[x] = h.report; idle = p.H[x][0][s.i].copy(), p.H[x][1][s.i].copy(); late = st.release_apart if x == 'L' else 0.; act = window(t, [(a - st.ready, b + (.08 if round(float(b), 3) in h.room else st.leave + late * (b == h.spans[-1][1]))) for a, b in h.spans], st.come, st.go); s.act = getattr(s, 'act', {}); s.act[x] = act
            W = mixm(idle[0], s.X @ h.W, act); low = 1 - .35 * window(t, [(b, b + .9) for _, b in h.spans if round(float(b), 3) in h.room], .1, .3); W[:, :3, 3] += np.outer(np.sin(np.pi * act) ** 2, [0, .10 * rig.arm, 0]) + np.outer(np.sin(np.pi * act) ** 2 * low, [0, 0, .22 * rig.arm]) + (0 if s.organ else np.outer((1 - act) * window(t, [(t[0] + 1, t[-1] - 1)], 1.), [sg * st.lap[0], 0, st.lap[1]])); Q = idle[1] * (1 - act)[:, None, None] + h.Q * act[:, None, None]; el = pole + np.stack([sg * .22 * noise(t, 2.3, s.key, x, 'elbow'), 0 * t, .12 * noise(t, 3.1, s.key, x, 'elbow2')], -1); edge = .13 * rig.H
            s.set(x, W, Q, s.swivel(x, W, el, .10, avoid=lambda E, sg=sg: 30 * np.maximum(0, edge - sg * E[:, 0]) / rig.H * 10))
        # feet
        plan = [None, None]; on = window(s.T, [(s.q.a, s.q.b)], .8); n = len(s.T); fullT = s.T
        if s.organ:
            f = s.feet
            for k, x in enumerate('LR'): B, yaw, pit = f.at[x]; plan[k] = (on, stand(rig, x, B + s.G[:3, 3], yaw, pit, s.foot[x]['ball']))
            for m, v in f.v.items(): p.parts[s.key, 'swing', f'p{m}'] = (-1.8 * v).astype('f4')
            g = {}
            for n_ in s.N: d = fullT - n_['t']; e = ease((d + .03) / .05) * (1 - ease((fullT - n_['end']) / .16)); k = I.meta['pipe_for'](n_['midi']); g[k] = np.maximum(g.get(k, 0), e * (.35 + .5 * n_['vel'] / 127))
            for k, e in g.items(): p.parts[s.key, 'flash', k] = e.astype('f4')
        elif s.box:
            b = s.boxat; at0 = np.array([0, b['y'], 0]); pl = b['pedal']; c = I.scale; box = p.show.prop(s.key + '.step', 'footbox', b['w'], b['d'], b['h'], -s.fx, b['heel'] - b['y'], b['plate'], pl[1] - b['y'], b['h'] - pl[2] - .002); s.carry(s.key + '.step', np.broadcast_to(s.G @ mat(np.eye(3), at0), (len(t), 4, 4)))
            spans = [(e[0]['t'] - .5, e[-1]['end'] + .4) for e in [[n for n in s.N if a - .01 <= n['t'] <= z] for a, z in s.q.spans] if e]; k = [(-9., 0.)]
            for a, v in ped:
                if any(u <= a <= w for u, w in spans) or (v == 0 and k[-1][1]): k += [(a - (st.pedal_down if v > k[-1][1] else st.pedal_up) * .5, k[-1][1]), (a + (st.pedal_down if v > k[-1][1] else st.pedal_up) * .5, float(v))]
            v = s.ped = path(fullT, k); tip_ = st.plate_deg * (1 - v); p.parts[s.key, 'swing', 'pedal'] = (-6. * v).astype('f4'); p.parts[s.key + '.step', 'swing', 'plate'] = (-tip_).astype('f4'); p.parts[s.key + '.step', 'slide', 'rod'] = (-.105 * c * np.sin(np.radians(6. * v))).astype('f4')
            o = np.zeros(n); heel = np.array([-s.fx, b['heel'], b['h'] + .009]) + s.G[:3, 3]; plan[1] = (on, stand(rig, 'R', np.broadcast_to(heel, (n, 3)), o - .02, -np.radians(tip_), s.foot['R']['heel'])); plan[0] = (on, stand(rig, 'L', np.broadcast_to(np.array([s.fx, b['heel'] + .004, b['h']]) + s.G[:3, 3], (n, 3)), o + .10, o, s.foot['L']['heel']))
        p.foot_plan = plan
        # eyes: mostly the hands, sometimes the conductor
        if s.organ:
            for i, (a, b) in enumerate(s.q.spans): p.gaze.append((a - .6, b, 'right' if i % 2 == 0 else 'left', .5))
        else:                                                             # the hands lie right under the face, where a look at one of them would swing round with every leap: she looks a little beyond it, to its own side
            for i, (a, b) in enumerate(s.q.spans):
                x = 'R' if i % 2 == 0 and 'R' in s.h or 'L' not in s.h else 'L'; at_ = np.nonzero((t > a) & (t < b) & (s.act[x] > .95))[0]
                if not len(at_): p.gaze.append((a - .6, b, 'right' if x == 'R' else 'left', .5)); continue
                v = apply(s.G @ s.h[x].W[at_], rig.palm[x][:3, 3]); v = np.stack([np.interp(s.T, t[at_], smooth(v[:, 0], .3)) + (1 if x == 'L' else -1) * st.look_out * rig.meta['arm'][1], np.full(n, np.median(v[:, 1])), np.full(n, np.median(v[:, 2]))], 1); p.gaze.append((a - .6, b, apply(p.world, v), .5))
    def finish(s):
        """after the arms are solved: keys go down under the fingertips"""
        D = {}; iX = inv(s.X)
        for x, h in s.h.items(): h.depths(lambda f, x=x: apply(iX, s.ball(x, f)), D)
        for (m, man), v in D.items(): s.p.parts[s.key, 'press', m, man] = full_(s.p, s.i, v)
        s.D = D; P = [apply(iX, .5 * (s.ball(x, 2) + s.ball(x, 4))) for x in s.h]; a = np.stack([s.act[x] for x in s.h]); on = a.max(0) > .9; c = sum(q * w[:, None] for q, w in zip(P, a)) / np.maximum(a.sum(0), 1e-6)[:, None]; w = apply(s.p.world[s.i] @ s.X, c); w[~on] = np.nan; s.p.contact[s.i] = w
    def measure(s):
        """over every note, at its exact time: fingertip on the bottom of its key, no sliding while it is held, foot on its pedal, hand out of the keys"""
        iX = inv(s.X); o = {}; e, t, sl, dn, cut, pen = [], [], [], [], [], np.zeros(len(s.t[::2])); lin = lambda A, x: (lambda i, u: A[i] * (1 - u) + A[i + 1] * u)(int((x - s.t[0]) * RATE), (x - s.t[0]) * RATE % 1)
        for x, h in s.h.items():
            B = {f: apply(iX, s.ball(x, f)) for f in range(1, 6)}
            for q, f in h.press: g = h.b.surface(q['midi'], q['ins'], 1.) + [0, 0, h.r[f - 1] - .0008]; e.append(np.linalg.norm(lin(B[f], q['t']) - g)); t.append(q['t']); dn.append(1 - lin(s.D[q['midi'], h.b.manual], q['t'])); a, b = int(np.ceil((q['t'] - s.t[0]) * RATE)), int((q['off'] - s.t[0]) * RATE); sl.append(np.linalg.norm(B[f][a:max(a + 1, b)] - g, axis=1).max()); cut.append(1e3 * (q['end'] - q['off']))
            W = (iX @ s.p.P.fk(f'wrist.{x}')[s.i])[::2]; K, r = hands.points(s.rig, x, s.p.H[x][1][s.i][::2]); d = np.maximum(0, r * .9 - h.b.field()(apply(W[:, None], K))).max(1); pen = np.maximum(pen, d * (s.t[::2] > 0))
        T = np.array(t); o['key'], o['slide'], o['neck'] = (T, np.array(e)), (T, np.array(sl)), (s.t[::2], pen); s.leandeg = l = np.degrees(s.lean(s.sub())); q = lambda m: [round(float(v), 1) for v in np.percentile(l[m], [10, 50, 90])] if m.any() else None; pl = s.play[s.i] > .95; u = s.full[s.i]; F = s.rig.meta['arm'][1]
        s.report.update(key_not_down_pct=round(100 * max(dn), 1), let_go_early_ms=[round(float(v)) for v in np.percentile(cut, [50, 95, 100])], lean_quiet=q(pl & (u < .3)), lean_full=q(pl & (u > .7))); s.report['wrist span F, quiet/full'] = {x: [round(float(np.ptp(np.percentile(s.p.P.fk(f'wrist.{x}')[s.i][m & (s.act[x] > .99), 2, 3], [10, 90])) / F), 3) if m.any() else None for m in (pl & (u < .3), pl & (u > .7))] for x in s.h}
        s.report['wrist above elbow F, quiet/full'] = {x: [round(float(np.median((s.p.P.fk(f'wrist.{x}')[s.i][m, 2, 3] - s.p.arms[x]['elbow'][s.i][m, 2])) / F), 2) if m.any() else None for m in (pl & (u < .3) & (s.act[x] > .99), pl & (u > .7) & (s.act[x] > .99))] for x in s.h}
        if s.organ:
            f = s.feet; e, t = [], []
            for q, x in f.press: i = int(round(q['t'] * RATE)); M = s.p.P.fk(f'foot.{x}')[i]; b = (M @ np.linalg.inv(s.rig.M[s.rig.i[f'foot.{x}']]) @ np.r_[s.foot[x]['ball'], 1])[:3] - s.G[:3, 3]; e.append(np.linalg.norm(b - [float(s.inst.at('pedal', q['midi'])[0][3]), f.y, f.zt - (f.y - f.piv) * np.sin(f.ang * f.v[q['midi']][i])])); t.append(q['t'])
            o['foot'] = (np.array(t), np.array(e))
        s.p.report[s.key] = s.report; print('   ', s.key, s.report, flush=True); return o


def full_(p, i, v): o = np.zeros(p.n, 'f4'); o[i] = v; return o
acts.PLAY.update(piano=Keys, organ=Keys)
