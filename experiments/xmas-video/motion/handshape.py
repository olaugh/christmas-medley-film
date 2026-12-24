"""The shape of a guitarist's hands: what the pictures show, not only where the fingertips are.
A pose found by eye (angles of all fingers and the palm's place at the neck or over the strings, style.TABLE['shape_fret'], ['shape_pick'], ['shape_pluck']) is the start and the strong prior;
the solver may leave it only as far as the pressing finger, the pick or the plucking fingers need.
    fretting(neck, specs)          -> hands.Fit      called by fretted.Neck.solve
    picking(rig, pick, pluck, ...) -> hands.Fit, pick matrices (both for every posture: muted and open, string by string)"""
import numpy as np
from . import ik, hands, style
from .tracks import noise, ease, smooth, window, join
from .ik import nrm, basis, rotvec, mat, apply
rad = lambda *q: np.radians(np.array(q, float))


def fan(rig, side, deg):
    """sideways angles of the four fingers, > 0 = toward the index's side"""
    return np.radians(np.array(deg, float)) * -np.sign(np.array(rig.meta['spread_sign'][side])[1:] * np.array([1, 1, -1, -1])) * (-1 if side == 'L' else 1)


def palm_at(th, yaw, up=0.):
    """the fretting palm's axes: fingers rise th degrees out of the strings' plane as they come over the treble edge; yaw > 0 = they point a little to the nut"""
    t, y = np.radians(th), np.radians(yaw); return basis(np.array([-np.cos(t) * np.cos(y), np.sin(y), np.sin(t) * np.cos(y)]), np.array([-np.sin(t), 0, -np.cos(t)]))


def tips(rig, side, nat): pm = np.linalg.inv(rig.palm[side]); return np.array([apply(pm, ik.finger_fk(rig, side, f, nat[f - 1:f])[0][0, 3]) for f in range(1, 6)])


def fretting(s, specs):
    """s: fretted.Neck; specs [(fingers {f: [(string, fret)]}, position)]. The pressing finger comes over the edge in an arch and stands on its string, the others hover above in a fan, the palm keeps off the neck, the thumb is behind it"""
    rig, I, n = s.rig, s.I, len(specs); st = style.of('shape_fret'); nf, ns = I.meta['frets'], I.meta['strings']; goal, w, out, nat, R0, t0 = np.zeros((n, 5, 3)), np.zeros((n, 5)), np.zeros((n, 5, 3)), np.zeros((n, 5, 4)), np.zeros((n, 3, 3)), np.zeros((n, 3)); sp = fan(rig, 'L', st.fan)
    for i, (g, p) in enumerate(specs):
        low = np.clip((np.mean([a for L in g.values() for a, _ in L]) - 1) / 4., 0, 1) if g else .4                # 0 = highest string, 1 = far across the neck
        nat[i, 0] = rad(*st.thumb); nat[i, 1:, 0] = sp + (fan(rig, 'L', [st.part * np.sign(np.mean(list(g)) - f) * (f not in g) for f in range(1, 5)]) if g else 0.); R0[i] = palm_at(st.rise + st.rise_low * low, st.yaw)
        for f in range(1, 5): nat[i, f, 1:] = rad(*(st.press if f in g else st.idle)); nat[i, f, 1:] -= low * rad(*st.stretch) * (f in g)
        for f, L in g.items(): q = [s.ball(f, *x) for x in L]; goal[i, f], out[i, f], w[i, f] = np.mean([x[0] for x in q], 0), nrm(np.mean([x[1] for x in q], 0)), 1.
        T = tips(rig, 'L', nat[i]); on = sorted(g) or [2]
        if not g: goal[i, 2] = s.ball(2, 3, int(np.clip(p + 1, 1, nf)))[0] + [0, 0, st.hover * s.sc]; w[i, 2] = .4
        t0[i] = np.mean([goal[i, f] - R0[i] @ T[f] for f in on], 0)
        m = s.a('thumb', float(np.clip(p + st.thumb_fret, 1, 15.))); th = m[:3, 3] + m[:3, 2] * (rig.rad['L', 1] - .001); th[1] = max(th[1], I.meta['scale_length'] * .43); goal[i, 0], out[i, 0], w[i, 0] = th, m[:3, 2], st.thumb_hold if p < 13 else .5 * st.thumb_hold
    s.goal = goal; fit = lambda R, t, pull: hands.fit(rig, 'L', goal, w, R, t, nat=nat, field=s.field, out=out, outw=.10, shoulder=s.shoulder, pole=s.ipole, pull=pull, bend=st.bend, prior=st.keep, apart=1.); F = fit(R0, t0, (st.turn, st.place)); pos = np.array([p for _, p in specs]); M = F.M @ rig.palm['L']; A = M.copy()
    for p in np.unique(pos):                                             # in one position the hand stays where it is and the fingers do the playing: every grip is fitted again near the mean of its position
        k = np.nonzero(pos == p)[0]; R = M[k[0], :3, :3]; R = R @ rotvec(ik.logvec(R.T @ M[k, :3, :3]).mean(0)); A[k] = mat(R, M[k, :3, 3].mean(0))
    return fit(A[:, :3, :3], A[:, :3, 3], (st.stay_turn, st.stay))


def breathe(rig, T, Q):
    """fingers without work are never quite still: each wanders slowly at its own pace, a few mm at the tip (one that presses is held by its string)"""
    st = style.of('shape_fret'); Q = Q.copy()
    for f in range(1, 5): v = noise(T, 1.1 + .23 * f, rig.name, 'idle', f); Q[:, f, 1] += np.radians(st.idle_move) * v; Q[:, f, 2] += np.radians(.6 * st.idle_move) * noise(T, 1.7 - .13 * f, rig.name, 'idle2', f)
    return Q


def give(rig, T, W, hits):
    """the whole hand sinks a little toward the neck's back at a chord or an accent and comes back; between them it drifts by less than a mm"""
    st = style.of('shape_fret'); W = W.copy(); d = np.zeros(len(T))
    for t, strong in hits: x = T - t; m = (x > -.06) & (x < .8); d[m] = np.maximum(d[m], (1. if strong else .45) * ease((x[m] + .06) / .08) * np.exp(-np.clip(x[m], 0, None) / .16))
    W[:, :3, 3] += st.give * (np.outer(-smooth(d, .03), [0, 0, 1.]) + .5 * np.stack([noise(T, 1.9 + .4 * k, rig.name, 'drift', k) for k in range(3)], 1)); return W


def held(ev, k, f, L):
    """does finger f stay down until event k? Only if no other grip came between: the hand is shaped for one grip at a time, and the finger that plays must be the one that is down"""
    j = next((i for i in range(k - 1, -1, -1) if ev[i]['fingers']), None); return j is not None and ev[j]['fingers'].get(f) == L


def let_go(press, ev, dur, lead):
    """a finger leaves its string before the hand takes a grip in which it has nothing to do there, also when the note rings on: two grips at once is what tears a small hand apart"""
    for f, P in press.items():
        for q in P:
            j = next((i for i in range(q[3] + 1, len(ev)) if ev[i]['fingers'] and ev[i]['fingers'].get(f) != q[2]), None)
            if j is not None: q[1] = min(q[1], max(q[0] + .035, ev[j]['t'] - lead - .92 * dur[j]))


def firm(w):
    """a finger on its way follows the hand's shape; the string pulls it only over the last bit (a goal that stays behind while the hand moves on would tear the finger about)"""
    return np.clip((w - .7) / .3, 0, 1) ** 2


def clear(neck, W, Q, go, rock):
    """a hand on its way (go 0..1..0) from one place to the next keeps out of neck and body: where it would go in, it is pushed out along the distance field, smoothly in time; one that rocks on the spot (0..1) may lean on the wood a little, or the finger would leave its string"""
    rig, F = neck.rig, neck.field; W = W.copy(); n = len(W); h = 2e-3; E = np.eye(3) * h; free = .001 + .0032 * rock; go = np.maximum(go, rock); i = np.nonzero(go > .02)[0]
    if not len(i): return W
    for _ in range(5):
        K, r = hands.points(rig, 'L', Q[i]); T = apply(W[i][:, None], K); d = r * .97 - F(T); k = d.argmax(1); m = np.arange(len(i)); deep = np.maximum(0, d[m, k] - free[i])
        if deep.max() < .0008: break
        P = T[m, k]; g = nrm(np.stack([F(P + e) - F(P - e) for e in E], 1)); push = np.zeros((n, 3)); push[i] = g * deep[:, None]; W[:, :3, 3] += spread(push) * np.minimum(1, 3 * go)[:, None]
    return W


def near(x):
    """0..1: something goes on here (a vibrato), with soft edges"""
    from scipy.ndimage import gaussian_filter1d as G, maximum_filter1d as M
    return G(M((np.abs(x) > 1e-6).astype(float), 13), 3., mode='nearest')


def spread(p, wide=4):
    """p (frames, 3) widened and rounded in time, never less than it was at its peaks"""
    from scipy.ndimage import gaussian_filter1d as G, maximum_filter1d as M
    a = np.linalg.norm(p, axis=1); q = G(p, wide * .7, axis=0, mode='nearest'); return nrm(q) * G(M(a, 2 * wide + 1), wide * .5, mode='nearest')[:, None]


def picking(rig, pick, pluck, ns, pos, field, shoulder, pole):
    """thumb and the side of the index hold the pick, its tip shows beyond the thumb; the other three open in a loose fan over the guitar's body. pluck(string, y) -> matrix. One grip for all strings"""
    st = style.of('shape_pick'); st = style._S({**style.TABLE['shape_pick'], **{k: (v, '') for k, v in st.by.get(rig.name, {}).items()}}); r1, r2 = rig.rad['R', 1], rig.rad['R', 2]; k = pick.scale; tip, g = np.array(pick.at('tip'))[:3, 3], np.array(pick.at('grip'))[:3, 3]; R = basis(np.array(st.pick_dir), np.array(st.pick_face)); PM = np.array([mat(R, pluck(q, p)[:3, 3] - R @ tip) for p in pos for q in range(1, ns + 1)]); n = len(PM)
    goal, w, nat = np.zeros((n, 5, 3)), np.zeros((n, 5)), np.zeros((n, 5, 4)); goal[:, 0], goal[:, 1] = apply(PM, g + [0, -st.back * r1, .95 * r1]), apply(PM, g + [0, 0, -.95 * r2]); w[:, 0], w[:, 1] = 1., .9; nat[:, 0], nat[:, 1, 1:] = rad(*st.thumb), rad(*st.index); nat[:, 1:, 0] = fan(rig, 'R', st.fan)
    for f, q in zip((2, 3, 4), (st.middle, st.ring, st.little)): nat[:, f, 1:] = rad(*q)
    R0 = basis(np.array(st.palm_y), np.array(st.palm_z)); T = tips(rig, 'R', nat[0]); t0 = np.mean([goal[:, f] - R0 @ T[f] for f in (0, 1)], 0)
    return hands.fit(rig, 'R', goal, w, np.broadcast_to(R0, (n, 3, 3)), t0, nat=nat, field=field, shoulder=shoulder, pole=pole, pull=(.3, .02), bend=st.bend, prior=.30, wfield=2.5, apart=1.), PM


def plucking(rig, goal, w, bass, field, shoulder, pole):
    """the plucking hand: a loose arch over the strings, knuckles well above them, the thumb out to the neck, the fingers apart; goal, w (n,5,..) are the fingertips on their strings"""
    st = style.of('shape_bass' if bass else 'shape_pluck'); goal, w = np.asarray(goal, float), np.asarray(w, float); n = len(goal); nat = np.zeros((n, 5, 4)); nat[:, 0] = rad(*st.thumb); nat[:, 1:, 0] = fan(rig, 'R', st.fan)
    for f, q in zip((1, 2, 3, 4), (st.index, st.middle, st.ring, st.little)): nat[:, f, 1:] = rad(*q)
    w = w * np.array(st.on, float)
    R0 = basis(np.array(st.palm_y), np.array(st.palm_z)); T = tips(rig, 'R', nat[0]); on = [1, 2] if bass else [1, 2, 3]; t0 = np.mean([goal[:, f] - R0 @ T[f] for f in on], 0)
    return hands.fit(rig, 'R', goal, w, np.broadcast_to(R0, (n, 3, 3)), t0, nat=nat, field=field, shoulder=shoulder, pole=pole, pull=(.35, .03), bend=st.bend, prior=.30, wfield=2.5, apart=1.)


# ---------------------------------------------------------------- the same notes again
_sections = []
class Again:
    """the same bar twice is never the same movement (OWNER, 2026-12-23 20:10): what a guitarist's hands do besides the notes, from vary.py. One cause moves the whole hand (it turns about the pick or the fingertips, and arm and elbow follow);
    where a finger would no longer reach or the hand would go into the instrument, there is less of it. Contacts, times, strings and frets stay"""
    def __init__(s, name, T, notes):
        from . import vary
        if not _sections: import extract; _sections.extend(extract.load()['sections'])
        s.name, s.T, s.st = name, T, style.of('again'); s.lead = s.st.lead.get(name, (1., 1.)); s.v = vary.Vary(name, T, _sections, notes); s.ix = {id(n): i for i, n in enumerate(s.v.notes)}; s.on = window(T, [(a + .7, b - .4) for a, b in join([(n['t'], max(n['end'], n['t'] + .2)) for n in notes], 1.6)], .7)          # nothing before the first note: instruments change there
    def each(s, ev, channel, by):
        """a factor round 1 for every event [notes] or {src: notes}"""
        z = s.v.each(channel); return np.clip(1 + by * np.array([z[s.ix[id((g['src'] if isinstance(g, dict) else g)[0])]] for g in ev]), 1 - .75 * min(1., by), 1 + 1.2 * by)
    def last(s, ev):
        """does the event end a run of repeats, or the piece's phrase?"""
        i = [s.ix[id(g[0])] for g in ev]; r = [s.v.run[k] for k in i]; return [k + 1 == len(ev) or r[k] >= 0 and r[k + 1] != r[k] for k in range(len(ev))]
    def pace(s, least): b = s.v.bars; d = np.diff(b); return smooth(np.clip(d[np.clip(np.searchsorted(b, s.T, 'right') - 1, 0, len(d) - 1)] / 2., least, 1.), .3)          # short bars: the hand has no time to go far
    def wave(s, channel, long=.6): return (s.v.bar(channel) + long * s.v.long(channel)) * s.on * (1 + .25 * s.v.grow)
    def drift(s, axis, by): s.slow = np.outer(by * smooth(s.wave('along'), .05), axis); return s.slow
    def place(s, ev, X, along, sc):
        """where along the strings every stroke falls: a slow drift that the whole hand makes, and a little per stroke; muted strokes keep to the bridge"""
        t = np.array([g[0]['t'] for g in ev]); mute = np.array([bool(g[0].get('pm') or g[0].get('dead')) for g in ev]); k = np.clip(np.searchsorted(t, s.T, 'right') - 1, 0, len(t) - 1); big = np.array([len(g) > 1 for g in ev]); by = smooth(np.where(mute[k], s.st.along_mute, s.st.along_open * np.where(big[k], 1., .5)), .12) * s.pace(.45); f = by * smooth(s.wave('along'), .05); s.slow = np.outer(f * sc, along); return np.outer((np.interp(t, s.T, f) + (s.each(ev, 'place', 1.) - 1) * s.st.along_stroke) * sc, along)
    def fingers(s, side, Q, which=(1, 2, 3, 4)):
        """the fingers without work open and close a little from bar to bar, together and each for itself"""
        a = s.wave(side + ' open'); d = s.st.curl if side == 'L' else s.st.curl_pick
        for f in which: b = (.6 * a + .55 * s.wave(f'{side} finger {f}')) * np.radians(d); b = b if side == 'L' else np.where(b > 0, .2 * b, b); Q[:, f, 1] += b; Q[:, f, 2] += .7 * b; Q[:, f, 3] += .3 * b
        return Q
    def turn(s, W, c, deg, channel, pose, rig, side, field, least=.5, by=1., free=False):
        """the hand W turns about the points c: deg = (across the strings, along the neck, out of the strings) from one channel, a little of a second. pose(W) -> how far the fingers miss (n,) and their angles.
        Where the turn would press the hand into the wood it rolls out of it, about the same points; where a finger would miss, there is less of it"""
        from scipy.ndimage import minimum_filter1d
        x, y, z = np.radians(deg)[:, None] * by * s.pace(least) * s.st.less.get(s.name, 1.); p, q = s.wave(channel), s.wave(channel + ' 2'); r = smooth(s.v.stroke(channel), .09) * s.on * s.st.stroke; a = smooth(np.stack([x * (.8 * q + .4 * p), y * (p + r), z * (.75 * p - .5 * q + .6 * r)], 1), .035); c = np.broadcast_to(c, (len(W), 3)); E = np.eye(3) * 2e-3; roll = np.zeros((len(W), 3)); one = np.ones(len(W))
        live = s.on if free else one
        def at(g): R = rotvec(roll * (g * live)[:, None]) @ rotvec(a * g[:, None]); M = W.copy(); M[:, :3, 3] = c + ik.mv(R, W[:, :3, 3] - c); M[:, :3, :3] = R @ W[:, :3, :3]; return M
        def deep(M, Q): K, r_ = hands.points(rig, side, Q); T = apply(M[:, None], K); d = r_ * .95 - field(T); k = d.argmax(1); i = np.arange(len(M)); return d[i, k], T[i, k]
        e0, Q = pose(W); d0, _ = deep(W, Q); le, ld = np.maximum(e0 + .0003, s.st.miss), np.maximum(d0, s.st.press[0]) if side == 'L' or not free else np.full(len(W), s.st.press[1])
        for _ in range(6):
            M = at(one); d, P = deep(M, pose(M)[1]); more = np.maximum(0, d - ld + .0002) * (d > ld)
            if more.max() < .0002: break
            v = np.cross(P - c, nrm(np.stack([field(P + u) - field(P - u) for u in E], 1))); m = np.linalg.norm(v, axis=1); roll += spread(nrm(v) * np.minimum(more / np.maximum(m, .02), .05)[:, None], 18)
        g = one
        for k in range(0 if free else 7):
            M = at(g); e, Q = pose(M); bad = (e > le) | (deep(M, Q)[0] > ld + .0003)
            if not bad.any(): break
            g = smooth(minimum_filter1d(np.where(bad, g * (.6 if k < 5 else 0.), g), 57), .15)          # the change from less to more takes half a second: nothing twitches
        return at(g), g
    def fretting(s, h, F, Q0, thumb, c0):
        """h: fretted.Fretting. The hand turns about its fingertips: the wrist sinks and rises, the elbow comes in or goes out; the thumb slides on the back of the neck"""
        rig, W, st = h.rig, h.W, s.st; tips = np.mean([ik.finger_fk(rig, 'L', f + 1, Q0[:, f])[0][:, 3] for f in (1, 2, 3)], 0); c = apply(W, tips); c[:, 2] = np.minimum(c[:, 2], c0[:, 2] + .004); thumb = thumb + np.outer(st.thumb * h.I.scale * smooth(s.wave('thumb'), .06), [0, 1., 0]); nz = np.array([0, 0, 1.])
        def pose(M):
            iM = ik.inv(M); Q = Q0.copy(); e = np.zeros(len(M)); Q[:, 0], _ = ik.solve_finger(rig, 'L', 1, apply(iM, thumb), np.full(len(M), .5), Q0[:, 0], iters=6)
            for f in range(1, 5): w = h.w[:, f]; Q[:, f], x = ik.solve_finger(rig, 'L', f + 1, apply(iM, h.goals[:, f]), firm(w), Q0[:, f], clear=(apply(iM, c0), ik.mv(iM[:, :3, :3], nz), rig.rad['L', f + 1] + .0055 * h.I.scale * (1 - w) - .003)); e = np.maximum(e, np.where(w > .999, x, 0))
            return e, Q
        W, g = s.turn(W, c, st.fret_turn_bass if h.I.kind == 'bassgtr' else st.fret_turn, 'fret arm', pose, rig, 'L', h.neck.field, .8); return W, thumb, g
    def picking(s, h, W, p):
        """h: fretted.Picking. The hand turns about the tip of the pick p: forearm flatter or steeper, wrist higher or lower; a run of single strokes is a small movement, its repeats differ by little too"""
        o = np.zeros(len(W)); return s.turn(W, p, s.st.pick_turn, 'pick arm', lambda M: (o, h.Q), h.rig, 'R', h.field, .3, (.5 + .75 * h.chordal) * s.lead[0], free=True)
    def plucking(s, h, W, Q0, c):
        """h: fretted.Plucking. The hand turns about the strings below its fingers"""
        o = np.zeros(len(W)); return s.turn(W, c + s.slow, s.st.pluck_turn, 'pick arm', lambda M: (o, Q0), h.rig, 'R', h.field)
