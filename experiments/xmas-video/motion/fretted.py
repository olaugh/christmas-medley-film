"""Guitars and bass guitar: which finger on which fret, the fretting hand's places and shifts, picking, strumming and plucking."""
import itertools
import numpy as np
from . import ik, hands, style, place, handshape
from .ik import nrm, mv, tr, basis, mat, rotvec
from .tracks import ease, path, smooth, window, through, noise, RATE
from .score import chords


# ---------------------------------------------------------------- fingering
def choices(notes, crowd=None):
    """ways to finger the fretted notes [(string, fret)] with fingers 1-4: [({finger: [(string, fret)..]}, position, cost)]. crowd(finger, note, finger, note) -> what the thickness of the fingers costs"""
    N = sorted({(s, f) for s, f in notes if f > 0}, key=lambda q: (q[1], -q[0])); out = []
    if not N: return [({}, None, 0.)]
    n = len(N)
    for F in itertools.product((1, 2, 3, 4), repeat=n):
        if any(b < a for a, b in zip(F, F[1:])): continue
        ok, c = True, 0.
        for i in range(n):
            for j in range(i):
                (s1, f1), (s2, f2) = N[j], N[i]
                if crowd is not None: c += crowd(F[j], N[j], F[i], N[i])
                if F[i] == F[j]: ok &= f1 == f2; c += (.55 if F[i] == 1 else 1.1) if crowd is None else .1 if abs(s1 - s2) == 1 else .5
                elif f1 == f2: c += .15 if s1 > s2 else 1.5
                else: ok &= (f2 - f1) <= 2.3 * (F[i] - F[j]) + .5
        if not ok: continue
        for p in {f - k + 1 for (s, f), k in zip(N, F)}:
            if p < 1: continue
            d = sum((f - (p + k - 1)) ** 2 for (s, f), k in zip(N, F)); g = {}; [g.setdefault(k, []).append(q) for q, k in zip(N, F)]
            out.append((g, p, c + 1.2 * d + ((.35 if crowd is None else 4.) if 4 in g and n == 1 else 0) + (.12 if n == 1 and 2 in g else 0)))
    return out


def finger(events, crowd=None, ban=None):
    """events [{t, notes [(string, fret)], vib}] -> adds 'fingers' {finger: [(string, fret)]} and 'pos' to each, the cheapest way through the piece"""
    C = [choices(e['notes'], crowd) for e in events]
    if ban: C = [[(g, p, c + ban.get((tuple(sorted((f, tuple(sorted(L))) for f, L in g.items())), p), 0.)) for g, p, c in q] for q in C]
    best = [np.array([c[2] for c in C[0]])]; back = []; lastp = [[c[1] for c in C[0]]]; held = [[c[0] for c in C[0]]]
    for i in range(1, len(events)):
        gap = max(.08, events[i]['t'] - events[i - 1]['t']); v, b, lp, hd = [], [], [], []; hard = min(3., .35 / gap)
        for g, p, c in C[i]:
            if events[i].get('vib'): c = c + .8 * (4 in g) + .25 * (1 in g)
            if crowd is not None and len(g) == 1 and events[i].get('end', 0) - events[i]['t'] > 1.4: c = c + 3. * (2 not in g)          # a long single note is what the eye rests on: the middle finger is the one that nothing hides
            q = []
            for j in range(len(best[-1])):
                p0, g0 = lastp[-1][j], held[-1][j]; m = 0. if p is None or p0 is None else .5 * min(4, abs(p - p0)) + (.3 + .8 * hard if p != p0 else 0) + (.7 * hard * max(0, abs(p - p0) - 1) if crowd is not None and gap < .3 else 0.)          # thick fingers: a lone little finger is hidden behind the others; and no leaps between fast notes
                for k, L in g.items():
                    if k in g0: m += -.35 if g0[k] == L else (.8 * hard)
                q.append(best[-1][j] + m)
            j = int(np.argmin(q)); v.append(q[j] + c); b.append(j); lp.append(p if p is not None else lastp[-1][j]); hd.append(g if g else held[-1][j])
        best.append(np.array(v)); back.append(b); lastp.append(lp); held.append(hd)
    j = int(np.argmin(best[-1])) if events else 0
    for i in range(len(events) - 1, -1, -1):
        events[i]['fingers'] = C[i][j][0]; events[i]['pos'] = lastp[i][j]
        if i: j = back[i - 1][j]
    p = next((e['pos'] for e in events if e['pos']), 2)
    for e in events: p = e['pos'] = e['pos'] or p
    return events


# ---------------------------------------------------------------- the fretting hand
class Neck:
    """what a hand can do on the neck of one instrument: postures by (fingers, position), fitted together"""
    def __init__(s, rig, I, G, kind='fretted', pole=(.35, -.1, -1.)):
        s.rig, s.I, s.G, s.kind = rig, I, G, kind; s.sc = I.scale; s.key, s.fit = {}, None; L = I.meta['scale_length']; root = I.root.matrix_world.copy()
        from mathutils import Matrix
        I.root.matrix_world = Matrix(); s.field = hands.Field.of(I, (-.11 * s.sc, .10 * L / .628, -.11 * s.sc), (.13 * s.sc, 1.10 * L, .10 * s.sc), .004 * max(.7, s.sc)); I.root.matrix_world = root; s.pole = np.array(pole)
        s.shoulder = (np.linalg.inv(G) @ np.r_[rig.head('upperarm01.L'), 1])[:3]; s.ipole = G[:3, :3].T @ nrm(s.pole); s.cache = {}; s.ban = {}
    def a(s, name, *q):
        k = (name, *q)
        if k not in s.cache: s.cache[k] = np.array(s.I.at(name, *q))
        return s.cache[k]
    def finger(s, events): return finger(events, s.crowd, s.ban)
    def crowd(s, i, a, j, b):
        """two fingertips on the neck need room: one thick finger takes two neighbouring strings at the same fret where a slim hand would use two fingers"""
        r = s.rig.rad; P, Q = (s.a('fret', *q)[:3, 3] for q in (a, b)); d = np.linalg.norm(P - Q)
        if i == j: return 4. * max(0., .5 * d / r['L', i + 1] - .75)                    # too far apart for one fingertip
        return 2.5 * max(0., 1 - d / (.80 * (r['L', i + 1] + r['L', j + 1])))
    def height(s, pos): return s.a('fret', 1, 1)[2, 3]
    def short(s, f, L):
        """one finger over several strings: how far its outer strings lie beyond the flat of the fingertip (the ball aims at their middle, so this is what the aim alone would hide)"""
        P = [s.a('fret', *q)[:3, 3] for q in L]; return max(0., .5 * max(np.linalg.norm(a - b) for a in P for b in P) - .85 * s.rig.rad['L', f + 1])
    def ball(s, finger, string, fret):
        """the middle of the finger's ball when it presses there; several strings (a barre): over their middle"""
        m = s.a('fret', string, fret); return m[:3, 3] + m[:3, 2] * (s.rig.rad['L', finger + 1] - .0012), m[:3, 2]
    def solve(s, specs):
        """specs: [(fingers {f: [(string, fret)]}, position)] -> the hand for each (handshape.py)"""
        return handshape.fretting(s, specs)


def moves(T, times, lead, dur, value_n):
    """for a list of arrivals: indices (from, to) and progress of the current move at each T. dur[k]: length of the move into k"""
    times = np.asarray(times); arr = times - lead; k = np.clip(np.searchsorted(arr - dur, T, 'right') - 1, 0, len(times) - 1); u = ease((T - (arr[k] - dur[k])) / np.maximum(1e-6, dur[k])); return np.maximum(k - 1, 0), k, u


class Fretting:
    """the left hand of a guitar part over its time T: wrist matrices in the instrument's space, finger angles, what is pressed"""
    def __init__(s, rig, I, G, notes, T, st, key, neck=None, vb=None):
        s.rig, s.I = rig, I; ev = []; vb = vb or style.of('vibrato'); along = getattr(vb, 'along', 0)
        for g in chords(notes): ev.append(dict(t=min(n['t'] for n in g), end=max(n.get('stop', n['end']) for n in g), notes=[(n['string'], n['fret']) for n in g], src=g, vib=any('vib' in n for n in g)))
        s.ev = ev; s.neck = neck or Neck(rig, I, G); kk = lambda g, p: (tuple(sorted((f, tuple(sorted(L))) for f, L in g.items())), p); ban = getattr(s.neck, 'ban', None)
        for go in range(8 if ban is not None else 1):                       # a grip these fingers can't reach is given up for the next best one
            s.neck.finger(ev); spec = {}; last = next((e for e in ev if e['fingers']), None)
            for e in ev:
                if e['fingers']: last = e
                e['post'] = spec.setdefault(kk(last['fingers'], last['pos']) if last else kk({}, 2), len(spec))
            F = s.fit = s.neck.solve([({f: list(L) for f, L in k}, p) for k, p in spec]); s.specs = list(spec); sh = getattr(s.neck, 'short', lambda f, L: 0.); miss = [max([F.err[i][f] + sh(f, L) for f, L in g] or [0.]) for i, (g, p) in enumerate(spec)]; bad = [(g, p, e) for (g, p), e in zip(spec, miss) if e > .0022]
            if ban is None or not bad or all((g, p) in ban for g, p, _ in bad): break
            for g, p, e_ in bad: ban[g, p] = 1.5 + 400 * e_
        n = len(T); t = np.array([e['t'] for e in ev]); post = np.array([e['post'] for e in ev]); B = F.M[:, :3, 3]; hand = s.neck.kind == 'fretted'; va = handshape.Again(rig.name, T, notes) if hand else None
        dist = np.r_[0, np.linalg.norm(np.diff(B[post], axis=0), axis=1)]; gap = np.r_[1., np.diff(t)]; want = st.shift_base + st.shift_per_m * dist + .04 * (np.r_[0, np.diff(post)] != 0); want = want * np.maximum(1., va.each(ev, 'shift', va.st.shift)) if hand else want; dur = np.minimum(want, np.maximum(.05, .62 * gap)); i, j, u = moves(T, t, st.shift_lead, dur, n); a, b = post[i], post[j]
        s.W = ik.mixm(F.M[a], F.M[b], u); Q0 = F.Q[a] * (1 - u)[:, None, None] + F.Q[b] * u[:, None, None]
        # what each finger holds, and when
        if s.neck.kind == 'fretted': Q0 = handshape.breathe(rig, T, Q0)
        s.press = {f: [] for f in range(1, 5)}
        for k, e in enumerate(ev):
            nx = ev[k + 1]['t'] if k + 1 < len(ev) else 1e9
            for f, L in e['fingers'].items():
                q = s.press[f]; keep = q and q[-1][2] == L and e['t'] - q[-1][1] < .30 and (s.neck.kind != 'fretted' or handshape.held(ev, k, f, L))
                if keep: q[-1][1] = max(e['end'], e['t'] + .05)
                else:
                    if q and e['t'] - q[-1][1] < .085: q[-1][1] = max(q[-1][0] + .3 * (e['t'] - q[-1][0]), e['t'] - .085)
                    q.append([e['t'], e['end'], L, k])
                other = ev[k + 1]['post'] if k + 1 < len(ev) else e['post']
                if other != e['post'] and nx - q[-1][1] < .06: q[-1][1] = max(e['t'] + .30 * (nx - e['t']), min(q[-1][1], nx - .06 - .25 * dur[k + 1])) if f not in ev[k + 1]['fingers'] or ev[k + 1]['fingers'].get(f) != L else q[-1][1]
                if other != e['post'] and dist[k + 1] > .006 * I.scale and (k + 1 >= len(ev) or ev[k + 1]['fingers'].get(f) != L): q[-1][1] = min(q[-1][1], max(e['t'] + .035, nx - st.shift_lead - .92 * dur[k + 1]))       # let go as the hand leaves
        if s.neck.kind == 'fretted': handshape.let_go(s.press, ev, dur, st.shift_lead)
        # vibrato: the hand rocks about the string, the tip rolls with it
        s.vib = np.zeros(n); vf = np.zeros((n, 4))
        if along: s.vib = s.neck.sing(T, ev); vf[:] = s.vib[:, None]          # the bowed ones: strings.Board
        for e in [] if along else ev:
            for m in e['src']:
                if 'vib' not in m: continue
                f = next((f for f, L in e['fingers'].items() if (m['string'], m['fret']) in L), None); t0 = m['t'] + m.get('vib_t', .2); x = T - t0; env = ease(x / vb.rise) * (1 - ease((T - m['end'] + .05) / .08)); amp = np.clip(m['vib'] / .17, .6, 1.8); v = env * amp * np.sin(2 * np.pi * m.get('vib_rate', vb.rate) * x) * (x > 0); s.vib += v
                if f: vf[:, f - 1] += v
        y = s.neck.a('string_dir', 1); piv = np.zeros((n, 3)); y = y / np.linalg.norm(y); lat = nrm(np.cross(y, [0, 0, 1.])); R = None if along else rotvec(np.outer(np.radians(vb.roll) * s.vib, y))
        Q = np.zeros((n, 5, 4)); Q[:, 0] = Q0[:, 0]; s.err = {}; s.goals = np.zeros((n, 5, 3)); s.w = np.zeros((n, 5)); ctr = np.zeros((n, 3)); cw = np.zeros(n)
        for f in range(1, 5):
            if not s.press[f]: continue
            keys = []; sp = []
            for a_, b_, L, k in s.press[f]: g = np.mean([s.neck.ball(f, *q)[0] for q in L], 0); a1 = a_ - st.shift_lead; b1 = max(b_, a_ + .03); keys += [(a1, g), (b1, g)]; sp.append((a1, b1))
            g = path(T, keys); W = np.zeros(n)
            for i_, (a1, b1) in enumerate(sp): up = np.clip(.62 * (a1 - sp[i_ - 1][1]) if i_ else 1., .05, .13); dn = np.clip(.62 * (sp[i_ + 1][0] - b1) if i_ + 1 < len(sp) else 1., .05, .11); W = np.maximum(W, window(T, [(a1, b1)], up, dn))
           
            s.goals[:, f] = g; s.w[:, f] = W; ctr += g * W[:, None]; cw += W
        if along: s.W = s.neck.rock(s.W, s.vib, F, a, b, u)
        else: ctr = np.where(cw[:, None] > 1e-3, ctr / np.maximum(cw, 1e-3)[:, None], s.W[:, :3, 3]); s.W = s.W.copy(); s.W[:, :3, 3] = ctr + mv(R, s.W[:, :3, 3] - ctr); s.W[:, :3, :3] = R @ s.W[:, :3, :3]
        if hasattr(s.neck, 'clear'): s.W = s.neck.clear(T, s.W, Q0, s.w.max(1))          # the bowed ones (strings.Board)
        elif getattr(st, 'shift_lift', 0): far = np.linalg.norm(B[b] - B[a], axis=1); s.W[:, 2, 3] += st.shift_lift * np.minimum(.012 * I.scale, .12 * far) * (4 * u * (1 - u)) * (1 + np.clip(va.each(ev, 'lift', va.st.lift) - 1, -.25, np.clip((dur - .10) / .20, 0, .9))[j] if hand else 1.)          # a hand on its way eases off the neck
        if s.neck.kind == 'fretted': s.W = handshape.clear(s.neck, s.W, Q0, 4 * u * (1 - u), handshape.near(s.vib)); s.W = handshape.give(rig, T, s.W, [(e['t'], len(e['notes']) > 1 or any('accent' in m for m in e['src'])) for e in ev])
        nz = np.array([0, 0, 1.]); hs = np.array([s.neck.height(p) for _, p in spec]); top = hs[a] * (1 - u) + hs[b] * u; c0 = np.zeros((n, 3)); c0[:, 2] = top; rock = y if along else lat; ft = ik.apply(F.M, ik.finger_fk(rig, 'L', 1, F.Q[:, 0])[0][:, 3])
        if hand: Q0 = va.fingers('L', Q0.copy()); s.W, s.thumb, s.free = va.fretting(s, F, Q0, ft[a] * (1 - u)[:, None] + ft[b] * u[:, None], c0)
        iW = ik.inv(s.W)
        for f in range(1, 5):
            g = s.goals[:, f] + rock * (vf[:, f - 1] * vb.tip * I.scale)[:, None]; w = s.w[:, f]; hv = rig.rad['L', f + 1] + .0055 * I.scale * (1 - w) - .003
            Q[:, f], e = ik.solve_finger(rig, 'L', f + 1, ik.apply(iW, g), handshape.firm(w) if s.neck.kind == 'fretted' else w, Q0[:, f], clear=(ik.apply(iW, c0), mv(iW[:, :3, :3], nz), hv)); s.err[f] = np.where(w > .999, e, 0)
            for a_, b_, L, k in s.press[f]: s.err[f] = s.err[f] + (sh(f, L) if len(L) > 1 else 0.) * ((T >= a_ - st.shift_lead) & (T <= b_) & (w > .999))
        # the thumb stays on the back of the neck while the hand slides
        g = s.thumb if hand else ft[a] * (1 - u)[:, None] + ft[b] * u[:, None]; Q[:, 0], e = ik.solve_finger(rig, 'L', 1, ik.apply(iW, g), (.9 * (1 - 4 * u * (1 - u)) if along else .5 * np.ones(n)), Q0[:, 0]); s.err[0] = e; s.Q = Q; s.t = t
        s.stop = np.zeros((n, I.meta['strings']), 'i2' if isinstance(ev[0]['notes'][0][1], int) else 'f4')
        for f in range(1, 5):
            for a_, b_, L, k in s.press[f]:
                for q, fr in L: m = (T >= a_ - st.shift_lead) & (T <= b_ + .01); s.stop[m, q - 1] = np.maximum(s.stop[m, q - 1], fr)
        s.contact = ik.apply(s.W, np.mean([ik.finger_fk(rig, 'L', f, Q[:, f - 1])[0][:, 3] for f in (2, 3, 4)], 0))          # always the fingertips, also over open strings: cameras aim here


# ---------------------------------------------------------------- the picking hand
class Picking:
    """the right hand of a pick player: the pick's path over the strings, the hand turning about its wrist, the arm taking the big strokes"""
    def __init__(s, rig, I, G, notes, T, st, pick, pole=(-.75, .35, -.55), key=''):
        s.rig, s.I = rig, I; sc = I.scale; a = lambda *q: np.array(I.at(*q)); ns = I.meta['strings']; n = len(T); root = I.root.matrix_world.copy()
        from mathutils import Matrix
        I.root.matrix_world = Matrix(); L = I.meta['scale_length']; s.field = hands.Field.of(I, (-.24 * sc, -.24 * sc, -.08 * sc), (.22 * sc, .34 * sc, .14 * sc), .006 * max(.7, sc)); I.root.matrix_world = root
        sh = (np.linalg.inv(G) @ np.r_[rig.head('upperarm01.R'), 1])[:3]; s.pole = np.array(pole); ip = G[:3, :3].T @ nrm(s.pole)
        # one posture for each string, muted near the bridge and open further up
        tip = np.array(pick.at('tip'))[:3, 3]; pos = (.036, .082)
        F, s.PM = handshape.picking(rig, pick, lambda k, y: a('pluck', k, y * sc), ns, pos, s.field, sh, ip); s.fit, s.ns = F, ns
        # the hand holds the pick the same way all the time: the mean grip
        H = ik.inv(F.M) @ s.PM; h = H[ns + 2]; s.Q1 = F.Q[ns + 2]; s.H = h; Wk = s.PM @ np.linalg.inv(h); s.Wk = Wk
        X = np.array([[a('pluck', k, pos[m] * sc)[:3, 3] for k in range(1, ns + 1)] for m in range(2)]); sp = abs(X[1, 0, 0] - X[1, 1, 0])
        ev = chords([q for q in notes if q.get('from') is None], .03); va = handshape.Again(rig.name, T, notes); vs = va.st; along = (X[1, 0] - X[0, 0]) / (pos[1] - pos[0]); place = va.place(ev, X, along, sc); zd, zh, zl, zf = va.each(ev, 'depth', vs.depth), va.each(ev, 'height', vs.height), va.each(ev, 'loop', vs.height), va.each(ev, 'flourish', vs.height); place[0], zd[0], zh[0] = 0., 1., 1.; last_of = va.last(ev); s.chordal = np.mean([len(g) > 1 for g in ev]); K = []; s.hits = []; pmk = []; share = []; lastdir = 1
        rest = np.array([X[1, 2, 0], X[1, 2, 1], X[1, 2, 2] + .016 * sc]); K.append((T[0] - 2, rest)); last = None
        for i, g in enumerate(ev):
            d = 1 if g[0].get('down', True) else -1; st_ = sorted((q['string'] for q in g), reverse=d > 0); t1, t2 = min(q['t'] for q in g), max(q['t'] for q in g); m = 0 if g[0].get('pm') or g[0].get('dead') else 1; nx = min(q['t'] for q in ev[i + 1]) if i + 1 < len(ev) else 1e9; pv = max(q['t'] for q in ev[i - 1]) if i else -1e9; ch = len(g) > 1; ac = any('accent' in q for q in g)
            amp = (st.pick_travel_chord if ch else st.pick_travel_accent if ac else st.pick_travel if m else st.pick_travel_mute) * sc; amp = amp * (np.clip(1.6 * zd[i] - .6, .5, 1.) if ch else zd[i]); A, B = X[m, st_[0] - 1] + place[i], X[m, st_[-1] - 1] + place[i]; pre = min(st.before * (1.6 if ch else 1), .40 * (t1 - pv)); aft = min(st.chord_after if ch else st.after, .40 * (nx - t2)); room = min(1., (nx - t2) / .25); a0 = min(amp, sp * .75) if ch else min(amp * .8, sp * .62); a1 = amp * (.55 + .45 * room) if ch else min(amp, sp * .7)
            e = np.array([d, 0, 0.]); P0, P1 = A - e * a0 + [0, 0, -.0010], B + e * a1 + [0, 0, -.0006 if not ch else .010 * sc * room * zh[i]]; tm = .5 * (t1 + t2); hw = max(.5 * (t2 - t1), .006 if not ch else .012)
            if last is not None and t1 - pv > 1.2: K.append((pv + min(.9, .5 * (t1 - pv)), last[1] * .4 + rest * .6)); 
            if t1 - pv > .5: K.append((t1 - pre - .16, P0 + [0, 0, .012 * sc * zh[i]]))
            elif last is not None and (P0[0] - last[1][0]) * d < 0: tb = .5 * (pv + last[2] + t1 - pre); K.append((tb, .5 * (P0 + last[1]) + np.array([0, 0, st.return_height * sc * (1.6 if ch else 1) * zh[i]])))
            elif last is not None and t1 - pre - pv - last[2] > .05: K.append((.5 * (pv + last[2] + t1 - pre), .5 * (P0 + last[1]) + np.array([0, 0, vs.loop * va.lead[1] * sc * zl[i] * min(1., (t1 - pv) / .4)])))          # between two strokes the pick rises, never as high as the last time
            K += [(t1 - pre, P0), (tm - hw, A), (tm + hw, B if ch else B + e * .0005), (t2 + aft, P1)]; far = zf[i] * (1.5 if last_of[i] else 1.) * sc; K += [(t2 + aft + .5 * vs.after, P1 + e * (vs.flourish[0] * far * (not ch)) + [0, 0, vs.flourish[1] * far * (1.3 if ch else 1.)])] if vs.after + .30 < nx - t2 < 1e8 and nx - t2 - aft > .45 else []; last = (t2, P1, aft); s.hits.append((tm, A if not ch else .5 * (A + B))); pmk += [(t1 - pre, float(m)), (t2 + aft * .5, float(m))]; share += [(t1 - pre, 1. if ch else 0.), (t2 + aft, 1. if ch else 0.)]
        end = max((q['end'] for q in notes), default=0); K.append((max(end, last[0] + last[2] + .5), last[1] + [0, 0, .006 * sc])); K.append((max(end, last[0] + last[2] + .5) + .8, rest)); K = [k for i, k in enumerate(sorted(K, key=lambda q: q[0])) ]
        K = [k for i, k in enumerate(K) if i == 0 or k[0] - K[i - 1][0] > 1e-4]; s.tip = p = through(T, K); mu = 1 - path(T, pmk); big = path(T, share)
        # the wrist: from the postures of the strings around the pick (continuous in x), the rest by turning the hand about the wrist
        base = smooth(np.interp(p[:, 0], X[1, ::-1, 0], np.arange(ns, 0, -1.)), .16); base = np.clip(base, 1, ns); i = np.clip(np.floor(base).astype(int), 1, ns - 1); fr = base - i; o = np.array(0)
        w1 = ik.mixm(Wk[ns + i - 1], Wk[ns + i], fr); w0 = ik.mixm(Wk[i - 1], Wk[i], fr); W = ik.mixm(w1, w0, smooth(mu, .06)); W[:, :3, 3] += va.slow; tp = (h @ np.r_[tip, 1])[:3]; cur = ik.apply(W, np.broadcast_to(tp, (n, 3))); d = p - cur; lam = st.wrist_share * (1 - big) + st.wrist_share_chord * big; lam = smooth(lam, .05)[:, None] * (1 + vs.share * va.v.bar('pick arm'))[:, None]
        W = W.copy(); W[:, :3, 3] += d * (1 - lam); c = W[:, :3, 3]; v0 = ik.apply(W, np.broadcast_to(tp, (n, 3))) - c; v1 = p - c; W[:, :3, :3] = ik.swing(v0, v1) @ W[:, :3, :3]; W[:, :3, 3] = p - mv(W[:, :3, :3], np.broadcast_to(tp, (n, 3))); s.Q = va.fingers('R', np.broadcast_to(s.Q1, (n, 5, 4)).copy(), (3, 4)); W, s.free = va.picking(s, W, p); s.W = W; s.tool = W @ h; s.base = base


class Plucking:
    """fingers on the strings: nylon guitar (thumb on the basses, i m a on the treble strings) or bass guitar (index and middle in turn, the thumb resting on the pickup).
    The hand stays almost still (ny-l); every finger prepares on its string, pulls through at the note, and opens again above it while the next one plays (ny-r, eb-f)"""
    def __init__(s, rig, I, G, notes, T, st, bass=False, pole=(-.75, .35, -.55)):
        s.rig, s.I = rig, I; sc = I.scale; a = lambda *q: np.array(I.at(*q)); ns = I.meta['strings']; n = len(T); root = I.root.matrix_world.copy(); X, Y, Z = np.eye(3)
        from mathutils import Matrix
        I.root.matrix_world = Matrix(); s.field = hands.Field.of(I, (-.24 * sc, -.24 * sc, -.13 * sc), (.22 * sc, .40 * sc, .16 * sc), .006 * max(.7, sc)); I.root.matrix_world = root
        sh = (np.linalg.inv(G) @ np.r_[rig.head('upperarm01.R'), 1])[:3]; s.pole = np.array(pole); ip = G[:3, :3].T @ nrm(s.pole); s.X = np.array([a('pluck', k, st.place * sc)[:3, 3] for k in range(1, ns + 1)]); r = [rig.rad['R', f] for f in range(1, 6)]; F = rig.meta['arm'][1]
        hand = s.hand = sum(np.linalg.norm(rig.finger_base('R', f)[0][:3, 3] - rig.finger_base('R', f + 1)[0][:3, 3]) for f in (2, 3, 4)) + r[2]                  # the hand's width
        # along the string each finger has its own place, one finger's width from the next: index nearest the neck
        gap = lambda i, j: st.apart * (r[i] + r[j]); s.y = {1: .5 * gap(1, 2), 2: -.5 * gap(1, 2)} if bass else {1: gap(1, 2), 2: 0., 3: -gap(2, 3)}; s.y[0] = s.y[1] + .75 * gap(0, 1); rest = np.array([-.036 * sc, .176 * sc, s.X[ns - 1, 2] - .0065 * sc])          # the upper edge of the pickup nearer the neck
        def touch(f, k, up=0.):                                         # the ball of finger f just on string k: fingers from above and from the far side, the thumb from the near side
            side = np.array([-.62, 0, .78]) if f == 0 else np.array([.55, 0, .84]); return s.X[k - 1] + side * (r[f] + I.meta['string_r'][k - 1] * .5 + up) + Y * s.y.get(f, 0.)
        s.touch = touch; va = handshape.Again(rig.name, T, notes); vs = va.st; ev = chords(notes, .02); zh, zf = va.each(ev, 'height', vs.height), va.each(ev, 'depth', vs.depth); slow = va.drift(Y * sc, vs.along_bass if bass else vs.along_nylon); at = lambda q: np.array([np.interp(q, T, slow[:, c]) for c in range(3)]); lastf = 2; al = []
        for g in ev:                                                     # a finger for every note
            t0 = g[0]['t']
            if bass: k = g[0]['string']; f = 3 - lastf if al and t0 - al[-1][0] < st.again else 1; lastf = f; al.append((t0, {f: k}))
            else:
                L = sorted((q['string'] for q in g), reverse=True); m = {}
                for k in L:
                    f = 0 if k >= 5 or (k == 4 and (len(L) > 1 or not al or al[-1][1].get(1) != 4) and L[0] == 4) else {4: 1, 3: 1, 2: 2, 1: 3}[k]
                    while f in m: f += 1
                    m[f] = k
                if len(m) == 1 and al and list(m)[0] > 0 and list(m)[0] in al[-1][1] and t0 - al[-1][0] < .3: f, k = list(m.items())[0]; m = {f - 1 if f > 1 else 2: k}
                al.append((t0, m))
        s.al = al; t = np.array([q[0] for q in al])
        spec = list(range(1, ns + 1)) if bass else [0]; goal, w = [], []
        for k in spec:
            g = np.zeros((5, 3)); q = np.zeros(5)
            if bass: g[1], g[2] = touch(1, k, .001), touch(2, k, .001); q[1] = q[2] = 1.; g[0] = rest + np.array([-.55, 0, .83]) * r[0]; q[0] = .8
            else:
                for f, kk in ((0, 5), (1, 3), (2, 2), (3, 1)): g[f] = touch(f, kk, .001); q[f] = 1.
            goal.append(g); w.append(q)
        fit = s.fit = handshape.plucking(rig, goal, w, bass, s.field, sh, ip)
        if bass: kk = np.array([list(m.values())[0] for _, m in al]); dur = np.minimum(.16, .7 * np.r_[1, np.diff(t)]); i, j, u = moves(T, t, st.before * .6, dur, n); W = ik.mixm(fit.M[kk[i] - 1], fit.M[kk[j] - 1], u); Q0 = fit.Q[kk[i] - 1] * (1 - u)[:, None, None] + fit.Q[kk[j] - 1] * u[:, None, None]
        else: W = np.broadcast_to(fit.M[0], (n, 4, 4)).copy(); Q0 = np.broadcast_to(fit.Q[0], (n, 5, 4)).copy()
        # the little the wrist does: across the strings with the line (from basses to trebles), along them slowly with the phrase
        lvl = np.array([np.mean(list(m.values())) for _, m in al]); x = smooth(np.interp(T, t, lvl), st.wrist_time); y = noise(T, 2.3, rig.name, 'pluck'); on = window(T, [(t[0] - .5, t[-1] + .5)], .6); sp = lambda v: v / max(1e-6, np.ptp(np.percentile(v[on > .5], [10, 90]))); W[:, :3, 3] += np.outer(-sp(x - x[on > .5].mean()) * on * st.wrist_across * F, X) + np.outer(sp(y) * on * st.wrist_along * F, Y)
        if len(t) > 1: tap = path(T, [q for a_, b_ in zip(t, np.r_[t[1:], t[-1] + 9]) for q in ((a_, 0.), (a_ + .06, 1.), (a_ + max(.10, min(.30, .8 * (b_ - a_))), 0.))]); W[:, 2, 3] += smooth(tap * (1 + .6 * va.v.stroke('give')), .02) * st.wrist_give * F
        W = W.copy(); W[:, :3, 3] += slow; Q0 = va.fingers('R', Q0.copy(), (3, 4) if bass else (4,)); W, s.free = va.plucking(s, W, Q0, s.X.mean(0))
        near = lambda q: int(np.argmin(np.abs(t - q))); Q = Q0.copy(); s.err = {}; s.tips = {}; act = np.zeros(n); jobs = []
        for f in range(5):
            N = [(q, m[f]) for q, m in al if f in m]
            if bass and f == 0: g = np.broadcast_to(np.array(goal)[0, 0], (n, 3)); s.tips[0] = g; jobs.append((0, g, np.full(n, .95), T[(T > t[0]) & (T < t[-1])][::30])); continue
            if not N: continue
            keys = []; sp_ = []; fl = (st.thumb_travel if f == 0 else st.finger_travel) * hand
            for i, (q, k) in enumerate(N):
                nx = N[i + 1][0] if i + 1 < len(N) else 1e9; pv = N[i - 1][0] if i else -1e9; P = touch(f, k) + at(q); c = near(q); b = min(st.before, .40 * (q - pv)); e_ = min(st.after, .30 * (nx - q)); up = P + (np.array([-.15, .1, .75]) if f == 0 else np.array([.12, 0, .75])) * fl * zh[c]
                if bass and k < ns: away = touch(f, k + 1) + at(q)                                                        # comes to rest on the next string
                else: away = P + (np.array([.72, .55, .42]) if f == 0 else np.array([-.85, 0, .52])) * fl * zf[c]         # the thumb goes on past the strings toward the neck, a finger curls into the palm
                keys += [(q - b, up), (q - min(.02, .3 * b), P), (q, P + [0, 0, -.0008]), (q + e_, away), (q + min(2 * e_ + .03, .55 * (nx - q)), away)]; sp_.append((q - b, q + e_)); act = np.maximum(act, np.exp(-np.clip(T - q, 0, None) / .12) * ease((T - q + .05) / .06) * (f > 0))
                if nx - q > .45: keys.append((q + 3 * e_ + .14, up))
            keys = [k_ for i_, k_ in enumerate(keys) if i_ == 0 or k_[0] > keys[i_ - 1][0] + 1e-4]; g = path(T, keys); s.tips[f] = g; jobs.append((f, g, window(T, sp_, .10, .22), np.array([q for q, _ in N])))
        hold, gos = (.35, 3) if bass else (style.of('shape_pluck').hold, 7)
        for go in range(gos):                                                 # where a finger can't quite reach, the wrist gives way a little
            iW = ik.inv(W); off, wt = np.zeros((n, 3)), np.full(n, .05)
            for f, g, w_, tt in jobs: Q[:, f], e = ik.solve_finger(rig, 'R', f + 1, ik.apply(iW, g), np.maximum(w_, hold), Q0[:, f], iters=12); s.err[f] = (tt, np.interp(tt, T, e)); v = g - ik.apply(W, ik.finger_fk(rig, 'R', f + 1, Q[:, f])[0][:, 3]); k_ = w_ ** 4 * (1. if f or not bass else .4); off += v * k_[:, None]; wt += k_
            if go < gos - 1: W[:, :3, 3] += 1.2 * smooth(off, .06) / smooth(wt, .06)[:, None]
        s.W = W
        idle = [f for f in range(1, 5) if f not in s.tips]                  # fingers without a string follow the others a little
        for f in idle: Q[:, f, 1] += np.radians(st.follow) * smooth(act, .03); Q[:, f, 2] += np.radians(st.follow * 1.2) * smooth(act, .04)
        s.Q = Q; s.hits = [(q, s.X[list(m.values())[0] - 1]) for q, m in al]
