"""finger.py - fingerings for the medley's piano, organ and strings, and hands for the drums: the cheapest path through all of each part.
Writes build/xmas-overlay/fingering.json: part -> [{t, midi, finger, (string 1 = highest, semis, pos) | hand}], in perf.json's note order; and prints what stays awkward."""
import json, itertools, collections, sys
sys.argv = sys.argv[:1]; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): import audit as A
P, nm, where = A.P, A.nm, A.where; OUT = {}
# ---- keyboard: Parncutt et al. 1997's finger spans (semitones): practical, comfortable, relaxed
SP = {(1, 2): (-5, -3, 1, 5, 8, 10), (1, 3): (-4, -2, 3, 7, 10, 12), (1, 4): (-3, -1, 5, 9, 12, 14), (1, 5): (-1, 1, 7, 10, 13, 15), (2, 3): (1, 1, 1, 2, 3, 5), (2, 4): (1, 1, 3, 4, 5, 7), (2, 5): (2, 2, 5, 6, 8, 10), (3, 4): (1, 1, 1, 2, 2, 4), (3, 5): (1, 1, 3, 4, 5, 7), (4, 5): (1, 1, 1, 2, 3, 5)}
def span(a, b, d):
    """a, b fingers, d = semitones from a to b, for the right hand"""
    if a == b: return 0 if d == 0 else 4 + abs(d)
    if a > b: a, b, d = b, a, -d
    lp, lc, lr, hr, hc, hp = SP[a, b]; return 2 * max(0, lr - d, d - hr) + 4 * max(0, lc - d, d - hc) + 20 * max(0, lp - d, d - hp)
BLACK = {1, 3, 6, 8, 10}
def keys(part, hand):
    C = A.chords([n for n in P[part] if n.get('hand') == hand and not n.get('skip')]); sg = 1 if hand == 'R' else -1; st = []
    for c in C:
        c.sort(key=lambda n: sg * n['midi']); o = []
        for f in itertools.combinations(range(1, 6), len(c)):
            v = sum(span(f[i], f[j], sg * (c[j]['midi'] - c[i]['midi'])) for i in range(len(c)) for j in range(i + 1, len(c))); v += sum(1.5 for x, n in zip(f, c) if x in (1, 5) and n['midi'] % 12 in BLACK and len(c) == 1) + sum(.5 for x in f if x == 4); o.append((f, v))
        st.append(o)
    best = [{f: (v, None) for f, v in st[0]}]
    for i in range(1, len(C)):
        dt = C[i][0]['t'] - C[i - 1][0]['t']; w = min(1, .3 / dt) if dt > 0 else 1; row = {}       # time to move the hand makes it cheap
        for f, v in st[i]:
            row[f] = min((b + v + w * sum(span(x, y, sg * (n['midi'] - m['midi'])) for x, m in zip(g, C[i - 1]) for y, n in zip(f, c_)) / (len(g) * len(f)), g) for g, (b, _) in best[-1].items() for c_ in [C[i]])
        best.append(row)
    f = min(best[-1], key=lambda k: best[-1][k][0]); path = [f]
    for row in reversed(best[1:]): path.append(row[path[-1]][1])
    path.reverse(); hard = []; mv = 0
    for i, (c, f) in enumerate(zip(C, path)):
        for x, n in zip(f, c): n['_f'] = x
        v = max((span(f[a], f[b], sg * (c[b]['midi'] - c[a]['midi'])) for a in range(len(c)) for b in range(a + 1, len(c))), default=0)
        if v >= 20: hard.append(f"{where(c[0])} stretch {[(nm(n['midi']), n['_f']) for n in c]}")
        if i:
            thumb = lambda c, f: sg * c[0]['midi'] - 1.7 * (f[0] - 1); d = abs(thumb(c, f) - thumb(C[i - 1], path[i - 1])); dt = c[0]['t'] - C[i - 1][0]['t']; mv += d > 3
            if d > 7 and d / dt > 45: hard.append(f"{where(c[0])} hand moves {d:.0f} semitones in {dt * 1000:.0f} ms")
    print(f'{part} {hand}: {len(C)} strokes, hand moves {mv} times, awkward {len(hard)}'); [print('    ', x) for x in hard[:12]]
for p, H in (('piano', 'LR'), ('organ', 'LR')):
    for h in H: keys(p, h)
    ls = [n for n in P[p] if n.get('hand') == 'L']; hit = [f"{where(n)} {nm(n['midi'])}" for n in P[p] if n.get('hand') == 'R' and any(abs(n['t'] - m['t']) < .03 and m['midi'] >= n['midi'] for m in ls)]; print(f'  {p}: hands crossing or on one key {len(hit)}', hit[:6])
    if p == 'organ':       # heel and toe, left foot for the lower half
        F = [n for n in P[p] if n.get('hand') == 'P']; last = None
        for a, b in zip([None] + F, F): b['_f'] = 'R' if a and b['midi'] > a['midi'] and a['_f'] == 'L' else 'L' if a and b['midi'] < a['midi'] and a['_f'] == 'R' else ('L' if b['midi'] < 44 else 'R') if not a else a['_f']
        print('  organ pedals: fastest gap', round(min(b['t'] - a['t'] for a, b in zip(F, F[1:])), 2), 's')
    OUT[p] = [dict(t=n['t'], midi=n['midi'], hand=n.get('hand'), finger=n.get('_f')) for n in P[p]]
# ---- strings: h = where the first finger lies, in semitones above the open string; finger -> what it reaches from there
VN = {1: (-1, 0), 2: (1, 2), 3: (3, 4), 4: (5, 4)}; VH = {1: (0,), 2: (1, 2), 3: (3, 2), 4: (4, 5)}
def frames(p, h):
    if p in ('violin1', 'violin2', 'viola'): return VN if h < 12 else VH
    if p in ('cello', 'solo_cello'): return {1: (0,), 2: (1, 2), 3: (2, 3), 4: (3, 4)} if h < 9 else {0: (-2,), 1: (0,), 2: (1, 2), 3: (3, 4)}
    return {1: (0,), 2: (1,), 4: (2,)} if h < 10 else {0: (-2,), 1: (0,), 2: (1, 2), 3: (3,)}
POS = {'v': [(0, '½'), (2, 'I'), (4, 'II'), (6, 'III'), (7, 'IV'), (9, 'V'), (11, 'VI'), (13, 'VII'), (14, 'VIII'), (16, 'IX'), (99, 'X+')], 'c': [(1, '½'), (2, 'I'), (4, 'II'), (6, 'III'), (8, 'IV'), (99, 'thumb')], 'b': [(1, '½'), (2, 'I'), (4, 'II'), (6, 'III'), (7, 'IV'), (9, 'V'), (99, 'thumb')]}
def bowed(p):
    O, L = A.OPEN[p], A.LEN[p]; kind = 'v' if p[0] == 'v' else 'c' if 'cello' in p else 'b'; top = {'v': 24, 'c': 22, 'b': 19}[kind]; mm = lambda x: L * (1 - 2 ** (-x / 12)); C = A.chords(P[p], .045); st = []
    def one(m, long):
        for s, o in enumerate(O):
            x = m - o
            if x == 0: yield (s, 0, None, 0), (2.5 if long else .6)       # an open string cannot vibrate
            if x <= 0 or x > top: continue
            for h in range(1, top):
                for f, R in frames(p, h).items():
                    for k, r in enumerate(R):
                        if h + r == x: yield (s, f, h, x), (.8 * k + .18 * max(0, h - 2) + (.35 * s if x > 7 else 0) + (.4 if f == 4 else 0) + (1 if f == 0 else 0) + (.5 if h % 1 else 0) + (.3 * abs(h - 2) if h < 2 else 0) + (3 if s == 3 and x > 7 else 0))
    seen, st = set(), []
    for c in C:
        ms = sorted({n['midi'] for n in c}, reverse=True); lg = max(n['end'] - n['t'] for n in c) > .7; S = [list(one(m, lg)) for m in ms]
        o = [((q[0][0],), q[0][1] ) for q in [(z,) for z in S[0]]] if len(ms) == 1 else [((a, b), u + v) for a, u in S[0] for b, v in S[1] if b[0] == a[0] + 1 and (a[2] is None or b[2] is None or a[2] == b[2]) and (a[1] != b[1] or a[1] == 0 or a[3] == b[3])]
        assert o, (p, c); st.append(o)
    where_h = lambda q: next((z[2] for z in q if z[2] is not None), None)
    best = [{(q, where_h(q)): (v, None) for q, v in st[0]}]
    for i in range(1, len(C)):
        dt = max(.05, C[i][0]['t'] - C[i - 1][0]['t']); row = {}
        for q, v in st[i]:
            h = where_h(q); 
            for (g, h0), (b, _) in best[-1].items():
                hh = h if h is not None else h0; sh = abs(mm(h) - mm(h0)) if h is not None and h0 is not None else 0
                w = b + v + (1.2 + sh / 28 * min(3, max(.4, .35 / dt)) if sh else 0) + .5 * abs(q[0][0] - g[0][0]) * (1 if abs(q[0][0] - g[0][0]) < 2 else 2.5)
                if len(q) == len(g) == 1 and q[0][1] == g[0][1] and q[0][1] and q[0][3] != g[0][3]: w += 1.5       # the same finger slides
                if len(q) == len(g) == 1 and q[0][1] == g[0][1] and q[0][1] and q[0][3] == g[0][3] and q[0][0] != g[0][0]: w += 1
                k = (q, hh)
                if k not in row or w < row[k][0]: row[k] = (w, (g, h0))
        best.append(row)
    k = min(best[-1], key=lambda k: best[-1][k][0]); path = [k]
    for row in reversed(best[1:]): path.append(row[path[-1]][1])
    path.reverse(); hard = []; shifts = 0; pos = collections.Counter(); name = lambda h: next(s for z, s in POS[kind] if h <= z); skipx = []
    for i, (c, (q, h)) in enumerate(zip(C, path)):
        ms = sorted({n['midi'] for n in c}, reverse=True); at = dict(zip(ms, q)); pos[name(h) if h is not None else 'open'] += 1
        for n in c: z = at[n['midi']]; n['_s'] = dict(string=z[0] + 1, finger=z[1] if z[2] is not None else 0, thumb=z[1] == 0 and z[2] is not None, semis=z[3], pos=name(z[2]) if z[2] is not None else 'open')
        if i:
            g, h0 = path[i - 1]; dt = c[0]['t'] - C[i - 1][0]['t']
            if h is not None and h0 is not None and h != h0:
                d = abs(mm(h) - mm(h0)); shifts += 1; gap = c[0]['t'] - max(n['end'] for n in C[i - 1])
                if d / dt > {'v': 500, 'c': 900, 'b': 1100}[kind]: hard.append(f"{where(c[0])} {nm(ms[0])}: shift {name(h0)} to {name(h)}, {d:.0f} mm in {dt * 1000:.0f} ms")
            if abs(q[0][0] - g[0][0]) > 1 and dt < .25: skipx.append(where(c[0]))
    print(f'{p}: {len(C)} strokes, {shifts} shifts, positions {dict(pos.most_common())}, quick string skips {len(skipx)}, awkward {len(hard)}'); [print('    ', x) for x in hard[:10]]
    OUT[p] = [dict(t=n['t'], midi=n['midi'], **n['_s']) for n in P[p]]
    for a, b in ((74.7, 77),(129.6, 134), (110.3, 116)):
        q = [n for n in P[p] if a <= n['t'] < b][:14]; print(f'     {a}s:', ' '.join(f"{nm(n['midi'])}:{'T' if n['_s']['thumb'] else n['_s']['finger']}/{'EADG'[n['_s']['string'] - 1] if p[:6] == 'violin' and p != 'viola' else n['_s']['string']}" for n in q))
for p in A.OPEN: bowed(p)
# ---- drums: two hands, by the cheapest path
XY = dict(hat=(-.55, .25), snare=(-.1, .2), tom1=(-.1, .6), tom2=(.2, .6), floor=(.5, .2), ride=(.65, .6), crash1=(-.45, .8), crash2=(.55, .9)); import copy, written; Q = copy.deepcopy(P); GIVEN = {(e['t'], e['what']) for e in written.apply(Q) if e['part'] == 'drums'}; C = [[n for n in c if n['what'] in XY and (n['t'], n['what']) not in GIVEN] for c in A.chords(P['drums'], .02)]; C = [c for c in C if c]; START = ((None, -9), (None, -9)); B = {START: (0, None, ())}; hist = []
for c in C:
    t = c[0]['t']; W = sorted({n['what'] for n in c}); row = {}
    for (l, r), (b, _, _) in B.items():
        for m in ([(a, z) for a in W for z in W if a != z] if len(W) > 1 else [(W[0], None), (None, W[0])]):
            v = b; now = []
            for (w0, t0), w, side in ((l, m[0], 0), (r, m[1], 1)):
                if w is None: now.append((w0, t0)); continue
                d = ((XY[w][0] - XY[w0][0]) ** 2 + (XY[w][1] - XY[w0][1]) ** 2) ** .5 if w0 else 0; need = .075 + .11 * d; dt = t - t0; v += 40 * max(0, need - dt) / need + .1 * d / max(dt, .05) + (.2 if side == 0 else 0); now.append((w, t))
            if m[0] and m[1] and XY[m[0]][0] > XY[m[1]][0]: v += .8
            v += 5 * (len(W) - 2 if len(W) > 2 else 0); k = tuple(now)
            if k not in row or v < row[k][0]: row[k] = (v, (l, r), m)
    row = dict(sorted(row.items(), key=lambda q: q[1][0])[:200]); hist.append(row); B = row
k = min(B, key=lambda k: B[k][0]); H = []
for row in reversed(hist): H.append(row[k][2]); k = row[k][1]
H.reverse(); last = {0: (None, -9), 1: (None, -9)}; bad = []; un = []
for c, m in zip(C, H):
    for side in (0, 1):
        if m[side]:
            w0, t0 = last[side]; d = ((XY[m[side]][0] - XY[w0][0]) ** 2 + (XY[m[side]][1] - XY[w0][1]) ** 2) ** .5 if w0 else 0; dt = c[0]['t'] - t0
            if dt < .075 + .11 * d: bad.append(f"{where(c[0])} {'LR'[side]} {w0} to {m[side]} in {dt * 1000:.0f} ms")
            last[side] = (m[side], c[0]['t'])
    x = {n['what'] for n in c} - set(m)
    if x: un.append(f'{where(c[0])} {[n["what"] for n in c]}: no hand for {sorted(x)}')
    for n in c: n['_h'] = 'L' if n['what'] == m[0] else 'R' if n['what'] == m[1] else None
print('drums: too quick for a hand', len(bad), bad[:12]); print('  no hand free', len(un), *un, sep='\n     ')
K = [n for n in P['drums'] if n['what'] == 'kick']; dbl = [n for a, n in zip(K, K[1:]) if n['t'] - a['t'] < .12]; print('  kick strokes needing the second pedal', len(dbl), 'of', len(K), '; hi-hat struck during them', sum(1 for n in P['drums'] if n['what'] == 'hat' and any(abs(n['t'] - k['t']) < .1 for k in dbl)))
OUT['drums'] = [dict(t=n['t'], what=n['what'], hand=n.get('_h')) for n in P['drums']]
(A.R / 'build/xmas-overlay/fingering.json').write_text(json.dumps(OUT))
