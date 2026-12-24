"""audit.py - can people play the medley? Reads the film's perf.json (final version) and lists what a real player could not do, or only with difficulty."""
import json, itertools, collections
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = json.loads((R / 'build/xmas-anim/perf.json').read_text()); P = D['parts']; NM = 'C C# D Eb E F F# G G# A Bb B'.split()
nm = lambda m: f'{NM[m % 12]}{m // 12 - 1}'; SEC = {s['name']: s['title'] for s in D['sections']}
where = lambda n: f"{n['t']:6.1f}s {n['sec']} b{n['bar'] + 1}"
def chords(N, w=.03):
    o = []
    for n in sorted(N, key=lambda n: n['t']):
        if o and n['t'] - o[-1][0]['t'] < w: o[-1].append(n)
        else: o.append([n])
    return o
def show(t, L, k=12): print(f'  {t}: {len(L)}'); [print('     ', x) for x in L[:k]]
def rate(C, k=8):       # fastest run of k strokes, strokes a second
    T = [c[0]['t'] for c in C]; b = max(((k - 1) / (T[i + k - 1] - T[i]), i) for i in range(len(T) - k + 1)) if len(T) >= k else (0, 0); return f'fastest {k} strokes {b[0]:.1f}/s at {where(C[b[1]][0])}'
mm = lambda f, L=650: L * (1 - 2 ** (-f / 12))
print('source', D['mix_name'], D['vox'])
for p, L in dict(rhythm=628, lead=628, mid=628, high=628, nylon=650, bass=864).items():
    N = P[p]; C = chords(N); print(f'\n== {p}: {len(N)} notes, frets {min(n["fret"] for n in N)}-{max(n["fret"] for n in N)}; {rate(C)}'); two = []; wide = []; fing = []; jump = []; pos = None; un = []
    for i, c in enumerate(C):
        S = [n['string'] for n in c]
        if len(set(S)) < len(S): two.append(where(c[0]) + ' ' + str([(n['string'], n['fret']) for n in c]))
        t = c[0]['t']; held = [n for n in N if n['t'] <= t + .03 and min(n['end'], n.get('stop', 1e9)) > t + .06 and not any(m['string'] == n['string'] and n['t'] + .03 < m['t'] <= t + .03 for m in N)]
        F = sorted((n['fret'], n['string']) for n in held if n['fret'] > 0)
        if F:
            sp = mm(F[-1][0], L) - mm(F[0][0], L); fr = F[-1][0] - F[0][0]; distinct = len({f for f, _ in F}); need = len(F) if len(F) <= 4 else distinct + sum(1 for f, g in itertools.groupby(F, key=lambda q: q[0]) if f != F[0][0] and len(list(g)) > 1)
            if sp > 115: wide.append(f'{where(c[0])} frets {[(s, f) for f, s in F]} {sp:.0f} mm, {fr} frets')
            if need > 4: fing.append(f'{where(c[0])} {F}')
            now = (F[0][0], F[-1][0])
            if pos:
                d = max(0, now[0] - pos[1] - 1, pos[0] - now[1] - 1) ; dt = t - pos[2]; mv = abs(mm(now[0], L) - mm(pos[0], L))
                if fr <= 5 and mv / max(dt, .02) > 1300 and mv > 90: jump.append(f'{where(c[0])} fret {pos[0]} to {now[0]} ({mv:.0f} mm) in {dt * 1000:.0f} ms')
            pos = (*now, t)
        if len(S) > 1 and p != 'nylon' and max(S) - min(S) + 1 != len(set(S)): un.append(where(c[0]) + ' strings ' + str(sorted(S)))
        if p == 'nylon' and len(c) > 4: un.append(where(c[0]) + f' {len(c)} notes at once')
    show('two notes on one string at once', two); show('reach over 115 mm (hard) ', wide, 20); show('more than four fingers', fing); show('very quick jumps', jump); show('strum skips a string' if p != 'nylon' else 'more than 4 plucks', un, 5)
print('\n== drums'); C = chords(P['drums'], .02); H = {'kick'}; over = [f"{where(c[0])} {[n['what'] for n in c]}" for c in C if len({n['what'] for n in c if n['what'] not in ('kick', 'foot')}) > 2]; show('more than two hands', over)
K = [[n] for n in P['drums'] if n['what'] == 'kick']; print('  kick', rate(K)); print('  hands', rate([[n for n in c if n['what'] != 'kick'] for c in C if any(n['what'] != 'kick' for n in c)]))
for w in ('ride', 'hat', 'snare', 'floor'): print('  ', w, rate([[n] for n in P['drums'] if n['what'] == w]))
RNG = dict(violin1=(55, 100), violin2=(55, 96), viola=(48, 88), cello=(36, 81), solo_cello=(36, 84), dbass=(28, 67)); OPEN = dict(violin1=(76, 69, 62, 55), violin2=(76, 69, 62, 55), viola=(69, 62, 55, 48), cello=(57, 50, 43, 36), solo_cello=(57, 50, 43, 36), dbass=(43, 38, 33, 28)); LEN = dict(violin1=328, violin2=328, viola=375, cello=690, solo_cello=690, dbass=1050)
SPAN = dict(violin1=95, violin2=95, viola=100, cello=135, solo_cello=135, dbass=130)
def stop_ok(p, ms):       # can one player stop these notes at once on neighbouring strings?
    ms = sorted(ms, reverse=True); O = OPEN[p]; b = 1e9
    for i in range(4 - len(ms) + 1):
        d = [m - O[i + j] for j, m in enumerate(ms)]
        if min(d) < 0: continue
        q = [LEN[p] * (1 - 2 ** (-x / 12)) for x in d if x]; b = min(b, max(q) - min(q) if q else 0)
    return b
for p in RNG:
    N = P[p]; C = chords(N, .045); lo, hi = min(n['midi'] for n in N), max(n['midi'] for n in N); print(f'\n== {p}: {nm(lo)}-{nm(hi)}; {rate(C)}; notes at once {dict(collections.Counter(len({n["midi"] for n in c}) for c in C))}; articulations {dict(collections.Counter(n["art"] for n in N))}')
    show('out of range', [f"{where(n)} {nm(n['midi'])}" for n in N if not RNG[p][0] <= n['midi'] <= RNG[p][1]]); bad = []
    for c in C:
        m = sorted({n['midi'] for n in c})
        if len(m) > 1 and stop_ok(p, m) > SPAN[p]: bad.append(f"{where(c[0])} {[nm(x) for x in m]}" + (' (fine divided between two)' if len(m) == 2 else ''))
    show('chords one player cannot stop', bad, 6); j = []
    for a, b in zip(C, C[1:]):
        x, y = max(n['midi'] for n in a), max(n['midi'] for n in b)
        if abs(x - y) > 14 and b[0]['t'] - a[0]['t'] < .2: j.append(f"{where(b[0])} {nm(x)} to {nm(y)} in {(b[0]['t'] - a[0]['t']) * 1000:.0f} ms")
    show('quick big leaps', j); lg = [f"{where(n)} {nm(n['midi'])} {n['end'] - n['t']:.1f}s" for n in N if n['end'] - n['t'] > 7]; show('bows over 7 s', lg, 4)
for p in ('piano', 'organ'):
    print(f'\n== {p}: hands {collections.Counter(n.get("hand") for n in P[p])}, skip {sum(1 for n in P[p] if n.get("skip"))}, {nm(min(n["midi"] for n in P[p]))}-{nm(max(n["midi"] for n in P[p]))}')
    for h in sorted({n.get('hand', '?') for n in P[p]}):
        C = chords([n for n in P[p] if n.get('hand', '?') == h]); print(' ', h, rate(C)); w = []; five = []; j = []; rep = []
        for a, c in zip([None] + C, C):
            m = sorted(n['midi'] for n in c); s = m[-1] - m[0]
            if s > 14: w.append(f'{where(c[0])} {[nm(x) for x in m]} = {s} semitones' + (' SKIP' if any(n.get('skip') for n in c) else ''))
            if len(m) > 5: five.append(f'{where(c[0])} {[nm(x) for x in m]}')
            if a:
                q = sorted(n['midi'] for n in a); dt = c[0]['t'] - a[0]['t']; mv = abs(sum(m) / len(m) - sum(q) / len(q))
                if mv > 12 and mv / dt > 60: j.append(f'{where(c[0])} {mv:.0f} semitones in {dt * 1000:.0f} ms')
                if set(q) & set(m) and dt < .11: rep.append(f'{where(c[0])} {dt * 1000:.0f} ms')
        show('span over a ninth', w, 14); show('more than five notes', five); show('quick jumps', j); show('repeats under 110 ms', rep)
print('\n== mallets')
for p, r in dict(glock=(67, 108), chimes=(60, 77)).items():
    C = chords(P[p]); print(f"  {p}: {nm(min(n['midi'] for n in P[p]))}-{nm(max(n['midi'] for n in P[p]))} usual instrument {nm(r[0])}-{nm(r[1])}; notes at once {dict(collections.Counter(len(c) for c in C))}; {rate(C)}"); show('out of range', sorted({nm(n['midi']) for n in P[p] if not r[0] <= n['midi'] <= r[1]}))
C = chords(P['timpani']); print('  timpani pitches', collections.Counter(nm(n['midi']) for n in P['timpani']), 'range D2-A3;', rate(C), dict(collections.Counter(len(c) for c in C))); print('  sleigh', rate(chords(P['sleigh'])))
print('\n== choir')
for p, r in dict(choir_s=(60, 81), choir_a=(53, 74), choir_t=(48, 69), choir_b=(40, 64)).items():
    N = sorted(P[p], key=lambda n: n['t']); print(f"  {p}: {nm(min(n['midi'] for n in N))}-{nm(max(n['midi'] for n in N))} usual {nm(r[0])}-{nm(r[1])}; notes at once {dict(collections.Counter(len(c) for c in chords(N)))}; {rate(chords(N), 5)}"); show('out of range', [f"{where(n)} {nm(n['midi'])} {n['end'] - n['t']:.1f}s" for n in N if not r[0] <= n['midi'] <= r[1]], 8)
    st = N[0]['t']; e = N[0]['end']; ph = []
    for n in N[1:]:
        if n['t'] - e > .12: ph.append((e - st, st)); st = n['t']
        e = max(e, n['end'])
    ph.append((e - st, st)); show('without a breath over 12 s', [f'{b:.1f}s: {a:.1f} s long' for a, b in ph if a > 12]); show('single notes over 10 s', [f"{where(n)} {n['end'] - n['t']:.1f}s" for n in N if n['end'] - n['t'] > 10])
