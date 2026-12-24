"""A Christmas medley in E: God Rest Ye Merry, Gentlemen / Shchedryk (Leontovych, 1916) / Greensleeves / Joy to the World (Mason, 1839). Our own arrangement.
python medley.py song  -> build/xmas/band.rock (the rock band's part)       python medley.py mix -> renders the rest and mixes it with the band stems"""
from xlib import *
import re
NAMES = dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11)
def ly(text, start, tr=0):
    """LilyPond \\relative melody -> [(midi or None, quarters)], ties joined"""
    prev, dur, out, tie = start, 1., [], False
    for w in text.replace('|', ' ').replace('(', ' ').replace(')', ' ').split():
        m = re.fullmatch(r"([a-gr])((?:is|es|s)?)([',]*)(\d*)(\.*)(~?)", w); assert m, w
        n, acc, octv, d, dots, t = m.groups()
        if d: dur = 4 / int(d) * (2 - .5 ** len(dots))
        if n == 'r': out.append((None, dur)); tie = False; continue
        base = prev - prev % 12 + NAMES[n]; i = lambda x: x // 12 * 7 + 'cdefgab'.index({v: k for k, v in NAMES.items()}[x % 12]); best = min((base - 12, base, base + 12), key=lambda x: abs(i(x) - i(prev))); best += 12 * (octv.count("'") - octv.count(',')); prev = best
        p = best + (1 if acc == 'is' else -1 if acc else 0) + tr
        if tie: out[-1] = (p, out[-1][1] + dur)
        else: out.append((p, dur))
        tie = bool(t)
    return out
# ---- the clock: section, bars, beats a bar, beats a minute
SEC = [('rest', 14, 4, 80), ('carol', 48, 3, 176), ('green', 18, 2, 56), ('joy', 10, 4, 84), ('tag', 4, 3, 176), ('end', 2, 4, 84)]
T0, t = {}, 0.
for n, bars, beats, bpm in SEC: T0[n] = (t, 60 / bpm, beats, bars); t += bars * beats * 60 / bpm
DUR = t + 5
def at(sec, bar, beat=0): t0, q, b, _ = T0[sec]; return t0 + (bar * b + beat) * q
def line(sec, notes, vel, bar=0, beat=0, gap=.97, art=(), scale=1, shape=None):
    """a melody -> (midi, start, end, vel ...)"""
    o, x = [], beat
    for i, (m, d) in enumerate(notes):
        d *= scale
        if m is not None: v = vel if not callable(vel) else vel(x); o.append((m, at(sec, bar, x), at(sec, bar, x + d * gap), v, *art))
        x += d
    return o
up = lambda L, k: [(m + k if m is not None else None, d) for m, d in L]
# ---- the tunes
REST1 = ly('e4 e b\' b a g fis e d e fis g a b2.', 60); REST_A = ly('e4 e g fis dis e d c b e dis e e dis2.', 60); REST_T = ly('e4 g e fis b b b g g g b b e, fis2.', 48); REST_B = ly('e4 e e dis b e b c g c b e c b2.', 48)
R2S = ly("b4 c a b c d e b a g e fis g a2.", 71); R2A = ly('e4 e d d g f e d dis e cis d g fis2.', 64); R2T = ly('gis4 a a g g g g g fis g g a d d2.', 53); R2B = ly('e4 a fis g c, b c g b e e d b d2.', 52)
MOT = ly('bes4 a8 bes g4', 72, -3); MOT2 = ly("d'4 c8 d bes4", 67, -3)
CLIMB = ly("g'4 g8 g f es d4 d8 d c bes c4 c8 c d c g4 g8 g g4", 71, -3); RUN = ly('d8 e fis g a bes c d c4 bes', 67, -3)
GS1 = ly("e8 g4 a8 b8. c16 b8 a4 fis8 d8. e16 fis8 g4 e8 e8. dis16 e8 fis4 dis8 b4 e8 g4 a8 b8. c16 b8 a4 fis8 d8. e16 fis8 g8. fis16 e8 dis8. cis16 dis8 e4.~ e4", 64)
GS2 = ly("d'4. d8. cis16 b8 a4 fis8 d8. e16 fis8 g4 e8 e8. dis16 e8 fis4 dis8 b4. d'4. d8. cis16 b8 a4 fis8 d8. e16 fis8 g8. fis16 e8 dis8. cis16 dis8 e2.", 60)
JOY = "d4 cis8. b16 a4. g8 fis4 e d4. a'8 b4. b8 cis4. cis8 d2~ d4. " + "d8 d cis b a a8. g16 fis8 " * 1 + "d'8 d cis b a a8. g16 fis8 fis8 fis fis fis fis16 g a4. g16 fis e8 e e e16 fis g4. fis16 e fis8 d'4 b8 a8. g16 fis8 g fis4 e d2"
JS = ly(JOY, 74, 2); JA = ly("fis4 a8. g16 fis4. e8 d4 cis d4. a'8 g4. g8 e4. e8 fis2~ fis4. fis8 fis a g fis fis8. e16 d8 fis8 fis a g fis fis8. e16 d8 d8 d d d d16 e fis4. e16 d cis8 cis cis cis16 d e4. d16 cis d8 fis4 g8 fis8. e16 d8 e d4 cis d2", 64, 2)
JB = ly("d4 d8. d16 d4. g,8 a4 a d4. fis8 g4. g8 a4. a8 d,2 d2 d2 d2 d2 d2 d4. d8 a'4. a8 a2 a2 d,2 d4. g,8 a4 a d2", 50, 2)
for a, b, n in ((REST1, REST_A, 16), (REST1, REST_T, 16), (REST1, REST_B, 16), (R2S, R2A, 16), (R2S, R2T, 16), (R2S, R2B, 16), (JS, JA, 40)): assert sum(d for _, d in a) == sum(d for _, d in b) == n, (sum(d for _, d in a), sum(d for _, d in b), n)
assert sum(d for _, d in JB) == 40, sum(d for _, d in JB); assert abs(sum(d for _, d in GS1) - 24) < 1e-9, sum(d for _, d in GS1); assert abs(sum(d for _, d in GS2) - 24) < 1e-9; assert sum(d for _, d in CLIMB) == 12 and sum(d for _, d in RUN) == 6
# Carol's chords, a bar each: (bass note as midi, chord)
E_, D_, C_, B_, A_, G_ = (40, (64, 67, 71)), (38, (62, 66, 69)), (36, (60, 64, 67)), (35, (59, 63, 66)), (33, (60, 64, 69)), (43, (62, 67, 71)); Bm = (35, (59, 62, 66))
CH = [None] * 4 + [E_, D_, C_, B_] * 2 + [E_, D_, C_, B_] * 2 + [C_, G_, A_, E_] + [A_, Bm, C_, Bm] + [E_, E_, A_, E_] + [B_] * 4 + [D_, C_, Bm, A_] + [E_, D_, C_, B_] + [E_] + [None] * 3
assert len(CH) == 48
def top(b): return MOT2 if 20 <= b < 28 else CLIMB if b == 28 else None if 29 <= b < 32 else RUN if b in (32, 34) else None if b in (33, 35) else MOT

# the string tremolo before the Carol: struck, away to nothing, then growing to the bar line. (beat, dynamic 0-100), swelling from one to the next
TREM = [(0, 80), (1, 20), (3.75, 100)]
def tremolo_gain(n):
    t = np.arange(n) / SR; k = [at('rest', 13, b) for b, _ in TREM]; g = np.interp(t, k, [(d - 100) * .2 for _, d in TREM]); g[t < k[0] - .05] = 0; return 10 ** (g / 20)       # dB, like the riff editor's dynamics

# ---- the band, as a .rock song
def fr(m):
    for s, o in ((1, 64), (2, 59), (3, 55), (4, 50), (5, 45), (6, 40)):
        if m - o >= (5 if s < 3 else 0): return f'{s}.{m - o}'
    return f'6.{max(0, m - 40)}'
PW = {40: '6.0+5.2+4.2', 38: '5.5+4.7+3.7', 36: '5.3+4.5+3.5', 35: '5.2+4.4+3.4', 33: '5.0+4.2+3.2', 43: '6.3+5.5+4.5', 44: '6.4+5.6+4.6', 45: '5.0+4.2+3.2', 47: '5.2+4.4+3.4', 52: '6.0+5.2+4.2'}
def bassfret(m):       # E1 A1 D2 G2
    m = m - 12 if m >= 40 else m
    while m < 28: m += 12
    s, o = next((s, o) for s, o in ((4, 28), (3, 33), (2, 38), (1, 43)) if m - o < (5 if s > 1 else 30)); return f'{s}.{m - o}'
def tab(notes, x0, sub):
    o, x = [], x0
    for m, d in notes:
        if m is not None: o.append(f'{round(x * sub)}:{fr(m)}' + ('v' if d >= 1 else ''))
        x += d
    return o
EXTRA_G = {}
def song():
    riffs, order = [], []; bpm = 120
    def riff(name, sec, bars, g1=(), g2=(), bass=(), dr=None, sub=4, fx=None):
        t0, q, beats, _ = T0[sec]; n = round(bars * beats * sub); d = {}
        for k, v in (dr or {}).items():
            v = v.replace(' ', ''); assert len(v) == n, (name, k, len(v), n); d[str(k)] = v
        r = dict(name=name, bars=bars, beats=beats, sub=sub, follow=False, tempo=60 / q / bpm * 100, g1=' '.join(g1), g2=' '.join(g2), bass=' '.join(bass), drums=d); r['tempo2'] = r['tempo']
        if fx: r['fx'] = fx
        riffs.append(r); order.append([len(riffs) - 1, 1])
    E12 = '.' * 12
    riff('Intro', 'rest', 14); riff('Carol, quiet', 'carol', 11); riff('Pick-up', 'carol', 1, g1=['0:6.0p 2:6.0p 4:6.0p 6:6.0p 8:5.2+4.4!'], bass=['8:3.2!'], dr={10: '....x.x.XXXX', 9: '........X.X.', 11: 'X.......X...'})
    # guitars: a chord with the bell's rhythm, palm mutes between
    def chug(b0, n, busy):
        g, l, bs = [], [], []
        for i in range(n):
            c = CH[b0 + i]; r = c[0]; o = 12 * i; P_ = PW[r]; low = '6.0' if r in (40, 52) else f"{P_.split('+')[0]}"
            g += ([f'{o}:{P_}!', f'{o+3}:{low}p', f'{o+4}:{low}p', f'{o+6}:{low}p', f'{o+7}:{low}p', f'{o+8}:{P_}', f'{o+10}:{low}p', f'{o+11}:{low}p'] if busy else [f'{o}:{P_}!', f'{o+4}:{low}p', f'{o+6}:{low}p', f'{o+8}:{P_}', f'{o+10}:{low}p'])
            f = bassfret(r); bs += [f'{o}:{f}!', f'{o+4}:{f}', f'{o+6}:{f}', f'{o+8}:{f}', f'{o+10}:{f}']; tn = top(b0 + i)
            if tn: l += tab(up(tn, 12 if tn is not CLIMB else 0), 3 * i, 4)
        return g, l, bs
    half = {0: 'X' + '.' * 23, 5: 'x.x.x.x.x.x.x.x.x.x.x.x.', 10: '............X...........', 11: 'X.....x.x.....x.X.x...x.'}; rep = lambda d, k: {a: b * k for a, b in d.items()}
    crash = lambda n, every: ''.join('X' + '.' * 11 if i % every == 0 else E12 for i in range(n))
    g, l, b = chug(12, 8, 0); riff('Carol', 'carol', 8, g, l, b, {**rep(half, 4), 0: crash(8, 4), 9: '.' * 90 + 'X.X.X.'})
    g, l, b = chug(20, 8, 0); riff('Carol, higher', 'carol', 8, g, l, b, {0: crash(8, 4), 2: 'x...x...x...' * 8, 10: '....X.......' * 7 + '....X.x.XXXX', 11: 'X.x...x.X.x.' * 8, 7: '.' * 92 + 'X...'})
    g, l, b = chug(28, 4, 1); riff('Climb', 'carol', 4, g, l, b, {0: 'x' + '.' * 47, 5: 'x...o...o...' * 4, 10: (E12 + 'x...........') * 2, 11: ('x...........' + 'x.......x...') * 2})       # a step back: half time, closed hat, no double kick
    g = [f'{i}:5.2' + ('!' if i % 12 == 0 else 'p') for i in range(0, 48, 2)]; l = tab(RUN, 0, 4) + tab(up(RUN, 12), 6, 4); riff('Runs', 'carol', 4, g, l, [f'{i}:3.2' for i in range(0, 48, 2)], {10: 'o.o.o.o.o.o.' + 'o.o.o.x.x.x.' + 'x.x.x.x.x.x.' + 'x.x.x.x.XXXX', 11: 'x...x...x...' * 2 + 'x.x.x.x.x.x.' * 2})       # the build starts soft
    g, l, b = chug(36, 8, 1); riff('Carol, all of it', 'carol', 8, g, l, b, {0: crash(8, 2), 2: 'x...x...x...' * 8, 10: '....X.......' * 7 + '....X...XXXX', 11: 'X.x...x.X.x.' * 8})       # the double kick waits for Joy and the last bells
    riff('Stop', 'carol', 4, ['0:6.0+5.2+4.2! 3:.'], ['0:1.12! 3:.'], ['0:4.0! 3:.'], {0: 'X' + '.' * 47, 1: 'X' + '.' * 47, 11: 'X' + '.' * 47, 10: 'X' + '.' * 47})
    riff('Greensleeves', 'green', 9, sub=6); riff('Greensleeves, up', 'green', 8, sub=6, dr={9: 'X.....x.....' * 7 + 'x.x.xxxxxxxx', 11: 'X...........' * 8, 5: '.' * 96, 0: '.' * 96}); riff('Breath', 'green', 1, sub=6, g1=['6:5.2+4.4+3.4!'], bass=['6:3.2!'], dr={10: 'x.x.x.XXXXXX', 9: '......X.X.X.', 11: 'X.....X.....'})
    # Joy: big chords under the tune, sixteenths of double kick. x runs in quarters over the whole verse
    g, bs, x = [], [], 0
    seq = [(40, 3), (45, 1), (47, 2), (40, 1.5), (44, .5), (45, 2), (47, 2), (40, 4), (40, 8), (40, 2), (47, 6), (40, 3), (45, 1), (47, 2), (40, 2)]; seq[0] = (40, 3.5); seq[1] = (45, .5)
    assert sum(d for _, d in seq) == 40, sum(d for _, d in seq)
    for r, d in seq:
        lo = '6.0' if r == 40 else PW[r].split('+')[0]
        for i in range(round(d * 4)):
            s = round(x * 4) + i
            if i % 8 == 0: g.append(f'{s}:{PW[r]}!')
            elif i % 2 == 0 and i % 8 != 2: g.append(f'{s}:{lo}p')
            if i % 2 == 0: bs.append(f'{s}:{bassfret(r)}' + ('!' if i == 0 else ''))
        x += d
    bar16 = {5: 'x...x...x...x...', 10: '....X.......X...', 11: 'X.xxX.x.X.xxX.xx'}; D_ = {k: v * 10 for k, v in bar16.items()}; D_[5] = '.' * 160; D_[2] = 'x...x...x...x...' * 10; D_[0] = ('X' + '.' * 31) * 5; D_[1] = ('.' * 24 + 'X.......') * 5; D_[10] = '....X.......X...' * 4 + '....X.......X..o' * 5 + '....X.......XXXX'
    D_[11] = 'X.xxX.x.X.xxX.xx' * 4 + 'X...x...X...x...' * 2 + 'xxxxxxxxxxxxxxxx' * 4; D_[9] = '.' * 156 + '..XX'; D_[7] = '.' * 156 + 'XX..'
    riff('Joy to the World', 'joy', 10, g, tab(JS, 0, 4), bs, D_)
    g = [f'{12*i+k}:{PW[r]}!' for i, r in enumerate((40, 38, 36, 35)) for k in (0, 4, 6, 8)]; riff('Bells again', 'tag', 4, g, [w for i in range(4) for w in tab(up(MOT, 12), 3 * i, 4)], [f'{12*i+k}:{bassfret(r)}!' for i, r in enumerate((40, 38, 36, 35)) for k in (0, 4, 6, 8)], {0: ('X' + '.' * 11) * 4, 10: 'X...X.X.X...' * 3 + 'X.XXXXXXXXXX', 11: 'x.x.x.x.x.x.' * 2 + 'xxxxxxxxxxxx' * 2, 9: '.' * 42 + 'X.X.X.'})
    riff('End', 'end', 2, ['0:6.0+5.2+4.2+3.1+2.0!r', '20:.', '24:6.0+5.2+4.2!', '27:.'], ['0:1.16v', '20:.', '24:1.12!', '27:.'], ['0:4.0!', '20:.', '24:4.0!', '27:.'], {0: 'X' + '.' * 23 + 'X.......', 1: 'X' + '.' * 23 + 'X.......', 11: 'X' + '.' * 19 + 'X.X.X.......', 10: 'X' + '.' * 19 + 'XX..X.......', 7: '.' * 22 + 'X.........', 9: '.' * 23 + 'X........'})
    EXTRA_G.update(n=len(riffs), names=[r['name'] for r in riffs])
    dead = dict(mute=0, solo=0); eq = dict(gain=.5, bass=.5, mid=.5, treble=.5)
    mix = dict(g1={**eq, 'amp': 0, 'pedals': {}, 'style': 0, 'takes': 2, 'width': 1, 'level': 0, 'reverb': .12, **dead}, g2={**eq, 'amp': 1, 'pedals': {'delay': [1, .75, .25, .2]}, 'style': 1, 'takes': 2, 'width': .35, 'level': 1, 'reverb': .3, **dead}, bass={**eq, 'pedals': {}, 'grit': .5, 'pick': 0, 'level': 0, 'reverb': 0, **dead}, drums={'kit': 0, 'hat': 1, 'snare': 1, 'wires': .6, 'hiss': .5, 'feet': 0, 'level': 0, 'pedals': {}, 'reverb': .3, **dead}, room=1.6, glue=.3, level=0)
    s = {'format': 'pfrock 1', 'title': 'Christmas medley', 'bpm': bpm, 'tuning': 'E', 'seed': 24, 'feel': dict(human=1, swing=0, lead=0, g1=0, g2=4, bass=-2, drums=0, tune=.4), 'riffs': riffs, 'order': order, 'mix': mix}
    (W / 'band.rock').write_text(json.dumps(s, indent=1)); print('band.rock', len(riffs), 'riffs,', round(DUR, 1), 's', {k: round(v[0], 2) for k, v in T0.items()})

def guitars():
    """two more guitars for Joy, neither busy: a middle one in sixths and tenths, a high one with a few long notes -> build/xmas/band2.rock (g1 middle, g2 high)"""
    song(); s = json.loads((W / 'band.rock').read_text())
    for r in s['riffs']: r.update(g1='', g2='', bass='', drums={})
    r = next(r for r in s['riffs'] if r['name'].startswith('Joy'))
    # quarters: chord changes as in song()'s seq
    mid = [(0, '3.9+4.6'), (2, '3.9+4.6'), (3.5, '3.9+4.7'), (4, '3.8+4.7'), (6, '3.9+4.6'), (8, '3.9+4.7'), (10, '3.8+4.7'), (12, '3.9+4.6'), (14, '2.9+4.9'), (16, '3.9+4.6'), (20, '2.9+4.9'), (24, '3.9+4.6'), (26, '3.8+4.7'), (29, '2.7+4.9'), (32, '3.9+4.6'), (35, '3.9+4.7'), (36, '3.8+4.7'), (38, '3.9+4.6')]
    high = [(4, 83), (6, 80), (8, 81), (10, 78), (12, 83), (15, None), (20, 80), (22, 83), (24, 88), (26, 87), (29, 81), (32, 80), (34, None), (36, 78), (38, 83)]
    r['g1'] = ' '.join(f'{round(4 * x)}:{n}' for x, n in mid); r['g2'] = ' '.join(f'{round(4 * x)}:' + (f'{fr(m)}v' if m else '.') for x, m in high)
    e = next(r for r in s['riffs'] if r['name'] == 'End'); e['g1'] = '0:3.9+4.6! 20:. 24:3.9+4.6! 27:.'; e['g2'] = '0:1.19v 20:. 24:1.19! 27:.'
    s['mix']['g1'].update(amp=3, takes=1, width=0, reverb=.15, gain=.5); s['mix']['g2'].update(takes=1, width=0, reverb=.35); (W / 'band2.rock').write_text(json.dumps(s, indent=1)); print('band2.rock')

# ---- everyone else
CHO, VOX = [], os.environ.get('VOX', 'words')       # the choir: see xlib.sing. VOX ooh: ooh and ahh, moving; words: more vowels
ROLLS = []        # the timpani's rolls for the riff editor, which writes them as one note: (start, end, note, from, to)
def parts():
    ROLLS.clear()
    S = {k: [] for k in SECTION}; solo, pno, ped, orc, gtr = [], [], [], [], []; cres = lambda a, b, n: (lambda x: a + (b - a) * min(1, x / n))
    A = lambda *x: orc.append(x); CHO.clear(); last = {}
    def sg(k, m, a, e, v, syl, wide=False):
        p = 'SATB'.index(k); c, v0, v1, ev = syl; fr_ = last.get(k, (0, 0)); CHO.append((p, m, a, max(.08, e - a), v, c, v0, v1, ev, fr_[0] if a - fr_[1] < .25 else 0, (-.8, .8, -.4, .35)[p] * (1 if wide else .75), .16 if wide else .3)); last[k] = (m, e)
    CON = .07
    def sing_bar(k, ms, sec, bar, turn, v, soft=False):
        """one bar of the choir: the syllables of turn 0..3"""
        three = len(ms) == 3; cut = 2 if three else (1.33 if k in 'SB' else 1); n = len(ms); wide = sec == 'green'
        if VOX == 'ooh':      # ooh and ahh only, always on the way from one to the other
            T_ = ([(0, n, ('', 'u', 'a', 2))] if turn % 2 == 0 else [(0, n, ('l', 'u', 'o', 2))]) if soft else [[(0, cut, ('l', 'u', 'a', 1)), (cut, n, ('l', 'a', 'o', 1))], [(0, n, ('n', 'a', 'u', 1))], [(0, cut, ('l', 'o', 'a', 1)), (cut, n, ('l', 'u', 'o', 1))], [(0, n, ('d', 'u', 'a', 1))]][turn % 4]
        else:
            T_ = [[(0, n, ('n', 'u', 'o', 1))], [(0, n, ('l', 'o', 'a', 1))], [(0, n, ('', 'a', 'u', 1))], [(0, n, ('m', 'e', 'i', 1))]][turn % 4] if soft else [[(0, cut, ('g', 'o', 'o', 0)), (cut, n, ('r', 'i', 'i', 0))], [(0, n, ('j', 'a', 'a', 0))], [(0, cut, ('', 'a', 'a', 0)), (cut, n, ('l', 'e', 'e', 0))], [(0, n / 3, ('l', 'u', 'u', 0)), (n / 3, n, ('j', 'a', 'o', 0))]][turn % 4]
        for a, b, syl in T_: sg(k, ms[0], at(sec, bar, a), at(sec, bar, b) - CON, v * (1 if a == 0 else .9), syl, wide)
    def sing_joy():
        tri = lambda r: {40: (4, 8, 11), 45: (9, 1, 4), 47: (11, 3, 6, 9), 44: (4, 8, 11)}[r]; seq = [(40, 3.5), (45, .5), (47, 2), (40, 1.5), (44, .5), (45, 2), (47, 2), (40, 4), (40, 8), (40, 2), (47, 6), (40, 3), (45, 1), (47, 2), (40, 2)]
        def ch(x):
            t = 0
            for r, d in seq:
                t += d
                if x < t - 1e-6: return tri(r)
            return tri(40)
        ten, x, was = [], 0, 59
        for (s_, d), (al, _) in zip(JS, JA) if len(JS) == len(JA) else [(q, (None, 0)) for q in JS]:
            pcs = [p for p in ch(x) if p not in (s_ % 12, (al or s_) % 12)] or list(ch(x)); was = min((m for m in range(52, 67) if m % 12 in pcs), key=lambda m: (abs(m - was), abs(m - 59))); ten.append((was, d)); x += d
        WORDS = [('l', 'u', 'a', 1), ('l', 'a', 'o', 1), ('n', 'o', 'a', 1), ('d', 'a', 'u', 1), ('l', 'o', 'a', 1)] if VOX == 'ooh' else [('g', 'o', 'o', 0), ('r', 'i', 'i', 0), ('j', 'a', 'a', 0), ('', 'a', 'a', 0), ('l', 'e', 'e', 0), ('l', 'u', 'u', 0), ('j', 'a', 'o', 0)]
        words, w = [], 0       # everyone sings the sopranos' words; a note too short for one goes on with the vowel before it
        for m, s, e, *_ in line('joy', JS, 1, gap=1):
            if e - s > .2: words.append((s, WORDS[w % len(WORDS)])); w += 1
        for k, L in (('S', JS), ('A', JA), ('T', ten), ('B', JB)):
            N_ = line('joy', L, 1, gap=1); cur_ = WORDS[0]
            for i, (m, s, e, *_) in enumerate(N_):
                syl = ('', cur_[2], cur_[2], 0) if e - s < .2 else [q for t_, q in words if t_ <= s + .01][-1]; cur_ = syl; nxt = N_[i + 1] if i + 1 < len(N_) else None
                sg(k, m, s, e - (.02 if nxt and nxt[2] - nxt[1] < .2 else CON), 1, syl)
    # God Rest: cello alone with the piano, then the section, then the second half growing to the dominant. The pick-up is the last beat of bar 0
    solo += line('rest', up(REST1, -12), cres(48, 62, 15), 0, 3); solo += line('rest', REST1, cres(64, 84, 15), 4, 3)      # from almost nothing
    for k in range(2):
        for voice, v, o in ((REST_A, 28, 0), (REST_T, 26, 0), (REST_B, 33, 0), (REST_B, 28, -12)): pno += [(m + o, s, e, v + 14 * k) for m, s, e, *_ in line('rest', voice, 1, 4 * k, 3)]
        if k:
            for d, voice, o in (('violin', REST_A, 12), ('violin2', REST_A, 0), ('viola', REST_T, 0), ('cello', REST_B, 0), ('doublebass', REST_B, 0)): S[d] += line('rest', up(voice, o), cres(44, 64, 15), 4, 3, .99)
    for d, voice, o in (('violin', R2S, 0), ('violin2', R2A, 0), ('viola', R2T, 0), ('cello', R2B, 0), ('doublebass', R2B, 0)): S[d] += line('rest', up(voice, o), cres(66, 104, 15), 8, 3, .99)
    solo += line('rest', up(R2S, -12), cres(88, 108, 15), 8, 3)
    for voice, o in ((R2A, 0), (R2T, 0), (R2B, 0), (R2B, -12)): pno += [(m + o, s, e, 52 + 28 * (s - at('rest', 8, 3)) / 12) for m, s, e, *_ in line('rest', voice, 1, 8, 3)]
    for bar in range(0, 13): ped += [(at('rest', bar, b) + .06, 1) for b in range(4)] + [(at('rest', bar, b) - .02, 0) for b in range(1, 5)]
    for m, d in ((71, 'violin'), (66, 'violin2'), (63, 'viola'), (47, 'cello'), (35, 'doublebass')): S[d].append((m, at('rest', 13), at('rest', 14) - .05, 108, 16, 14))
    ped.append((at('rest', 13) + .05, 0)); ro = lambda sec, b0, n, m, a, z: ROLLS.append((at(sec, b0), at(sec, b0 + n), m, a, z)) or [A('timpani', m, at(sec, b0) + i * .075, 0, a + (z - a) * (i * .075 / (at(sec, b0 + n) - at(sec, b0))) ** 1.5) for i in range(int((at(sec, b0 + n) - at(sec, b0)) / .075))]
    ro('rest', 13, 1, 47, .15, .8); A('swell', 0, at('rest', 12, 2), at('rest', 14) - at('rest', 12, 2), .6)
    for m, t_ in ((64, at('rest', 0)), (71, at('rest', 0, 1.5))): A('chime', m, t_, 0, .16)
    for c, b in (((52, 59, 64, 67), 4), ((59, 63, 66), 8)):
        if b == 4: [sg(k, m, at('rest', 5), at('rest', 8), .3, ('', 'u', 'o', 2)) for k, m in zip('BTAS', c)]
    # Carol
    for b in range(20, 44):      # the choir: four parts spread out, with the bells' rhythm
        c = CH[b]; V = dict(B=c[0] + 12, T=c[1][2] - 12, A=c[1][1], S=c[1][0] + 12)
        for k, m in V.items(): sing_bar(k, [m] * 3, 'carol', b, b % 4, .7 if b < 28 else .78 if b < 32 else .7 + .08 * (b - 32) if b < 36 else .95)
    for b in range(48):
        c, tn = CH[b], top(b); full = 12 <= b < 44; lv = 60 if b < 4 else 68 if b < 12 else 96
        if tn is MOT or tn is MOT2:
            if not full or b >= 36: pno += [(m + o, s, e, lv if o == 0 else lv - 8) for o in ((0, 12) if b < 45 else (0,)) for m, s, e, *_ in line('carol', tn, 1, b, gap=.8)]
            if b < 12 or b >= 20: [A('glock', m + 24, s, 0, (.35 if b < 12 else .55) * (1 if i == 0 else .7)) for i, (m, s, *_) in enumerate(line('carol', tn, 1, b))]
        if b >= 4 and tn is not None and b < 44:
            a = (13,) if tn in (MOT, MOT2) else (0,); v = 78 if b < 8 else 92 if b < 12 else 112; g_ = .6 if a[0] else .97
            desks = [('viola', 0)] if b < 8 else [('viola', 0), ('violin2', 0), ('violin', 12)]
            for d, o in desks: S[d] += line('carol', up(tn, o), v, b, gap=g_, art=a)
        if c and b < 44:
            S['cello'].append((c[0] + 12, at('carol', b), at('carol', b + 1) - .02, 80 if b < 12 else 106)); 
            if b >= 8: S['doublebass'].append((c[0] if c[0] >= 28 else c[0] + 12, at('carol', b), at('carol', b + 1) - .02, 84 if b < 12 else 104))
        if c and full: [A('organ', m, at('carol', b), (at('carol', b + 1) - at('carol', b)) * .98, .6 if b < 28 else .85) for m in (c[0], c[0] + 12, *c[1])]
        if 4 <= b < 44: [A('sleigh', 0, at('carol', b, k / 2), 0, (.9, .35, .55, .35, .55, .35)[k] * (.6 if b < 12 else 1)) for k in range(6)]
        if full and b % 4 == 0: A('timpani', {40: 40, 36: 48, 35: 47, 38: 50, 33: 45, 43: 43}[c[0]], at('carol', b), 0, .85); A('chime', {40: 64, 36: 60, 35: 59, 38: 62, 33: 57, 43: 67}[c[0]], at('carol', b), 0, .7)
    ro('carol', 10, 2, 47, .1, .85); A('swell', 0, at('carol', 10), at('carol', 12) - at('carol', 10), .6); ro('carol', 32, 4, 47, .2, .9); A('swell', 0, at('carol', 33), at('carol', 36) - at('carol', 33), .8); A('bassdrum', 0, at('carol', 12), 0, .9); A('bassdrum', 0, at('carol', 36), 0, .9)
    A('timpani', 40, at('carol', 44), 0, 1); A('bassdrum', 0, at('carol', 44), 0, 1); A('chime', 64, at('carol', 44), 0, .9)
    for d, m in (('violin', 76), ('violin2', 71), ('viola', 64), ('cello', 52), ('doublebass', 40)): S[d].append((m, at('carol', 44), at('carol', 44, .8), 118))
    # Greensleeves, beat = dotted quarter: quarters / 1.5. Bar 0 holds the pick-up; the tune starts in bar 1
    z = 1 / 1.5; start = 2 - z / 2; gc = [(40, 59, 64, 67), (38, 57, 62, 66), (40, 55, 59, 64), (35, 54, 59, 63), (40, 59, 64, 67), (38, 57, 62, 66), (35, 54, 57, 63), (40, 55, 59, 64)]
    gtr += [(m, s, e + .25, 92) for m, s, e, *_ in line('green', GS1, 1, 0, start, scale=z)]
    for i, c in enumerate(gc): gtr += [(c[(0, 1, 2, 3, 2, 1)[k]] if k else c[0], at('green', 1 + i, k / 3), at('green', 2 + i), 74 if k == 0 else 56) for k in range(6)]
    [A('glock', m + 12, s, 0, .3) for m, s, *_ in line('green', GS1[8:], 1, 2, 1.0 if False else (sum(d for _, d in GS1[:8]) * z + start) - 4, scale=z) if True]
    # the choir here is wide open: basses low, sopranos an octave and more above the altos' old place, each part in a corner of its own
    G1 = dict(S=(76, 74, 75, 76), A=(67, 66, 69, 67), T=(59, 57, 63, 59), B=(40, 38, 47, 40)); G2 = dict(S=(74, 74, 76, 75, 79, 78, 78, 79), A=(67, 66, 67, 66, 71, 69, 69, 71), T=(59, 57, 59, 59, 62, 62, 63, 64), B=(43, 38, 40, 47, 43, 50, 47, 40))
    for k in 'SATB':
        for i, m in enumerate(G1[k]): sing_bar(k, [m] * 2, 'green', 5 + i, i, .34, soft=True)
        for i, m in enumerate(G2[k]): sing_bar(k, [m] * 2, 'green', 9 + i, i, .5 + .05 * i, soft=i < 2)
    gc2 = [(43, 59, 62, 67), (38, 57, 62, 66), (40, 55, 59, 64), (35, 54, 59, 63), (43, 59, 62, 67), (38, 57, 62, 66), (35, 54, 57, 63), (40, 55, 59, 64)]
    S['violin'] += line('green', up(GS2, 12), cres(88, 112, 16), 9, scale=z); S['violin2'] += line('green', GS2, cres(80, 106, 16), 9, scale=z); solo += line('green', up(GS2, -12), cres(92, 112, 16), 9, scale=z)
    for i, c in enumerate(gc2):
        a, e = at('green', 9 + i), at('green', 10 + i) - .02; v = 74 + 4 * i
        S['viola'].append((c[2], a, e, v)); S['cello'].append((c[0] + 12, a, e, v)); S['doublebass'].append((c[0], a, e, v)); pno += [(c[0] - 12, a, e, 62 + 3 * i)] + [((c[0], c[2], c[1] + 12, c[3] + 12, c[1] + 12, c[2])[k], at('green', 9 + i, k / 3), e, 52 + 3 * i) for k in range(6)]; ped += [(a - .02, 0), (a + .06, 1)]
        if i % 2 == 0: A('timpani', {43: 43, 40: 40, 35: 47}[c[0]], a, 0, .5 + .04 * i)
    for d, m in (('violin', 83), ('violin2', 75), ('viola', 66), ('cello', 47), ('doublebass', 35)): S[d].append((m, at('green', 17), at('green', 18) - .03, 116, 16, 14))
    ped.append((at('green', 17), 0)); ro('green', 17, 1, 47, .3, 1); A('swell', 0, at('green', 15), at('green', 18) - at('green', 15), 1); [A('organ', m, at('green', 17), 2.1, .9) for m in (35, 47, 59, 63, 66, 71)]
    # Joy
    early = lambda L: [(m, a - .035, *r) for m, a, *r in L]       # a bow speaks slowly: lead the beat a little
    S['violin'] += early(line('joy', up(JS, 12), 116, gap=.96)); S['violin2'] += early(line('joy', JA, 112, gap=.96)); S['viola'] += early(line('joy', up(JA, 0), 108, gap=.96)); S['cello'] += line('joy', JB, 110); S['doublebass'] += line('joy', [(m if m < 45 else m - 12, d) for m, d in JB], 108)
    [A('organ', m, s, e - s, .95) for L in (JS, JA, JB, up(JB, 12)) for m, s, e, *_ in line('joy', L, 1, gap=.96)]; sing_joy()
    [A('glock', m + 12, s, 0, .5) for m, s, *_ in line('joy', JS, 1)]; pno += [(m + o, s, e, 104) for o in (0, 12) for m, s, e, *_ in line('joy', JS, 1, gap=.9)] + [(m + o, s, e, 100) for o in (0, -12) for m, s, e, *_ in line('joy', JB, 1, gap=.95)]
    for b in range(10):
        A('sleigh', 0, at('joy', b), 0, 1); [A('sleigh', 0, at('joy', b, k / 2), 0, .8 if k % 2 == 0 else .45) for k in range(1, 8)]
        if b % 2 == 0: A('chime', 64, at('joy', b), 0, .8); A('timpani', 40, at('joy', b), 0, .9); A('bassdrum', 0, at('joy', b), 0, .8)
    ro('joy', 9, .5, 47, .5, 1); A('chime', 71, at('joy', 3), 0, .8); A('chime', 76, at('joy', 7), 0, .8)
    for b, r in enumerate((E_, D_, C_, B_)):
        for d, o in (('viola', 0), ('violin2', 0), ('violin', 12)): S[d] += line('tag', up(MOT, o), 118, b, gap=.6, art=(13,))
        S['cello'].append((r[0] + 12, at('tag', b), at('tag', b + 1) - .02, 112)); S['doublebass'].append((max(r[0], 28), at('tag', b), at('tag', b + 1) - .02, 110)); [A('organ', m, at('tag', b), 1.0, .95) for m in (r[0], r[0] + 12, *r[1])]; [sing_bar(k, [m] * 3, 'tag', b, b, .97) for k, m in dict(B=r[0] + 12, T=r[1][2] - 12, A=r[1][1], S=r[1][0] + 12).items()]; [A('glock', m + 24, s, 0, .6) for m, s, *_ in line('tag', MOT, 1, b)]; A('chime', r[0] + 24, at('tag', b), 0, .9)
    A('swell', 0, at('tag', 1), at('end', 0) - at('tag', 1), 1); ro('tag', 2, 2, 47, .4, 1); h = 5.1 * 60 / 84      # the last chord stops, the drums fill, and everybody hits once more
    for d, m in (('violin', 88), ('violin', 83), ('violin2', 80), ('violin2', 76), ('viola', 71), ('cello', 52), ('doublebass', 40)): S[d].append((m, at('end', 0), at('end', 0) + h, 120))
    [A('organ', m, at('end', 0), h, 1) for m in (28, 40, 52, 59, 64, 68, 71, 76)]; [sg(k, m, at('end', 0), at('end', 0) + h, 1, ('l', 'o' if VOX == 'ooh' else 'i', 'a', 1)) for k, m in (('B', 52), ('T', 59), ('T', 64), ('A', 71), ('S', 76), ('S', 80))]; [A('chime', m, at('end', 0, b), 0, 1 - .1 * i) for i, (m, b) in enumerate(((64, 0), (71, 1), (76, 2), (68, 3), (64, 4)))]
    A('bassdrum', 0, at('end', 0), 0, 1); A('timpani', 40, at('end', 0), 0, 1); ROLLS.append((at('end', 0), at('end', 0) + h, 40, .3, .7)); [A('timpani', 40, at('end', 0) + i * .075, 0, .3 + .4 * i / 60) for i in range(int(h / .075))]; [A('sleigh', 0, at('end', 0, k / 2), 0, .7 - .05 * k) for k in range(10)]; pno += [(m, at('end', 0), at('end', 0) + h, 112) for m in (28, 40, 52, 59, 64, 68, 76, 88)]
    x = at('end', 0, 6)
    for d, m in (('violin', 88), ('violin', 83), ('violin2', 80), ('violin2', 76), ('viola', 71), ('cello', 52), ('doublebass', 40)): S[d].append((m, x - .02, x + .42, 127))
    [A('organ', m, x, .42, 1) for m in (28, 40, 52, 59, 64, 68, 71, 76)]; [sg(k, m, x, x + .42, 1, ('d', 'a', 'a', 0)) for k, m in (('B', 52), ('T', 59), ('T', 64), ('A', 71), ('S', 76), ('S', 83))]; [A('chime', m, x, 0, 1) for m in (64, 76)]
    A('bassdrum', 0, x, 0, 1); pno += [(m, x, x + .5, 124) for m in (28, 40, 52, 59, 64, 68, 76, 88)]; A('sleigh', 0, x, 0, 1); A('swell', 0, at('end', 0, 3.5), x - at('end', 0, 3.5), 1)
    # the timpani only where the kit is silent or sparse: under the band and at the end the owner preferred the medley without them
    room = lambda t_: t_ < at('carol', 12) - .01 or at('green', 0) - .01 <= t_ < at('green', 17) - .01
    orc[:] = [q for q in orc if q[0] != 'timpani' or room(q[2])]; ROLLS[:] = [q for q in ROLLS if room(q[0])]
    return S, solo, pno, ped, orc, gtr
def classical(notes, dur):
    """fingerstyle guitar with the voted strings and pluck"""
    sys.path.insert(0, str(ROOT / 'build/guitar-refit')); import common as G
    opens = (64, 59, 55, 50, 45, 40); ev, busy = [], [0.] * 6
    notes = [(m + 12 if m < 40 else m, *r) for m, *r in notes]       # below the low E: up an octave
    for m, s, e, v in sorted(notes, key=lambda n: (n[1], -n[0])):
        c = [i for i, o in enumerate(opens) if 0 <= m - o <= 12]; c.sort(key=lambda i: (busy[i] > s, abs((m - opens[i]) - 2))); i = c[0]; busy[i] = s + .3; ev.append(dict(start=s, end=e, pitch=m, velocity=v, string=i + 1, fret=m - opens[i]))
    NY = {'String loss fit': 1, 'Bridge loading': 1, 'Second polarization': .3, 'Polarization detune': 1.5, 'Finger softness': 6500, 'Finger dynamics': 1.7, 'Finger preload': 30, 'Let strings ring': 0}
    a = min(n[1] for n in notes) - .2; ev = [{**e, 'start': e['start'] - a, 'end': e['end'] - a} for e in ev]; n = max(e['end'] for e in ev) + 2; x = G.render(G.lib('new'), ev, n, NY); x = fftconvolve(x, G.body('g05'))[:len(x)]; out = np.zeros(round(dur * SR)); i = round(a * SR); out[i:i + len(x)] = x[:len(out) - i]; return np.stack([out, out]) * .7
GROUPS = dict(bells=('chime', 'glock', 'sleigh'), perc=('timpani', 'bassdrum', 'swell'), organ=('organ',), choir=())
def render(*want):
    """stems, or only those named: strings solo bells perc organ choir piano guitar"""
    if not want: build()
    want = want or ('strings', 'solo', *GROUPS, 'piano', 'guitar'); S, solo, pno, ped, orc, gtr = parts()
    with ProcessPoolExecutor(12) as ex:
        for k in want:
            if k == 'strings': x = section(S, DUR, ex); x = x * tremolo_gain(x.shape[-1])
            elif k == 'solo': x = seats([player('cello', solo, DUR, 77, -.05, section=False)], DUR, ex)
            elif k == 'piano': x = piano(pno, DUR, ped)
            elif k == 'guitar': x = classical(gtr, DUR)
            elif k == 'choir': x = sing(CHO, DUR, ex); k = 'choir' if VOX == 'ooh' else 'choir-words'
            else: x = orch([e for e in orc if e[0] in GROUPS[k]], DUR, 11, ex)
            assert np.isfinite(x).all(), k; np.save(W / f'stem-{k}.npy', x.astype(np.float32)); print(k, 'loudness', round(float(loud(x)), 1), 'peak', round(float(abs(x).max()), 3), flush=True)
def tracker():
    """the whole medley as a riff-editor song: the band and every other part, written on the same steps"""
    NEW = ('keys', 'strs', 'timp', 'cello', 'nylon', 'choir', 'organ', 'bells', 'perc')
    song(); s = json.loads((W / 'band.rock').read_text()); S, solo, pno, ped, orc, gtr = parts(); L_ = {'violin': 1, 'violin2': 2, 'viola': 3, 'cello': 4, 'doublebass': 5}; LO = {1: (55, 100), 2: (55, 93), 3: (48, 84), 4: (36, 74), 5: (28, 55)}
    t, where = 0., []
    for ri, _ in s['order']: r = s['riffs'][ri]; q = 60 / s['bpm'] / r['tempo'] * 100; where.append((t, q, r)); t += r['bars'] * r['beats'] * q; r.update({k: {} for k in NEW})
    def find(x): return next(w for w in reversed(where) if w[0] <= x + .04)
    dyn = lambda v: min(100, max(20, 20 * round(np.interp(v, (34, 52, 70, 92, 116), (1, 2, 3, 4, 5)))))
    lost = 0
    def put(part, line, m, a, e, v, art=0):
        nonlocal lost
        t0, q, r = find(a); n = r['bars'] * r['beats'] * r['sub']; s0 = round((a - t0) / q * r['sub']); s1 = round((e - t0) / q * r['sub']); c = r[part].setdefault(s0, {'n': {}, 'a': '', 'v': []})
        if c['n'].get(line): lost += 1; return
        if part == 'strs':
            lo, hi = LO[line]
            while m < lo: m += 12
            while m > hi: m -= 12
        c['n'][line] = m; c['v'].append(v); c.setdefault('m', {})[line] = {13: 'p', 16: 't'}.get(art, '')
        if s1 < n and art != 13: c = r[part].setdefault(max(s0 + 1, s1), {'n': {}, 'a': '', 'v': []}); c['n'].setdefault(line, 0)
    for d in S:
        for q in sorted(S[d], key=lambda q: (q[1], -q[0])): put('strs', L_[d], q[0], *q[1:4], q[4] if len(q) > 4 else 0)
    for q in solo: put('cello', 1, *q[:4])
    by = {}
    for q in pno: by.setdefault(round(q[1], 2), []).append(q)
    for g in by.values():
        g = sorted({q[0]: q for q in g}.values(), key=lambda q: -q[0]); hi = [q for q in g if q[0] >= 55][:4]; lo = [q for q in g if q[0] < 55]
        for i, q in enumerate(hi): put('keys', i + 1, *q)
        for i, q in enumerate(lo[-2:]): put('keys', 5 + i if len(lo) > 1 else 6, *q)
    chords = lambda L: [sorted(g, key=lambda q: -q[0]) for _, g in sorted((k, [q for q in L if round(q[1], 2) == k]) for k in {round(q[1], 2) for q in L})]
    tune = {(q[0], round(q[1], 3)) for q in gtr if q[3] == 92}                       # the guitar: the tune on line 1, the bass on 6, the broken chord between them on the first free line
    free = {}
    for q in sorted(gtr, key=lambda q: (q[1], -q[0])):
        line = 1 if q[3] == 92 else 6 if q[3] == 74 else next((l for l in (4, 3, 2, 5) if free.get(l, 0) <= q[1] + .02), 3)
        free[line] = q[2]; put('nylon', line, q[0] + 12 * (q[0] < 40), q[1], q[2], 92)       # the player leans on the tune
    for p, m, t_, h, v, c_, v0, v1, *_ in CHO: put('choir', p + 1, m, t_, t_ + h, 127 * v); t0, w, u = find(t_); c = u['choir'][round((t_ - t0) / w * u['sub'])]; c['a'] = 'o' if v0 in 'uo' and v < .6 else ''
    for g in chords([(m, t_, t_ + h, 127 * v) for k, m, t_, h, v in orc if k == 'organ']):
        hi = [q for q in g if q[0] >= 55][:4]; lo = [q for q in g if q[0] < 55]
        for i, q in enumerate(hi): put('organ', i + 1, *q)
        for i, q in enumerate(lo[-2:]): put('organ', 5 + i if len(lo) > 1 else 6, *q)
    for k, m, t_, h, v in orc:
        if k == 'glock': put('bells', 1, m, t_, 1e9, 52 if v < .4 else 70)
        elif k == 'chime': put('bells', 2, m, t_, 1e9, 52 if v < .5 else 92)
        elif k == 'sleigh': t0, w, u = find(t_); put('perc', 1, 60, t_, 1e9, 60 if u['name'].startswith('Carol, quiet') else 92)     # the player marks the bar and the beat
        elif k == 'bassdrum': put('perc', 2, 60, t_, 1e9, 116)
        elif k == 'swell': e = t_ + h; t0 = find(e - .06)[0]; put('perc', 3, 60, max(t0, t_), e, 127 * v)                      # a roll that crosses into the next riff starts there
    # the timpani: single strokes, and rolls as one note that swells to its last step
    solid = {round(t_, 3) for t0, t1, m, a, z in ROLLS for t_ in [t0 + i * .075 for i in range(int((t1 - t0) / .075))]}; hits = {}
    for q in orc:
        if q[0] == 'timpani': hits.setdefault((round(q[2], 3), q[1]), []).append(q[4])
    ones = [(t_, m, max(v)) for (t_, m), v in sorted(hits.items()) if t_ not in solid or len(v) > 1 or max(v) == 1]
    def tstep(x): t0, q, r = find(x); return r, round((x - t0) / q * r['sub'])
    for t_, m, v in ones: r, k = tstep(t_); r['timp'][k] = f'{k}:1.{m}' + ('!' if v >= .95 else '') + f'~{dyn(127 * v)}'
    for t0, t1, m, a, z in ROLLS:
        r, k = tstep(t0); n = r['bars'] * r['beats'] * r['sub']; e = min(n, round((t1 - t0) / find(t0)[1] * r['sub']) + k)
        if k in r['timp']: k += r['sub'] // 2          # after the stroke that opens it
        for j in [j for j in r['timp'] if k <= j < e]: del r['timp'][j]
        r['timp'][k] = f'{k}:1.{m}tw~{dyn(127 * a)}'; r['timp'][int(e - 1)] = f'{int(e - 1)}:~{dyn(127 * z)}'
        if e < n and e not in r['timp']: r['timp'][int(e)] = f'{int(e)}:1.0'
    for _, _, r in where: r['timp'] = ' '.join(r['timp'][k] for k in sorted(r['timp']))
    r0 = where[0][2]; b0 = 13 * r0['beats'] * r0['sub']; swell = {b0 + round(b * r0['sub']): d for b, d in TREM}
    for k in swell: r0['strs'].setdefault(k, {'n': {}, 'a': '', 'v': []})
    for _, _, r in where:
        for part in NEW:
            if part == 'timp': continue
            o, was = [], 80
            for k in sorted(r[part]):
                c = r[part][k]; M = {l: c.get('m', {}).get(l, '') for l, m in c['n'].items() if m}; one = len(set(M.values())) < 2       # marks that differ are written line by line
                w = f'{k}:' + '+'.join(f'{l}.{m}' + ('' if one or not m else f'({M[l]})') for l, m in sorted(c['n'].items(), reverse=True)) + (next(iter(M.values()), '') if one else '') + c['a']
                if c['v'] and (d := dyn(float(np.mean(c['v'])))) != was: w += f'~{d}'; was = d
                if r is r0 and part == 'strs' and k in swell: w = w.split('~')[0] + ('w' if k < max(swell) else '') + f'~{swell[k]}'
                o.append(w)
            r[part] = ' '.join(o)
    eq = dict(low=.5, high=.5, pedals={}, mute=0, solo=0); s['mix']['keys'] = {'pedal': 1, **eq, 'level': 0, 'reverb': .35}; s['mix']['strs'] = {'size': 1, **eq, 'level': 0, 'reverb': .5}; s['mix']['timp'] = {**eq, 'level': 0, 'reverb': .45}
    for k, rv in dict(cello=.5, nylon=.35, choir=.6, organ=.5, bells=.4, perc=.35).items(): s['mix'][k] = {**eq, 'level': 0, 'reverb': rv}
    for k in NEW: s['feel'][k] = 0
    s['mix']['level'] = -5       # with every part in, room for the loud sections to stand above the quiet ones
    (W / 'medley.rock').write_text(json.dumps(s, indent=1)); print('medley.rock;', lost, 'notes shared a line and were left out')
if __name__ == '__main__': {'song': song, 'guitars': guitars, 'tracker': tracker, 'render': render}[sys.argv[1]](*sys.argv[2:])
