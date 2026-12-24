"""overlay.py - a score that scrolls like PFRock's, laid over the Christmas film. Input: the film's perf.json (notes) and shots.json (who is on screen); both read only.
    frame(t, parts, label, w, h, panel='bottom', title=None) -> RGBA uint8, transparent outside the panel; a pure function of its arguments
    overlay.py still T PARTS [LABEL]        one picture on grey -> build/xmas-overlay/still-*.png
    overlay.py film IN.mp4 OUT.mp4 [--from A --to B] [--shots F]     lays it over a finished film (IN '-' = a dark test background, with the music)
    overlay.py png DIR --from A --to B      transparent PNGs, one a frame
Tab for fretted parts, a grid for drums, notes on staves for the rest. Clefs, accidentals and meter digits are engraved outlines (smufl.py).
Barlines stand left of all that belongs to the downbeat (bars()); the notes stay at their times."""
import sys, os, json, math, bisect, functools, subprocess, argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[2]; ANIM = Path(os.environ.get('XMAS_ANIM', ROOT / 'build/xmas-anim')); OUT = ROOT / 'build/xmas-overlay'; MIX = ROOT / 'build/xmas/final/christmas-medley.wav'
FPS, PXF, SS, TILE = 30, 10, 3, 1200; PPS = FPS * PXF       # whole pixels a frame: no shimmer. SS: drawn this much larger, then reduced
INK, DIM, GO, LIT, ACC, LINE, BAR, STAFF, HEAD = '#f0ebe4', '#b9afa4', '#ff7d55', '#ff8a4f', '#ffb26b', '#5c554d', '#8d837a', '#7a7168', '#f7d9a5'
rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
FACE = {'ui': ('/System/Library/Fonts/Avenir Next.ttc', 2), 'mono': ('/System/Library/Fonts/Menlo.ttc', 1), 'it': ('/System/Library/Fonts/Supplemental/Georgia Italic.ttf', 0), 'num': ('/System/Library/Fonts/Supplemental/Georgia Bold.ttf', 0)}
@functools.lru_cache(None)
def font(k, px): return ImageFont.truetype(FACE[k][0], round(px), index=FACE[k][1])
sys.path.insert(0, str(Path(__file__).resolve().parent)); import written, smufl
P = json.loads((ANIM / 'perf.json').read_text()); written.apply(P['parts']); PART, BEATS, SECS = P['parts'], P['beats'], P['sections']
TAB = dict(rhythm=6, lead=6, mid=6, high=6, nylon=6, bass=4); OPEN = {6: 'E B G D A E'.split(), 4: 'G D A E'.split()}
DR = [('Crash', ('crash1', 'crash2')), ('Ride', ('ride', 'hat', 'open', 'bell', 'foot')), ('Toms', ('tom1', 'tom2', 'floor')), ('Snare', ('snare',)), ('Kick', ('kick',))]
UNP = dict(sleigh='Sleigh bells', bassdrum='Bass drum', cymbal='Cymbal')
CLEF = dict(violin1='tr', violin2='tr', viola='alto', cello='bc', solo_cello='bc', dbass='db', glock='gl', chimes='tr', timpani='bc', choir_s='tr', choir_a='tr', choir_t='bc', choir_b='bc')
NAME = dict(rhythm='Rhythm guitar', lead='Lead guitar', mid='Guitar 3', high='Guitar 4', nylon='Nylon guitar', bass='Bass', drums='Drums', violin1='Violins 1', violin2='Violins 2', viola='Violas', cello='Cellos', solo_cello='Solo cello', dbass='Double basses', piano='Piano', organ='Organ', glock='Glockenspiel', chimes='Tubular bells', timpani='Timpani', choir_s='Sopranos', choir_a='Altos', choir_t='Tenors', choir_b='Basses', **UNP)
LOW = dict(tr=30, alto=24, bc=18, db=18, gl=30); OCT = dict(tr=0, alto=0, bc=0, db=12, gl=-24); LET = 'FCGDAEB'; mod = lambda a, b: a % b

# ---- what a shot's parts become: lanes, each with its notes
def spell(m, f):
    """as staff.js: the name nearest to the key on the line of fifths -> (step: 7 an octave, C0 = 0; alteration)"""
    for p in range(f - 3, f + 9):
        if (p * 7 - m) % 12 == 0: L = LET[(p + 1) % 7]; a = (p + 1) // 7; o = (m - a) // 12 - 1; return o * 7 + 'CDEFGAB'.index(L), a
def section(t): return next((s for s in reversed(SECS) if s['t0'] <= t + 1e-3), SECS[0])
SEC = {s['name']: s for s in SECS}
def quarters(n): return n.get('qd', .5) * (1.5 if SEC[n['sec']]['meter'][1] == 8 else 1)
VAL = [(4, 1, 0), (3, 2, 1), (2, 2, 0), (1.5, 4, 1), (1, 4, 0), (.75, 8, 1), (.5, 8, 0), (.375, 16, 1), (.25, 16, 0), (.125, 32, 0)]
def value(q): return next(((b, d) for v, b, d in VAL if q >= v * .93), (32, 0))
@functools.lru_cache(None)
def lanes(parts):
    """-> tuple of (kind, name, ((part, notes, stem), ...))"""
    ps = [p for p in parts if p in PART]; o = []; ch = [p for p in ps if p.startswith('choir')]
    if ch:
        for nm, two in (('Sopranos, altos', ('choir_s', 'choir_a')), ('Tenors, basses', ('choir_t', 'choir_b'))):
            q = [p for p in two if p in ch]
            if q: o.append((CLEF[q[0]], nm if len(q) == 2 else NAME[q[0]], tuple((p, 0 if len(q) == 1 else 1 if p == two[0] else -1) for p in q)))
    for p in ps:
        if p in TAB: o.append(('tab', NAME[p], ((p, 0),)))
        elif p == 'drums': o.append(('drums', NAME[p], ((p, 0),)))
        elif p in UNP: o.append(('hits', NAME[p], ((p, 0),)))
        elif p in ('piano', 'organ'): o += [('tr', NAME[p], ((p + '/R', 0),)), ('bc', '', ((p + '/L', 0),))]
        elif p in CLEF: o.append((CLEF[p], NAME[p], ((p, 0),)))
    return tuple(o[:2])
HMAX = 330 - 44 - 6       # HMAX: what two lanes share, so that the panel stays in the lowest 32 % of the picture
def system(L):       # two staves that belong together: 'brace' for one player's two hands (barlines run through both), 'bracket' for the choir (barlines stay apart, as for singers)
    if len(L) != 2: return None
    a, b = (l[2][0][0] for l in L); return 'brace' if a.endswith('/R') and b.endswith('/L') and a[:-2] == b[:-2] else 'bracket' if a.startswith('choir') and b.startswith('choir') else None
KEYX, KEYD, EDGE = 3.76, .92, .3; KEYW = lambda f: KEYX + KEYD * abs(f) + .7 + 1.63 + .15       # clef, key and meter, in line spaces: the key begins a space after the bass clef's dots; KEYD: from one accidental to the next; EDGE: how far the staff begins before the clef's column
def units(k, r): return max(r[0] / 2 + 1.3, {'tr': 5.8, 'gl': 7}.get(k, 5.3)), max(r[1] / 2, .9) + 1.1       # line spaces above and below the bottom line
@functools.lru_cache(512)
def layout(parts, span):
    """-> ((lane, room, y0, sp), ...), as large as fits what is played in the shot"""
    L = lanes(parts); two = len(L) == 2; H = HMAX if two else 240; o = []; st = [l for l in L if l[0] not in ('tab', 'drums', 'hits')]
    U = {l: units(l[0], reach(l, span)) for l in st}; need = sum(sum(U[l]) for l in st); left = H; rows = {}
    for l in L:
        if l[0] == 'tab': rows[l] = TAB[l[2][0][0]]
        elif l[0] == 'drums': rows[l] = len(DR)
    if two and any(l[0] == 'hits' for l in L): left -= 58
    if len(st) == 2 or not two: room = {l: left for l in st} if not two else {l: left * sum(U[l]) / need for l in st}
    else: room = {l: left * (.55 if rows else 1) for l in st}
    res = {l: 17 + (32 if any(q.get('pm') for q in notes(l[2][0][0])) else 17) for l in L if l[0] == 'tab'}; ssp = min([16.2] + [room[l] / sum(U[l]) for l in st]); tl = left - sum(room.values()); tot = sum(rows.values()); m = {l: res.get(l, 14) for l in rows}
    sy = system(L)
    if sy:       # one system: the staves keep at most 7 spaces between them, what is left over goes above and below; room for the brace left of the key
        w = max(KEYW(z['key']['sharps']) for z in SECS if z['t0'] < span[1] and z['t1'] > span[0]); ssp = min(ssp, (COL - 34) / (w + EDGE)); a, b = L; free = H - need * ssp; gap = min(free, max(0, 7 - (U[a][1] + U[b][0] - 4)) * ssp); top = (free - gap) / 2
        ya = top + U[a][0] * ssp; ra = int(ya + U[a][1] * ssp + gap / 2); yb = ya + (U[a][1] + U[b][0]) * ssp + gap - ra; return ((a, ra, ya, ssp, sy == 'brace' and 'down'), (b, int(H) - ra, yb, ssp, sy == 'brace' and 'up'))
    if st: ssp = min(ssp, (COL - 17) / max(EDGE + KEYW(z['key']['sharps']) for z in SECS if z['t0'] < span[1] and z['t1'] > span[0]))
    for l in L:
        k = l[0]
        if k == 'hits': r = 58 if two else 90; o.append((l, r, r / 2, 40)); continue
        if k in ('tab', 'drums'):
            r = int(tl) if len(rows) == 1 else int(m[l] + (tl - sum(m.values())) * rows[l] / tot); n = rows[l]
            if k == 'tab': sp = min(36, (r - res[l]) / (n - 1)); o.append((l, r, (r - res[l] - sp * (n - 1)) / 2 + 17, sp))
            else: sp = min(44, (r - 8) / n); o.append((l, r, (r - sp * n) / 2, sp))
            continue
        r = int(room[l]); up, dn = U[l]; o.append((l, r, (r - (up + dn) * ssp) / 2 + up * ssp, ssp))
    return tuple(o)
@functools.lru_cache(None)
def notes(key):
    p, _, hand = key.partition('/'); return [n for n in PART[p] if not hand or (n.get('hand', 'R') == 'R') == (hand == 'R')]
@functools.lru_cache(None)
def chords(key, kind):
    """notes struck together, with their written shape: what the staff draws"""
    G = []
    for n in sorted(notes(key), key=lambda n: (n['t'], n['midi'])):
        if G and abs(n['t'] - G[-1]['t']) < .03 and n['sec'] == G[-1]['sec']: G[-1]['n'].append(n)
        else: G.append(dict(t=n['t'], n=[n], sec=n['sec'], bar=n['bar'], q=n['q']))
    seen, acc = None, {}
    for i, g in enumerate(G):
        for n in g['n']:       # struck things have no written length: up to the next stroke, a beat at most
            if 'qd' not in n: n['qd'] = min(1, max(.125, G[i + 1]['q'] - g['q'])) if i + 1 < len(G) and G[i + 1]['sec'] == g['sec'] else 1
        s = SEC[g['sec']]; f = s['key']['sharps']; sig = {(LET[i] if f > 0 else LET[6 - i]): (1 if f > 0 else -1) for i in range(abs(f))}
        if (g['sec'], g['bar']) != seen: seen, acc = (g['sec'], g['bar']), {}
        g['end'] = max(n['end'] for n in g['n']); g['v'] = value(max(quarters(n) for n in g['n'])); H = []
        for m in sorted({n['midi'] for n in g['n']}):
            d, a = spell(m + OCT[kind], f); L = 'CDEFGAB'[d % 7]; was = acc.get(d, sig.get(L, 0)); H.append((d, a if a != was else None)); acc[d] = a
        g['h'] = H; g['beat'] = (g['sec'], g['bar'], math.floor(g['q'] + .02))
    return G
def reach(lane, span):       # how far notes and stems go above and below the bottom line, in steps
    k = LOW[lane[0]]; d = [h[0] + e for key, st in lane[2] for g in chords(key, lane[0]) if span[0] - 2 <= g['end'] and g['t'] <= span[1] + 5 for h in g['h'] for e in ((0, 6) if st > 0 else (0, -6) if st < 0 else (0,))]; return max(d + [k + 8]) - k, k - min(d + [k])

# ---- drawing, all in units of the finished picture; the canvas is SS times larger
class Pen:
    def __init__(s, w, h, x0=0): s.im = Image.new('RGBA', (w * SS, h * SS), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im); s.x0 = x0
    def X(s, x): return (x - s.x0) * SS
    def rect(s, x, y, w, h, c, r=0):
        if w <= 0 or h <= 0: return
        q = [s.X(x), y * SS, s.X(x + w) - 1, (y + h) * SS - 1]; (s.d.rounded_rectangle(q, r * SS, fill=c) if r else s.d.rectangle(q, fill=c))
    def dot(s, x, y, r, c): s.d.ellipse([s.X(x - r), (y - r) * SS, s.X(x + r), (y + r) * SS], fill=c)
    def line(s, pts, w, c, cap=True):
        q = [(s.X(x), y * SS) for x, y in pts]; s.d.line(q, fill=c, width=max(1, round(w * SS)), joint='curve')
        if cap: [s.d.ellipse([x - w * SS / 2, y - w * SS / 2, x + w * SS / 2, y + w * SS / 2], fill=c) for x, y in (q[0], q[-1])]
    def path(s, x, y, sp, seg, w, c):       # staff.js's path(): points and Bezier curves in line spaces, y up
        o = [tuple(seg[0])]
        for q in seg[1:]:
            if len(q) == 2: o.append(tuple(q)); continue
            a = o[-1]; o += [tuple((1 - u) ** 3 * a[i] + 3 * (1 - u) ** 2 * u * q[i] + 3 * (1 - u) * u * u * q[2 + i] + u ** 3 * q[4 + i] for i in (0, 1)) for u in np.linspace(.05, 1, 20)]
        for a, b in zip(o, o[1:]): s.line([(x + a[0] * sp, y - a[1] * sp), (x + b[0] * sp, y - b[1] * sp)], w * sp, c)
    def oval(s, x, y, a, b, c, hole=None):       # a note head, tilted
        th = np.linspace(0, 2 * np.pi, 48); k = -.35; f = lambda a, b, k: [(s.X(x + a * math.cos(u) * math.cos(k) - b * math.sin(u) * math.sin(k)), (y + a * math.cos(u) * math.sin(k) + b * math.sin(u) * math.cos(k)) * SS) for u in th]
        s.d.polygon(f(a, b, k), fill=c)
        if hole: s.d.polygon(f(a * hole[0], b * hole[1], hole[2]), fill=(0, 0, 0, 0))
    def text(s, x, y, t, f, px, c, anchor='mm'): s.d.text((s.X(x), y * SS), t, font=font(f, px * SS), fill=c, anchor=anchor)
    def glyph(s, code, x, y, sp, c):       # an engraved shape, its origin at x, y; drawn 4 times larger still
        l, b, r, t = smufl.box(code); X0, Y0 = math.floor(s.X(x + l * sp)) - 1, math.floor((y - t * sp) * SS) - 1; w, h = math.ceil((r - l) * sp * SS) + 3, math.ceil((t - b) * sp * SS) + 3; m = Image.new('L', (w * 4, h * 4)); d = ImageDraw.Draw(m)
        for k, ink in smufl.outline(code): d.polygon([((s.X(x + u * sp) - X0) * 4, ((y - v * sp) * SS - Y0) * 4) for u, v in k], fill=255 if ink else 0)
        q = Image.new('RGBA', s.im.size, (*rgb(c), 0)); q.paste(Image.new('RGB', (w, h), rgb(c)), (X0, Y0)); a = Image.new('L', s.im.size); a.paste(m.resize((w, h), Image.BOX), (X0, Y0)); q.putalpha(a); s.im.alpha_composite(q)
    def out(s): return np.asarray(s.im.convert('RGBa').resize((s.im.width // SS, s.im.height // SS), Image.BOX)).astype(np.float32) / 255       # colour already multiplied by alpha
ACCG = {1: 0xE262, -1: 0xE260, 0: 0xE261, 2: 0xE263, -2: 0xE264}; CLEFG = dict(tr=(0xE050, 1), gl=(0xE054, 1), alto=(0xE05C, 2), bc=(0xE062, 3), db=(0xE064, 3))       # the glyph, and the line it stands on
def clef(p, x, y0, sp, kind, c): g, l = CLEFG[kind]; p.glyph(g, x + .1 * sp, y0 - l * sp, sp, c)
def ledger(kind, H): return H[0][0] <= LOW[kind] - 2 or H[-1][0] >= LOW[kind] + 10
def accidentals(kind, H):
    """-> [(step, alteration, left edge from the note's middle in line spaces), ...]: clear of head and ledger lines; a second column where two would touch"""
    o, cols = [], []; r = 1.32 if ledger(kind, H) else .98
    for d, a in H:
        if a is None: continue
        k = next((k for k in range(9) if all(q[0] != k or abs(q[1] - d) >= 6 for q in cols)), 0); cols.append((k, d)); o.append((d, a, -r - 1.12 * k - smufl.box(ACCG[a])[2]))
    return o
SHARP = dict(tr=(38, 35, 39, 36, 33, 37, 34), bc=(24, 21, 25, 22, 19, 23, 20), alto=(31, 28, 32, 29, 26, 30, 27)); FLAT = dict(tr=(34, 37, 33, 36, 32, 35, 31), bc=(20, 23, 19, 22, 18, 21, 17), alto=(27, 30, 26, 29, 25, 28, 24))
GAP = 6       # pixels between a barline and a number or a drum block
DIG = lambda sp: min(30, sp * 1.1)       # a fret number's size
@functools.lru_cache(4096)
def wide(s, dg): return font('mono', dg * SS).getlength(s) / SS
@functools.lru_cache(64)
def onsets(U):
    """what a lane strikes, in the order written: [((section, quarter), x, left edge, right edge), ...] with all that hangs on the notes (no sustain lines)"""
    lane, _, _, sp = U[:4]; kind = lane[0]; I = {z['name']: i for i, z in enumerate(SECS)}; o = []
    if kind in ('tab', 'drums', 'hits'):
        for q in notes(lane[2][0][0]): x = q['t'] * PPS; a, b = (wide(str(q['fret']), DIG(sp)) / 2,) * 2 if kind == 'tab' else (2, 13); o.append(((I[q['sec']], q['q']), x, x - a, x + b))
        return sorted(o)
    hw = .64
    for key, stem in lane[2]:
        C = chords(key, kind); n = {}
        for g in C: n[g['beat']] = n.get(g['beat'], 0) + (g['v'][0] >= 8)
        for g in C:
            H = g['h']; led = ledger(kind, H); l = 1.15 if led else .72; r = l; b, dots = g['v']; prev = None
            for d, _ in H: two = prev is not None and d - prev == 1; r = max(r, (2 * hw if two else 0) + (1.4 if dots else .72)); prev = None if two else d
            if b >= 8 and n[g['beat']] == 1: up = stem > 0 if stem else (LOW[kind] + 4 - H[0][0]) >= (H[-1][0] - LOW[kind] - 4); r = max(r, (hw if up else -hw) + .95)
            x = g['t'] * PPS; o.append(((I[g['sec']], g['q']), x, x - max([l] + [-a[2] for a in accidentals(kind, H)]) * sp, x + r * sp))
    return sorted(o)
@functools.lru_cache(64)
def bars(L, span):
    """the lines of a panel, the same for all its lanes: ((middle, the width of a barline or 0 for a beat line, the beat's first note, width), ...). A line stands left of the first note's number, head, ledger lines and accidentals; where the previous note leaves no room, in the middle of the gap (before a rest: close behind the note)"""
    O = [onsets(u) for u in L]; st = [u[3] for u in L if u[0][0] in LOW]; air = max([GAP] + [.5 * sp for sp in st]); norm = max([1.65 * sp + 1 for sp in st], default=0)
    K = [[q[0] for q in o] for o in O]; MR = [np.maximum.accumulate([-1e9] + [q[3] for q in o]) for o in O]; ML = [np.minimum.accumulate(([q[2] for q in o] + [1e9])[::-1])[::-1] for o in O]; B = []
    for b in BEATS:
        i = next(i for i, z in enumerate(SECS) if z['name'] == b['section']); q = b['bar'] * SECS[i]['beats'] + b['beat'] - .02; k = [bisect.bisect_left(z, (i, q)) for z in K]; hit = [o[j] for o, j in zip(O, k) if j < len(o) and o[j][0] < (i, q + .04)]
        B.append((b, min([z[1] for z in hit], default=b['t'] * PPS), min(m[j] for m, j in zip(ML, k)), max(m[j] for m, j in zip(MR, k)), hit))
    if not st: norm = max([z[1] - z[2] for b, *_, hit in B if span[0] - 3 < b['t'] < span[1] + 5 for z in hit], default=2) + GAP + 1       # the same distance from bar to bar
    o = []
    for b, x, left, right, _ in B:
        w = 2 if b['down'] else 1; X = min(x - norm, left - air - w / 2)
        if X - air - w / 2 < right: X = min((left + right) / 2, right + air + w / 2); w = min(w, max(1, (left - right) / 3))
        o.append(((round(X - w / 2) + w / 2) if left - right > 8 else X, w if b['down'] else 0, x, w))
    return tuple(o)
def upto(e, B):       # where a sustain line ends: one that ends with the bar stops at the barline
    return next((x - 5 for x, down, xb, _ in B if down and x - 5 < e <= xb + 20), e)
def seen(L, x0, x1, pad=80): return [n for n in L if n['t'] * PPS < x1 + pad and max(n['end'], n['t']) * PPS > x0 - pad]
@functools.lru_cache(160)
def tile(U, i, lit, Q):
    """a stretch of the lane, TILE pixels wide. lit: the notes alone, in the colour of sounding notes; None: the empty staff. Q: (the panel's lanes, the shot), for the barlines"""
    lane, room, y0, sp = U[:4]; x0 = i * TILE; x1 = x0 + TILE; p = Pen(TILE, room, x0); kind = lane[0]; ink = LIT if lit else INK
    lines = [q for q in bars(*Q) if x0 - 700 < q[0] < x1 + 700]
    if kind == 'tab':
        n = TAB[lane[2][0][0]]; h = sp * (n - 1)
        if not lit:
            for k in range(n): p.rect(x0, y0 + k * sp - .75, TILE, 1.5, LINE)
            for x, down, _, w in lines: p.rect(x - w / 2, y0, w, h, BAR if down else '#3a3632')
        dg = DIG(sp)
        N = seen(notes(lane[2][0][0]), x0, x1)
        for q in N:
            x = q['t'] * PPS; y = y0 + (q['string'] - 1) * sp; s = str(q['fret']); w = wide(s, dg); e = q['end'] * PPS
            if e - x > w + 26 and not q.get('pm'): e = upto(e - 4, [z for z in lines if z[0] > x]) + 4; e - x - w / 2 - 8 > 12 and p.rect(x + w / 2 + 4, y - 2, e - x - w / 2 - 8, 4, (*rgb(ink), 150), 2)       # no stub before a barline
        for q in N:
            x = q['t'] * PPS; y = y0 + (q['string'] - 1) * sp; s = str(q['fret']); w = wide(s, dg)
            if not lit: p.rect(x - w / 2 - 2, y - dg * .42, w + 4, dg * .84, '#161412')
            p.text(x, y + .5, s, 'mono', dg, ink if lit or not q.get('accent') else ACC)
        y = y0 + h + 23; T = sorted({round(q['t'], 2): q for q in notes(lane[2][0][0]) if x0 - 700 < q['t'] * PPS < x1 + 700}.values(), key=lambda q: q['t']) if not lit else []; run = []
        for q in T + [None]:
            if q and q.get('pm') and (not run or q['t'] - run[-1]['t'] < .8): run.append(q); continue
            if run: a, b = run[0]['t'] * PPS, run[-1]['t'] * PPS; p.text(a - 8, y, 'PM', 'ui', 17, '#d99b78', 'lm'); p.rect(a + 24, y - 1, max(0, b - a - 16), 2, '#8a6552')
            run = [q] if q and q.get('pm') else []
        if not lit:
            for q in N:
                if q.get('vib') and q['end'] - q['t'] > .45: x = q['t'] * PPS + 20; yy = y0 + (q['string'] - 1) * sp - 11; m = min([5, int((q['end'] - q['t']) * PPS / 22)] + [int((z - GAP - 1 - x) / 22) for z, down, *_ in lines if down and z > x]); m > 0 and p.line([(x + u, yy + 3.2 * math.sin(u / 11 * math.pi)) for u in np.arange(0, 22 * m, 1.5)], 2, '#d99b78')
    elif kind in ('drums', 'hits'):
        rows = DR if kind == 'drums' else [(lane[1], None)]; cell = sp
        if not lit:
            for k in range(len(rows)): p.rect(x0, y0 + k * cell + (1.5 if kind == 'drums' else -cell / 2), TILE, cell - 3, '#24211f')
            for x, down, _, w in lines: p.rect(x - w / 2, y0 if kind == 'drums' else y0 - cell / 2, w, cell * len(rows) - 3, BAR if down else '#3a3632')
        for q in seen(notes(lane[2][0][0]), x0, x1):
            k = next((i for i, (_, w) in enumerate(rows) if w is None or q['what'] in w), None)
            if k is None: continue
            v = q['vel']; x = q['t'] * PPS; y = y0 + k * cell + (1.5 if kind == 'drums' else -cell / 2); c = '#ffd9a8' if lit else '#ff8a4f' if v > 88 else '#d0572f' if v > 52 else '#7d4330'; long = (q['end'] - q['t']) * PPS
            p.rect(x - 2, y + 2, long if long > 30 else 15, cell - 7, c, 3)
    else:
        Y = lambda d: y0 - (d - LOW[kind]) * sp / 2; hw = .64 * sp
        if not lit:
            for k in range(5): p.rect(x0, y0 - k * sp - .75, TILE, 1.5, STAFF)
            for x, down, *_ in lines:
                if down: top = 0 if U[4:] == ('up',) else y0 - 4 * sp; p.rect(x - 1, top, 2, (room if U[4:] == ('down',) else y0) - top, BAR)
        for key, stem in lane[2]:
            O = [z for z in onsets(U) if x0 - 700 < z[1] < x1 + 700]; G = [g for g in (chords(key, kind) if lit is not None else ()) if x0 - 400 < g['t'] * PPS < x1 + 400 or g['t'] * PPS < x0 < g['end'] * PPS]; groups = {}
            for g in G:
                g['up'] = stem > 0 if stem else (LOW[kind] + 4 - g['h'][0][0]) >= (g['h'][-1][0] - LOW[kind] - 4)
                if g['v'][0] >= 8: groups.setdefault(g['beat'], []).append(g)
            beam = {}
            for B in groups.values():
                if len(B) < 2: continue
                up = stem > 0 if stem else (LOW[kind] + 4 - min(g['h'][0][0] for g in B)) >= (max(g['h'][-1][0] for g in B) - LOW[kind] - 4); yb = min(min(Y(g['h'][-1][0]) for g in B) - 3 * sp, y0 - 2 * sp) if up else max(max(Y(g['h'][0][0]) for g in B) + 3 * sp, y0 - 2 * sp)
                yb = max(4, min(room - 6, yb))
                for g in B: g['up'] = up; beam[id(g)] = yb
                sx = lambda g: g['t'] * PPS + (hw - 1 if up else -hw + 1); p.rect(sx(B[0]) - 1, yb if up else yb - .5 * sp, sx(B[-1]) - sx(B[0]) + 2, .5 * sp, ink)
                for a, b in zip(B, B[1:]):
                    if a['v'][0] >= 16 and b['v'][0] >= 16: p.rect(sx(a), yb + (.8 * sp if up else -1.3 * sp), sx(b) - sx(a), .5 * sp, ink)
                for j, g in enumerate(B):
                    if g['v'][0] >= 16 and not (j and B[j - 1]['v'][0] >= 16) and not (j + 1 < len(B) and B[j + 1]['v'][0] >= 16): p.rect(sx(g) if j == 0 else sx(g) - 1.1 * sp, yb + (.8 * sp if up else -1.3 * sp), 1.1 * sp, .5 * sp, ink)
            for g in G:
                x = g['t'] * PPS; base, dots = g['v']; lo, hi = g['h'][0][0], g['h'][-1][0]; e = upto(g['end'] * PPS - 6, [z for z in lines if z[0] > x]); e = next((z[2] - 5 for z in O if z[1] - z[2] > 1.2 * sp and x + 9 < z[2] - 5 < e <= z[1] + 20), e); tr = g['n'][0].get('art') == 'trem'
                if not lit:
                    for d in [*range(LOW[kind] - 2, lo - 1, -2), *range(LOW[kind] + 10, hi + 1, 2)]: p.rect(x - 1.15 * sp, Y(d) - .75, 2.3 * sp, 1.5, BAR)
                if base < 32 and base > 1:
                    ye = beam.get(id(g)); s = x + (hw - 1 if g['up'] else -hw + 1); far = Y(lo if g['up'] else hi); tip = ye if ye is not None else max(3, min(room - 3, Y(hi) - 3.3 * sp if g['up'] else Y(lo) + 3.3 * sp)); p.line([(s, far), (s, tip)], .13 * sp, ink, False)
                    if ye is None and base >= 8:
                        for j in range(1 if base == 8 else 2): v = 1 if g['up'] else -1; yy = tip + v * j * .85 * sp; p.path(s, yy, sp, [[0, 0], [.1, -v * .9, 1.1, -v * 1.1, .75, -v * 2.3]], .2, ink)
                    if tr:
                        for j in range(3): yy = (tip + (Y(hi) if g['up'] else Y(lo))) / 2 + (j - 1) * .6 * sp; p.line([(s - .6 * sp, yy + .2 * sp), (s + .6 * sp, yy - .2 * sp)], .28 * sp, ink, False)
                prev = None
                for d, a in g['h']:
                    xx = x + (2 * hw - 2 if prev is not None and d - prev == 1 else 0); y = Y(d); (p.oval(xx, y, .68 * sp, .47 * sp, ink) if base >= 4 else p.oval(xx, y, .72 * sp, .5 * sp, ink, (.62, .72, -.75) if base == 2 else (.55, .8, .9))); prev = d if xx == x else None
                    if dots: p.dot(xx + 1.2 * sp, y - (.5 * sp if (d - LOW[kind]) % 2 == 0 else 0), .17 * sp, ink)
                    if e - xx > 60 and base <= 4: p.rect(xx + 1.7 * sp, y - 2, e - xx - 1.7 * sp, 4, (*rgb(ink), 105), 2)
                for d, a, l in accidentals(kind, g['h']): p.glyph(ACCG[a], x + l * sp, Y(d), sp, ink)
                if g['n'][0].get('art') in ('short', 'pizz'): p.dot(x, Y(lo) + .95 * sp if g['up'] else Y(hi) - .95 * sp, .17 * sp, ink)
    return p.out()
def strip(U, a, n, lit, Q):
    room = U[1]; o = np.zeros((room, n, 4), np.float32); x = max(a, 0)
    while x < a + n: i = x // TILE; k = min((i + 1) * TILE, a + n) - x; o[:, x - a:x - a + k] = tile(U, i, lit, Q)[:, x - i * TILE:x - i * TILE + k]; x += k
    return o
@functools.lru_cache(64)
def column(U, w, sec):
    lane, room, y0, sp = U[:4]; p = Pen(w, room); k = lane[0]
    if k == 'tab': n = TAB[lane[2][0][0]]; [p.text(w - 22, y0 + j * sp, s, 'ui', min(22, sp * .8), DIM) for j, s in enumerate(OPEN[n])]
    elif k == 'drums': [p.text(w - 14, y0 + (j + .5) * sp, nm, 'ui', min(23, sp * .7), DIM, 'rm') for j, (nm, _) in enumerate(DR)]
    elif k == 'hits': p.text(w - 14, y0, lane[1], 'ui', 20, DIM, 'rm')
    else:
        s = SEC[sec]; f = s['key']['sharps']; x = w - KEYW(f) * sp       # as wide as the key needs; four sharps at the largest size still start inside the label's margin
        for j in range(5): p.rect(x - EDGE * sp, y0 - j * sp - .75, w - x + EDGE * sp, 1.5, STAFF)
        clef(p, x, y0, sp, k, INK); q = {'db': 'bc', 'gl': 'tr'}.get(k, k); [p.glyph(ACCG[1 if f > 0 else -1], x + (KEYX + KEYD * i) * sp, y0 - ((SHARP if f > 0 else FLAT)[q][i] - LOW[q]) * sp / 2, sp * .95, INK) for i in range(abs(f))]
        for j, m in enumerate(s['meter']): b = smufl.box(0xE080 + m); p.glyph(0xE080 + m, w - (.15 + 1.63 / 2 + .92 * (b[0] + b[2]) / 2) * sp, y0 - (3 - 2 * j) * sp, .92 * sp, INK)
    return p.out()
@functools.lru_cache(16)
def joint(kind, h, sp):
    """what joins a system's staves at the left, h high: 30 pixels, the last 2 are the line down both staves"""
    p = Pen(30, h + 12); m = 6; p.rect(28, m, 2, h, INK)
    if kind == 'bracket':
        p.rect(17, m - 3, 5, h + 6, INK)
        for y, v in ((m - 3, -1), (m + h + 3, 1)): p.line([(17 + u, y + v * (.5 + u * u / 45)) for u in np.linspace(1, 11, 12)], 2, INK)
    else:
        q = lambda P, u: sum(c * a for c, a in zip(((1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u * u, u ** 3), P)); V = np.linspace(0, 1, 60); H2 = h / 2
        for v in (1, -1):       # each half: an outer and an inner curve, thin at the tip and at the point, thick between
            y = lambda k: m + H2 + v * H2 * k; a = [(q((25, 4, 19, 7), u), y(1 - q((0, .22, .72, 1), u))) for u in V]; b = [(q((25, 11, 24, 7), u), y(1 - q((0, .22, .66, 1), u))) for u in V]
            p.d.polygon([(x * SS, y * SS) for x, y in a + b[::-1]], fill=INK); p.line(a, .9, INK)
    return p.out()
@functools.lru_cache(64)
def words(t, f, px, c): w = int(font(f, px).getlength(t)) + 14; p = Pen(w, int(px * 1.5)); p.text(6, px * .75, t, f, px, c, 'lm'); return p.out()
def over(dst, src, x, y, a=1.):       # both multiplied by their alpha
    h, w = src.shape[:2]; X0, Y0 = max(0, x), max(0, y); X1, Y1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 > X0 and Y1 > Y0: s = src[Y0 - y:Y1 - y, X0 - x:X1 - x] * a; d = dst[Y0:Y1, X0:X1]; d *= 1 - s[..., 3:]; d += s
def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)

# ---- the panel
MX, COL, HEADX, CHIP, PAD, FOOT = 48, 176, 400, 44, 6, 16       # margins, the fixed column, the playhead from the panel's left edge, the label's line
@functools.lru_cache(16)
def plate(w, h): p = Pen(w, h); p.rect(0, 0, w, h, (18, 17, 16, 205), 18); return p.out()
@functools.lru_cache(8)
def shade(n, head):
    x = np.arange(n); a = np.where(x < head, .5 + .5 * np.clip(1 - (head - x) / 140, 0, 1) ** 2, 1.) * np.clip(x / 40, 0, 1) * np.clip((n - x) / 150, 0, 1); return a.astype(np.float32)[None, :, None]
def panel(t, parts, label, span):
    """-> premultiplied RGBA of the panel alone, or None"""
    L = layout(tuple(parts), span)
    if not L: return None
    Q = L, tuple(span); W = 1920 - 2 * MX; H = CHIP + PAD + sum(u[1] for u in L); o = plate(W, H).copy(); f = round(t * FPS); a = f * PXF - (HEADX - COL); n = W - COL; sh = shade(n, HEADX - COL); y = CHIP; sec = section(t)['name']
    now = lambda q: q['t'] <= t + .017 and t < max(q['end'], q['t'] + ring); ring = .16; level = lambda q: 1 if q['end'] - q['t'] > .1 else max(0, 1 - (t - q['t']) / ring)
    for u in L:
        lane, room, y0, sp = u[:4]; s = strip(u, a, n, 0, Q) * sh; end = round(span[1] * PPS) - a - 20; G = np.zeros((room, n), np.float32); kind = lane[0]       # G: where the drawing in the colour of sounding notes shows
        ring = 1.2 if lane[2][0][0] == 'chimes' else .16       # s that a stroke without a length stays lit: a tubular bell rings on
        if lane[2][0][0] == 'chimes' and 0 <= end < n: s[:, end:] = (strip(u, a, n, None, Q) * sh)[:, end:]       # one stroke in four bars: the next, which this panel never reaches, is not announced (the owner, 2026-12-24)
        def light(yc, r, x, e, v): G[max(0, int(yc - r)):max(0, int(yc + r)), max(0, x):max(0, min(n, e))] = v
        if kind in ('tab', 'drums', 'hits'):
            N = notes(lane[2][0][0])
            for i, q in enumerate(N):
                if not now(q): continue
                k = q['string'] - 1 if kind == 'tab' else 0 if kind == 'hits' else next((i for i, (_, w) in enumerate(DR) if q['what'] in w), 0) + .5; x = round(q['t'] * PPS) - a; e = round(q['end'] * PPS) - a
                if kind == 'tab': nx = next((round(z['t'] * PPS) - a for z in N[i + 1:i + 40] if z['string'] == q['string'] and z['t'] > q['t'] + .02), n); light(y0 + k * sp, sp / 2, x - 19, max(x + 19, min(e, nx - 19)), level(q))
                else: light(y0 + k * sp, sp / 2, x - 4, max(x + 16, e), level(q))
        else:
            for key, _ in lane[2]:
                C = chords(key, kind)
                for i, q in enumerate(C):
                    if not now(q): continue
                    nx = round(C[i + 1]['t'] * PPS) - a if i + 1 < len(C) else n; x = round(q['t'] * PPS) - a; clear = max([1.3] + [.1 - z[2] for z in accidentals(kind, C[i + 1]['h'])] if i + 1 < len(C) else [1.3])       # not into the next note's accidental
                    for d, _ in q['h']: light(y0 - (d - LOW[kind]) * sp / 2, .7 * sp, x - int(sp), max(x + int(sp), min(nx - int(clear * sp), round(q['end'] * PPS) - a)), level(q))
        if G.any(): g = G[..., None]; s = s * (1 - g) + strip(u, a, n, 1, Q) * g + s * g * (1 - strip(u, a, n, 1, Q)[..., 3:])
        over(o, s, COL, y); over(o, column(u, COL, sec), 0, y); y += room
    sy = system(tuple(u[0] for u in L))
    if sy: a, b = L; x = round(COL - (EDGE + KEYW(SEC[sec]['key']['sharps'])) * a[3]); top = CHIP + a[2] - 4 * a[3]; over(o, joint(sy, round(CHIP + a[1] + b[2] - top), a[3]), x - 28, round(top) - 6)
    p = np.zeros((H - CHIP - PAD + 6, 3, 4), np.float32); p[:] = np.array([*rgb(HEAD), 255]) / 255 * .85; over(o, p, HEADX - 1, CHIP - 4)
    lab = label or ('Choir' if len(L) == 2 and all(u[0][2][0][0].startswith('choir') for u in L) else ' / '.join(dict.fromkeys(u[0][1] for u in L if u[0][1]))); over(o, words(lab, 'ui', 28, GO), 18, 6)
    s = section(t); bar = max((b for b in BEATS if b['t'] <= t + 1e-3), key=lambda b: b['t'], default=BEATS[0]); q = words(f"{s['title']}   bar {bar['bar'] + 1}", 'ui', 22, DIM); over(o, q, W - q.shape[1] - 18, 9); return o
def frame(t, parts=(), label=None, w=1920, h=1080, panel_at='bottom', title=None, title_age=None, alpha=1., raw=False, span=None):
    """span: the shot's start and end, by which the staves are fitted. title_age: seconds since the title appeared (it stays 4.5 s)"""
    o = np.zeros((1080, 1920, 4), np.float32); q = panel(t, tuple(parts), label, tuple(span) if span else (section(t)['t0'], section(t)['t1'])) if panel_at != 'none' else None
    if q is not None: over(o, q, MX, 1080 - FOOT - q.shape[0] if panel_at == 'bottom' else FOOT, alpha)
    if title:
        u = 1.5 if title_age is None else title_age; a = ease(u / .6) * ease((4.5 - u) / .7)
        if a > 0: k = words(title, 'ui', 66, '#fff6e6'); d = words(title, 'ui', 66, '#0b0d14'); y = 56 if panel_at != 'top' else 960; [over(o, d, MX + 18 + i, y + j, a * .35) for i, j in ((3, 4), (-2, 3), (4, 0), (0, 6))]; over(o, k, MX + 18, y, a)
    if (w, h) != (1920, 1080): o = np.asarray(Image.fromarray((o * 255 + .5).astype(np.uint8), 'RGBa').resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
    if raw: return o
    a = np.maximum(o[..., 3:], 1e-6); return np.concatenate([np.clip(o[..., :3] / a, 0, 1), o[..., 3:]], -1).__mul__(255).__add__(.5).astype(np.uint8)

# ---- the shots
STAND_IN = [(0, 14, ('solo_cello',)), (14, 27, ('piano',)), (27, 42, ('violin1', 'solo_cello')), (42, 48, ('piano',)), (48, 53.25, ('viola', 'glock')), (53.25, 58, ('rhythm',)), (58, 62.5, ('drums',)), (62.5, 70.6, ('lead', 'bass')), (70.6, 74.7, ('choir_s', 'choir_a', 'choir_t', 'choir_b')), (74.7, 78.8, ('lead',)), (78.8, 83, ('lead', 'rhythm')), (83, 87, ('drums',)), (87, 91, ()), (91, 110.3, ('nylon',)), (110.3, 119, ('choir_s', 'choir_a', 'choir_t', 'choir_b')), (119, 127.5, ('violin1', 'cello')), (127.5, 129.6, ('timpani',)), (129.6, 135, ('lead', 'rhythm')), (135, 141, ('mid', 'high')), (141, 147, ('choir_s', 'choir_a', 'choir_t', 'choir_b')), (147, 152, ('drums',)), (152, 158.2, ('organ',)), (158.2, 162.3, ('lead', 'bass')), (162.3, 173.1, ('rhythm', 'drums'))]
def shots(path=None):
    f = Path(path) if path else ANIM / 'shots.json'
    if f.exists(): return json.loads(f.read_text())
    o = []
    for a, b, p in STAND_IN:
        o.append(dict(t0=a, t1=b, parts=p, label=None, title=None, panel='bottom'))
    return o
def film_frame(t, S, raw=True):
    i = next((k for k in range(len(S) - 1, -1, -1) if S[k]['t0'] <= t + 1e-4), 0); s = S[i]; a = b = i
    if 'chimes' in s['parts']:       # one panel over several shots
        while a and S[a - 1]['parts'] == s['parts']: a -= 1
        while b + 1 < len(S) and S[b + 1]['parts'] == s['parts']: b += 1
    was = S[i - 1] if i else {}; same = i and tuple(was.get('parts') or ()) == tuple(s['parts'] or ()) and was.get('panel') == s.get('panel')
    ti = next((q for q in reversed(S[:i + 1]) if q.get('title')), None); age = t - ti['t0'] if ti else 9
    return frame(t, tuple(s['parts'] or ()), s.get('label'), panel_at=s.get('panel') or 'bottom', title=ti['title'] if ti and age < 4.5 else None, title_age=age, span=(S[a]['t0'], S[b]['t1']), alpha=1 if same else ease((t - s['t0']) / .25 + .1), raw=raw)
def straight(o): a = np.maximum(o[..., 3:], 1e-6); return (np.concatenate([np.clip(o[..., :3] / a, 0, 1), o[..., 3:]], -1) * 255 + .5).astype(np.uint8)
def _film(a): t, S = a; return (np.clip(film_frame(t, S), 0, 1) * 255 + .5).astype(np.uint8).tobytes()
def film(src, dst, a, b, S):
    from concurrent.futures import ProcessPoolExecutor
    n = round((b - a) * FPS); bg = ['-f', 'lavfi', '-i', f'color=0x1c2a44:s=1920x1080:r={FPS}:d={b - a}'] if src == '-' else ['-ss', str(a), '-i', src]; au = ['-ss', str(a), '-i', str(MIX)]
    c = ['ffmpeg', '-v', 'error', '-y', *bg, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '1920x1080', '-r', str(FPS), '-i', '-', *au, '-filter_complex', f'[0:v]fps={FPS},scale=1920:1080:out_range=pc,format=rgb24[b];[b][1:v]overlay=format=rgb:alpha=premultiplied:shortest=1,scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709[v]', '-map', '[v]', '-map', '2:a', '-t', str(b - a), '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', dst]
    q = subprocess.Popen(c, stdin=subprocess.PIPE)
    with ProcessPoolExecutor(8) as ex:
        for z in ex.map(_film, ((a + i / FPS, S) for i in range(n)), chunksize=30): q.stdin.write(z)
    q.stdin.close(); assert q.wait() == 0; print(dst, n, 'frames')
if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('cmd', choices=('still', 'film', 'png')); A.add_argument('arg', nargs='*'); A.add_argument('--from', dest='a', type=float, default=0); A.add_argument('--to', dest='b', type=float, default=P['duration']); A.add_argument('--shots'); z = A.parse_args(); OUT.mkdir(exist_ok=True)
    if z.cmd == 'still':
        t = float(z.arg[0]); o = frame(t, tuple(z.arg[1].split(',')), z.arg[2] if len(z.arg) > 2 else None, raw=True); bg = np.full((1080, 1920, 3), (.13, .18, .3)); f = OUT / f'still-{t:g}-{z.arg[1].replace(",", "+")}.png'; Image.fromarray(((bg * (1 - o[..., 3:]) + o[..., :3]).clip(0, 1) * 255).astype(np.uint8)).save(f); print(f)
    elif z.cmd == 'film': film(z.arg[0], z.arg[1], z.a, z.b, shots(z.shots))
    else:
        d = Path(z.arg[0]); d.mkdir(parents=True, exist_ok=True); S = shots(z.shots)
        for i in range(round(z.a * FPS), round(z.b * FPS)): Image.fromarray(straight(film_frame(i / FPS, S))).save(d / f'{i:05d}.png', compress_level=1)
