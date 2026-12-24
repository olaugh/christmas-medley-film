"""extract.py - the medley's score and sound for the film: build/xmas-anim/perf.json and audio.npz.
    extract.py                 take the newest consistent medley (score + mix); does nothing if it has not changed
    extract.py --check         and prove the sync: score against every stem and the mix -> sync.json, sync.png; exit code 1 if something is off by more than a frame
    extract.py --mix FILE      another mix (default: the newest build/xmas/medley*.wav or final/*.wav; in final/ if there is one); --vox words|ooh; --force
Reads experiments/xmas-medley and build/xmas, writes only to build/xmas-anim. Every version is copied to build/xmas-anim/src/<hash>/, so the other session can go on working while the film is rendered.
All times are seconds in the mix. The fields are described in DESIGN.md ("Notes: extract.py")."""
import sys, os, re, json, time, hashlib, shutil, subprocess, argparse
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; MED = Path(os.environ.get('XMAS_MEDLEY', ROOT / 'experiments/xmas-medley')); W = Path(os.environ.get('XMAS_BUILD', ROOT / 'build/xmas')); OUT = Path(os.environ.get('XMAS_OUT', ROOT / 'build/xmas-anim')); WEB = ROOT / 'src/rock/web'; FPS = 30
# what a section is called on screen. A section this doesn't know gets its own name; `tune` False = a return or an ending, no title card
TITLE = dict(rest=('God Rest Ye Merry, Gentlemen', True), carol=('Carol of the Bells', True), green=('Greensleeves', True), joy=('Joy to the World', True), tag=('Carol of the Bells', False), end=('Joy to the World', False))
ORCH = dict(chime='chimes', swell='cymbal'); DESK = dict(violin='violin1', violin2='violin2', viola='viola', cello='cello', doublebass='dbass'); CHOIR = ('choir_s', 'choir_a', 'choir_t', 'choir_b')
ART = {8: 'pizz', 9: 'pizz', 10: 'pizz', 11: 'short', 12: 'short', 13: 'short', 16: 'trem'}
STEM = dict(rhythm='rhythm', lead='lead', bass='bass', drums='drums', mid='mid', high='high', nylon='guitar', solo_cello='solo', piano='piano', organ='organ', chimes='bells', glock='bells', sleigh='bells', timpani='perc', bassdrum='perc', cymbal='perc', **{k: 'strings' for k in DESK.values()}, **{k: 'choir' for k in CHOIR})
say = lambda *a: print(*a, flush=True)
def digest(files):
    h = hashlib.sha256()
    for f in files: h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:12]
def write(path, data):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp'); tmp.write_text(data) if isinstance(data, str) else tmp.write_bytes(data); os.replace(tmp, path)

# ---- which medley
def usual_vox(): m = re.search(r"VOX = .*?environ\.get\('VOX', '(\w+)'\)", (MED / 'medley.py').read_text()); return m[1] if m else 'ooh'       # which choir the medley makes when nobody says otherwise
def pick_mix(name=None, vox=None):
    """the newest full mix and its choir. Of several made together: the one in final/, then the one with the choir that medley.py makes by default"""
    c = sorted([*W.glob('medley*.wav'), *(W / 'final').glob('*.wav')], key=lambda f: -f.stat().st_mtime); usual = usual_vox()
    def sung(f):
        if 'words' in f.name: return 'words'
        if f.with_name(f.stem + '-words.wav').exists(): return 'ooh'
        twin = next((q for q in c if q != f and q.parent == W and q.stat().st_size == f.stat().st_size and ('words' in q.name or q.with_name(q.stem + '-words.wav').exists()) and digest_one(q) == digest_one(f)), None); return sung(twin) if twin else usual
    if name: f = Path(name); f = f if f.exists() else W / name; assert f.exists(), f'no such mix: {name}'; return f.resolve(), vox or sung(f.resolve())
    assert c, f'no medley*.wav in {W}'; f = min((f for f in c if c[0].stat().st_mtime - f.stat().st_mtime < 120), key=lambda f: (f.parent.name != 'final', sung(f) != (vox or usual), -f.stat().st_mtime)); return f, vox or sung(f)
def kept(mix): d = mix.parent / 'source'; return d if (d / 'medley.py').exists() and (d / 'band.rock').exists() else None       # a finished mix keeps its score and stems beside it
def sources(mix):
    m, w = (kept(mix),) * 2 if kept(mix) else (MED, W); return [f for f in (m / 'medley.py', m / 'mix.py', m / 'xlib.py', w / 'band.rock', w / 'band2.rock', WEB / 'perform.js', WEB / 'rock.js', WEB / 'worklet.js', mix) if f.exists()]
def snapshot(mix, vox, a):
    """a copy of the sources taken while nobody was writing them -> (folder, manifest)"""
    for k in range(20):
        fs = sources(mix); st = [(f.stat().st_mtime_ns, f.stat().st_size) for f in fs]; h = digest(fs); young = time.time() - max(f.stat().st_mtime for f in fs)
        if young > 4 and st == [(f.stat().st_mtime_ns, f.stat().st_size) for f in fs]: break
        say(f'the medley is being written ({young:.0f} s ago): waiting'); time.sleep(3)
    else: raise SystemExit('the medley kept changing for a minute: try again')
    d = OUT / 'src' / h; notes = []; score_t = max(f.stat().st_mtime for f in fs if f.name in ('medley.py', 'xlib.py', 'band.rock', 'band2.rock')); mix_t = mix.stat().st_mtime
    if score_t > mix_t + 30:       # somebody is working on the score and has not mixed it yet: the film stays with the last version whose score and mix belong together
        notes.append(f'the score is {(score_t - mix_t) / 60:.0f} min newer than the mix {mix.name}'); mh = digest_one(mix)
        for m in sorted((OUT / 'src').glob('*/manifest.json'), key=lambda m: -m.stat().st_mtime):
            q = json.loads(m.read_text())
            if q['mix_sha'] == mh and q['vox'] == vox and not q['notes'] and not a.current: say(notes[0] + f": using the snapshot {m.parent.name}, which belongs to this mix (--current: the newest score all the same)"); return m.parent, q
    if not (d / 'manifest.json').exists():
        tmp = d.with_name(d.name + f'.{os.getpid()}'); tmp.mkdir(parents=True)
        for f in fs:
            to = tmp / ('mix.wav' if f == mix else f.name)
            if subprocess.run(['cp', '-c', str(f), str(to)], stderr=subprocess.DEVNULL).returncode: shutil.copyfile(f, to)       # -c: a clone, costs no disk
        shutil.copyfile(tmp / 'perform.js', tmp / 'perform.mjs')
        write(tmp / 'manifest.json', json.dumps(dict(hash=h, mix=str(mix), mix_sha=digest_one(tmp / 'mix.wav'), vox=vox, taken=time.strftime('%Y-%m-%d %H:%M:%S'), mix_time=mix_t, score_time=score_t, notes=notes), indent=1))
        if d.exists(): shutil.rmtree(d)       # our own half-finished copy
        tmp.rename(d)
    return d, json.loads((d / 'manifest.json').read_text())
def digest_one(f): return hashlib.sha256(f.read_bytes()).hexdigest()[:16]

# ---- the score
KEYS_ = dict(maj=np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]), min=np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]))
NAME = 'C C# D Eb E F F# G G# A Bb B'.split(); SHARPS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}
def key_of(hist, first=None):
    s = [(np.corrcoef(np.roll(p, k), hist)[0, 1] + (.25 if k == first else 0), k, m) for m, p in KEYS_.items() for k in range(12)]; _, k, m = max(s); return dict(tonic=NAME[k], mode='major' if m == 'maj' else 'minor', sharps=SHARPS[k if m == 'maj' else (k + 3) % 12])
def chord_of(hist, bass, key):
    """the triad of a bar -> root, mode, share of the bar's sound that belongs to it. Of two that fit alike: the one on the bass, then the one from the key"""
    h = hist / (hist.sum() or 1); s = []; scale = {(NAME.index(key['tonic']) + i) % 12 for i in ((0, 2, 4, 5, 7, 9, 11) if key['mode'] == 'major' else (0, 2, 3, 5, 7, 8, 10, 11))}
    for k in range(12):
        for m, iv in (('major', (0, 4, 7)), ('minor', (0, 3, 7))): w = [h[(k + i) % 12] for i in iv]; s.append((sum(w) + .15 * (w[0] > .05) + .1 * (w[1] > .05) + (.12 if k == bass else 0) + (.08 if {(k + i) % 12 for i in iv} <= scale else 0), k, m, sum(w)))
    v, k, m, fit = max(s); return NAME[k], m, round(float(fit), 2)
def two_hands(notes, pedals=False):
    """which hand plays what (and, on the organ, which notes are the feet's), a chord at a time: the widest gap that leaves both hands a span they can reach"""
    order = sorted(notes, key=lambda n: (n['t'], n['midi'])); by, was = [], (None, None)
    for n in order:
        if by and n['t'] - by[-1][0]['t'] < .035: by[-1].append(n)
        else: by.append([n])
    for g in by:
        g.sort(key=lambda n: n['midi']); L = g
        if pedals and len({n['midi'] for n in g}) > 2:
            low = [n for n in g if n['midi'] < 50][:2]; [n.update(hand='P') for n in low]; L = [n for n in g if n not in low]
        if not L: continue
        held = [n for n in order if n['t'] < L[0]['t'] - .035 and n['end'] > L[0]['t'] + .05 and 'hand' in n and n['hand'] != 'P']; best = None
        for k in range(len(L) + 1):
            l, r = [n['midi'] for n in L[:k]], [n['midi'] for n in L[k:]]; lh, rh = l + [n['midi'] for n in held if n['hand'] == 'L'], r + [n['midi'] for n in held if n['hand'] == 'R']
            c = sum(max(0, max(x) - min(x) - 12) * 4 + max(0, len(x) - 5) * 20 for x in (lh, rh) if x) + sum(max(0, m - 62) for m in l) * .5 + sum(max(0, 57 - m) for m in r) * .5 + (0 if l and r else 1 if len(L) == 1 else 5) - (.3 * min(8, r[0] - l[-1]) if l and r else 0)
            if l and was[0] is not None: c += .15 * abs(np.mean(l) - was[0])
            if r and was[1] is not None: c += .15 * abs(np.mean(r) - was[1])
            if best is None or c < best[0]: best = (c, k)
        k = best[1]; [n.update(hand='L') for n in L[:k]]; [n.update(hand='R') for n in L[k:]]
        for hand, x in (('L', L[:k]), ('R', L[k:][::-1])):       # wider than a hand: it takes the outer notes, the others sound without a finger (`skip`)
            for n in x:
                if abs(n['midi'] - x[0]['midi']) > 14: n['skip'] = True
        was = (np.mean([n['midi'] for n in L[:k]]) if k else was[0], np.mean([n['midi'] for n in L[k:]]) if k < len(L) else was[1])
def build(d, man):
    log = []; note = lambda s: (log.append(s), say('note:', s)); env = {**os.environ, 'VOX': man['vox'], 'PYTHONDONTWRITEBYTECODE': '1'}
    r = subprocess.run([sys.executable, '-I', str(HERE / 'extract_capture.py'), str(d), str(d / 'scratch')], capture_output=True, text=True, env=env)
    if r.returncode: raise SystemExit('the medley could not be read:\n' + r.stderr[-3000:])
    c = json.loads(r.stdout); [note(w) for w in c['warn']]; rec = c['rec']; T0 = {k: tuple(v) for k, v in c['T0'].items()}; names = list(T0)
    for f in c['band']:
        if (d / f).exists() and json.loads((d / f).read_text()) != c['band'][f]: note(f'{f} in build/xmas is not what medley.py writes now: the band may be from another version (the check will tell)')
    jobs = [f"{d / 'band.rock'}:g1=rhythm,g2=lead,bass=bass,drums=drums"] + ([f"{d / 'band2.rock'}:g1=mid,g2=high"] if (d / 'band2.rock').exists() else [])
    r = subprocess.run(['node', str(HERE / 'extract_perform.mjs'), str(d / 'perform.mjs'), str(d / 'rock.js'), *jobs], capture_output=True, text=True)
    if r.returncode: raise SystemExit('the band could not be performed:\n' + r.stderr[-3000:])
    band = json.loads(r.stdout); [note(w) for w in band['notes']]; parts = {}
    # where a performed time falls in the mix: perform.js adds 20 ms, the editor's limiter looks 3 ms ahead, mix.py cuts the start of the band stems
    m = re.search(r'\[:, round\(([\d.]+) \* SR\):\]', (d / 'mix.py').read_text()); cut = float(m[1]) if m else .012; m or note('the cut of the band stems was not found in mix.py: 12 ms assumed'); m = re.search(r'sampleRate \* (\.\d+)\)', (d / 'worklet.js').read_text()); OFF = (float(m[1]) if m else .003) - cut
    for F in band['files']:
        for p, L in F['parts'].items():
            top = np.percentile([n['force'] for n in L], 98) if L else 1
            for n in L: n['vel'] = round(min(127., 112 * n.pop('force') / top)); n['t'] += OFF; n['end'] += OFF
            if L: parts[p] = L
    # the orchestra
    seats = {}; [seats.setdefault(s['desk'], []).append(s['notes']) for s in rec.get('seats', [])]
    for desk, notes in rec.get('strings', {}).items():
        G = {}; [G.setdefault(round(q[1], 3), []).append(q) for q in notes]; S = seats.get(desk, []); o = []
        ok = all(len(s) == len(G) for s in S) and S
        for i, (_, g) in enumerate(sorted(G.items())):
            a = [s[i][1] - g[k % len(g)][1] for k, s in enumerate(S)] if ok else [0.]; b = [s[i][2] - g[k % len(g)][2] for k, s in enumerate(S)] if ok else [0.]
            for j, q in enumerate(sorted(g, key=lambda q: -q[0])): o.append(dict(t=q[1] + float(np.mean(a)), end=q[2] + float(np.mean(b)), wt=q[1], midi=round(q[0]), vel=round(q[3]), art=ART.get(int(q[4]) if len(q) > 4 else 0, 'plain'), **(dict(desk=j) if len(g) > 1 else {}), dt=[round(x - float(np.mean(a)), 4) for x in a[:2]]))
        if notes and not ok: note(f'{desk}: the players do not match the written notes, written times used')
        if o: parts[DESK.get(desk, desk)] = o
    sw = c.get('strings_swell') or []
    if sw:
        for p in DESK.values():
            for n in parts.get(p, []):
                if n['art'] == 'trem' and n['wt'] < sw[-1][0] and n['end'] > sw[0][0]: n['swell'] = [[round(t, 3), round(v / 100, 3)] for t, v in sw]
    for s in rec.get('solo', []): parts['solo_cello'] = [dict(t=q[1], end=q[2], midi=round(q[0]), vel=round(q[3]), art=ART.get(int(q[4]) if len(q) > 4 else 0, 'plain')) for q in s['notes']]
    if rec.get('piano'): parts['piano'] = [dict(t=q[1], end=q[2], midi=round(q[0]), vel=round(q[3])) for q in rec['piano']]
    if rec.get('nylon'):
        raw, src = rec.get('nylon_raw') or [], sorted(rec['nylon'], key=lambda q: (q[1], -(q[0] + 12 * (q[0] < 40))))
        if len(raw) == len(src):
            off = min(q[1] for q in src) - min(e['start'] for e in raw); raw = sorted(raw, key=lambda e: (e['start'], -e['pitch'])); parts['nylon'] = [dict(t=e['start'] + off, end=e['end'] + off, midi=e['pitch'], vel=round(e['velocity']), string=e['string'], fret=e['fret']) for e in raw]
        else: raise SystemExit('the nylon guitar: its strings could not be read')
        nylon_hand(parts['nylon'], note)
    rolls = c['rolls']; choir = rec.get('choir', [])
    for k, m, t, h, v in rec.get('orch', []):
        p = ORCH.get(k, k); n = dict(t=t, end=t + h, midi=round(m), vel=round(min(127, 127 * v)))
        if p == 'timpani' and any(a - .001 <= t < b and m == r for a, b, r, *_ in rolls) and any(abs((t - a) / .075 - round((t - a) / .075)) < .01 for a, b, r, *_ in rolls if a - .001 <= t < b): n['roll'] = True
        if p in ('sleigh', 'bassdrum', 'cymbal'): n.pop('midi')
        parts.setdefault(p, []).append(n)
    for p, m, t, h, v, cons, a, b, ev in choir: parts.setdefault(CHOIR[p], []).append(dict(t=t, end=t + h, midi=round(m), vel=round(min(127, 127 * v)), cons=cons, vowel=a, then=b))
    levels = c.get('levels')
    if levels:
        for p in [p for p in parts if STEM[p] not in levels]: note(f'{p} is written but not in the mix: left out'); del parts[p]
    dur = wavfile.read(d / 'mix.wav', mmap=True); dur = dur[1].shape[0] / dur[0]
    if abs(dur - c['dur']) > .2: raise SystemExit(f"the mix {man['mix']} lasts {dur:.2f} s, the score {c['dur']:.2f} s: they are not the same version. Choose a mix with --mix, or wait for the new one.")
    # one stroke where two are written on top of each other; every note gets its place in the bar
    riffs = band['files'][0]['riffs']; sub = lambda s: next((r['sub'] for r in riffs if T0[s][0] - .01 <= r['t'] < T0[s][0] + T0[s][1] * T0[s][2] * T0[s][3] - .01), 4)
    sec = lambda t: next((s for s in reversed(names) if T0[s][0] <= t + .06), names[0])
    for p, L in parts.items():
        seen = {}; o = []
        for n in sorted(L, key=lambda n: (n['t'], -n.get('midi', 0))):
            k = (n.get('midi'), n.get('what'), n.get('string')); q = seen.get(k)
            if q is not None and abs(n['t'] - q['t']) < .012: q['vel'] = max(q['vel'], n['vel']); q['end'] = max(q['end'], n['end']); q.pop('roll', None); continue
            seen[k] = n; o.append(n)
        on = sorted({round(n.get('wt', n['t']), 2) for n in o})
        for n in o:
            wt = n.pop('wt', n['t']); s = sec(wt); t0, spb, beats, bars = T0[s]; x = (wt - t0) / spb; g = 6 if sub(s) == 6 else 4; q = round(x * g) / g
            if abs(q - x) > .075: q = round(x * 12) / 12 if abs(round(x * 12) / 12 - x) < .02 else x
            n['sec'] = s; n['q'] = round(q, 4); n['bar'] = int((q + 1e-6) // beats); ed = (n['end'] - n['t']) / spb; i = np.searchsorted(on, round(wt, 2) + .03); gap = (on[i] - wt) / spb if i < len(on) else 99
            if n['end'] > n['t']: gap = round(gap * g) / g; n['qd'] = round(gap if gap > 0 and .5 <= ed / gap <= 1.12 else max(1 / g, np.ceil((ed - .12) * g) / g), 4)
            n['t'] = round(max(0., n['t']), 4); n['end'] = round(max(n['t'], n['end']), 4)
        parts[p] = o
    for p in ('piano', 'organ'):
        if p in parts: two_hands(parts[p], p == 'organ')
    # sections, beats, harmony
    A = [(n['t'], max(n['end'], n['t'] + .15), n['midi'], n['vel']) for p, L in parts.items() if p not in ('drums', 'timpani', 'glock', 'chimes') for n in L if n.get('midi')]; S = []; beats = []; harm = []; phr = []; i = 0; bar0 = 0
    def pcs(a, b, least=.04):
        h = np.zeros(12); low = 999
        for t, e, m, v in A:
            w = min(e, b) - max(t, a)
            if w > least * (b - a): h[m % 12] += w * v; low = min(low, m) if w > .3 * (b - a) else low
        return h, low
    for s in names:
        t0, spb, nb, bars = T0[s]; t1 = t0 + spb * nb * bars; h, _ = pcs(t0, t1, 0); key = key_of(h, min((q for q in A if t0 - .06 <= q[0] < t1), key=lambda q: (round(q[0]), q[2]), default=[0, 0, 0])[2] % 12) if h.any() else dict(tonic='C', mode='major', sharps=0); title, new = TITLE.get(s, (s.replace('_', ' ').capitalize(), True)); S.append(dict(name=s, title=title, tune=new, t0=round(t0, 4), t1=round(t1, 4), bpm=round(60 / spb, 3), beats=nb, bars=bars, bar0=bar0, meter=[6, 8] if sub(s) == 6 and nb == 2 else [nb, 4], sub=sub(s), key=key))
        for b in range(bars):
            h, low = pcs(t0 + b * nb * spb, t0 + (b + 1) * nb * spb)
            if h.any(): r, m, conf = chord_of(h, low % 12, key); harm.append(dict(t=round(t0 + b * nb * spb, 4), end=round(t0 + (b + 1) * nb * spb, 4), root=r, mode=m, fit=conf))
            for k in range(nb): beats.append(dict(t=round(t0 + (b * nb + k) * spb, 4), bar=b, beat=k, section=s, i=i, down=k == 0)); i += 1
        bar0 += bars
    for r in riffs: phr.append(dict(name=r['name'], section=sec(r['t']), t0=round(r['t'], 4), t1=round(r['t'] + r['len'], 4)))
    act = {}
    for p, L in parts.items():       # when each part plays: spans of notes with no rest longer than 1.5 s
        o = act[p] = []
        for n in L:
            if o and n['t'] - o[-1][1] < 1.5: o[-1][1] = max(o[-1][1], n['end'])
            else: o.append([n['t'], n['end']])
    out = dict(duration=round(dur, 4), audio=str(d / 'mix.wav'), mix_name=Path(man['mix']).name, source_hash=man['hash'], vox=man['vox'], fps=FPS, sections=S, phrases=phr, beats=beats, harmony=harm, tunings=band['files'][0]['tuning'], active=act, notes=man['notes'] + log, parts=parts)
    if rec.get('pedal') and 'piano' in parts: out['piano_pedal'] = [[round(a, 4), b] for a, b in sorted(rec['pedal'])]
    return out
def nylon_hand(L, note):
    """the medley's own choice of strings, unless a hand can't do it: then the nearest fingering that one can"""
    opens = (64, 59, 55, 50, 45, 40); hold = lambda n: min(n['end'], n['t'] + 60)
    def bad(L):
        b = []
        for i, n in enumerate(L):
            for m in L[:i]:
                if m['string'] == n['string'] and m['t'] <= n['t'] < m['t'] + .02: b.append(i)
        for i, n in enumerate(L):
            f = [m['fret'] for m in L[:i + 1] if hold(m) > n['t'] + .12 and m['fret'] and not any(k['string'] == m['string'] and m['t'] < k['t'] <= n['t'] for k in L[:i + 1])]
            if f and max(f) - min(f) > 4: b.append(i)
        return sorted(set(b))
    b = bad(L)
    if not b: return
    # beam search, onset by onset: a string holds one note, the fretted ones that still ring lie within four frets, little shifting, low frets
    G = []
    for n in L:
        if G and n['t'] - G[-1][0]['t'] < .02: G[-1].append(n)
        else: G.append([n])
    beam = [(0., {}, 2., ())]       # cost, string -> (fret, end, melody?), hand position, choices
    for g in G:
        nxt = []
        for cost, st, pos, ch in beam:
            opt = [[]]
            for n in g: opt = [o + [(s, n['midi'] - opens[s])] for o in opt for s in range(6) if 0 <= n['midi'] - opens[s] <= 12 and s not in [q[0] for q in o]]
            for o in opt:
                new = {s: v for s, v in st.items() if v[1] > g[0]['t'] + .05}; c = cost
                for n, (s, f) in zip(g, o):
                    if s in new: c += (6 if new[s][2] else 1.5) * min(1., (new[s][1] - g[0]['t']) / .5)      # cuts off what still rings there
                    new[s] = (f, hold(n), n['vel'] > 85); c += .1 * f + .7 * max(0, f - 5) + (0 if s == n['string'] - 1 else .4)
                fr = {s: v for s, v in new.items() if v[0]}
                while fr and max(v[0] for v in fr.values()) - min(v[0] for v in fr.values()) > (3 if max(v[0] for v in fr.values()) < 5 else 4):       # let go of a held note rather than stretch
                    old = [s for s in fr if s not in [q[0] for q in o]]
                    if not old: c += 60; break
                    s = max(old, key=lambda s: abs(fr[s][0] - np.mean([f for _, f in o if f] or [pos]))); c += (6 if fr[s][2] else 1.) * min(1., (fr[s][1] - g[0]['t']) / .5); del fr[s]; del new[s]
                if len({v[0] for v in fr.values()}) > 4: c += 20
                p = min((v[0] for v in fr.values()), default=pos); c += .6 * abs(p - pos); nxt.append((c, new, p, ch + (tuple(o),)))
        nxt.sort(key=lambda q: q[0]); beam = nxt[:300]
    n0 = 0
    for g, o in zip(G, beam[0][3]):
        for n, (s, f) in zip(g, o): n0 += s + 1 != n['string']; n['string'], n['fret'] = s + 1, f
    for i, n in enumerate(L):       # a held note that had to be left, or whose string is taken, ends there for the hand (`stop`); the sound may ring on
        for m in L[i + 1:]:
            if m['t'] >= n['end']: break
            if m['string'] == n['string'] or (m['fret'] and n['fret'] and abs(m['fret'] - n['fret']) > 4): n['stop'] = round(m['t'], 4); break
    note(f"nylon guitar: {len(b)} of {len(L)} notes were on strings one hand could not hold together; refingered ({n0} notes moved to another string, pitches unchanged)")

# ---- the sound
def feature(d):
    sr, x = wavfile.read(d / 'mix.wav'); x = x.astype(np.float32) / 32768; m = x.mean(1); n = int(np.ceil(len(m) / sr * FPS)); ft = np.arange(n) / FPS; E = (30, 80, 160, 350, 800, 2000, 5000, 12000); at = np.clip(np.round(ft * sr).astype(int), 0, len(m) - 1)
    pw = lambda y, sec: uniform_filter1d(y.astype(np.float64) ** 2, max(1, round(sec * sr)))[at]
    hp = lambda y, lo: sosfiltfilt(butter(2, lo, 'high', fs=sr, output='sos'), y); db = lambda p: 10 * np.log10(p + 1e-9); unit = lambda v, lo, hi: np.clip((v - lo) / max(1e-6, hi - lo), 0, 1)
    l = db(sum(pw(hp(x[:, c], 60), .1) for c in (0, 1)) / 2); lo, hi = np.percentile(l[:int(n * .97)], (4, 99.5)); loud = unit(l, max(lo, hi - 40), hi); B = np.stack([db(pw(sosfiltfilt(butter(2, (a, b), 'band', fs=sr, output='sos'), m), .06)) for a, b in zip(E, E[1:])], 1); BL = np.stack([unit(b, np.percentile(b, 99.5) - 40, np.percentile(b, 99.5)) for b in B.T], 1)
    def on(lo, hi):
        f = flux(m[None], sr, ((lo, hi),)); f = np.interp(np.arange(0, len(m) / sr, .002), np.arange(len(f)) * 88 / 44100, f); o = np.array([f[max(0, round((t - .5 / FPS) * 500)):round((t + .5 / FPS) * 500) + 1].max(initial=0) for t in ft]); return np.clip(o / np.percentile(o, 99), 0, 1)
    N = 8192; w = np.hanning(N); fr = np.fft.rfftfreq(N, 1 / sr); ok = (fr > 80) & (fr < 2500); pc = np.round(69 + 12 * np.log2(fr[ok] / 440)).astype(int) % 12; C = np.zeros((n, 12), np.float32); pad = np.pad(m, N // 2)
    for i, a in enumerate(at): s = abs(np.fft.rfft(pad[a:a + N] * w))[ok]; C[i] = np.bincount(pc, s ** 2, 12) ** .5
    C /= np.maximum(C.max(1, keepdims=True), 1e-6)
    return dict(fps=FPS, t=ft.astype(np.float32), loud_db=l.astype(np.float32), loud=loud.astype(np.float32), loud_slow=gaussian_filter1d(loud, 1.2 * FPS / 2.35 * 1.5).astype(np.float32), bands=BL.astype(np.float32), bands_db=B.astype(np.float32), band_edges=np.array(E), onset=on(150, 9000).astype(np.float32), onset_low=on(35, 130).astype(np.float32), onset_high=on(3000, 12000).astype(np.float32), chroma=C)
def flux(x, sr=44100, bands=((150, 600), (600, 2400), (2400, 9000))):
    """how much new energy arrives, every 2 ms, summed over bands. x: channels x samples at 44.1 kHz"""
    o = 0
    for lo, hi in bands: e = np.log(uniform_filter1d(sosfiltfilt(butter(2, (lo, hi), 'band', fs=sr, output='sos'), x.sum(0)) ** 2, 330)[::88] + 1e-7); q = np.zeros(len(e)); q[2:-2] = np.maximum(0, e[4:] - e[:-4]); o = o + q
    return o

# ---- the proof
def stem(name, vox, cut, at=None):
    for f in ((at or W) / f'band-{name}.f32', (at or W) / f'stem-{name}{"-words" if name == "choir" and vox == "words" else ""}.npy'):
        if not f.exists(): continue
        if f.suffix == '.f32': return f, resample_poly(np.fromfile(f, np.float32).reshape(-1, 2).T, 147, 160, axis=1)[:, round(cut * 44100):]
        return f, np.load(f).astype(np.float32)
    return None, None
def lag_curve(f, times, reach=.12):      # the mean flux around the written onsets, at lags of 2 ms
    r = round(reach / .00199546); i = np.round(np.asarray(times) * 44100 / 88).astype(int); i = i[(i > r) & (i < len(f) - r - 1)]; return np.arange(-r, r + 1) * 88 / 44.1, np.stack([f[a - r:a + r + 1] for a in i]) if len(i) else np.zeros((0, 2 * r + 1))
def measure(f, times, bias=0., reach=.12, near=.06):
    """-> offset (ms, + = the sound comes after the score), clarity (peak of the mean curve over its spread at random times), and how many single onsets are found within a frame"""
    L, M = lag_curve(f, times, reach)
    if len(M) < 4: return None
    c = uniform_filter1d(M.mean(0), 3); k = int(np.argmax(np.where(abs(L) <= 1000 * near, c, -1))); rnd = np.random.default_rng(1); T = np.sort(times); base = [lag_curve(f, T + s, .01)[1].mean() for s in rnd.uniform(-.5, .5, 60)]; z = (c[k] - np.mean(base)) / (np.std(base) + 1e-9)
    w = abs(L - L[k]) <= 1000 * near; P = M[:, w]; one = L[w][P.argmax(1)] - bias; weak = P.max(1) < .15 * np.median(P.max(1)); one = one[~weak]
    return dict(ms=round(float(L[k] - bias), 1), clarity=round(float(z), 1), n=len(M), spread=round(float(np.percentile(one, 75) - np.percentile(one, 25)) / 1.35, 1), frame=round(100 * float(np.mean(abs(one - (L[k] - bias)) <= 1000 / FPS)), 0))
def spect(x, N, hop=256):
    x = np.pad(x.sum(0), N // 2); n = (len(x) - N) // hop + 1; w = np.hanning(N).astype(np.float32); return np.stack([abs(np.fft.rfft(x[i * hop:i * hop + N] * w)).astype(np.float32) for i in range(n)])
def pitched(x, notes, reach=.45, hop=256):
    """for bows and voices, whose attacks are too soft for the ruler above: how the energy at each new note's own partials rises around its written start, against the same a semitone or a tritone away.
    -> ms from the score to the half-way point of the rise, and by how many dB more the written pitch rises than the wrong ones"""
    r = round(reach * 44100 / hop); rows, wrong, at = [], [], []; SP = {}
    for k, n in enumerate(notes):
        m = n['midi']; before = [q for q in notes if q['t'] < n['t'] - .02 and q['end'] > n['t'] - .3]
        if n['end'] - n['t'] < .12 or any((q['midi'] - m) % 12 in (0, 7, 5, 4) for q in before): continue       # this pitch, or one that shares partials with it, was sounding already
        N = 4096 if m >= 60 else 8192
        if N not in SP: SP[N] = np.log(spect(x, N, hop) ** 2 + 1e-9)
        E, i = SP[N], round(n['t'] * 44100 / hop)
        if i < r or i + r >= len(E): continue
        def rise(m):
            c = 0; f0 = 440 * 2 ** ((m - 69) / 12)
            for h in (1, 2, 3):
                b = round(h * f0 * N / 44100)
                if b < E.shape[1] - 2: c = c + E[i - r:i + r + 1, b - 1:b + 2].max(1)
            return c / 3
        rows.append(rise(m)); wrong.append(np.mean([rise(m + d) for d in (-6, -1, 1, 6)], 0)); at.append(n['t'])
    if len(rows) < 4: return None
    R, Q = np.array(rows), np.array(wrong); L = np.arange(-r, r + 1) * hop / 44.1; a, b = (L > -350) & (L < -120), (L > 90) & (L < 220); gain = lambda M: float(np.mean(M[:, b].mean(1) - M[:, a].mean(1)) * 4.343); c = np.median(R, 0); lo, hi = np.median(c[a]), np.max(c[(L > 0) & (L < 220)]); k = int(np.flatnonzero((c > (lo + hi) / 2) & (L > -120))[0])
    return dict(ms=round(float(L[k]), 1), contrast=round(gain(R) - gain(Q), 1), right=round(100 * float(np.mean((R[:, b].mean(1) - R[:, a].mean(1)) > (Q[:, b].mean(1) - Q[:, a].mean(1))))), n=len(R))
def check(perf, d, man):
    from concurrent.futures import ThreadPoolExecutor
    SLOW = ('violin1', 'violin2', 'viola', 'cello', 'dbass', 'solo_cello', 'cymbal', *CHOIR, 'organ'); vox = man['vox']; m = re.search(r'\[:, round\(([\d.]+) \* SR\):\]', (d / 'mix.py').read_text()); cut = float(m[1]) if m else .012; sr, x = wavfile.read(d / 'mix.wav'); mix = x.T.astype(np.float32) / 32768; P = perf['parts']; res = dict(source_hash=perf['source_hash'], mix=man['mix'], parts={}, stems={}, mix_onsets={}, mix_pitches={}, problems=[])
    # the ruler itself: strokes at known times, over the faint noise a stem has
    r = np.random.default_rng(3); y = 1e-4 * r.standard_normal((1, 44100 * 12)); T = np.arange(1, 11) + r.uniform(0, .3, 10)
    for t in T: i = round(t * 44100); k = np.arange(20000); y[0, i:i + 20000] += .3 * np.exp(-k / 6000) * r.standard_normal(20000)
    bias = measure(flux(y), T)['ms']; res['ruler_bias_ms'] = bias
    names = sorted({STEM[p] for p in P}); on = {p: np.array(sorted({round(n['t'], 3) for n in P[p] if not n.get('roll') and not n.get('from')})) for p in P}; for_plot = {}
    def one(name):
        f, s = stem(name, vox, cut, kept(Path(man['mix'])))
        if s is None: return name, None
        o = dict(file=f.name, newer=f.stat().st_mtime > man['mix_time'] + 30, parts={}, sections={}); fx = flux(s); n = min(s.shape[1], mix.shape[1])
        mine = [p for p in P if STEM[p] == name]
        for p in mine:
            t = on[p]; t = t[np.r_[True, np.diff(t) > .05]] if len(t) else t; other = np.sort(np.concatenate([on[q] for q in mine if q != p] or [np.zeros(0)]))
            if len(other): alone = np.array([abs(other - a).min() > .06 for a in t]); t = t[alone] if alone.sum() >= 5 else t
            q = measure(fx, t, bias, near=.1 if p in ('cymbal',) or name in ('choir', 'strings', 'solo') else .06)
            if q:
                q['sections'] = {}
                for S in perf['sections']:
                    u = t[(t >= S['t0'] - .05) & (t < S['t1'] - .05)]; v = measure(fx, u, bias) if len(u) >= 8 else None
                    if v: q['sections'][S['name']] = v['ms']
            if p in SLOW and p != 'cymbal': (q := q or {})['pitch'] = pitched(s, P[p])
            o['parts'][p] = q
        # the same sound inside the mix: its waveform against the mix's, section by section, +-50 ms
        a, b = np.diff(s[:, :n].sum(0)), np.diff(mix[:, :n].sum(0))       # (the difference: a held low chord fits itself again a period later)
        for S in perf['sections']:
            i, j = round(S['t0'] * 44100), min(n, round((S['t1'] + (3 if S is perf['sections'][-1] else 0)) * 44100)); u = a[i:j]
            if len(u) < 44100 or (u ** 2).mean() < 1e-10: continue
            N = 1 << int(np.ceil(np.log2(2 * len(u)))); q = np.fft.irfft(np.fft.rfft(b[i:j], N) * np.conj(np.fft.rfft(u, N)), N); r_ = 2205; q = np.concatenate([q[-r_:], q[:r_ + 1]]) / np.sqrt((u ** 2).sum() * (b[i:j] ** 2).sum()); k = int(np.argmax(q)); o['sections'][S['name']] = (round((k - r_) / 44.1, 2), round(float(q[k]), 2))
        return name, (o, fx)
    with ThreadPoolExecutor(5) as ex:
        for name, q in ex.map(one, names):
            if q is None: res['problems'].append(f'no stem for {name}: its parts are only checked in the mix'); continue
            o, fx = q; res['parts'].update(o.pop('parts')); res['stems'][name] = o; for_plot[name] = fx
            if o['newer']: res['problems'].append(f"stem {name} ({o['file']}) is newer than the mix")
    fm = flux(mix); TUNE = [p for p in ('solo_cello', 'nylon', 'lead', 'piano', 'violin1', 'organ', 'choir_s') if p in P]
    for S in perf['sections']:
        t = np.unique(np.concatenate([on[p][(on[p] >= S['t0'] - .05) & (on[p] < S['t1'] - .05)] for p in P if p not in SLOW] or [np.zeros(0)])); t = t[np.r_[True, np.diff(t) > .04]] if len(t) else t; q = measure(fm, t, bias)
        if q: res['mix_onsets'][S['name']] = q
        i, j = max(0, round((S['t0'] - 1) * 44100)), round((S['t1'] + 1) * 44100); L = {p: [dict(n, t=n['t'] - i / 44100, end=n['end'] - i / 44100) for n in P[p] if S['t0'] - .05 <= n['t'] < S['t1'] - .05] for p in TUNE}; best = max(((q, p) for p in TUNE if L[p] and (q := pitched(mix[:, i:j], L[p]))), key=lambda q: q[0]['contrast'], default=None)
        if best: res['mix_pitches'][S['name']] = dict(best[0], part=best[1])
    say(f"\nscore against the stems (ms, + = heard after the score; the ruler's own bias, {bias} ms, is taken off)\n{'part':11}{'offset':>7}{'clarity':>9}{'spread':>8}{'in a frame':>11}{'onsets':>8}   by section")
    for p, q in sorted(res['parts'].items(), key=lambda q: (STEM[q[0]], q[0])):
        if not q or p in SLOW and p != 'cymbal': continue
        say(f"{p:11}{q['ms']:7.0f}{q['clarity']:9.1f}{q['spread']:8.1f}{q['frame']:10.0f}%{q['n']:8}   " + '  '.join(f'{k} {v:.0f}' for k, v in q['sections'].items()))
        if q['clarity'] < 4: res['problems'].append(f"{p}: its onsets don't stand out in its stem (clarity {q['clarity']})")
        elif abs(q['ms']) > 1000 / FPS: res['problems'].append(f"{p}: {q['ms']} ms from its stem")
    say('\nbows, voices and organ: the rise of each written pitch in the stem (a soft attack is half-way up later than it starts)\n' + f"{'part':11}{'half up':>8}{'dB above wrong pitches':>24}{'notes right':>13}{'notes':>7}")
    for p, q in sorted(res['parts'].items()):
        if p not in SLOW or p == 'cymbal': continue
        q = (q or {}).get('pitch')
        if not q: res['problems'].append(f'{p}: too few notes stand alone to be checked'); continue
        say(f"{p:11}{q['ms']:6.0f}ms{q['contrast']:22.1f}{q['right']:13}%{q['n']:8}")
        if q['contrast'] < 3 or not -40 < q['ms'] < 160: res['problems'].append(f"{p}: {q['ms']} ms from its stem, contrast {q['contrast']} dB")
    say('\nstems against the mix (ms, correlation): the mix is made of these stems, at these times')
    for k, o in res['stems'].items():
        say(f'{k:11}' + '  '.join(f'{s} {a:+.2f} ({c:.2f})' for s, (a, c) in o['sections'].items())); good = [a for a, c in o['sections'].values() if c > .045]
        if not good: res['problems'].append(f"stem {k}: too quiet in the mix for its waveform to be found (best correlation {max([c for _, c in o['sections'].values()] or [0])})")
        elif max(map(abs, good)) > 5: res['problems'].append(f'stem {k}: {good} ms from the mix')
    say('\nscore against the mix, struck and plucked parts: ' + '  '.join(f"{s} {q['ms']:.0f} ms (clarity {q['clarity']}, {q['frame']:.0f}% of {q['n']} in a frame)" for s, q in res['mix_onsets'].items()))
    say('written pitches in the mix: ' + '  '.join(f"{s} {q['part']} {q['ms']:.0f} ms, {q['contrast']} dB, {q['right']}% of {q['n']}" for s, q in res['mix_pitches'].items()))
    for s, q in res['mix_onsets'].items():
        if abs(q['ms']) > 1000 / FPS and not (res['mix_pitches'].get(s, {}).get('contrast', 0) > 3 and abs(res['mix_pitches'][s]['ms']) < 130): res['problems'].append(f"section {s}: {q['ms']} ms in the mix")
    hard = [p for p in res['problems'] if re.search(r' ms (from|in)|don\'t stand', p)]; res['ok'] = not hard; write(OUT / 'sync.json', json.dumps(res, indent=1)); plot(perf, for_plot, fm, res); say('\n' + ('SYNC OK' if res['ok'] else 'SYNC NOT PROVED') + ''.join('\n  - ' + p for p in res['problems'])); return res['ok']
def plot(perf, fx, fm, res):
    """sync.png: for four moments, every stem's new energy with the score's onsets on top"""
    from PIL import Image, ImageDraw, ImageFont
    font = lambda s: ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', s); P = perf['parts']; S = perf['sections']; names = [k for k in fx]; wins = []
    for s in S:       # the busiest three seconds of each long section
        if s['t1'] - s['t0'] < 6: continue
        t = np.arange(s['t0'], s['t1'] - 3, .5); k = [len({STEM[p] for p in P for n in P[p] if a <= n['t'] < a + 3}) + .01 * sum(a <= n['t'] < a + 3 for p in P for n in P[p]) for a in t]; wins.append((s['name'], float(t[int(np.argmax(k))])))
    wins = wins[:4]; w, row = 860, 46; im = Image.new('RGB', (2 * w + 40, 2 * (row * (len(names) + 1) + 60) + 20), 'white'); g = ImageDraw.Draw(im)
    for j, (nm, a) in enumerate(wins):
        x0, y0 = 110 + (j % 2) * (w + 10), 40 + (j // 2) * (row * (len(names) + 1) + 60); W_ = w - 110; g.text((x0, y0 - 30), f'{nm}, from {a:.1f} s, 3 s. Grey: new energy in the sound. Red: the score', font=font(18), fill='black')
        for i, k in enumerate([*names, 'mix']):
            f = fx.get(k, fm); i0 = round(a * 44100 / 88); v = f[i0:i0 + round(3 * 44100 / 88)]; v = v / (np.percentile(f, 99.7) + 1e-9); y = y0 + (i + 1) * row; g.text((x0 - 95, y - 30), k, font=font(16), fill='black'); g.line((x0, y, x0 + W_, y), fill=(210, 210, 210))
            for t in sorted({n['t'] for p in P if k == 'mix' or STEM[p] == k for n in P[p] if a <= n['t'] < a + 3 and (k != 'mix' or p in ('drums', 'nylon', 'piano', 'glock'))}): X = x0 + (t - a) / 3 * W_; g.line((X, y, X, y - row + 6), fill=(225, 60, 50))
            for q, h in enumerate(v): X = x0 + q / len(v) * W_; g.line((X, y, X, y - min(1, h) * (row - 8)), fill=(90, 95, 105))
    im.save(OUT / 'sync.png')
def load(): return json.loads((OUT / 'perf.json').read_text())
def main():
    a = argparse.ArgumentParser(); a.add_argument('--check', action='store_true'); a.add_argument('--mix'); a.add_argument('--vox'); a.add_argument('--force', action='store_true'); a.add_argument('--current', action='store_true', help='the newest score even if it is newer than the mix'); a = a.parse_args(); (OUT / 'src').mkdir(parents=True, exist_ok=True)
    mix, vox = pick_mix(a.mix or os.environ.get('XMAS_MIX'), a.vox); d, man = snapshot(mix, vox, a); me = digest([HERE / f for f in ('extract.py', 'extract_capture.py', 'extract_perform.mjs')]); perf = load() if (OUT / 'perf.json').exists() and (OUT / 'audio.npz').exists() else {}
    if perf.get('source_hash') == d.name and perf.get('made_by') == me and perf.get('vox') == vox and not a.force: say(f"perf.json is up to date: {man['mix']}, {d.name}")
    else:
        t = time.time(); perf = build(d, man); perf['made_by'] = me; F = feature(d); tmp = OUT / f'audio.{os.getpid()}.npz'; np.savez_compressed(tmp, source_hash=d.name, **F); os.replace(tmp, OUT / 'audio.npz'); write(OUT / 'perf.json', json.dumps(perf)); say(f"perf.json: {Path(man['mix']).name} ({perf['duration']:.1f} s), {sum(map(len, perf['parts'].values()))} notes in {len(perf['parts'])} parts, {len(F['t'])} frames of sound, version {d.name}, {time.time() - t:.0f} s")
    if a.check and not check(perf, d, man): sys.exit(1)
if __name__ == '__main__': main()
