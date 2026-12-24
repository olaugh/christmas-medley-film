"""Christmas medley toolkit: string sections, orchestra (pf_orch), stereo piano, classical guitar, a hall. Everything is rendered dry, in seconds, at 44.1 kHz."""
import sys, os, json, ctypes as ct, subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, sosfilt
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(os.environ.get('PFSYNTH', Path.home() / 'sources/jun04-pfsynth')); W = ROOT / 'build/xmas'; SR = 44100
sys.path[:0] = [str(ROOT / 'tools')]
import test_instrument_api as T
from mkmidi import write_midi
P = ct.POINTER(ct.c_float); K = dict(chime=0, glock=1, sleigh=2, timpani=3, bassdrum=4, swell=5, organ=6, ahh=7, ooh=8)

def build():
    subprocess.run(['cc', '-O3', '-ffast-math', '-std=c99', '-Wall', '-dynamiclib', 'src/core/pf_orch.c', '-o', 'build/xmas/orch.dylib'], cwd=ROOT, check=True)
    subprocess.run(['cc', '-O2', '-std=c99', '-dynamiclib', *T.SOURCES, '-o', 'build/xmas/pfi.dylib'], cwd=ROOT, check=True)

# ---- orchestra: [kind, midi, start, hold, vel]
def _orch(a):
    ev, dur, seed = a; L = ct.CDLL(str(W / 'orch.dylib')); f = L.pf_orch_note; f.argtypes = [ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_uint, P, P, ct.c_long, ct.c_long, ct.c_double]; f.restype = None
    n = round(dur * SR); x = np.zeros((2, n), np.float32)
    for i, (k, m, t, h, v) in enumerate(ev): f(K[k], m, v, h, seed + 7919 * i, x[0].ctypes.data_as(P), x[1].ctypes.data_as(P), round(t * SR), n, SR)
    return x.astype(float)
def orch(ev, dur, seed=1, ex=None):
    J = [(ev[i::8], dur, seed + 100003 * i) for i in range(8) if ev[i::8]]
    return sum((ex.map if ex else map)(_orch, J), np.zeros((2, round(dur * SR))))

# ---- the choir: [part, midi, start, hold, vel, consonant, vowel, then, evolve, from, pan, width]
class Sung(ct.Structure): _fields_ = [(k, ct.c_double) for k in ('midi', 'vel', 'hold', 'from_', 'pan', 'width', 'loose')] + [(k, ct.c_int) for k in ('cons', 'vowel', 'then', 'evolve', 'voices')] + [(k, ct.c_uint) for k in ('part', 'seed')]
LOOSE = 1.4
def _sing(a):
    ev, dur = a; f = ct.CDLL(str(W / 'orch.dylib')).pf_orch_sing; f.argtypes = [ct.POINTER(Sung), P, P, ct.c_long, ct.c_long, ct.c_double]; f.restype = None; n = round(dur * SR); x = np.zeros((2, n), np.float32)
    for i, (p, m, t, h, v, c, a_, b_, e, fr_, pan, w) in ev: q = Sung(m, v, h, fr_, pan, w, LOOSE, ord(c) if c else 0, ord(a_), ord(b_), e, 7, p, 17 + 7919 * i); f(ct.byref(q), x[0].ctypes.data_as(P), x[1].ctypes.data_as(P), round(t * SR), n, SR)
    return x.astype(float)
def sing(ev, dur, ex): E = list(enumerate(ev)); return sum(ex.map(_sing, [(E[i::10], dur) for i in range(10) if E[i::10]]), np.zeros((2, round(dur * SR))))

# ---- bowed strings: notes (midi, start, end, vel[, articulation, param[, flags]])
BODY = dict(violin='violin-cc-quartet3', viola='viola-wood-quartet4', cello='cello-wood-quartet4', doublebass='doublebass-wood-quartet2'); GAIN = dict(violin=-24.9, viola=-7.6, cello=-7.8, doublebass=.2)
ENS = {'Dynamic law': 1, 'Dynamic exponent': 2, 'Dynamic brightness': 1.5, 'Attack law': .35, 'Vibrato variety': .8, 'Mute floor': -9, 'Vibrato rate': 5.4}
OWN = dict(violin={'Contact follow': 1, 'Bow noise': -24, 'Bow noise law': 8, 'Dynamic brightness': 6}, viola={'Brightness': .89245, 'Friction speed': .06825, 'Bow width': 1.1367, 'Force brightness': 2, 'Torsion': 3.69935, 'Bow noise': -30}, cello={'Bow noise': -17}, doublebass={'Bite': .35, 'Starting force': .35, 'Attack': 55, 'Loss law': .15, 'Bow noise': -60})
def _bow(a):
    inst, notes, dur, over, ctl = a; L = ct.CDLL(str(W / 'pfi.dylib')); L.pfi_size.restype = ct.c_ulong; L.pfi_size.argtypes = [ct.c_char_p]; L.pfi_init.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_double]; L.pfi_param_find.argtypes = [ct.c_void_p, ct.c_char_p]
    L.pfi_set.argtypes = [ct.c_void_p, ct.c_int, ct.c_double]; L.pfi_load.argtypes = [ct.c_void_p, ct.POINTER(T.Score)]; L.pfi_render.argtypes = [ct.c_void_p, P, P, ct.c_int]
    mem = ct.create_string_buffer(L.pfi_size(inst.encode()) + 16); assert L.pfi_init(mem, inst.encode(), SR) == 0
    for k, v in {**ENS, **OWN.get(inst, {}), **over}.items():
        i = L.pfi_param_find(mem, k.encode()); assert i >= 0, (inst, k); L.pfi_set(mem, i, float(v))
    N = sorted(notes, key=lambda n: n[1]); arr = (T.Note * len(N))()
    for q, n in zip(N, arr):
        n.pitch, n.start, n.end, n.velocity = q[:4]; n.string = n.fret = n.finger = -1; n.articulation = q[4] if len(q) > 4 else 0; n.art_param = q[5] if len(q) > 5 else 0; n.flags = q[6] if len(q) > 6 else 0
    class Ctl(ct.Structure): _fields_ = [('t', ct.c_double), ('value', ct.c_float), ('kind', ct.c_int)]
    c = (Ctl * max(1, len(ctl)))(*[Ctl(*q) for q in ctl]); s = T.Score(); s.notes = ct.cast(arr, type(s.notes)); s.n_notes = len(N); s.duration = dur
    if ctl: s.controls = ct.cast(c, type(s.controls)); s.n_controls = len(ctl)
    assert L.pfi_load(mem, ct.byref(s)) == 0; n = round(dur * SR); x = np.zeros(n, np.float32)
    for i in range(0, n, 256): L.pfi_render(mem, x[i:].ctypes.data_as(P), None, min(n, i + 256) - i)
    b = wavfile.read(ROOT / f'research/arrange/bodies/{BODY[inst]}.wav')[1].astype(float)
    if inst == 'violin' and over.get('Player seed', 0) % 2: b = np.interp(np.arange(len(b)) / 1.04, np.arange(len(b)), b)       # every other violin is 4 % larger, as in SQTracker
    return fftconvolve(x.astype(float), b)[:n] * 10 ** (GAIN[inst] / 20)
def player(inst, notes, dur, k, pan, ctl=(), section=True):
    """seat k of a section: comes in, tunes, vibrates and leans on notes in a way of its own"""
    r = np.random.default_rng([k, len(inst), len(notes)]); late = r.normal(0, .006); w = 0; N = []
    for q in sorted(notes, key=lambda q: q[1]):
        w = .6 * w + r.normal(0, .007); j = (late + w) if section else w * .5
        N.append((q[0], max(0, q[1] + j), max(q[1] + j + .05, q[2] + j + r.normal(0, .006)), min(127, q[3] * (1 + r.normal(0, .05))), *q[4:]))
    ov = {'Player seed': k % 99, 'Intonation scatter': 8 if section else 5, 'Intonation drift': 5 if section else 3}
    if section: ov['Vibrato rate'] = 5.4 + r.normal(0, .35)
    return (inst, N, dur, ov, list(ctl)), pan
def seats(jobs, dur, ex):
    out = np.zeros((2, round(dur * SR)))
    for x, (_, pan) in zip(ex.map(_bow, [j for j, _ in jobs]), jobs):
        th = (pan + 1) * np.pi / 4; d = round(SR * .00028 * abs(pan)); near, far = (1, 0) if pan > 0 else (0, 1)
        g = [np.cos(th), np.sin(th)]; out[near] += g[near] * x; out[far, d:] += g[far] * x[:len(x) - d]
    return out
SECTION = dict(violin=(7, -.75, -.15), violin2=(6, -.45, .1), viola=(5, .1, .5), cello=(5, .3, .75), doublebass=(3, .45, .8))
def divide(notes, k):
    """where the part has a chord, the section divides: seat k takes one note of it"""
    G = {}
    for q in notes: G.setdefault(round(q[1], 3), []).append(q)
    return [g[k % len(g)] for g in G.values()]
def section(parts, dur, ex, ctl=()):
    """parts: {desk name: notes}. Each player is rendered alone and seated across the stage"""
    J = []
    for name, notes in parts.items():
        n, a, b = SECTION[name]; inst = name.rstrip('2')
        J += [player(inst, divide(notes, k), dur, 10 * list(SECTION).index(name) + k + 1, a + (b - a) * k / (n - 1), ctl) for k in range(n)]
    return seats(J, dur, ex)

def piano(notes, dur, pedal=(), name='piano'):
    f = W / name; ev = []
    for m, s, e, v in notes: ev += [(s, 0x90, m, int(max(1, min(127, v)))), (e, 0x80, m, 0)]
    ev += [(t, 0xB0, 64, int(127 * v)) for t, v in pedal]; write_midi(str(f) + '.mid', ev)
    subprocess.run([str(ROOT / 'build/piano-refit/render_r1'), str(f) + '.mid', str(f) + '.f32', '2', '-18', '-22', '-17', '1'], check=True, stdout=subprocess.DEVNULL)
    x = np.fromfile(str(f) + '.f32', np.float32).reshape(-1, 2).T.astype(float); n = round(dur * SR); return np.pad(x, ((0, 0), (0, max(0, n - x.shape[1]))))[:, :n]

def hall(sec=2.6, bright=1.0, pre=.022, seed=5):
    """a concert hall by calculation: a few early reflections, then noise that dies away faster the higher it is"""
    r = np.random.default_rng(seed); n = round((sec * 1.3 + .1) * SR); t = np.arange(n) / SR; out = np.zeros((2, n)); edges = [60, 200, 500, 1200, 2800, 6000, 12000]; T60 = np.array([1.1, 1.08, 1, .88, .66, .42]) * sec
    for c in range(2):
        for lo, hi, T_ in zip(edges, edges[1:], T60): out[c] += sosfilt(butter(2, (lo, hi), 'band', fs=SR, output='sos'), r.standard_normal(n)) * np.exp(-6.908 * t / T_) * (bright if hi > 2800 else 1) * np.sqrt(np.log2(hi / lo) / (hi - lo)) * 20
        out[c] *= 1 - np.exp(-t / .03)
        for k in range(9): i = int((.008 + .07 * r.random()) * SR); out[c, i] += r.choice([-1, 1]) * 6 * (1 - i / SR / .1)
    out = np.pad(out, ((0, 0), (int(pre * SR), 0))); return out / np.sqrt((out ** 2).sum(1).mean())
def wet(x, ir): return np.stack([fftconvolve(x[c], ir[c])[:x.shape[1]] for c in range(2)])
def loud(x):
    f = np.fft.rfftfreq(x.shape[1], 1 / SR); y = np.fft.irfft(np.fft.rfft(x) * 10 ** (4 / 20 / (1 + (1500 / np.maximum(f, 1)) ** 4)) / np.sqrt(1 + (38 / np.maximum(f, 1)) ** 4), x.shape[1]); n = int(.4 * SR)
    p = np.array([(y[:, i:i + n] ** 2).mean(1).sum() for i in range(0, y.shape[1] - n, n // 4)]); p = p[p > 1e-7]; p = p[p > .1 * p.mean()]; return -.691 + 10 * np.log10(p.mean())
def save(path, x, lufs=-18, fade=.4):
    x = x * 10 ** ((lufs - loud(x)) / 20); m = int(fade * SR); x[:, -m:] *= np.linspace(1, 0, m); pk = abs(x).max()
    if pk > .95: x *= .95 / pk
    assert np.isfinite(x).all(); wavfile.write(path, SR, np.round(x.T * 32767).astype(np.int16)); return round(float(loud(x)), 1), round(float(abs(x).max()), 2), round(x.shape[1] / SR, 1)
