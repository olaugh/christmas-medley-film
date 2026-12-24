"""extract_capture.py <snapshot dir> <scratch dir>  - what the orchestra is really given to play, as JSON on stdout.
Runs the snapshot's own medley.py with every synthesizer replaced by a recorder, so late changes made inside render() (a bow that starts early, a note moved up an octave, the strings of the nylon guitar)
are caught too. Nothing is rendered, and the folder it writes to is the scratch dir, never build/xmas. VOX in the environment picks the choir, as in the medley."""
import sys, json, types, contextlib, traceback
from pathlib import Path
snap, scratch = Path(sys.argv[1]), Path(sys.argv[2]); scratch.mkdir(parents=True, exist_ok=True); sys.dont_write_bytecode = True; sys.path.insert(0, str(snap))
import numpy as np
class Any(types.ModuleType):      # the synthesizers' modules: names are there, nothing works
    def __getattr__(s, k): return type(k, (), {}) if not k.startswith('__') else super().__getattribute__(k)
for m in ('test_instrument_api', 'mkmidi'): sys.modules[m] = Any(m)
REC, warn = {}, []
G = types.ModuleType('common'); G.lib = lambda *a, **k: None; G.body = lambda *a: np.ones(4); G.ref = None
def g_render(L, ev, n, *a, **k): REC['nylon_raw'] = [dict(e) for e in ev]; return np.zeros(max(1, round(n * 44100)))
G.render = g_render; sys.modules['common'] = G
def main():
    import xlib; xlib.W = scratch; import medley as M; M.W = scratch
    out = dict(sections=[list(s) for s in M.SEC], T0={k: list(v) for k, v in M.T0.items()}, dur=M.DUR, doc=M.__doc__ or '', band={})
    M.song(); out['band']['band.rock'] = json.loads((scratch / 'band.rock').read_text())
    if hasattr(M, 'guitars'): M.guitars(); out['band']['band2.rock'] = json.loads((scratch / 'band2.rock').read_text())
    small = np.full((2, 8), .01); group = {}
    class Ex:
        def __init__(s, *a, **k): pass
        def __enter__(s): return s
        def __exit__(s, *a): return False
        map = staticmethod(map)
    def seats(jobs, dur, ex):
        who = group.pop('desks', None) or [None] * len(jobs)
        for (job, pan), d in zip(jobs, who): inst, N = job[0], job[1]; REC.setdefault('seats', []).append(dict(desk=d or 'solo_' + inst, inst=inst, pan=pan, notes=[[float(v) for v in q[:7]] for q in N]))
        return small.copy()
    was = xlib.section
    def section(parts, dur, ex, ctl=()): group['desks'] = [n for n in parts for _ in range(xlib.SECTION[n][0])]; REC['strings'] = {k: [[float(v) for v in q[:7]] for q in v] for k, v in parts.items()}; return was(parts, dur, ex, ctl)
    def piano(notes, dur, pedal=(), name='piano'): REC['piano'] = [[float(v) for v in q] for q in notes]; REC['pedal'] = [[float(a), float(b)] for a, b in pedal]; return small.copy()
    def orch(ev, dur, seed=1, ex=None): REC.setdefault('orch', []).extend([k, *map(float, r)] for k, *r in ev); return small.copy()
    def sing(ev, dur, ex): REC['choir'] = [[int(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4]), *q[5:9]] for q in ev]; return small.copy()
    xlib.seats = M.seats = seats; xlib.section = M.section = section; M.piano = piano; M.orch = orch; M.sing = sing; M.ProcessPoolExecutor = Ex; M.build = lambda: None; M.loud = lambda x: 0.
    M.tremolo_gain = lambda n: 1.; np.save = lambda *a, **k: None
    old = M.classical
    def classical(notes, dur): REC['nylon'] = [[float(v) for v in q] for q in notes]; old(notes, dur); return small.copy()
    M.classical = classical
    try: M.render()
    except Exception as e: warn.append('render() of the medley could not be followed to its end: ' + traceback.format_exc(limit=-2)); 
    if not REC.get('orch'):      # the plain way, if render() has changed beyond recognition
        try: S, solo, pno, ped, orc, gtr = M.parts(); REC.setdefault('strings', S); REC.setdefault('solo', solo); REC.setdefault('piano', pno); REC.setdefault('pedal', ped); REC.setdefault('orch', orc); REC.setdefault('nylon', gtr); REC.setdefault('choir', [list(q[:9]) for q in M.CHO])
        except Exception as e: warn.append('parts() failed: ' + repr(e))
    REC['solo'] = [s for s in REC.get('seats', []) if s['desk'].startswith('solo_')]; out['rolls'] = [[float(v) for v in r] for r in getattr(M, 'ROLLS', [])]
    out['strings_swell'] = [[float(M.at('rest', 13, b)), float(d)] for b, d in getattr(M, 'TREM', [])]
    try: import mix as X; out['levels'] = {k: list(v) for k, v in X.LEVEL.items()}; out['edges'] = [e / X.SR for e in X.edges]
    except Exception as e: warn.append('mix.py could not be read: ' + repr(e)); out['levels'] = None
    out['rec'] = REC; out['warn'] = warn; return out
with contextlib.redirect_stdout(sys.stderr): o = main()
json.dump(o, sys.stdout, default=lambda v: v.item() if hasattr(v, 'item') else str(v))
