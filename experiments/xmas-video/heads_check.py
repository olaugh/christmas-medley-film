"""How much of each picture strangers' heads take in front of the players (dolls, quick; writes only to DIR; 4 jobs side by side take half a minute):  heads_check.py - SHOTS DIR"""
import sys, types, json
from pathlib import Path
X = Path(__file__).resolve().parent; sys.path[:0] = [str(X)]
import numpy as np
src = (X / 'director.py').read_text();
D = types.ModuleType('director'); D.__file__ = str(X / 'director.py'); sys.modules['director'] = D; exec(compile(src, D.__file__, 'exec'), D.__dict__)
F = D.Film(quick=True, standins='all', say=lambda *a: None); only = D.numbers(sys.argv[2]); out = {c['id']: c for c in F.solve(only, keep=False)}
import bpy; d = Path(sys.argv[3]); d.mkdir(parents=True, exist_ok=True); F.cams = out; tot = 0
for q in F.S:
    if q['id'] not in only: continue
    c = out[q['id']]; cam = D.Camera(c); w = []
    if not q['wide']:
        for u in (0., .5, 1.):
            F.pose(q['t0'] + u * (q['t1'] - q['t0'] - .04)); C, R, lens, foc = cam.at(u); v = 0.
            for n in F.names:
                if n in c['who']: continue
                m = F.points(n); h = D.project(m['skull'], C, R, lens); k = 2.2 * 1.4 * m['radius'] * lens / 36. / max(.15, h[2])
                if 0 < h[2] < .9 * foc: v += max(0., min(1, h[0] + k / 2) - max(0, h[0] - k / 2)) * max(0., min(1, h[1] + k * D.ASPECT / 2) - max(0, h[1] - k * D.ASPECT / 2))
            w.append(v)
        print(f"{q['id']:3d} {q['kind']:9s} {str(q['char'] or q['group']):10s} heads in front {max(w):5.1%}  hidden {c['hidden']:.0%} clutter {c['clutter']} az {c['az']:.0f} {'; '.join(c['problems'])}", flush=True); tot += max(w)
        with D.quiet(): F.scene.render.resolution_percentage = 33; F.render(round((q['t0'] + .5 * (q['t1'] - q['t0'])) * D.FPS), d / f"{q['id']:02d}.png")
print('sum', round(tot, 3))
