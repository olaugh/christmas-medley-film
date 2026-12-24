"""Where does somebody play the same thing again, and do they move the same way then?      repeat.py NAME[,NAME..] [--cache DIR] [--worst N] [--brief]
For every passage that repeats exactly in the written score: film times, pattern (bars) x repeats, the shots that show the player, and for successive repeats how different the motion is:
rms difference in % of the motion's own range over one pattern (typical pair / most alike pair). The motion comes from the newest curves in the cache (--cache: another folder); nothing is baked.
Wrists (joint and knuckles together, so a turning hand counts) and elbows are measured from the chest that carries the instrument, the head from the chest, the trunk from the feet."""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import bpy
import base, cast, extract
from motion import ik, score, show as SH, tracks, vary
KEYS = ('wrist L', 'wrist R', 'elbow L', 'elbow R', 'head', 'trunk')


def motion(name, cache):
    """{part: (n, k) metres}, from the newest pickle"""
    f = max(cache.glob(name + '-*.pkl'), key=lambda f: f.stat().st_mtime); d = pickle.loads(f.read_bytes()); rig = ik.Rig.of(base.load(name)); n = len(d['root']); P = ik.Pose(rig, n); P.loc = ik.mv(rig.M[rig.i['root']][:3, :3], d['root'].astype(float)); q = d['quat'].astype(float); P.R = {b: ik.unquat(q[:, i]) for i, b in enumerate(d['bones'])}
    high = any(k in o for o in d['objs'] for k in ('.violin', '.viola')); I = ik.inv(P.fk('spine01' if high else 'spine03')); at = lambda b: ik.apply(I, P.fk(b)[:, :3, 3]); o = {}
    for x in 'LR': o['wrist ' + x] = np.hstack([at(f'wrist.{x}'), at(f'finger3-1.{x}')]); o['elbow ' + x] = at(f'lowerarm01.{x}')
    c = ik.inv(P.fk('spine01')); H = P.fk('head') @ np.linalg.inv(rig.M[rig.i['head']]); o['head'] = ik.apply(c, ik.apply(H, np.broadcast_to(rig.head('head') + np.array(rig.meta['nose']) * [0, 1, 1] - [0, 0, rig.head('head')[2]], (n, 3)))); o['trunk'] = P.fk('spine01')[:, :3, 3]; return o, f


def alike(A, r):
    """(typical, least) share and the range in mm, over the pairs of successive repeats"""
    L = r['m'] * r['half']; k = max(12, int(L * 30)); X = np.array([[np.interp(r['t0'] + (j + np.arange(k) / k) * L, np.arange(len(A)) / tracks.RATE, A[:, c]) for c in range(A.shape[1])] for j in range(r['times'])]); R = np.sqrt((np.ptp(X, axis=2) ** 2).sum(1)); d = np.sqrt(((X[1:] - X[:-1]) ** 2).sum(1).mean(1)) / np.maximum(1e-4, .5 * (R[1:] + R[:-1])); return float(np.median(d)), float(d.min()), 1000 * float(np.median(R))


def main():
    a = argparse.ArgumentParser(); a.add_argument('names'); a.add_argument('--cache', type=Path, default=SH.CACHE); a.add_argument('--worst', type=int); a.add_argument('--brief', action='store_true', help='one line per player and part: the median over all repeats'); a = a.parse_args(); P, C = score.written(extract.load()), cast.load(); shots = json.loads((SH.OUT / 'shots.json').read_text())
    for name in a.names.split(','):
        M, f = motion(name, a.cache); by = {}; rows = []
        for r, n in cast.notes(P, C, name): by.setdefault((r['part'], r['instrument']), []).append(n)
        for (part, kind), N in by.items():
            for r in vary.runs(N, P['sections']):
                e = r['t0'] + r['times'] * r['m'] * r['half']; rows.append((part, kind, r, e, [s['id'] for s in shots if name in s['who'] and min(e, s['t1']) - max(r['t0'], s['t0']) > .3], {k: alike(M[k], r) for k in KEYS}))
        print(f'== {name}  ({f.name})  {len(rows)} repeated passages')
        if a.brief:
            for part in dict.fromkeys(r[0] for r in rows): Q = [r for r in rows if r[0] == part]; print(f'  {part:10s} {len(Q):3d} passages ' + '  '.join(f"{k} {100 * np.median([q[5][k][0] for q in Q]):3.0f}%" for k in KEYS))
            continue
        if a.worst: rows = sorted(rows, key=lambda r: np.mean([min(.4, r[5][k][0]) for k in KEYS]))[:a.worst]
        print(f"  {'part':10s} {'film time':>15s}  {'bars x times':12s} {'shots':14s} " + ' '.join(f'{k:>15s}' for k in KEYS) + '    % typical/least (range mm)')
        for part, kind, r, e, sh, v in rows: print(f"  {part:10s} {r['t0']:7.2f}-{e:7.2f}  {r['m'] / 2:4g} x {r['times']:<5d} {','.join(map(str, sh)) or '-':14s} " + ' '.join(f'{100 * v[k][0]:4.0f}/{100 * v[k][1]:<3.0f}({v[k][2]:4.0f})'.rjust(15) for k in KEYS))
if __name__ == '__main__': main()
