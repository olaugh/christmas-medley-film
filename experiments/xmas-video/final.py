"""The last assembly in one command:  final.py prepare        freeze a copy of everything, bake all players side by side, solve the cameras, check, one still of each shot
                                   final.py check DIR      the checks again on a frozen copy
Then, from the frozen copy that it names:  DIR/experiments/xmas-video/make_video.py [--from S --to S] --workers N ...   (make_video.py without --freeze: the copy is frozen already)
Checks: motion of everybody loads; cameras without problems; changes of instrument that must be hidden, the singing reindeer never large (off_camera.py); no instrument through its player (through.py)."""
import json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; PY = sys.executable; JOBS = 5         # side by side: about 4 GB and 2-3 cores each
BAKE = "import sys; sys.path[:0] = [sys.argv[1]]; import extract, cast; from motion import show as SH; SH.Show(extract.load(), cast.load(), [sys.argv[2]], verbose=False); print('BAKED')"
ENV = dict(os.environ, XMAS_BUILD=str(HERE.parents[1] / 'build/xmas'), XMAS_MEDLEY=str(HERE.parents[1] / 'experiments/xmas-medley'))


def many(name, cmds):
    """commands side by side -> {key: (exit code, output)}"""
    t = time.time(); run = lambda k: (k, subprocess.run(cmds[k], capture_output=True, text=True, env=ENV))
    with ThreadPoolExecutor(JOBS) as ex: R = {k: (p.returncode, p.stdout + p.stderr) for k, p in ex.map(run, cmds)}
    print(f'{name}: {len(R)} jobs in {time.time() - t:.0f} s', flush=True); return R
def lines(s, *w): return [x.strip() for x in s.splitlines() if any(q in x for q in w)]
def check(d):
    x = d / 'experiments/xmas-video'; o = d / 'build/xmas-anim'; C = json.loads((o / 'cast.json').read_text()); bad = 0; HELD = ('violin', 'viola', 'cello', 'dbass', 'egtr', 'bassgtr', 'nylon')
    for c in json.loads((o / 'cameras.json').read_text())['cams']:
        if c['problems']: bad += 1; print(f"  camera {c['id']} ({c['kind']} {','.join(c['who'])}): {'; '.join(c['problems'])}")
    p = subprocess.run([PY, str(x / 'off_camera.py')], capture_output=True, text=True, env=ENV); bad += p.returncode != 0; print('  off camera:', 'OK' if not p.returncode else ' | '.join(lines(p.stdout, 'FAULT')))
    who = [c['name'] for c in C['characters'] if set(c['instruments']) & set(HELD)]; R = many('instruments against players', {n: [PY, str(x / 'motion/through.py'), n] for n in who})
    for n, (e, s) in R.items(): L = lines(s, 'THROUGH'); bad += bool(L) or e not in (0, 1); print(f"  {n}: {'OK' if not e else ' | '.join(L[:3]) or s.strip()[-300:]}")
    print('CHECKS OK' if not bad else f'{bad} FAULTS', flush=True); return bad
def prepare():
    t = time.time(); import make_video as M; x = Path(M.freeze()).parent; d = x.parents[1]; names = [c['name'] for c in json.loads((d / 'build/xmas-anim/cast.json').read_text())['characters']]
    R = many('baking', {n: [PY, '-c', BAKE, str(x), n] for n in names}); lost = [n for n, (e, s) in R.items() if e or 'BAKED' not in s]
    for n in lost: print('  FAILED', n, R[n][1].strip()[-700:])
    if lost: sys.exit('not everybody can be loaded')
    (d / 'stills').mkdir(exist_ok=True); p = subprocess.run([PY, str(x / 'director.py'), '--stills', str(d / 'stills'), '--scale', '.5', '--samples', '12'], capture_output=True, text=True, env=ENV); print('\n'.join(lines(p.stdout, ' ! ', 'cameras in'))); (d / 'director.log').write_text(p.stdout + p.stderr)
    if p.returncode: sys.exit('director.py failed: ' + p.stderr[-900:])
    check(d); print(f'FROZEN {d}   ({(time.time() - t) / 60:.1f} min)', flush=True)


if __name__ == '__main__': prepare() if sys.argv[1:2] == ['prepare'] else sys.exit(1 if check(Path(sys.argv[2])) else 0) if sys.argv[1:2] == ['check'] else print(__doc__)
