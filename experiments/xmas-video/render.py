"""render.py - the frames: several processes, any order, resumable, and only what changed.
    render.py --scale 1 --samples 24 --workers 3              everything that is not there yet
    render.py --from 54 --to 62 --scale .5 --samples 8        a stretch;  --shot 14,17-19  whole shots;  --step 3  every third frame
    render.py ... --status | --verify | --clean               what is there | read every frame again | throw away frames of older versions
Frames lie in build/xmas-anim/frames/<size and quality>/<first frame of the shot>-<key>/<frame>.png. The key is made of all that can change the picture of that shot (camera, times, score, casting, set, instruments,
motion, the assets of whoever is in view), so an edit of one shot, or a new Rudolph, renders only the shots concerned again. Workers take blocks of frames by lock files; a lock whose process is dead is taken over.
A frame is written under another name first, so a frame that is there is complete."""
import sys, os, json, time, math, hashlib, argparse, subprocess, signal
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import OUT
FPS = 30; HERE = Path(__file__).resolve().parent; ROOT = OUT / 'frames'; BLOCK = 10; RECYCLE = 700; CACHE = OUT / 'frames/hashes.json'
LOOKS = ('stage.py', 'stage_geo.py', 'stage_mat.py', 'stage_plan.py', 'aurora.py', 'instruments.py', 'instruments_geo.py', 'director_standins.py', 'speed.py', 'beard.py', 'armhole.py')       # sources that everybody's picture depends on


def options(A):
    A.add_argument('--from', dest='a', type=float, help='seconds'); A.add_argument('--to', dest='b', type=float); A.add_argument('--shot', help='numbers from shots.json: 3 or 3,7-9'); A.add_argument('--scale', type=float, default=1.); A.add_argument('--samples', type=int, default=24); A.add_argument('--step', type=int, default=1, help='every n-th frame only'); A.add_argument('--workers', type=int, default=1)
    A.add_argument('--quick', action='store_true', help='dolls and instruments without the set'); A.add_argument('--standins', nargs='?', const='all', default='', metavar='NAMES', help='dolls instead of the characters: all, or only these (a,b,c)'); A.add_argument('--keep', action='store_true', help='keep frames whose key is out of date, if they are the only ones'); A.add_argument('--slow', action='store_true', help='without speed.py: nothing hidden or simplified, frame by frame'); A.add_argument('--fine', action='store_true', help='better shadows (contact shadows right, half the grain) for 5 %% more time'); A.add_argument('--dry', action='store_true', help='numbers instead of pictures, to test the machinery without Blender'); return A


class Job:
    """which frames, and where each of them belongs"""
    def __init__(s, z, shots=None, cams=None, keys=None):
        if getattr(z, 'slow', False): os.environ['XMAS_FAST'] = '0'          # workers inherit it
        if getattr(z, 'fine', False): os.environ['XMAS_FINE'] = '1'
        import shots as SH; s.z = z; slow = os.environ.get('XMAS_FAST', '1') == '0'; fine = os.environ.get('XMAS_FINE') == '1' and not slow; s.S = shots or SH.load(); d = json.loads((OUT / 'cameras.json').read_text()); s.C = {c['id']: c for c in (cams or d['cams'])}; s.standins = d.get('standins', []); s.end = round(s.S[-1]['t1'] * FPS); s.dir = ROOT / (f'{round(1920 * z.scale)}x{round(1080 * z.scale)}-s{z.samples}' + '-quick' * z.quick + '-slow' * slow + '-fine' * fine + '-dolls' * bool(z.standins) + '-dry' * z.dry); s._h = {}
        a, b = (round((z.a or 0) * FPS), min(s.end, round(z.b * FPS) if z.b is not None else s.end)); ids = numbers(z.shot) if z.shot else None
        s.frames = [i for q in s.S if ids is None or q['id'] in ids for i in range(max(a, round(q['t0'] * FPS)), min(b, round(q['t1'] * FPS))) if i % z.step == 0]
        base = [s.file(HERE / f) for f in LOOKS] + [s.file(OUT / 'perf.json'), s.file(OUT / 'cast.json')] + [s.file(f) for f in sorted((HERE / 'motion').glob('*.py'))]; s.key = {}
        for q in s.S:
            c = s.C[q['id']]; k = [base, q['t0'], q['t1'], [c[x] for x in ('keys', 'fstop', 'light', 'see')], c.get('ease'), c.get('detail'), [s.file(OUT / f'assets/{n}.blend') for n in c['see']]]; s.key[q['id']] = hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:10]
        s.fresh = dict(s.key)
        if keys: s.key = {int(k): v for k, v in keys.items()}       # a worker keeps the keys its parent began with, even if somebody edits a source meanwhile
        s.of = {i: q for q in s.S for i in range(round(q['t0'] * FPS), round(q['t1'] * FPS))}
    def file(s, f):
        """the hash of a file; kept by size and time, since assets are large"""
        if not f.exists(): return None
        st = f.stat(); k = f'{f}:{st.st_size}:{st.st_mtime_ns}'
        if k not in s._h: s._h[k] = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
        return s._h[k]
    def folder(s, q): return s.dir / f"{round(q['t0'] * FPS):05d}-{s.key[q['id']]}"
    def path(s, i):
        q = s.of[i]; p = s.folder(q) / f'{i:05d}.png'
        if s.z.keep and not p.exists(): old = sorted((x for x in s.dir.glob(f"*-*/{i:05d}.png")), key=lambda x: -x.stat().st_mtime); return old[0] if old else p
        return p
    def todo(s): return [i for i in s.frames if not s.path(i).exists()]
    def blocks(s):
        o = []
        for i in s.frames:
            if o and s.of[o[-1][-1]] is s.of[i] and len(o[-1]) < BLOCK: o[-1].append(i)
            else: o.append([i])
        return o


def numbers(x): return [i for q in x.split(',') for i in (range(int(q.split('-')[0]), int(q.split('-')[-1]) + 1))]
def alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True
def take(lock):
    """this block is mine, or None"""
    for _ in range(2):
        try: f = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(f, str(os.getpid()).encode()); os.close(f); return True
        except FileExistsError:
            try: pid = int(lock.read_text() or 0)
            except (FileNotFoundError, ValueError): return None
            if pid and alive(pid): return None
            dead = lock.with_name(f'{lock.name}.{os.getpid()}')       # only one process succeeds in moving the dead lock away
            try: os.rename(lock, dead); dead.unlink()
            except FileNotFoundError: return None
    return None
def whole(p):
    """is this PNG complete?"""
    with open(p, 'rb') as f: f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 12)); return n > 100 and f.read()[4:8] == b'IEND'


def work(J, k, n):
    """one process: blocks from its own part of the film first, then whatever is left"""
    B = J.blocks(); B = B[len(B) * k // n:] + B[:len(B) * k // n]; F = None; count = 0
    for b in B:
        if all(J.path(i).exists() for i in b): continue
        d = J.folder(J.of[b[0]]); d.mkdir(parents=True, exist_ok=True); lock = d / f'{b[0]:05d}.lock'
        if not take(lock): continue
        try:
            left = [i for i in b if not J.path(i).exists()]
            if not J.z.dry and left:
                if F is None: import director as D; F = D.Film(only={x for q in {J.of[i]['id'] for i in J.frames} for x in J.C[q]['see']}, quick=J.z.quick, samples=J.z.samples, scale=J.z.scale, standins=J.z.standins, say=lambda *a: print(*a, flush=True)); F.S, F.cams = J.S, J.C
                if F.fast and left == b and len(b) > 1:        # a whole block in one go; single frames below
                    import speed
                    with D.quiet(): T = speed.roll(F, b, J.path)
                    count += len(b); [print(f'FRAME {i} {t:.2f}', flush=True) for i, t in zip(b, T)]
            for i in left:
                p = J.path(i)
                if p.exists(): continue
                t = time.time(); tmp = d / f'tmp-{os.getpid()}-{i:05d}.png'
                if J.z.dry: dry(i, tmp)
                else:
                    with D.quiet(): F.render(i, tmp)
                assert whole(tmp), f'frame {i} was not written'; os.replace(tmp, p); count += 1; print(f'FRAME {i} {time.time() - t:.2f}', flush=True)
        finally: lock.unlink(missing_ok=True)
        if count >= RECYCLE: print('RECYCLE', flush=True); break       # a fresh process now and then: Blender's memory grows
def dry(i, p): from PIL import Image, ImageDraw; im = Image.new('RGB', (320, 180), (i * 7 % 256, i * 3 % 256, 60)); ImageDraw.Draw(im).text((9, 9), str(i)); im.save(p, 'PNG'); time.sleep(.02)


def run(z, argv, shots=None, cams=None, say=print):
    """all frames of the job, with z.workers processes. Returns the job"""
    J = Job(z, shots, cams); todo = J.todo(); say(f'{len(J.frames)} frames wanted, {len(J.frames) - len(todo)} are there -> {J.dir}')
    if not todo: return J
    t0 = time.time(); n = max(1, min(z.workers, math.ceil(len(todo) / BLOCK))); left = len(todo); W = {}; fails = 0; log = OUT / 'frames/log'; log.mkdir(parents=True, exist_ok=True); last = 0.; job = log / f'job-{os.getpid()}.json'; job.write_text(json.dumps(dict(shots=J.S, cams=list(J.C.values()), keys=J.key))); argv = [*argv, '--job', str(job)]
    def start(k): f = open(log / f'worker{k}.txt', 'a'); W[k] = (subprocess.Popen([sys.executable, str(HERE / 'render.py'), *argv, '--worker', f'{k}/{n}'], stdout=f, stderr=subprocess.STDOUT, start_new_session=True), f)
    try:
        for k in range(n): (log / f'worker{k}.txt').write_text(''); start(k)
        while W:
            time.sleep(.5)
            for k in list(W):
                p, f = W[k]
                if p.poll() is None: continue
                f.close(); del W[k]
                if p.returncode: fails += 1; say(f'worker {k} stopped with {p.returncode}: ' + ' | '.join((log / f'worker{k}.txt').read_text().strip().splitlines()[-3:]))
                if J.todo() and (p.returncode == 0 or fails <= 3 * n) and len(W) < math.ceil(len(J.todo()) / BLOCK): start(k)
            if time.time() - last > 15:
                last = time.time(); now = len(J.todo()); done = len(todo) - now
                if done: v = (time.time() - t0) / done; say(f'{len(J.frames) - now}/{len(J.frames)} frames, {v:.2f} s a frame, {now * v / 60:.1f} min left', flush=True)
    except KeyboardInterrupt:
        for p, f in W.values(): p.terminate()
        say('stopped; run again to go on'); sys.exit(130)
    miss = J.todo(); say(f'{len(todo) - len(miss)} frames in {time.time() - t0:.0f} s' + (f', {len(miss)} MISSING (see {log})' if miss else ''))
    job.unlink(missing_ok=True); old = [q for q, k in Job(z, shots, cams).key.items() if k != J.key[q]]
    if old: say(f'! sources or assets of {len(old)} shots were changed while they were rendered: run again to bring those frames up to date')
    if miss: sys.exit(1)
    return J


def status(J):
    for q in J.S:
        w = [i for i in J.frames if J.of[i] is q]
        if w: h = sum(J.path(i).exists() for i in w); print(f"{q['id']:3d} {q['t0']:7.2f} {q['kind']:10s} {h:4d}/{len(w):<4d} {'done' if h == len(w) else ''}")
def clean(J):
    """frames of versions that no shot uses any more"""
    import shutil; keep = {J.folder(q).name for q in J.S}; old = [d for d in J.dir.glob('*-*') if d.is_dir() and d.name not in keep]
    for d in old: shutil.rmtree(d)
    print(f'{len(old)} old folders removed from {J.dir}')
def main():
    A = options(argparse.ArgumentParser()); A.add_argument('--worker'); A.add_argument('--job'); [A.add_argument(x, action='store_true') for x in ('--status', '--verify', '--clean')]; z = A.parse_args(); j = json.loads(Path(z.job).read_text()) if z.job else {}; S, C = j.get('shots'), j.get('cams')
    if z.worker: k, n = map(int, z.worker.split('/')); return work(Job(z, S, C, j.get('keys')), k, n)
    if not (OUT / 'cameras.json').exists(): sys.exit('no cameras.json: run director.py (or make_video.py) first')
    J = Job(z, S, C)
    if z.status: return status(J)
    if z.clean: return clean(J)
    if z.verify:
        bad = [i for i in J.frames if J.path(i).exists() and not whole(J.path(i))]; [J.path(i).unlink() for i in bad]; print(f'{len(J.frames) - len(J.todo())} of {len(J.frames)} frames are there and whole; {len(bad)} broken ones removed'); return
    run(z, sys.argv[1:], S, C)


if __name__ == '__main__': main()
