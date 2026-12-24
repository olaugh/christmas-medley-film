"""make_video.py - one command from the score to the film.
    make_video.py                                  the film: 1920x1080, 30 fps, 24 samples, --fine shadows (always on at this size and quality) -> build/xmas-anim/christmas-medley-film.mp4   (--workers 3)
    make_video.py --animatic                       the whole piece small, 10 pictures a second, few samples: to judge the edit with the music -> animatic.mp4
    make_video.py --animatic --quick               the same without the set (a few minutes)
    make_video.py --from 70 --to 78 --scale .5 --samples 8       a stretch, with sound -> previews/
    make_video.py --view rudolph:left_hand --from 74 --to 79     one camera on one player for the whole stretch (for checking hands); kinds: portrait instrument left_hand right_hand, santa:conductor
    --freeze     copy the sources first and work from the copy: for long renders while others edit (build/xmas-anim/frozen/)
    --no-overlay (picture and sound only)  --plan (stop before rendering)  --out FILE
Steps, each skipped when nothing has changed: extract.py, cast.py, shots.py, characters that are missing, director.py (cameras), render.py, picture.mp4, and the score overlay of experiments/xmas-overlay, which also adds the mix."""
import sys, os, json, time, argparse, subprocess, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import OUT, load as load_perf
import render as R
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; PY = sys.executable; FPS = 30; OVERLAY = REPO / 'experiments/xmas-overlay/overlay.py'; OPY = REPO / 'build/body-venv/bin/python'
FILMS = Path(os.environ.get('XMAS_FILMS', OUT))      # where the films go, also from a frozen copy
FADE = .5, 1.8       # s, from and to black


def step(name, *cmd, must=True):
    t = time.time(); p = subprocess.run([PY, str(HERE / name), *map(str, cmd)], capture_output=True, text=True); L = [x for x in (p.stdout + p.stderr).strip().splitlines() if x.strip() and not x.startswith(('Fra:', 'Saved:', 'Time:'))]
    print(f'{name} {" ".join(map(str, cmd))}: {time.time() - t:.0f} s' + (f'\n    ' + '\n    '.join(L[-12:]) if p.returncode or name == 'director.py' else f"  {L[-1][:150] if L else ''}"), flush=True)
    if p.returncode and must: sys.exit(f'{name} failed')
    return p.returncode
def data():
    """score, casting, shots"""
    import hashlib; step('extract.py'); h = load_perf()['source_hash']; f = OUT / 'cast.json'
    if not f.exists() or json.loads(f.read_text()).get('perf_hash') != h: step('cast.py')
    import shots as SH
    if not SH.FILE.exists() or not (OUT / 'shots.sig').exists() or (OUT / 'shots.sig').read_text() != SH.signature(): step('shots.py')
def characters():
    """build the characters whose assets are missing (people.py, reindeer.py)"""
    C = json.loads((OUT / 'cast.json').read_text())['characters']; miss = {'reindeer.py' if c['kind'] in ('reindeer', 'rudolph') else 'people.py' for c in C if not (OUT / f"assets/{c['name']}.blend").exists()}
    for f in sorted(miss):
        if (HERE / f).exists() and (HERE / 'motion/show.py').exists(): step(f, must=False)
def cameras(z):
    import director as D
    try: d = json.loads(D.FILE.read_text())
    except FileNotFoundError: d = {}
    if d.get('sig') != D.camera_sig(): step('director.py', *(['--quick'] if not (HERE / 'motion/show.py').exists() else []), *(['--standins', z.standins] if z.standins else []))


def view(z):
    """a private shot list: one camera on one player from --from to --to"""
    import shots as SH, cast as K, director as D
    n, kind = z.view.split(':'); P, C = load_perf(), K.load(); a, b = round((z.a or 0) * FPS) / FPS, round((z.b or P['duration']) * FPS) / FPS; r = next((r for r in K.sounding(C, n, (a + b) / 2) or K.roles(C, n)), None); L = [dict(id=0, t0=a, t1=b, section='', kind=kind, wide=False, char=n, group=None, who=[n], instrument=r['instrument'] if r else 'baton', parts=[r['part']] if r else [], label=r['label'].capitalize() if r else None, title=None, panel='bottom' if r and not z.no_overlay else 'none', cam=None, why='a view')]
    F = D.Film(quick=z.quick or not z.look, standins=z.standins, only=None if z.around else [n])
    with D.quiet(): cams = F.solve(S=L, keep=False)
    print('camera:', cams[0]['problems'] or 'ok'); f = OUT / f'previews/view-{os.getpid()}.json'; f.parent.mkdir(exist_ok=True); f.write_text(json.dumps(dict(shots=L, cams=cams))); return f, L


def picture(J, a, b, step_, dst, h=1080):
    """frames -> a film without overlay, bt709; it always begins at 0 of the music (black before the stretch), as the overlay step wants it"""
    n0, n1 = J.frames[0], J.frames[-1] + 1; whole = math.ceil(load_perf()['duration'] * FPS - .01); f = []       # the film's end, not that of a --view
    if n0 == 0: f.append(f'fade=t=in:st=0:d={FADE[0]}')
    if n1 >= whole - step_: f.append(f'fade=t=out:st={(whole - n0) / FPS - FADE[1]}:d={FADE[1]}')
    if n0: f.append(f'tpad=start_duration={n0 / FPS:.6f}:color=black')
    vf = ','.join(([f'fps={FPS}'] if step_ > 1 else []) + f + [f'scale=1920:{h}:flags=lanczos:in_range=pc:out_range=tv:out_color_matrix=bt709', 'format=yuv420p', 'setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709'])
    tmp = dst.with_name(dst.stem + '.part.mp4'); p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'image2pipe', '-framerate', f'{FPS}/{step_}', '-c:v', 'png', '-i', '-', '-vf', vf, '-r', str(FPS), '-c:v', 'libx264', '-preset', 'medium', '-crf', '13' if step_ == 1 else '18', '-movflags', '+faststart', str(tmp)], stdin=subprocess.PIPE)
    for i in J.frames: p.stdin.write(J.path(i).read_bytes())
    p.stdin.close(); assert p.wait() == 0, 'ffmpeg failed'; os.replace(tmp, dst); print(f'{dst}: {len(J.frames)} frames'); return dst
def finish(pic, dst, a, b, shots, overlay=True):
    """the score overlay and the mix"""
    if overlay and OVERLAY.exists() and OPY.exists():
        t = time.time(); p = subprocess.run([str(OPY), str(OVERLAY), 'film', str(pic), str(dst), '--from', f'{a:.6f}', '--to', f'{b:.6f}', *(['--shots', str(shots)] if shots else [])], capture_output=True, text=True)
        if p.returncode == 0: print(f'overlay: {time.time() - t:.0f} s'); return True
        print('! the overlay failed, the film is made without it:', (p.stdout + p.stderr).strip()[-600:])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{a:.6f}', '-i', str(pic), '-ss', f'{a:.6f}', '-i', load_perf()['audio'], '-t', f'{b - a:.6f}', '-map', '0:v', '-map', '1:a', *(['-c:v', 'copy'] if a == 0 else ['-c:v', 'libx264', '-crf', '15', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']), '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', str(dst)], check=True); return False
def probe(f):
    d = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(f)], capture_output=True, text=True).stdout); v = next(s for s in d['streams'] if s['codec_type'] == 'video'); a = next((s for s in d['streams'] if s['codec_type'] == 'audio'), {}); print(f"{f}\n    {v['width']}x{v['height']} {v['r_frame_rate']} {v.get('nb_frames')} frames, video {float(v['duration']):.3f} s, sound {float(a.get('duration', 0)):.3f} s, {int(d['format']['size']) / 1e6:.1f} MB, {v.get('color_space')} {v.get('color_range')}")

def freeze():
    """a copy of sources, characters, score data and shots that nobody edits, with links to the rest of the repo behind it -> the copy of this script. Frames, logs and films still go to the real folders"""
    import shutil; d = OUT / f'frozen/{time.strftime("%m%d-%H%M%S")}'; e, b = d / 'experiments', d / 'build'; o = b / OUT.name; [x.mkdir(parents=True) for x in (e, o)]; skip = ('.git', 'experiments', 'build')
    [(d / q.name).symlink_to(q) for q in REPO.iterdir() if q.is_dir() and q.name not in skip]; [(b / q.name).symlink_to(q) for q in OUT.parent.iterdir() if q.name != OUT.name]
    for q in (REPO / 'experiments').iterdir():
        if q.name in (HERE.name, 'xmas-overlay'): shutil.copytree(q, e / q.name, ignore=shutil.ignore_patterns('__pycache__', '.git'))
        elif q.is_dir(): (e / q.name).symlink_to(q)
    for q in ('frames', 'previews', 'motion'): (OUT / q).mkdir(exist_ok=True)
    for q in OUT.iterdir():
        if q.name == 'assets': subprocess.run(['cp', '-Rc', str(q), str(o / q.name)], check=True)       # clones: they take no room
        elif q.is_dir(): (o / q.name).symlink_to(q) if q.name != 'frozen' else None
        elif q.suffix != '.mp4' and q.name[0] != '.': shutil.copy2(q, o / q.name)
    (o / '.one_blender').symlink_to(OUT / '.one_blender')
    print('working from', e / HERE.name, flush=True); os.environ['XMAS_FILMS'] = str(FILMS); os.environ.setdefault('XMAS_BUILD', str(REPO / 'build/xmas')); os.environ.setdefault('XMAS_MEDLEY', str(REPO / 'experiments/xmas-medley'));      # so that no path into the copy is written down
    return e / HERE.name / 'make_video.py'


def main():
    A = R.options(argparse.ArgumentParser()); A.add_argument('--freeze', action='store_true'); A.add_argument('--animatic', action='store_true'); A.add_argument('--view'); A.add_argument('--look', action='store_true', help='with --view: solve the camera with the set present'); A.add_argument('--around', action='store_true', help='with --view: the others are there too'); A.add_argument('--no-overlay', action='store_true'); A.add_argument('--plan', action='store_true'); A.add_argument('--out'); z = A.parse_args(); t0 = time.time(); given = ' '.join(sys.argv)
    if z.animatic: z.scale = z.scale if '--scale' in given else .3333; z.samples = z.samples if '--samples' in given else 4; z.step = z.step if '--step' in given else 3
    if z.scale == 1 and z.samples >= 24 and not (z.animatic or z.quick or z.slow): z.fine = True          # film quality always has the good shadows: without them bramble's arms are grey at 133 s
    if z.freeze: os.execv(PY, [PY, str(freeze()), *(x for x in sys.argv[1:] if x != '--freeze')])
    data(); characters(); shots = None
    if z.view: f, L = view(z); shots = f.with_suffix('.shots.json'); shots.write_text(json.dumps(L)); S, C = L, json.loads(f.read_text())['cams']
    else: cameras(z)
    if z.plan: return
    argv = [x for k, v in (('--from', z.a), ('--to', z.b), ('--shot', z.shot), ('--scale', z.scale), ('--samples', z.samples), ('--step', z.step), ('--standins', z.standins or None)) if v is not None for x in (k, str(v))] + [f'--{k}' for k in ('quick', 'keep', 'dry') if getattr(z, k)]
    if not z.view: S = C = None
    J = R.run(z, argv, S, C); bad = [i for i in J.frames if not R.whole(J.path(i))]; assert not bad, f'broken frames: {bad[:5]}'
    a, b = J.frames[0] / FPS, min(J.end, J.frames[-1] + z.step) / FPS; full = not z.view and a == 0 and b * FPS >= J.end - .5
    if not full and J.frames != list(range(J.frames[0], J.frames[-1] + 1, z.step)): print('the shots do not follow each other: no film is made of them, the frames are in', J.dir); return
    name = ('animatic' + '-quick' * z.quick if z.animatic else 'christmas-medley-film') if full else 'previews/' + (z.view.replace(':', '-') + '-' if z.view else '') + f'{a:.1f}-{b:.1f}'; dst = Path(z.out) if z.out else FILMS / f'{name}.mp4'; dst.parent.mkdir(parents=True, exist_ok=True)
    pic = picture(J, a, b, z.step, (FILMS / 'previews' if not full else FILMS) / f'{dst.stem}.picture.mp4'); finish(pic, dst, a, b, shots, not z.no_overlay); probe(dst); print(f'finished in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__': main()
