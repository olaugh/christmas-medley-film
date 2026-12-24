"""Short synchronized clips of the motion, with the exact stretch of the final mix.
    clip.py NAME[,NAME..] T0 T1 OUT.mp4 --view VIEW[,VIEW2] [--size 640x640] [--samples 12] [--fps 60] [--sheet] [--every 1] [--cols 6] [--follow]
Views: those of check.py; several stand side by side in one picture. OUT.png instead of OUT.mp4 (or --sheet as well) gives a sheet of consecutive frames with their film times.
T0 is moved to a film frame (n / 30). --fps 60 shows the frames between as well, for checking only: the film has 30. The camera stands still unless --follow (for people who walk).
Curves are read or baked first; only the rendering waits for other Blenders (the lock of one_blender.py), so it may be started with or without that script."""
import argparse, fcntl, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]


def turn():
    """hold the lock of one_blender.py, unless that script started us and holds it already"""
    if 'one_blender.py' in subprocess.run(['ps', '-o', 'command=', '-p', str(os.getppid())], capture_output=True, text=True).stdout: return None
    f = open(HERE.parents[2] / 'build/xmas-anim/.one_blender', 'w'); t = time.time(); fcntl.flock(f, fcntl.LOCK_EX); w = time.time() - t
    if w > 1: print(f'waited {w:.0f} s for another render', flush=True)
    return f


def coarse(S, names):
    """leave out the subdivision of the skins: a frame takes .07 s instead of 3"""
    for n in names:
        for o in S.objects(n):
            for m in getattr(o, 'modifiers', []): (setattr(m, 'render_levels', 0) if m.type == 'SUBSURF' else None)


def sheet(files, times, out, cols=6, wide=1800):
    from PIL import Image, ImageDraw
    a = Image.open(files[0]); w = min(a.width, wide // cols); h = round(a.height * w / a.width); S = Image.new('RGB', (w * cols, h * -(-len(files) // cols)))
    for i, (f, t) in enumerate(zip(files, times)): q = Image.open(f).convert('RGB').resize((w, h), Image.LANCZOS); ImageDraw.Draw(q).text((5, 4), f'{t:.3f}', fill=(255, 235, 120)); S.paste(q, (w * (i % cols), h * (i // cols)))
    S.save(out); print(out, flush=True)


def render(S, names, t0, t1, views, size, fps=30, every=1, follow=False, tmp=None, only=None):
    """one PNG per frame -> (files, times)"""
    import bpy
    from mathutils import Vector
    from PIL import Image
    from motion import check as CK
    n0 = round(t0 * 30) * fps // 30; T = np.arange(n0, max(n0 + 1, round(t1 * fps)), every) / fps; sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = size; S.visible(names); H = float(np.mean([S.players[n].rig.H for n in names])); files = []
    def aim(p, W, at):
        """the point looked at: a name of Show.points, several joined by +, or the middle of the body"""
        if at is None: return np.array(W.translation) + [0, 0, H * .54]
        return np.mean([p[k] or p['chest'] for k in at.split('+')], 0)
    q = T[np.unique(np.linspace(0, len(T) - 1, min(len(T), 24)).astype(int))]; A = {v: [] for v in views}; yaw = []; B = []
    for t in q:                                                          # where the camera stands: from the whole stretch, so that it does not move with the hands
        S.apply(t, names); W = [S.chars[n].arm.matrix_world.copy() for n in names]; pp = [S.points(n) for n in names]; yaw.append(np.mean([np.exp(1j * w.to_euler().z) for w in W])); B.append([np.array(w.translation) for w in W])
        for v in views: A[v].append([aim(p, w, CK.VIEWS[v][0]) for p, w in zip(pp, W)])
    y = float(np.angle(np.mean(yaw)))
    for i, t in enumerate(T):
        S.apply(t, names); row = []; g = lambda a: np.array([np.interp(t, q, np.array(a)[:, k]) for k in range(3)]); base = g(np.mean(B, 1)) if follow else np.mean(B, (0, 1)); CK.lights(Vector(base), y, H)
        for v in views:
            at, d, az, el = CK.VIEWS[v]; a = np.array(A[v]); m = a.mean(1); tg = Vector(g(m) if follow else m.mean(0)); d = d * H * (1 if at is None or at == 'head' else H ** -.35) + 1.4 * float(np.ptp(a.mean(0), axis=0).max() if len(names) > 1 else 0); b, e = np.radians(az) + y, np.radians(el); row.append(CK.look(f'_clip{os.getpid()}_{len(row)}', tg, tg + d * Vector((np.sin(b) * np.cos(e), -np.cos(b) * np.cos(e), np.sin(e))), 50))
        f = f'{tmp}/{i:05d}.png'; files.append(f)
        if len(row) == 1: shutil.move(row[0], f)
        else: im = [Image.open(r).convert('RGB') for r in row]; o = Image.new('RGB', (sum(x.width for x in im), im[0].height)); x0 = 0; [(o.paste(x, (sum(z.width for z in im[:k]), 0))) for k, x in enumerate(im)]; o.save(f); [os.remove(r) for r in row]
    return files, T


def encode(tmp, out, t0, seconds, fps, audio):
    r = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', str(fps), '-i', f'{tmp}/%05d.png', '-ss', f'{t0:.6f}', '-t', f'{seconds:.6f}', '-i', str(audio), '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-crf', '18', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-t', f'{seconds:.6f}', str(out)])
    if r.returncode: sys.exit('ffmpeg failed')
    print(out, flush=True)


def main():
    a = argparse.ArgumentParser(); a.add_argument('names'); a.add_argument('t0', type=float); a.add_argument('t1', type=float); a.add_argument('out'); a.add_argument('--view', default='whole'); a.add_argument('--size', default='640x640'); a.add_argument('--samples', type=int, default=12); a.add_argument('--fps', type=int, default=30, choices=(30, 60)); a.add_argument('--sheet', action='store_true'); a.add_argument('--every', type=int, default=1); a.add_argument('--cols', type=int, default=6); a.add_argument('--follow', action='store_true'); a.add_argument('--fine', action='store_true', help='with subdivided skins, 40 times slower'); a.add_argument('--mannequins', action='store_true'); a.add_argument('--nocache', action='store_true'); a = a.parse_args()
    import extract, cast
    from motion import check as CK, show as SH
    size = tuple(int(x) for x in a.size.split('x')); size = (size * 2)[:2]; names = a.names.split(','); views = a.view.split(','); bad = [v for v in views if v not in CK.VIEWS]
    if bad: sys.exit(f'no view {bad}; there are {" ".join(CK.VIEWS)}')
    P, C = extract.load(), cast.load(); CK.stage(size[0], a.samples); S = SH.Show(P, C, names, a.mannequins, cache=not a.nocache); coarse(S, names) if not a.fine else None; keep = turn(); out = Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True); t = time.time(); movie = out.suffix != '.png'
    if movie and a.every > 1: sys.exit('--every is for sheets only')
    with tempfile.TemporaryDirectory(prefix='clip') as tmp:
        files, T = render(S, names, a.t0, a.t1, views, size, a.fps, a.every, a.follow, tmp); print(f'{len(files)} frames in {time.time() - t:.0f} s, film time {T[0]:.4f} s, {a.fps} fps', flush=True)
        if movie: encode(tmp, out, T[0], len(T) / a.fps, a.fps, SH.HERE.parents[2] / P['audio'] if not os.path.isabs(P['audio']) else P['audio'])
        if a.sheet or not movie: sheet(files, T, out.with_suffix('.png'), a.cols)
    del keep
if __name__ == '__main__': main()
