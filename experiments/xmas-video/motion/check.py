"""Tests and pictures of the motion.
    check.py numbers [names..]                 every note: finger, pick, stick and bow errors, speeds, jumps, reach
    check.py shot NAME T [views] [--size 640]  stills: full, left, right, face, side, top   (T seconds, or note:K, or several with commas)"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]
import bpy
from mathutils import Matrix, Vector
import base_test as BT, extract, cast
from motion import show as SH, ik
OUT = SH.CACHE / 'checks'


def stage(size=640, samples=12):
    OUT.mkdir(parents=True, exist_ok=True); BT.OUT = str(OUT); return BT.scene(size, size, samples)
def look(name, target, frm, lens=50):
    s = bpy.context.scene; c = s.camera; t = Vector([float(v) for v in target]); c.data.lens = lens; c.data.clip_start = .01; c.location = Vector([float(v) for v in frm]); c.rotation_euler = (t - c.location).to_track_quat('-Z', 'Y').to_euler(); p = str(OUT / (name + '.png')); s.render.filepath = p; fd = os.dup(1); fe = os.dup(2); nul = os.open(os.devnull, os.O_WRONLY); os.dup2(nul, 1); os.dup2(nul, 2)
    try: bpy.ops.render.render(write_still=True)
    finally: os.dup2(fd, 1); os.dup2(fe, 2); [os.close(q) for q in (fd, fe, nul)]
    return p
VIEWS = dict(full=(None, 1.75, 0, 6), side=(None, 1.75, 60, 8), side2=(None, 1.75, -60, 8), back=(None, 1.75, 170, 12), left=('tip_l', .34, 5, 12), left2=('tip_l', .34, 65, 30), left3=('tip_l', .34, -50, 50), left4=('tip_l', .36, 165, 10), right=('tip_r', .36, -10, 12), right2=('tip_r', .36, -70, 25), right3=('tip_r', .36, 40, 35), right4=('tip_r', .36, 5, 75), face=('head', .55, 10, 0), top=(None, 1.5, -10, 65),
    seat=(None, 1.75, -98, 10), seat2=(None, 1.75, -132, 22), keys=('hand_l+hand_r', .62, -62, 40), keys2=('hand_l+hand_r', .75, -95, 20), keys3=('hand_l+hand_r', .80, 75, 50), pedals=('feet', .90, -70, 20), pedals2=('feet', .85, 128, 24), pedals3=('feet', .62, 100, 12), kick=('feet', .75, 122, 8), kick2=('feet', .80, -118, 7),                                                             # keyboards
    whole=(None, 1.7, 32, 8), whole2=(None, 1.7, -40, 8), hands=('hand_l+hand_r', .95, 10, 14), hands2=('hand_l+hand_r', .95, 70, 18), feet=('feet', .95, 35, 14), feet2=('feet', .95, -80, 10), contact=('contact', .55, 0, 14), contact2=('contact', .55, -60, 12), bow=('contact+hand_r', 1.05, -25, 14), bow2=('contact+hand_r', 1.05, -100, 14), upper=('chest', 1.05, 20, 5), upper2=('chest', 1.05, -45, 8), bust=('chest+head', 1.55, 20, 4), bust2=('chest+head', 1.55, -45, 6), mouth=('head', .42, 0, -3))         # points of Show.points, distance in H, degrees round the player from the front, degrees up
def lights(at, yaw, H):
    k = 0; M = Matrix.Translation(at) @ Matrix.Rotation(yaw, 4, 'Z')
    for o in bpy.data.objects:
        if o.type == 'LIGHT': loc = ((-2.2, -3., 3.2), (2.8, -1.8, 1.6), (1.5, 2.6, 3.))[k % 3]; o.location = M @ Vector(loc); o.rotation_euler = (Vector(at) + Vector((0, 0, 1)) - o.location).to_track_quat('-Z', 'Y').to_euler(); k += 1
        if o.name.startswith('floor'): o.location = (0, 0, at[2])
def pictures(S, name, times, views, tag=None):
    f = []; H = S.players[name].rig.H; S.visible([name])
    for t in times:
        S.apply(t, [name]); p = S.points(name); W = S.chars[name].arm.matrix_world; yaw = W.to_euler().z; lights(W.translation, yaw, H)
        for v in views:
            at, d, az, el = VIEWS[v]; tg = Vector(np.mean([p[k] or p['chest'] for k in at.split('+')], 0)) if at else W.translation + Vector((0, 0, H * .54)); d = d * H * (1 if at is None or at == 'head' else H ** -.35 * 1.0); a, e = np.radians(az) + yaw, np.radians(el); f.append(look(f'_{name}{len(f)}', tg, tg + d * Vector((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))), 50))
    BT.sheet(tag or f'{name}', f, len(views) if len(views) > 1 else min(6, len(times))); return OUT / f'{tag or name}.png'


def main():
    a = argparse.ArgumentParser(); a.add_argument('what'); a.add_argument('names', nargs='*'); a.add_argument('--size', type=int, default=480); a.add_argument('--samples', type=int, default=10); a.add_argument('--views', default='full,side,left,left2,right,right2'); a.add_argument('--t', default='60'); a.add_argument('--mannequins', action='store_true'); a.add_argument('--tag'); a.add_argument('--nocache', action='store_true'); a = a.parse_args(); P, C = extract.load(), cast.load(); stage(a.size, a.samples); S = SH.Show(P, C, a.names or None, a.mannequins, cache=not a.nocache)
    if a.what == 'shot':
        for n in a.names: pictures(S, n, [float(x) for x in a.t.split(',')], a.views.split(','), a.tag)
    elif a.what == 'numbers':
        from motion import tests; tests.run(S, a.names or S.names)
if __name__ == '__main__': main()
