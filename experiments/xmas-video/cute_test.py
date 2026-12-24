"""Pictures of the cute characters.   cute_test.py bare | look NAMES | face NAME | sheet   -> build/xmas-anim/people-test/"""
import os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, bpy
from mathutils import Vector
import base as B, base_test as T
OUT = os.path.join(B.OUT, 'people-test'); T.OUT = OUT


def scene(w, h, n):
    """T.scene with shadows of three rays a light: with one, soft shadows on skin, sleeves and beards are grainy and look like dirt"""
    s = T.scene(w, h, n); s.eevee.shadow_ray_count = 3; s.eevee.shadow_step_count = 8; return s


def mid(c): return np.array(c.meta['head_centre'])


def bare(face=None, prop=None, name='bare', **kw):
    t0 = time.time(); scene(440, 560, 12); c = B.make_body(name, {}, prop or {}, face=face, **kw); print('built', round(time.time() - t0, 1), 's', len(c.body.data.vertices)); h = c.height; H = c.meta['head_height']; e = mid(c)
    f = [T.shot(f'_b{a}', (0, 0, h * .5), h * 2.0, a, 4, 50) for a in (0, 40, 90)] + [T.shot(f'_f{a}', e, 2.5 * H, a, 0, 60) for a in (0, 38, 90)]
    T.sheet('_' + name, f, 6); return c


def hands(c, name):
    from mathutils import Matrix
    f = []; pb = c.arm.pose.bones; bpy.context.view_layer.update()
    for a, e in ((0, 15), (90, 10), (180, 30)): f.append(T.shot(f'_h{a}', (pb['wrist.L'].matrix @ c.hand_frame('L')).translation, .75 * c.height, a, e, 70))
    T.sheet(name, f, 3)


def expr(c, name, az=12):
    H = c.meta['head_height']; e = mid(c); bpy.context.scene.render.resolution_x = bpy.context.scene.render.resolution_y = 440; f = []
    for i, (k, fn) in enumerate(EXPR):
        c.rest(); fn(c); f.append(T.shot(f'_e{i}', e, 2.35 * H, az, 0, 60))
    c.rest(); T.sheet(name, f, 4)


EXPR = [('rest', lambda c: None), ('smile', lambda c: (c.set_mouth(0, 0, 0, 1), c.brow(.4))), ('ah', lambda c: (c.set_mouth(1), c.brow(.5))), ('oo', lambda c: (c.set_mouth(.25, 0, 1), c.brow(.3, 0, .3))),
        ('closed', lambda c: (c.set_lids(1, 1), c.set_mouth(0, 0, 0, .6))), ('surprised', lambda c: (c.set_mouth(.5, 0, .75), c.set_lids(-.15, -.15), c.brow(1.))), ('laugh', lambda c: (c.set_mouth(.8, .35, 0, .8), c.brow(.6), c.set_lids(.2, .2))), ('ee', lambda c: (c.set_mouth(.25, 1), c.brow(.2)))]


def look(*names):
    """quick pictures while designing; look NAME expr also makes the expressions"""
    import people as P
    ex = 'expr' in names
    for n in [q for q in names if q != 'expr']:
        t0 = time.time(); scene(440, 560, 10); c = P.make(n); print(n, 'built', round(time.time() - t0, 1), 's', sum(len(o.data.vertices) for o in c.objects[1:]), 'vertices'); h = c.height; H = c.meta['head_height']; e = mid(c)
        f = [T.shot(f'_{n}{a}', (0, 0, h * .56), h * 2.15, a, 4, 50) for a in (0, 40, 180)] + [T.shot(f'_{n}f{a}', e, 2.9 * H, a, 0, 60) for a in (0, 38, 90)]; T.sheet('_look_' + n, f, 6)
        if ex: expr(c, '_expr_' + n)
        else: c.set_lids(1, 1); c.set_mouth(0, 0, 0, 1); bpy.context.scene.render.resolution_y = 440; T.shot(f'_shut_{n}', e, 2.0 * H, 12, 0, 60)


def save(*names):
    import people as P
    for n in names: scene(64, 64, 1); c = P.make(n); p = c.save(); print(p, round(os.path.getsize(p) / 1e6, 1), 'MB', sum(len(o.data.vertices) for o in c.objects if o.type == 'MESH'), 'vertices')


def play(name, t, views='full,side,left,left2,right,right2', tag=None, size=480):
    """the saved character playing, posed by motion/ (with a cache of our own, so that nobody else's is touched)"""
    import extract, cast, pathlib; from motion import show as SH, check as CH, tests
    SH.CACHE = pathlib.Path(os.environ.get('TMPDIR', '/tmp')) / 'cute-motion'; CH.OUT = pathlib.Path(OUT); scene(int(size), int(size), 12); S = SH.Show(extract.load(), cast.load(), [name]); tests.run(S, [name]); print(CH.pictures(S, name, [float(x) for x in t.split(',')], views.split(','), tag or f'_play_{name}'))


def final(*names):
    """the pictures for the redesign, of the SAVED asset (first: save NAME): front, three-quarter, side, back, face, expressions, hands, and the smile from far away"""
    for n in names:
        scene(620, 800, 16); c = B.load(n); h = c.height; H = c.meta['head_height']; e = mid(c)
        for v, a in (('front', 0), ('threequarter', 38), ('side', 90), ('back', 180)): T.shot(f'cute_{n}_{v}', (0, 0, h * .57), h * 1.95, a, 4, 50)
        bpy.context.scene.render.resolution_y = 620; T.shot(f'cute_{n}_face', e, 2.6 * H, 14, 0, 60); expr(c, f'cute_{n}_expressions'); hands(c, f'cute_{n}_hands'); far(c, n)


def far(c, n):
    """the character 250 and 150 pixels tall, at rest (mouth_line 1 and 2) and smiling, in true pixels"""
    s = bpy.context.scene; f = []; h = c.height; w0, h0 = s.render.resolution_x, s.render.resolution_y; top = max((o.matrix_world @ Vector(v)).z for o in c.objects if o.type == 'MESH' for v in o.bound_box); s.render.resolution_x, s.render.resolution_y = 300, 300; s.render.filter_size = 1.2
    for px in (250, 150):
        for smile, k in ((0, 1.), (0, 2.), (1, 1.), (1, 2.)): c.rest(); c.set_mouth(0, 0, 0, smile); c.mouth_line(k); d = 50 / 36 * top * 300 / px; f.append(T.shot(f'_far{n}{px}{smile}{int(k)}', (0, 0, top / 2), d, 0, 3, 50))
    c.rest(); T.sheet(f'cute_far_{n}', f, 4); s.render.resolution_x, s.render.resolution_y = w0, h0


def heads():
    """the head shapes of cute.HEADS, bald"""
    import cute as K, people as P
    f = []
    for (k, v), t in zip(K.HEADS.items(), ('rosy', 'honey', 'caramel', 'milk', 'espresso')): scene(360, 400, 10); c = P.kid('h', {}, v, t, 'hazel'); K.brows(c, B.simple('b', (.05, .02, .01))); K.lash_line(c, P.CLASH()); f += [T.shot(f'_h{k}{a}', mid(c), 2.3 * c.meta['head_height'], a, 0, 60) for a in (0, 90)]
    T.sheet('_heads', f[::2] + f[1::2], 5)


def pose(name, t, views='full,whole,hands,face'):
    """one large picture and details of a character at work"""
    play(name, t, views, f'cute_{name}_pose', 620)


def lineup(*names):
    """side by side at their true sizes"""
    scene(1500, 900, 24); names = names or ('juniper', 'santa', 'pip'); w = 0; C = []
    for n in names: c = B.load(n); r = max(.42, c.meta['head_width'] * 1.25); w += r / 2; C.append((c, w)); w += r / 2 + .20
    for (c, x), yaw in zip(C, np.linspace(9, -9, len(C))): c.arm.location.x = x - w / 2 + .05; c.arm.rotation_euler.z = math.radians(yaw); c.set_mouth(0, 0, 0, .75); c.mouth_line(1.4); c.brow(.2); [c.rot('upperarm01.' + s, 0) for s in 'LR']
    T.shot('cute_people_sheet', (0, 0, .93), 4.9, 0, 3, 50)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); w = sys.argv[1]
    if w == 'bare': c = bare(); expr(c, '_bare_expr'); hands(c, '_bare_hands')
    else: globals()[w](*sys.argv[2:])
