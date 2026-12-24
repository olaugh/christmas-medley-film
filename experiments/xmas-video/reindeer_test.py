"""Checks of reindeer.py.   reindeer_test.py <what> [names...]"""
import os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, bpy
from mathutils import Vector, Matrix
import base as B, base_test as T, reindeer as R
T.OUT = OUT = os.path.join(B.OUT, 'reindeer-test'); os.makedirs(OUT, exist_ok=True)


def bald(n='rudolph', az='0,35,90'):
    """the bare sculpture without fur and clothes, quick"""
    T.scene(420, 420, 8); t0 = time.time(); s = R.Deer('bald', dict(height=1.46), glow=True, nose=dict(color=(.55, .012, .012))) if n == 'plain' else R.CAST[n](n); c = s.c; print('built', round(time.time() - t0, 1), len(s.h.P), 'crown', round(c.meta['height'], 3), 'arm', c.meta['arm'], 'leg', c.meta['leg'], 'seat', c.meta['seat'], 'sh', c.meta['shoulder_z']); hs = .25 * s.S; t = s.wld([[0, -.02, .015]])[0]; f = []
    for a in map(int, az.split(',')): f.append(T.shot(f'_b{a}', (0, 0, .82), 2.9, a, 3, 55))
    for a in map(int, az.split(',')): f.append(T.shot(f'_c{a}', t, 3.0 * hs, a, 0, 75))
    T.sheet('cute_bald', f, 3)


def look(*names, tag='cute_look_'):
    """full figure and head, at rest"""
    for n in names:
        T.scene(560, 600, 16); t0 = time.time(); c = R.build(n); print(n, 'built', round(time.time() - t0, 1), 's', {o.name.split('_', 1)[1]: len(o.data.polygons) for o in c.extras if o.type == 'MESH' and len(o.data.polygons) > 20000}, 'crown', round(c.meta['height'], 3), 'top', round(c.meta.get('top', 0), 3), 'arm', np.round(c.meta['arm'], 3), 'leg', np.round(c.meta['leg'], 3), 'seat', round(c.meta['seat'], 3)); R.set_glow(c, .45); hh = c.meta.get('top', c.meta['height']); fc = np.array(c.meta['face']); f = []
        for a in (0, 35, 90): f.append(T.shot(f'_l{a}', (0, 0, hh * .5), hh * 1.62, a, 4, 50))
        for a in (0, 35, 90): f.append(T.shot(f'_m{a}', fc + [0, .06, .05], 1.15, a, 0, 50))
        T.sheet(tag + n, f, 3)


def night():
    """dark blue surroundings with a warm key, nearer to the film's light"""
    s = bpy.context.scene; bg = next(n for n in s.world.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (.03, .055, .14, 1); bg.inputs[1].default_value = .5
    for o in s.objects:
        if o.type == 'LIGHT' and o.data.type == 'AREA': o.data.energy *= .55


def glow(n='rudolph'):
    T.scene(420, 420, 16); night(); c = R.build(n); fc = np.array(c.meta['face']); f = []
    for v in (0, .15, .4, .7, 1., 1.3): R.set_glow(c, v); f.append(T.shot(f'_g{v}', fc + [0, 0, .02], .62, 25, 0, 45))
    T.sheet('glow', f, 6)


def faces(*names):
    """expressions: rest, smile, sung vowels, closed eyes, wink, looks"""
    E = [('rest', 0, lambda c: None), ('smile', 25, lambda c: (c.set_mouth(0, 0, 0, 1), c.brow(.4))), ('ah', 25, lambda c: (c.set_mouth(1), c.brow(.6))), ('ah0', 0, lambda c: (c.set_mouth(.8, .2, 0, .4), c.brow(.5))), ('ee', 25, lambda c: c.set_mouth(.35, 1)), ('oh', 25, lambda c: (c.set_mouth(.6, 0, 1), c.brow(.3, 0, .8))),
         ('blink', 25, lambda c: c.set_lids(1, 1)), ('blink0', 0, lambda c: (c.set_lids(1, 1), c.set_mouth(0, 0, 0, 1))), ('wink', 20, lambda c: (c.set_lids(1, .25), c.set_mouth(0, 0, 0, 1), c.brow(0, .8))), ('look', 0, lambda c: (c.look((1.2, -1.2, 1.6)), c.brow(1.))), ('wide', -30, lambda c: (c.set_lids(-.3, -.3), c.brow(1.2), c.set_mouth(.3, 0, .6))), ('side', 90, lambda c: c.set_mouth(.7))]
    for n in names:
        T.scene(400, 400, 12); c = R.build(n); fc = np.array(c.meta['face']); hw = c.meta['head_width']; f = []; R.set_glow(c, .3)
        for k, a, fn in E: c.rest(); c.set_lids(); c.brow(); c.look(fc + [0, -9, 0]); fn(c); f.append(T.shot(f'_{k}', fc + [0, .06, .03], 1.95 * hw, a, 0, 55))
        T.sheet('cute_faces_' + n, f, 6)


def close(*names):
    """mouth shapes and the hands, larger"""
    for n in names:
        T.scene(480, 480, 16); c = R.build(n); R.set_glow(c, .3); fc = np.array(c.meta['face']); hw = c.meta['head_width']; f = []; pb = c.arm.pose.bones
        for k, a, fn in (('ah', 0, lambda: c.set_mouth(1.)), ('ah2', 60, lambda: c.set_mouth(1., 0, 0, .5)), ('oh', 0, lambda: c.set_mouth(.6, 0, 1.)), ('oh2', 50, lambda: c.set_mouth(.6, 0, 1.)), ('blink', 15, lambda: (c.set_lids(1, 1), c.set_mouth(0, 0, 0, 1)))): c.rest(); c.set_lids(); fn(); f.append(T.shot('_c' + k, fc + [0, 0, -.01], 1.35 * hw, a, 0, 60))
        c.rest(); c.set_lids(); bpy.context.view_layer.update()
        for g in range(2, 6): c.curl('R', g, 60, 80, 45)
        c.curl('R', 1, 15, 30, 35); bpy.context.view_layer.update()
        for x, w in (('L', 0), ('L', 90), ('L', -60), ('R', 0), ('R', -90)): M = pb['wrist.' + x].matrix @ c.hand_frame(x); q = np.array(M.translation) + np.array(M.col[1])[:3] * .04; f.append(T.shot(f'_c{x}{w}', q, .62, w, 15, 60))
        T.sheet('cute_close_' + n, f, 5)


def oh(*names):
    """round mouths only: small o, big o, and halfway"""
    for n in names:
        T.scene(420, 420, 12); c = R.build(n); fc = np.array(c.meta['face']); hw = c.meta['head_width']; f = []
        for o, r in ((.6, 1.), (.15, 1.), (.4, .5)):
            c.set_mouth(o, 0, r, .3); f += [T.shot(f'_o{o}{a}', fc + [0, 0, -.01], 1.25 * hw, a, 0, 60) for a in (0, 50)]
        T.sheet('_oh_' + n, f, 6)


def play(n='rudolph', times='62,72.5', views='full,side,face,left,right', tag=''):
    """the saved character playing, posed by motion/ (its caches go to the scratch folder, so that nobody else's are touched)"""
    import tempfile, extract, cast; from pathlib import Path; from motion import show as SH, check as CK
    SH.CACHE = Path(tempfile.gettempdir()) / 'reindeer-motion'; T.scene(480, 540, 12); CK.OUT = Path(OUT); CK.BT.OUT = OUT; t0 = time.time(); S = SH.Show(extract.load(), cast.load(), [n]); print('planned', round(time.time() - t0, 1)); R.set_glow(S.chars[n], .5)
    CK.VIEWS.update(full=(None, 1.95, 0, 6), side=(None, 1.95, 60, 8), side2=(None, 1.95, -55, 8), face=('head', .95, 20, 0)); CK.pictures(S, n, [float(x) for x in times.split(',')], views.split(','), 'cute_play_' + n + tag)


def drums(n='blitzen', times='65,87'):
    """at the real kit as motion/ sets it up for this body: stool, pedals, sticks"""
    play(n, times, 'full,side,side2,hands,feet', '_drums'); os.replace(os.path.join(OUT, 'cute_play_' + n + '_drums.png'), os.path.join(OUT, 'cute_pose_' + n + '_drums.png'))


def pair(*names, tag='cute_reindeer_sheet'):
    """everybody named side by side: front, three quarter, side, back; faces; and the head bent and turned"""
    names = names or ('rudolph', 'blitzen'); k = len(names); T.scene(300 * k + 120, 640, 16); cs = []; f = []
    for i, n in enumerate(names): c = R.build(n); c.arm.location = ((i - (k - 1) / 2) * 1.12, 0, 0); cs.append(c); R.set_glow(c, .45)
    def turn(a): [setattr(c.arm, 'rotation_euler', (0, 0, -math.radians(a))) for c in cs]
    for a in (0, 40, 90, 180): turn(a); bpy.context.view_layer.update(); f.append(T.shot(f'_p{a}', (0, 0, .86), 4.6 if k < 3 else 5.2, 0, 4, 60 if k < 3 else 40))
    turn(0); [(c.set_mouth(0, 0, 0, 1.), c.brow(.3)) for c in cs]; f.append(T.shot('_pf', (0, 0, 1.24), 3.3, 0, 0, 62)); turn(35); bpy.context.view_layer.update(); f.append(T.shot('_pg', (0, 0, 1.24), 3.3, 0, 0, 62)); turn(0)
    for c in cs: c.rot('head', 16, 0, 12); c.rot('neck02', 10); c.set_lids(1, 1)
    f.append(T.shot('_ph', (0, 0, 1.24), 3.3, 0, 0, 62))
    for c in cs: c.rot('head', -12, 40, 0); c.set_lids(); c.set_mouth(.9, 0, 0, .3)
    f.append(T.shot('_pi', (0, 0, 1.24), 3.3, 0, 0, 62)); T.sheet(tag, f, 4)


def family(*names):
    """all (or the seven that aren't in the main sheet) at true scale in a row, then everybody's face: at rest, and laughing with closed eyes"""
    from PIL import Image
    names = names or tuple(R.FAMILY); k = len(names); T.scene(330 * k, 640, 16); cs = [R.build(n) for n in names]; rows = []
    for i, c in enumerate(cs): c.arm.location = ((i - (k - 1) / 2) * 1.16, 0, 0); R.detail(c, 1); c.mouth_line(1.4); R.set_glow(c, .4)
    sc = bpy.context.scene; T.shot('_w', (0, 0, .93), 1.16 * k * 1.02 * 85 / 36, 0, 3, 85); rows.append([Image.open(os.path.join(OUT, '_w.png')).convert('RGB').copy()]); sc.render.resolution_x, sc.render.resolution_y = 330, 330; rest, laugh = [], []
    for c in cs: c.arm.location = (0, 0, 0); c.hide(True)
    for c in cs:
        c.hide(False); R.detail(c, 0); c.mouth_line(1.); fc, hw = np.array(c.meta['face']), c.meta['head_width']; rest.append(Image.open(T.shot('_r', fc + [0, .05, .05], 1.9 * hw, 28, 2, 50)).convert('RGB').copy()); c.set_lids(1, 1); c.set_mouth(.6, 0, 0, 1); c.brow(.5); laugh.append(Image.open(T.shot('_r', fc + [0, .05, .05], 1.9 * hw, -12, 0, 50)).convert('RGB').copy()); c.hide(True)
    S = Image.new('RGB', (330 * k, 640 + 660)); S.paste(rows[0][0], (0, 0)); [S.paste(q, (330 * i, 640)) for i, q in enumerate(rest)]; [S.paste(q, (330 * i, 970)) for i, q in enumerate(laugh)]; S.save(os.path.join(OUT, 'cute_family_first.png')); [os.remove(os.path.join(OUT, f)) for f in ('_w.png', '_r.png')]; print(S.size)


def together(*names):
    """people and reindeer from the saved assets, at true scale under the same light: cute_one_family.png; everybody shuts the eyes in the second picture"""
    names = names or ('juniper', 'rudolph', 'santa', 'blitzen', 'pip'); k = len(names); T.scene(1500, 700, 16); cs = [B.load(n) for n in names]; x = 0; xs = []
    for i, c in enumerate(cs): w = .56 if c.height > 1.3 else .44; x += w; xs.append(x); x += w
    for c, q in zip(cs, xs): c.arm.location = (q - x / 2, 0, 0); R.set_glow(c, .4); c.mouth_line(1.3); [setattr(c.arm, 'rotation_euler', (0, 0, -.16 * (q - x / 2)))]
    f = [T.shot('_t0', (0, 0, .84), x * 1.10 * 60 / 36, 0, 3, 60)]
    for c in cs: c.set_lids(1, 1); c.set_mouth(0, 0, 0, 1)
    f.append(T.shot('_t1', (0, 0, 1.02), x * .74 * 60 / 36, 0, 1, 60)); T.sheet('cute_one_family', f, 1)


def loaded(*names):
    """every saved asset: does it load, close its eyes by itself, change its coat, and how heavy is it at each level?"""
    for n in names or R.CAST:
        T.scene(64, 64, 1); c = B.load(n); R.set_glow(c, .4); up = lambda: bpy.context.evaluated_depsgraph_get(); ld = next(o for o in c.extras if o.name.split('.')[0].endswith('_lids')); v = lambda k: round(ld.evaluated_get(up()).data.shape_keys.key_blocks[k].value if False else ld.data.shape_keys.evaluated_get(up()).key_blocks[k].value, 2); r = []
        for l, sm in ((0, 0), (.5, 0), (1, 0), (1, 1)): c.set_lids(l, l); c.set_mouth(0, 0, 0, sm); bpy.context.view_layer.update(); r.append((v('shutL'), v('happyR')))
        c.set_lids(); c.set_mouth(); q = []
        for lv in (0, 1, 2): R.detail(c, lv); g = up(); q.append(sum(len(o.evaluated_get(g).data.vertices) for o in c.objects if o.type == 'MESH'))
        m = c.meta; print(n, 'eyes (shut, happy)', r, 'vertices', q, 'crown', round(m['height'], 2), 'top', round(m['top'], 2), 'arm', np.round(m['arm'], 3).tolist(), 'leg', np.round(m['leg'], 3).tolist(), 'seat', round(m['seat'], 3))


def far(*names):
    """can the smile be read from far away? each character 250 and 150 pixels tall, at rest and smiling, with the coats meant for that distance"""
    from PIL import Image
    for n in names or ('rudolph', 'blitzen'):
        c = None; im = []
        for px, lv, k in ((250, 1, 1.5), (150, 2, 2.)):
            T.scene(int(px * .95), int(px * 1.22), 16); c = R.build(n); R.detail(c, lv); c.mouth_line(k); R.set_glow(c, .3); H = c.meta['height']; d = H * 1.22 * 50 / 36 * (1.0)
            for sm in (0, 1): c.set_mouth(0, 0, 0, sm); im.append(Image.open(T.shot(f'_f{px}{sm}', (0, 0, H * .56), d, 0, 3, 50)).convert('RGB').copy())
        S = Image.new('RGB', (sum(q.width for q in im), im[0].height), (62, 84, 120)); x = 0
        for q in im: S.paste(q, (x, S.height - q.height)); x += q.width
        S.save(os.path.join(OUT, f'cute_far_{n}.png')); print(S.size)
    [os.remove(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.startswith('_f') and f.endswith('.png')]


def levels(n='rudolph'):
    """the three coats side by side at the same size"""
    T.scene(480, 560, 16); c = R.build(n); f = []; dg = lambda: bpy.context.evaluated_depsgraph_get()
    for lv in (0, 1, 2):
        R.detail(c, lv); c.mouth_line(1 + .5 * lv); g = dg(); print('level', lv, sum(len(o.evaluated_get(g).data.vertices) for o in c.objects if o.type == 'MESH'), 'vertices'); f.append(T.shot(f'_v{lv}', (0, 0, .84), 2.6, 25, 4, 50))
    T.sheet('cute_detail_' + n, f, 3)


if __name__ == '__main__': w = sys.argv[1]; globals()[w](*sys.argv[2:])
