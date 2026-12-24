"""Checks of base.py: mannequins at the main proportions, rendered small with EEVEE.   base_test.py <what> [views...]"""
import os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.spatial import cKDTree
import bpy
from mathutils import Vector, Matrix, Quaternion
import base as B
OUT = os.path.join(B.OUT, 'base-test')

SPEC = {
 'santa': (dict(gender=1, age=.8, weight=.4, cheeks=1., cheeks_up=.5, head_fat=.6, nose_width=1., nose_volume=1., nose_tip_width=1., nose_wings=.6, nose_length=-.2, eye_open=1.3, eye_bags=-1., mouth_smile=.6, brow_up=.4, smooth={'face': 3, 'torso': 10}),
           dict(height=1.75, head=1.5, head_w=1.1, head_h=.95, head_taper=-.12, hand=1.4, belly=1., torso_w=1.12, torso_d=1.1, arm_thick=1.25, leg_len=.8, leg_thick=1.15, neck_len=.7, neck_thick=1.3, eyes=1.5, foot=1.3)),
 'elf': (dict(gender=.5, age=.22, cheeks=.7, cheeks_up=.4, ear_pointed=1., ear_height=1., ear_size=1., ear_wing=.6, nose_tip_up=.6, nose_length=-.3, nose_volume=.5, nose_tip_width=.5, eye_open=.8, eye_bags=-1., mouth_width=.5, mouth_smile=.8, smooth={'face': 3}),
         dict(height=1.15, head=2.1, head_w=1.08, head_h=.95, head_taper=.18, hand=1.55, foot=1.5, leg_len=.85, arm_thick=1.1, neck_thick=.95, neck_len=.9, eyes=1.7, eye_space=.1, finger_thick=1.1, shoulder_w=.9)),
 'lady': (dict(gender=0, age=.75, weight=.35, cheeks=.8, cheeks_up=.5, head_fat=.4, nose_volume=.3, nose_length=-.4, nose_tip_up=.5, eye_open=1., eye_bags=-1., mouth_smile=.7, lip_lower=.3, smooth={'face': 3}),
          dict(height=1.6, head=1.5, head_w=1.06, head_h=.96, hand=1.25, belly=.45, belly_drop=.3, leg_len=.85, eyes=1.6, neck_thick=1.05, foot=1.15)),
 'reindeer': (dict(gender=1, age=.5, nose_volume=-.5, nose_depth=-1., nose_width=-.5, eye_open=.8, mouth_smile=.5, mouth_width=1., smooth={'face': 6, 'torso': 12, 'limbs': 6}),
         dict(height=1.65, head=1.6, head_h=1., neck_len=1.5, neck_thick=1.35, hand=1.45, finger_thick=1.25, belly=.4, torso_d=1.1, leg_len=.85, shin_thick=.85, eyes=1.6, eye_space=.6, muzzle=1., foot=1.2)),
}


def scene(w=640, h=640, samples=12):
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.resolution_x, s.render.resolution_y = w, h; s.render.engine = 'BLENDER_EEVEE'; s.eevee.taa_render_samples = samples
    s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'
    wd = bpy.data.worlds.new('w'); s.world = wd; wd.use_nodes = True; bg = next(n for n in wd.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (.10, .14, .26, 1); bg.inputs[1].default_value = .7
    for loc, e, size, col in (((-2.2, -3., 3.2), 130, 1.6, (1, .86, .70)), ((2.8, -1.8, 1.6), 35, 2., (.65, .78, 1)), ((1.5, 2.6, 3.), 160, 1., (.55, .75, 1))):
        l = bpy.data.lights.new('a', 'AREA'); l.energy = e; l.size = size; l.color = col; o = bpy.data.objects.new('l', l); s.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector((0, 0, 1.)) - o.location).to_track_quat('-Z', 'Y').to_euler()
    me = bpy.data.meshes.new('floor'); me.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [], [(0, 1, 2, 3)]); o = bpy.data.objects.new('floor', me); me.materials.append(B.simple('floor', (.25, .28, .34), .8)); s.collection.objects.link(o)
    c = bpy.data.cameras.new('c'); o = bpy.data.objects.new('c', c); s.collection.objects.link(o); s.camera = o; return s


def shot(name, target, dist, az=0., el=5., lens=50):
    """az: 0 in front of the character (at -Y), 90 = from the character's left"""
    dist = float(dist); target = [float(v) for v in target]; s = bpy.context.scene; c = s.camera; a, e = math.radians(az), math.radians(el); t = Vector(target); c.data.lens = lens; c.data.clip_start = .01
    c.location = t + dist * Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))); c.rotation_euler = (t - c.location).to_track_quat('-Z', 'Y').to_euler()
    p = os.path.join(OUT, name + '.png'); s.render.filepath = p; t0 = time.time(); dist = float(dist)
    fd = os.dup(1); nul = os.open(os.devnull, os.O_WRONLY); fe = os.dup(2); os.dup2(nul, 1); os.dup2(nul, 2)
    try: bpy.ops.render.render(write_still=True)
    finally: os.dup2(fd, 1); os.dup2(fe, 2); os.close(nul); os.close(fd); os.close(fe)
    print(f'{name}: {time.time() - t0:.1f} s'); return p


def sheet(name, files, cols):
    from PIL import Image
    im = [Image.open(f).convert('RGB') for f in files]; w, h = im[0].size; r = (len(im) + cols - 1) // cols; S = Image.new('RGB', (w * cols, h * r))
    for i, q in enumerate(im): S.paste(q, (w * (i % cols), h * (i // cols)))
    p = os.path.join(OUT, name + '.png'); S.save(p); [os.remove(f) for f in files]; print(p)


def variants(n='elf'):
    """one face while its settings are added one by one"""
    n = n[0] if isinstance(n, list) else n; sh, pr = SPEC[n]; macro = {k: v for k, v in sh.items() if k in ('gender', 'age', 'weight')}; flat = dict(macro, smooth=dict(torso=0, limbs=0, face=0, skull=0)); f = []
    V = [(flat, {k: v for k, v in pr.items() if k not in ('eyes', 'eye_space', 'head_taper', 'muzzle')} | dict(eyes=1.)), ({**sh, 'smooth': flat['smooth']}, dict(pr, eyes=1., eye_space=0, head_taper=0)), ({**sh, 'smooth': flat['smooth']}, dict(pr)),
         ({**sh, 'smooth': dict(skull=0)}, pr), ({**sh, 'smooth': dict(face=0)}, pr), (sh, pr)]
    for i, (q, r) in enumerate(V):
        scene(420, 420); c = B.make_body(n, q, r); e = (np.array(c.j('eye.L')) + c.j('eye.R')) / 2; hs = c.p['head'] * c.scale; t = e + [0, .03, -.03 * hs]
        f += [shot(f'_v{i}{a}', t, .62 * hs, a, 0, 70) for a in (0, 35)]
    sheet('variants', f, 4)


def bodies(which=('santa', 'elf', 'reindeer')):
    for n in which:
        scene(480, 640); t0 = time.time(); c = B.make_body(n, *SPEC[n]); print(n, 'built', round(time.time() - t0, 1)); h = c.height; e = (np.array(c.j('eye.L')) + c.j('eye.R')) / 2; hs = c.p['head'] * c.scale
        f = [shot(f'_{n}{a}', (0, 0, h * .5), h * 1.75, a, 5, 50) for a in (0, 40, 90)] if 1 else []; f += [shot(f'_{n}f{a}', e + [0, .03, -.02 * hs], .72 * hs, a, 0, 70) for a in (0, 35, 90)]
        sheet('body_' + n, f, 6); print({k: v for k, v in c.meta.items() if k not in ('palm', 'mouth_keys', 'fingers')})



def faces(which=('santa', 'elf', 'reindeer'), ex=None):
    """each face: front, three quarter, side at rest, then expressions"""
    E = [('smile', lambda c: (c.set_mouth(0, 0, 0, 1), c.brow(.4))), ('ah', lambda c: (c.set_mouth(1), c.brow(.6))), ('ee', lambda c: c.set_mouth(.35, 1)), ('oh', lambda c: (c.set_mouth(.6, 0, 1), c.brow(.3, 0, .6))),
         ('blink', lambda c: c.set_lids(1, 1)), ('wink', lambda c: (c.set_lids(1, .4), c.set_mouth(0, 0, 0, 1), c.brow(0, .8))), ('look', lambda c: (c.look((.6, -.8, c.height * 1.05)), c.brow(1.)))]
    for n in which:
        scene(420, 420); c = B.make_body(n, *SPEC[n]); e = (np.array(c.j('eye.L')) + c.j('eye.R')) / 2; hs = c.p['head'] * c.scale; t = e + [0, .03, -.03 * hs]
        f = [shot(f'_{n}f{a}', t, .62 * hs, a, 0, 70) for a in (0, 35, 90)]
        for k, fn in E: c.rest(); fn(c); f.append(shot(f'_{n}{k}', t, .62 * hs, 20 if k != 'look' else 0, 0, 70))
        sheet('face_' + n, f, 5)


def dressed(which=('elf',)):
    """a quick outfit per mannequin, to try every helper"""
    for n in which:
        scene(480, 640); t0 = time.time(); c = B.make_body(n, *SPEC[n], skin=B.skin(scalp=(.25, .09, .03)) if n == 'elf' else None); dress(c, n); print(n, 'dressed', round(time.time() - t0, 1), 's;', sum(len(o.data.polygons) for o in c.objects[1:]), 'faces'); print({o.name: len(o.data.polygons) for o in c.objects[1:]}); h = c.height; e = (np.array(c.j('eye.L')) + c.j('eye.R')) / 2; hs = c.p['head'] * c.scale
        f = [shot(f'_{n}{a}', (0, 0, h * .53), h * 1.8, a, 5, 50) for a in (0, 40, 180)]; f += [shot(f'_{n}f{a}', e + [0, .03, -.02 * hs], .8 * hs, a, 0, 60) for a in (0, 40)] + [shot(f'_{n}w', c.j('wrist.L'), .5, 30, 10, 60)]
        sheet('dressed_' + n, f, 6)


def dress(c, n):
    k = c.scale
    if n == 'elf':
        red, grn, crm = (.42, .02, .025), (.02, .16, .055), (.75, .66, .50)
        t = B.garment(c, 'sweater', [('wrist', -.01), ('hem', -.01), ('neck', .012)], .011, B.cloth('sweater', red, 'knit'), loosen=8, folds=.0025); tr = B.garment(c, 'trousers', [('waist', .06), ('ankle', -.02)], .007, B.cloth('trousers', grn, 'corduroy'), loosen=5, folds=.002)
        rib = B.cloth('rib', crm, 'rib')
        for l, w in (('wrist.L', .017), ('wrist.R', .017), ('hem', .02), ('neck', .016)): B.trim(c, 'cuff_' + l, t.loops[l], w, .006, rib, 'band', along=w * .6)
        bt = B.shoes(c, 'shoes', B.cloth('shoe', (.02, .13, .05), 'felt'), B.leather('sole', (.10, .05, .025)), toe=1.5, curl=1.); c.hide_covered(t, tr, bt)
        hc = B.hair_mat('hair', (.25, .09, .03)); hd = c.j('head'); e = c.j('eye.L'); sc = B.scalp(c, lambda P: np.minimum(P[:, 2] - e[2] - .045 * hsz(c) * np.clip(1 - (P[:, 1] - e[1]) / (.09 * hsz(c)), -1.5, 1), 1)); P, N, BB = B.sample(sc, 420); c.paint(lambda P: B.smoothstep(-.004, .006, P[:, 2] - e[2] - .045 * hsz(c) * np.clip(1 - (P[:, 1] - e[1]) / (.09 * hsz(c)), -1.5, 1)))
        B.groom(c, 'hair', P, N, lambda P: np.stack([P[:, 0] * 4, (P[:, 1] - hd[1]) * 5 + .15, 0 * P[:, 0] - .3], 1), .065 * hsz(c), radius=.0105 * hsz(c), flat=.35, lift=.25, mat=hc, B=BB, curl=.0015); B.eyebrows(c, hc, thick=.0035 * hsz(c), length=.013 * hsz(c)); B.eyelashes(c)
    if n == 'santa':
        red = B.cloth('velvet', (.45, .012, .018), 'velvet'); wf = B.fur_mat('white', (.80, .78, .76), (.93, .92, .90)); wh = B.simple('under', (.75, .73, .70), .9); hz = c.j('upperleg01.L')[2]
        t = B.garment(c, 'coat', [('wrist', -.02), ('hem', .02), ('neck', .02)], .016, red, loosen=10, folds=.004); tr = B.garment(c, 'trousers', [('waist', .10), ('ankle', -.12)], .012, red, loosen=6, folds=.004); sk = B.skirt(c, 'skirt', hz + .10, hz - .13, .35, .024, waves=.006, mat=red, over=t)
        for nm, l, w in (('cuffL', t.loops['wrist.L'], .03), ('cuffR', t.loops['wrist.R'], .03), ('collar', t.loops['neck'], .03), ('hem', sk.loops['hem'], .03)):
            q = B.trim(c, nm, l, w, .022, wh, 'tube'); 
            if nm == 'hem': pass
            B.fur(c, nm + '_fur', q, 160000, .015, .0014, lift=.75, mat=wf, curl=.6)
        B.trim(c, 'belt', B.ring(c, sk, z=hz + .075), .028, .008, B.leather('belt'), 'band', lift=.002); bt = B.shoes(c, 'boots', B.leather('boot'), offset=.012, toe=1.15, shaft=.17); c.hide_covered(t, tr, bt)
        H = hsz(c); m = c.j('oris05', True); e = c.j('eye.L'); hm = B.hair_mat('beard', (.80, .78, .75), rough=.55)
        s = B.scalp(c, lambda P: np.minimum(np.minimum(m[2] + .012 * H + np.maximum(0, np.abs(P[:, 0]) - .03 * H) * 1.6 - P[:, 2], c.j('head')[1] - P[:, 1] + .0 * H), np.hypot(P[:, 0] * .8, (P[:, 2] - m[2]) * 1.5) - .020 * H)); P, N, BB = B.sample(s, 520)
        B.groom(c, 'beard', P, N, lambda P: np.stack([P[:, 0] * 2, 0 * P[:, 0] - .35, 0 * P[:, 0] - 1.], 1), .11 * H, n=11, radius=.011 * H, flat=.45, mat=hm, B=BB, curl=.004, curl_turns=1.4); B.eyebrows(c, hm, thick=.006 * H, length=.022 * H)
    if n == 'lady':
        grn = B.cloth('dress', (.30, .015, .03), 'wool'); hz = c.j('upperleg01.L')[2]; t = B.garment(c, 'bodice', [('wrist', -.06), ('hem', .06), ('neck', .0)], .012, grn, loosen=10, folds=.002); sk = B.skirt(c, 'skirt', hz + .13, .20, .28, .018, waves=.014, mat=grn, over=t); wh = B.cloth('lace', (.8, .77, .7), 'cotton')
        B.trim(c, 'hemband', sk.loops['hem'], .02, .008, wh, 'band'); B.trim(c, 'sash', B.ring(c, sk, z=hz + .115), .03, .006, wh, 'band', lift=.001); bt = B.shoes(c, 'shoes', B.leather('shoe', (.12, .02, .02))); c.hide_covered(t); B.eyelashes(c)
        for x in 'LR': B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .018, .008, wh, 'band')
        B.trim(c, 'collar', t.loops['neck'], .018, .010, wh, 'band')
    if n == 'reindeer':
        f = B.fur_mat('coat', (.10, .045, .02), (.33, .17, .08)); s = B.base_shell(c, 'body'); hw = c.bone_w('wrist.L') + c.bone_w('wrist.R'); m = c.j('oris05', True); e = [c.j('eye.' + x) for x in 'LR']
        mk = lambda P: np.minimum(B.smoothstep(.0, .012, np.min([np.linalg.norm(P - q, axis=1) for q in e], 0) - 1.12 * c.eye_r), B.smoothstep(.012, .03, np.linalg.norm((P - m) * [.5, 1, 1.5], axis=1)))
        B.fur(c, 'fur', s, 100000, .014, .0019, lift=.22, mat=f, mask=mk, flow=B.limb_flow(c)); c.body.data.materials[0] = B.simple('hide', (.12, .055, .028), .8)


def hsz(c): return c.p['head'] * c.scale


def orient(c, bone, R):
    """turn a pose bone so that its armature-space axes are R (3x3, columns X Y Z)"""
    bpy.context.view_layer.update(); pb = c.arm.pose.bones[bone]; base_ = pb.parent.matrix @ pb.parent.bone.matrix_local.inverted() @ pb.bone.matrix_local; pb.rotation_quaternion = (base_.to_3x3().inverted() @ Matrix(R.tolist())).to_quaternion(); bpy.context.view_layer.update()


def nrm(v): return np.array(v, float) / np.linalg.norm(v)


def hand_to(c, side, pos, Y, Z, pole, twist=.6):
    """palm origin to pos with fingers along Y and palm normal Z; elbow towards pole. Only for the checks: motion/ik.py is the real one"""
    F = np.array(c.hand_frame(side)); Z = nrm(np.array(Z, float) - np.dot(Z, nrm(Y)) * nrm(Y)); Y = nrm(Y); T = np.eye(4); T[:3, :3] = np.stack([np.cross(Y, Z), Y, Z], 1); T[:3, 3] = pos; Wm = T @ np.linalg.inv(F); w = Wm[:3, 3]
    pb = c.arm.pose.bones; bpy.context.view_layer.update(); S = np.array(pb['upperarm01.' + side].head); L1, L2 = c.meta['arm']; d = w - S; D = np.linalg.norm(d); u = d / D; reach = (L1 + L2) * .995
    if D > reach: print('  out of reach by', round((D - reach) * 100, 1), 'cm'); D = reach
    a = (L1 * L1 - L2 * L2 + D * D) / (2 * D); h = math.sqrt(max(0, L1 * L1 - a * a)); q = np.array(pole, float) - S; q = nrm(q - u * (q @ u)); E = S + u * a + q * h; Wp = S + u * D
    y1, y2 = nrm(E - S), nrm(Wp - E); f = y2 - y1 * (y1 @ y2); z = nrm(f); R1 = np.stack([np.cross(y1, z), y1, z], 1); orient(c, 'upperarm01.' + side, R1); z2 = nrm(y2 * (y1 @ y2) - y1); R2 = np.stack([np.cross(y2, z2), y2, z2], 1); orient(c, 'lowerarm01.' + side, R2)
    want = Matrix(Wm[:3, :3].tolist()).to_quaternion(); b = pb['lowerarm02.' + side]; wr = pb['wrist.' + side]; base_ = b.matrix @ b.bone.matrix_local.inverted() @ wr.bone.matrix_local; rel = base_.to_quaternion().inverted() @ want       # wrist rotation still missing: give part of its twist to the forearm
    ax = (base_.to_3x3().inverted() @ b.matrix.to_3x3()) @ Vector((0, 1, 0)); t = 2 * math.atan2(Vector((rel.x, rel.y, rel.z)).dot(ax), rel.w); t = (t + math.pi) % (2 * math.pi) - math.pi; print(f'  {side} forearm twist {math.degrees(t):.0f}'); b.rotation_quaternion = Quaternion((0, 1, 0), t * twist); orient(c, 'wrist.' + side, Wm[:3, :3])


def cyl(name, a, b, r, mat, r2=None):
    a, b = np.array(a, float), np.array(b, float); t = nrm(b - a); e = nrm(np.cross(t, [.3, .2, .9])); f = np.cross(t, e); n = 20; q = np.linspace(0, 2 * math.pi, n, endpoint=False); P = np.concatenate([a + (np.cos(q)[:, None] * e + np.sin(q)[:, None] * f) * r, b + (np.cos(q)[:, None] * e + np.sin(q)[:, None] * f) * (r2 or r)]); me = bpy.data.meshes.new(name); me.from_pydata(P.tolist(), [], [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]); me.materials.append(mat); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def box(name, ctr, X, Y, Z, size, mat):
    P = [np.array(ctr) + x * size[0] / 2 * np.array(X) + y * size[1] / 2 * np.array(Y) + z * size[2] / 2 * np.array(Z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]; me = bpy.data.meshes.new(name); me.from_pydata([list(p) for p in P], [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]); me.materials.append(mat); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); m = o.modifiers.new('b', 'BEVEL'); m.width = .012; m.segments = 3; return o


def guitar(c):
    k = c.height / 1.75 if c.height > 1.4 else c.height / 1.45; m = c.meta; D = nrm([1, -.22, .50]); front = min(m['belly_front'], c.P[:13380][np.abs(c.P[:13380, 2] - m['hip_z'] - .12 * k) < .05 * k, 1].min()) if False else m['belly_front']; N = nrm(np.array([0, -1, .10]) - D * (np.array([0, -1, .10]) @ D)); U = np.cross(N, D) * -1; U = U if U[2] > 0 else -U
    B0 = np.array([-.10 * k, front - .035 * k, m['hip_z'] + .13 * k]); wood, dark = B.simple('wood', (.35, .06, .02), .25, coat=1), B.simple('dark', (.03, .02, .015), .4)
    box('gbody', B0, D, U, N, (.42 * k, .30 * k, .045 * k), wood); nut = B0 + D * .62 * k + N * .012 * k; cyl('neck', B0 + D * .12 * k + N * .012 * k, nut, .024 * k, dark, .020 * k); neck = B0 + D * .45 * k + N * .012 * k
    c.rot('spine03', 4); c.rot('head', 12, 0, 0); c.rot('neck02', 5)
    hand_to(c, 'L', neck + np.array([.0, -.030 * k, -.045 * k]) - D * .0, [-.12, -.18, 1], [.05, 1, .30], [.45, -.1, m['hip_z'] - .2]); hand_to(c, 'R', B0 + N * .075 * k + D * .03 * k + U * .02 * k, nrm(D * .8 - U * .7 + N * .02), -N + .05 * U, [-.6, .25, m['hip_z'] + .15])
    for f, a in ((2, (48, 62, 38)), (3, (55, 66, 40)), (4, (40, 78, 42)), (5, (42, 70, 40))): c.curl('L', f, *a, spread=4 if f in (2, 5) else 1)
    c.curl('L', 1, 6, 22, 24)
    for f, a in ((2, (42, 58, 34)), (3, (50, 62, 38)), (4, (56, 66, 40)), (5, (60, 66, 42))): c.curl('R', f, *a)
    c.curl('R', 1, 8, 18, 30); c.set_mouth(0, 0, 0, .7); c.brow(.3); bpy.context.view_layer.update(); c.look(neck)


def violin(c):
    k = min(1., sum(c.meta['arm']) / .52); pb = c.arm.pose.bones; bpy.context.view_layer.update(); col = c.j('clavicle.L', True) * .55 + c.j('neck01') * .45; D = nrm([.66, -.75, -.06]); N = nrm([-.28, -.05, 1.]); N = nrm(N - D * (N @ D)); S = np.cross(D, N); r = c.meta['chin']
    B0 = np.array([.075 * k, r[1] * .6 - .02 * k, c.j('neck01')[2] + .005 * k]); wood, dark = B.simple('wood', (.35, .10, .02), .25, coat=1), B.simple('dark', (.02, .015, .012), .4)
    box('vbody', B0 + D * .15 * k, D, S, N, (.34 * k, .19 * k, .04 * k), wood); cyl('vneck', B0 + D * .28 * k + N * .018 * k, B0 + D * .56 * k + N * .018 * k, .014 * k, dark); neck = B0 + D * .44 * k + N * .018 * k; con = B0 + D * .20 * k + N * .045 * k; bow = nrm(S * .96 + N * .25); frog = con + bow * .10 * k * (1 if bow[0] < 0 else -1); bow = bow if bow[0] < 0 else -bow; frog = con + bow * .27 * k
    cyl('bow', frog + bow * .03 * k, con - bow * .36 * k, .004 * k, dark); c.rot('head', 10, 14, -10); c.rot('neck02', 4, 6)
    hand_to(c, 'L', neck + S * (-.030 if S[0] > 0 else .030) * k * 0 + np.array([.012, .0, -.050]) * k, nrm(N * 1. + D * .15), nrm(-S * (1 if S[0] > 0 else -1) + .0 * N), [.35, -.25, c.meta['hip_z']]); hs = c.p['hand'] * c.scale; hand_to(c, 'R', frog + N * .040 * hs - D * .035 * hs, nrm(D * .75 - N * .60 - bow * .25), nrm(-N * .75 - D * .6), [-.7, -.1, c.meta['shoulder_z'] - .25])
    for f, a in ((2, (38, 70, 40)), (3, (46, 72, 42)), (4, (46, 74, 44)), (5, (40, 66, 40))): c.curl('L', f, *a)
    c.curl('L', 1, -4, 6, 10)
    for f, a in ((2, (22, 40, 22)), (3, (32, 44, 24)), (4, (30, 42, 24)), (5, (20, 46, 30))): c.curl('R', f, *a)
    c.curl('R', 1, 18, 30, 30); c.set_lids(.35, .35); bpy.context.view_layer.update(); c.look(neck)


def poses(which=('santa', 'elf', 'reindeer')):
    for n in which:
        for kind, fn in (('guitar', guitar), ('violin', violin)):
            scene(480, 600, 12); c = B.make_body(n, *SPEC[n]); (dress(c, n) if n != 'reindeer' else None); fn(c); h = c.height; pb = c.arm.pose.bones; pal = {x: np.array((pb['wrist.' + x].matrix @ c.hand_frame(x)).translation) for x in 'LR'}; hs = c.p['hand'] * c.scale
            f = [shot(f'_{n}{a}', (0, -.05, h * .56), h * 1.6, a, 8, 50) for a in (-10, 45)] + [shot(f'_{n}{x}{a}', pal[x], .52 * hs, a, e, 60) for x, a, e in (('L', 0, 15), ('L', 100, 10), ('R', -25, 15), ('R', -100, 20))]
            sheet(f'pose_{n}_{kind}', f, 6)


def close(which=('santa', 'elf')):
    """larger close-ups: faces with expressions, hands open and closed"""
    for n in which:
        scene(720, 720, 24); c = B.make_body(n, *SPEC[n], skin=B.skin(scalp=(.25, .09, .03)) if n == 'elf' else None); dress(c, n) if n != 'reindeer' else None; e = (np.array(c.j('eye.L')) + c.j('eye.R')) / 2; hs = c.p['head'] * c.scale; t = e + [0, .03, -.03 * hs]; f = []
        c.rest(); c.set_mouth(0, 0, 0, .8); c.brow(.3); f.append(shot(f'_{n}c1', t, .5 * hs, 15, 0, 70)); c.rest(); c.set_mouth(.9, .2, 0); c.brow(.6); f.append(shot(f'_{n}c2', t, .5 * hs, -8, -5, 70)); c.rest(); c.set_lids(1, 1); f.append(shot(f'_{n}c3', t, .5 * hs, 25, 8, 70)); c.rest()
        for g in range(1, 6): c.curl('L', g, *((0, 0, 0) if g == 1 else (5, 8, 5)), spread=6)
        for g in range(1, 6): c.curl('R', g, *((20, 35, 40) if g == 1 else (62, 85, 50)))
        ha = c.p['hand'] * c.scale; pb = c.arm.pose.bones; sz = c.meta['shoulder_z']; R = sum(c.meta['arm']) * .8; hand_to(c, 'L', [.28 * R + .12, -.95 * R, sz], [0, -.2, 1], [0, 1, .2], [.6, 0, .3]); hand_to(c, 'R', [-.28 * R - .12, -.95 * R, sz], [0, -.2, 1], [0, 1, .2], [-.6, 0, .3]); bpy.context.view_layer.update()
        for x, sg in (('L', 1), ('R', -1)):
            M = pb['wrist.' + x].matrix @ c.hand_frame(x); q = np.array(M.translation) + np.array(M.col[1])[:3] * .03 * ha; z = np.array(M.col[2])[:3]
            f += [shot(f'_{n}h{x}{w}', q, .42 * ha, w, 10, 60) for w in (-20, 60 * sg, 160)]
        sheet('close_' + n, f, 5)


def saved(which=('elf', 'santa', 'lady')):
    """save, load into an empty scene, sit down, sing, and time a frame's evaluation"""
    for n in which:
        scene(480, 640); c = B.make_body(n, *SPEC[n]); dress(c, n); t0 = time.time(); p = c.save(os.path.join(OUT, f'mannequin_{n}.blend')); print('save', round(time.time() - t0, 2), 's', round(os.path.getsize(p) / 1e6, 1), 'MB')
        scene(480, 640); t0 = time.time(); c = B.load(n, p); print('load', round(time.time() - t0, 2), 's', len(c.extras), 'extras')
        for x in 'LR': c.rot('upperleg01.' + x, 88, 0, 4 if x == 'L' else -4); c.rot('lowerleg01.' + x, 84); c.rot('upperarm01.' + x, 10); c.rot('lowerarm01.' + x, 30)
        c.sit(1); c.set_mouth(.7, .3, 0); c.look((0, -3, 1.4)); c.arm.location.z = c.meta['seat'] - (c.meta['hip_z'] - (c.meta['leg'][1] + c.meta['ankle_z'] - c.meta['seat'])); h = c.height
        t0 = time.time()
        dg = bpy.context.evaluated_depsgraph_get()
        for i in range(10): c.rot('spine03', i); bpy.context.view_layer.update(); dg.update(); nv = sum(len(o.evaluated_get(dg).data.vertices) for o in c.objects[1:])
        print('pose evaluation', round((time.time() - t0) * 100, 1), 'ms a frame', nv, 'points'); k = c.meta['seat']; box('stool', (0, .02, k / 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.34, .3, k), B.simple('w', (.3, .15, .07)))
        f = [shot(f'_s{a}', (0, -.1, h * .42), h * 1.6, a, 8, 50) for a in (0, 50, 100)]; sheet('saved_' + n, f, 3)


def helpers(which=('elf', 'reindeer')):
    """gloves, waistcoat with a V over a shirt, open coat, bound hat, shrinkwrapped badge row, wide eyes; hoof caps and a sweater over fur"""
    for n in which:
        scene(560, 640, 16); c = B.make_body(n, *SPEC[n], nails=False); k = c.scale; hd = c.j('head', True); H = hsz(c); hz = c.j('upperleg01.L')[2]; red = B.cloth('r', (.42, .02, .025), 'felt'); crm = B.cloth('c', (.75, .66, .50), 'cotton')
        t = B.garment(c, 'shirt', [('wrist', -.02), ('hem', -.02), ('neck', .012)], .009, crm, loosen=8, folds=.002)
        if n == 'elf':
            v = B.garment(c, 'waistcoat', [('shoulder', -.01), ('hem', -.02), ('vneck', (.13, .05))], .010, red, loosen=8, over=t); g = B.garment(c, 'gloves', [('>wrist', -.02)], .0035, B.cloth('g', (.02, .16, .055), 'wool'), loosen=1); print('glove loops', list(g.loops), 'waistcoat', list(v.loops))
            tr = B.garment(c, 'trousers', [('waist', .06), ('ankle', -.02)], .008, red); sk = B.skirt(c, 'tails', hz + .06, hz - .16, .3, .018, mat=red, over=v, open_front=70); c.hide_covered(t, tr, g); B.shoes(c, 'shoes', B.leather('l'), toe=1.4, curl=.7)
            top = c.P[:13380][c.bone_w('head')[:13380] > .5][:, 2].max(); h = cyl('hat', [0, hd[1] * .3, top - .055 * H], [0, .06 * H, top + .16 * H], .105 * H, red, .01 * H); B.bind(c, h, 'head')
            fr = np.array([[.05 * k, -.5, z] for z in np.linspace(hz + .10, hz + .24, 4)]); X = v.P; fr[:, 1] = [X[np.argmin((X[:, 0] - q[0]) ** 2 + (X[:, 2] - q[2]) ** 2 + 9. * (X[:, 1] > 0))][1] + .02 for q in fr]; f2 = B.fit(c, fr, .004, over=v); print('fit moved cm', (np.linalg.norm(f2 - fr, axis=1) * 100).round(1))
            for i, q in enumerate(f2): B.bind(c, box(f'badge{i}', q, (1, 0, 0), (0, 1, 0), (0, 0, 1), (.022, .008, .022), B.simple('gold', (.7, .4, .08), .3, metal=1.)))
        else:
            hoof = B.garment(c, 'hoofs', [('tips', .8)], .003, B.simple('hoof', (.03, .02, .015), .35), loosen=1); fm = B.fur_mat('coat', (.10, .045, .02), (.33, .17, .08)); s = B.base_shell(c, 'body'); fv = np.asarray(s.B @ t.field).ravel(); from_ = cKDTree(s.P); e = [c.j('eye.' + x) for x in 'LR']; m = c.j('oris05', True)
            mk = lambda P: np.minimum.reduce([B.smoothstep(.0, .010, np.min([np.linalg.norm(P - q, axis=1) for q in e], 0) - 1.02 * c.eye_r), B.smoothstep(.008, .02, np.linalg.norm((P - m) * [.5, 1, 1.5], axis=1)), (fv[from_.query(P)[1]] < .012).astype(float)])
            o = B.fur(c, 'fur', s, 60000, .012, .0024, lift=.2, mat=fm, mask=mk, flow=B.limb_flow(c)); print('blades', o['blades']); c.body.data.materials[0] = B.simple('hide', (.12, .055, .028), .8); c.hide_covered(t)
        c.set_lids(-.15, -.15); c.set_mouth(.35, .5, 0, .5); c.brow(.7); hand_to(c, 'L', [.22 * k, -.36 * k, c.meta['shoulder_z']], [0, -.2, 1], [0, 1, .2], [.6, 0, .3]); hand_to(c, 'R', [-.22 * k, -.36 * k, c.meta['shoulder_z']], [0, -.2, 1], [0, -1, .2], [-.6, 0, .3]); bpy.context.view_layer.update(); h = c.height
        f = [shot(f'_h{a}', (0, -.05, h * .52), h * 1.45, a, 6, 50) for a in (0, 50, 180)] + [shot('_hf', (0, hd[1], c.j('eye.L')[2] - .02), .75 * H, 18, 2, 70)]; sheet('helpers_' + n, f, 4)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); w = sys.argv[1]; globals()[w](*([sys.argv[2:]] if sys.argv[2:] else []))
