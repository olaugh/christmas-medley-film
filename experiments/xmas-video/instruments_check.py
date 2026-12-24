"""Checks and pictures for instruments.py.
    python instruments_check.py shot egtr0 out.png [--az 20 --el 30 --dist 1 --at x,y,z --lens 60 --marks --size 960x540 --samples 16 --scale 1]
    python instruments_check.py numbers            distances from every anchor to the drawn surface
    python instruments_check.py sheet out.png      the catalogue"""
import sys, os, math, argparse, contextlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from mathutils import Matrix, Vector
import instruments as ins

@contextlib.contextmanager
def quiet():
    """EEVEE repeats warnings on the C side"""
    sys.stdout.flush(); a, b = os.dup(1), os.dup(2); n = os.open(os.devnull, os.O_WRONLY); os.dup2(n, 1); os.dup2(n, 2)
    try: yield
    finally: sys.stdout.flush(); os.dup2(a, 1); os.dup2(b, 2); [os.close(i) for i in (a, b, n)]
def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)
def light(kind, loc, energy, color, size, target=(0, 0, 0)):
    l = bpy.data.lights.new('l', kind); l.energy = energy; l.color = color; o = bpy.data.objects.new('l', l); bpy.context.scene.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    if kind == 'AREA': l.size = size
def studio(size=(960, 540), samples=16, r=1., ground=None, target=(0, 0, 0)):
    """night-blue room with a warm key, cool rims and soft panels for the metal to reflect; r = the subject's size"""
    sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.render.resolution_x, sc.render.resolution_y = size; sc.render.resolution_percentage = 100; e = sc.eevee; e.taa_render_samples = samples; e.use_raytracing = True; e.use_shadows = True; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; nt = w.node_tree; N = nt.nodes; L = nt.links; tc = N.new('ShaderNodeTexCoord'); s = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'], s.inputs[0]); ramp = N.new('ShaderNodeValToRGB'); el = ramp.color_ramp.elements
    m = N.new('ShaderNodeMapRange'); m.inputs[1].default_value = -1; L.new(s.outputs[2], m.inputs[0]); L.new(m.outputs[0], ramp.inputs[0])
    for i, (p, c) in enumerate(((0, (.05, .05, .09)), (.45, (.05, .07, .14)), (.55, (.30, .26, .30)), (.72, (.12, .20, .38)), (1, (.5, .6, .8)))): q = el[i] if i < 2 else el.new(p); q.position = p; q.color = c + (1,)
    L.new(ramp.outputs[0], N['Background'].inputs[0]); N['Background'].inputs[1].default_value = .8
    t = Vector(target); k = r * r
    light('AREA', t + Vector((-1.1, -1.5, 1.7)) * r, 62 * k, (1, .84, .66), .9 * r, t); light('AREA', t + Vector((1.7, -.7, .8)) * r, 22 * k, (.6, .75, 1), 1.0 * r, t); light('AREA', t + Vector((.6, 1.6, 1.5)) * r, 50 * k, (.55, .72, 1), .8 * r, t); light('AREA', t + Vector((-1.6, 1.1, .7)) * r, 26 * k, (.5, 1, .85), .6 * r, t)
    if ground is not None:
        bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, ground)); p = bpy.context.object; ma = bpy.data.materials.new('floor'); ma.use_nodes = True; b = ma.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.10, .13, .22, 1); b.inputs['Roughness'].default_value = .55; p.data.materials.append(ma)
def camera(at, az, el, dist, lens=60, up=None):
    c = bpy.data.cameras.new('c'); c.lens = lens; c.clip_start = .005; o = bpy.data.objects.new('c', c); bpy.context.scene.collection.objects.link(o); a, e = math.radians(az), math.radians(el); d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))); o.location = Vector(at) + d * dist; o.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); bpy.context.scene.camera = o; return o
def render(path):
    bpy.context.scene.render.filepath = os.path.abspath(path); t = time.time()
    with quiet(): bpy.ops.render.render(write_still=True)
    print('rendered', path, f'{time.time() - t:.1f} s')
def split(k):
    n = k.rstrip('0123456789'); return (n, int(k[len(n):] or 0))
STAND = Matrix.Rotation(math.radians(90), 4, 'X')                 # held instruments: y up, the top to the audience
def marks(I):
    """a ball and a normal at a selection of anchors"""
    r = .0022 * I.scale; ma = {}
    def m(c):
        if c not in ma: x = bpy.data.materials.new('mark'); x.use_nodes = True; b = x.node_tree.nodes['Principled BSDF']; b.inputs['Emission Color'].default_value = c + (1,); b.inputs['Emission Strength'].default_value = 2; b.inputs['Base Color'].default_value = c + (1,); ma[c] = x
        return ma[c]
    def put(M, c, r=r):
        g = ins.Geo(); g.ball(r, m(c), seg=12, rows=8); g.cyl(r * .3, r * 8, m(c), 8); o = g.obj('mark', I.root); o.matrix_basis = M
    for nm, M, c in ins.samples(I): put(M, c, r * (1 if I.kind in ins.HELD else 6))

def bvh(o):
    from mathutils.bvhtree import BVHTree
    m = world(o); return BVHTree.FromPolygons([m @ v.co for v in o.data.vertices], [tuple(p.vertices) for p in o.data.polygons])
def world(o): return (world(o.parent) if o.parent else Matrix()) @ (o.matrix_parent_inverse @ o.matrix_basis if o.parent else o.matrix_basis)
def axis(o): m = np.array(world(o)); v = np.array([x.co for x in o.data.vertices]).reshape(-1, 6, 3).mean(1); return v @ m[:3, :3].T + m[:3, 3]
def to_line(p, L): a, b = L[:-1], L[1:]; d = b - a; t = np.clip(((p - a) * d).sum(1) / np.maximum(1e-15, (d * d).sum(1)), 0, 1); return np.linalg.norm(a + d * t[:, None] - p, axis=1).min()
def numbers(only=None, scale=.72):
    """every anchor against the drawn meshes, with the instrument scaled, turned and moved: mm from the surface (or the string's axis), degrees between the normals"""
    bad = 0
    def line(name, what, n, mm, deg=None, lim=1., note=''):
        nonlocal bad; ok = mm <= lim and (deg is None or deg <= 12); bad += not ok; print(f'{name:12} {what:26} {n:4d} points  worst {mm:6.3f} mm' + (f'  {deg:5.1f} deg' if deg is not None else ' ' * 11) + f'  {"ok" if ok else "BAD"} {note}')
    def surf(name, what, pairs, angle=True):
        w = [], []
        for M, t in pairs:
            q, n, _, d = t.find_nearest(M.translation); w[0].append(d * 1000); w[1].append(math.degrees((M.to_3x3() @ Vector((0, 0, 1))).normalized().angle(n)))
        k = int(np.argmax(w[1])); line(name, what, len(w[0]), max(w[0]), max(w[1]) if angle else None)
    for kind, nv in ins.KINDS.items():
        for v in range(nv):
            if only and kind not in only: continue
            I = ins.build(kind, v, scale); I.root.matrix_world = Matrix.Translation((1.3, -2.1, .4)) @ Matrix.Rotation(.7, 4, 'X') @ Matrix.Rotation(1.1, 4, 'Z'); W = lambda n, *a, **k: I.world(n, *a, **k); nm = f'{kind}{v}'; I.root.matrix_basis = I.root.matrix_world; P = I.parts
            if 'strings' in I.meta:
                key = 'fret' if 'fret' in I.anchors else 'stop'; e, op, low = [], [], []; body = bvh(P['body']); up = I.world('normal'); stops = range(0, I.meta['frets'] + 1) if key == 'fret' else [x / 2 for x in range(0, 49)]
                for k in range(1, I.meta['strings'] + 1):
                    I.set_string(k, 0); a0 = axis(P[f'string{k}']); op += [to_line(np.array(W(key, k, f, False).translation), a0) * 1000 for f in stops]
                    if key == 'fret': op += [to_line(np.array(W(q, k).translation), a0) * 1000 for q in ('pluck', 'mute')]
                    else: op += [abs(to_line(np.array(W('bow_contact', k, p).translation), a0) - I.meta['string_r'][k - 1]) * 1000 for p in (0, .25, .42, .7, 1)]
                    for f in stops:
                        I.set_string(k, f); L = axis(P[f'string{k}']); e.append(to_line(np.array(W(key, k, f).translation), L) * 1000)
                        for p in L[4:-2]:
                            h = body.ray_cast(Vector(p) + up * .03, -up)
                            if h[0]: low.append(((Vector(p) - h[0]).dot(up) - I.meta['string_r'][k - 1]) * 1000)
                    I.set_string(k, 0)
                line(nm, 'pressed string', len(e), max(e)); line(nm, 'open string', len(op), max(op)); line(nm, 'string sinks into the neck', len(low), max(0, -min(low)), None, .45)
                surf(nm, 'thumb on the neck', [(W('thumb', f), body) for f in (1, 2, 3, 5, 7)])
                if hasattr(I, 'bow'):
                    hl = I.bow.meta['hair_length']; c, sg, h_ = [], [], []
                    for k in range(1, 5):
                        for s in (.02, .5, .98):
                            for po in (.2, .42, .7): 
                                M = I.root.matrix_world @ I.at('bow_frame', k, s, po); H = np.array([(M @ I.bow.at('hair', q).translation) for q in np.linspace(0, 1, 60)]); c.append(to_line(np.array(W('bow_contact', k, po).translation), H) * 1000); n = M.to_3x3() @ Vector((0, 1, 0))
                                for j in range(1, 5):
                                    if j != k: q = np.array(W('bow_contact', j, po).translation) - H[0]; sg.append(-q @ np.array(n) * 1000)
                                h_ += [body.find_nearest(Vector(p))[3] * 1000 for p in H]
                    line(nm, 'hair on the string', len(c), max(c)); print(f'{nm:12} hair above the other strings by {min(sg):.2f} mm or more; hair to the body {min(h_):.1f} mm or more'); bad += min(sg) < .3
                    bt = bvh(I.bow.parts['bow']); I.bow.root.matrix_basis = Matrix(); bt = bvh(I.bow.parts['bow']); surf(nm, 'bow grips', [(I.bow.at('grip', f), bt) for f in ('thumb', 'index', 'middle', 'ring', 'pinky')])
            if 'key' in I.anchors:
                lo, hi = I.meta['range']; ms = (1, 2) if kind == 'organ' else (1,); kw = lambda m: dict(manual=m) if kind == 'organ' else {}
                surf(nm, 'keys up', [(W('key', k, **kw(m)), bvh(P[f'k{m}.{k}'])) for m in ms for k in range(lo, hi + 1)]); surf(nm, 'keys up, far in', [(W('key', k, inset=.09 * scale, **kw(m)), bvh(P[f'k{m}.{k}'])) for m in ms for k in range(lo, hi + 1)]); [I.press(k, 1, m) for m in ms for k in range(lo, hi + 1)]; surf(nm, 'keys down', [(W('key', k, 1., **kw(m)), bvh(P[f'k{m}.{k}'])) for m in ms for k in range(lo, hi + 1)])
                if kind == 'organ': surf(nm, 'pedals', [(W('pedal', k), bvh(P[f'p{k}'])) for k in range(24, 56)])
                else: surf(nm, 'pedals', [(W(k), bvh(P[k])) for k in ('pedal', 'sostenuto', 'una_corda')])
                surf(nm, 'bench', [(W('bench'), bvh(P['bench']))], False)
            if 'hit' in I.anchors and kind not in ('cymbals', 'sleigh'):
                if kind == 'drumkit':
                    kit = bvh(P['kit']); cy = {k: bvh(P[k]) for k in ('crash', 'crash2', 'ride', 'hat')}; surf(nm, 'drums', [(W('hit', k, s), kit) for k in ('snare', 'tom1', 'tom2', 'tom3', 'kick', 'kick2') for s in (-1, 0, 1)]); surf(nm, 'cymbals', [(W('hit', k), cy[c]) for k, c in (('crash', 'crash'), ('crash2', 'crash2'), ('ride', 'ride'), ('bell', 'ride'), ('hat', 'hat'), ('hat_bow', 'hat'), ('hat_bell', 'hat'))]); surf(nm, 'feet', [(W('foot', a), bvh(P['pedal_' + a])) for a in ('kick', 'kick2', 'hat')]); [I.step(a, 1) for a in ('kick', 'kick2', 'hat')]; surf(nm, 'feet down', [(W('foot', a, 1.), bvh(P['pedal_' + a])) for a in ('kick', 'kick2', 'hat')]); surf(nm, 'rims', [(W('hit', 'rim_' + a), kit) for a in ('snare', 'tom1', 'tom2', 'tom3')], False); surf(nm, 'seat', [(W('bench'), kit)])
                    for b, a in (('beater', 'kick'), ('beater2', 'kick2')): I.beat(1, 1 if b == 'beater' else 2); t = bvh(P[b]); q = W('hit', a); line(nm, f'{b} meets the head', 1, abs(t.find_nearest(q.translation)[3]) * 1000)
                elif kind == 'timpani': surf(nm, 'heads', [(W('hit', k, s), bvh(P[f'head{I.meta["drum_for"](k)}'])) for k in range(33, 58) for s in (-1, 0, 1)])
                elif kind == 'bassdrum': surf(nm, 'head', [(W('hit', 0, s), bvh(P['drum'])) for s in (-1, 0, 1)])
                else: surf(nm, 'bars', [(W('hit', k), bvh(P[f'n{k}'])) for k in range(I.meta['range'][0], I.meta['range'][1] + 1)])
            if kind == 'cymbals' and v == 0: surf(nm, 'cymbal', [(W('hit', 0, s), bvh(P['cymbal'])) for s in (-1, 0, 1)])
            if kind == 'sleigh': surf(nm, 'butt', [(W('butt'), bvh(P['handle']))])
            if 'tip' in I.anchors and not kind.startswith('bow'): p = P.get('mallet') or P.get('star') or P.get('stick') or P['pick']; line(nm, 'tip', 1, bvh(p).find_nearest(W('tip').translation)[3] * 1000)
            if 'stand' in I.anchors: surf(nm, 'floor', [(W('stand'), bvh(P['podium']))])
            if kind == 'stool': surf(nm, 'seat', [(W('bench'), bvh(P['stool']))])
            if 'chin' in I.anchors: surf(nm, 'chinrest', [(W('chin'), bvh(P['body']))])
            if 'endpin' in I.anchors: line(nm, 'endpin', 1, bvh(P['body']).find_nearest(W('endpin').translation)[3] * 1000)
            for n in ('strap_a', 'strap_b', 'lap', 'back', 'forearm', 'shoulder', 'chest', 'knee_l', 'knee_r'):
                if n in I.anchors: t = bvh(P['body']); d = t.find_nearest(W(n).translation)[3] * 1000; line(nm, n, 1, d, None, 12, '(where a body or strap rests)')
            I.delete()
    print('all anchors within their limits' if not bad else f'{bad} BAD')

VIEW = dict(violin=(28, 12), viola=(28, 12), cello=(28, 8), dbass=(28, 8), piano=(-48, 22), organ=(155, 14), drumkit=(-20, 16), timpani=(12, 28), glock=(-160, 35), chimes=(160, 10), bassdrum=(35, 12), cymbals=(20, 25), amp=(-28, 10), podium=(-25, 28), music_stand=(155, 15), mic=(150, 8), stool=(20, 20), sleigh=(15, 10))
def bounds(I):
    p = [world(o) @ Vector(c) for o in bpy.data.objects if o.data and hasattr(o.data, 'polygons') and len(o.data.polygons) and not o.name.startswith('Plane') for c in o.bound_box]; return Vector([min(q[i] for q in p) for i in range(3)]), Vector([max(q[i] for q in p) for i in range(3)])
def sheet(out, only=None, cell=(480, 540), cols=6):
    """one picture with every kind and variant"""
    from PIL import Image, ImageDraw, ImageFont
    jobs = [(k, v) for k, n in ins.KINDS.items() for v in range(n) if not only or k in only]; W, H = cell; S = Image.new('RGB', (W * cols, (H + 34) * -(-len(jobs) // cols)), (16, 20, 34)); d = ImageDraw.Draw(S); f = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 22); tmp = os.path.splitext(out)[0] + '_cell.png'; t0 = time.time()
    for i, (k, v) in enumerate(jobs):
        clear(); I = ins.build(k, v); held = k in ins.HELD
        if held: I.root.matrix_world = STAND; I.root.matrix_basis = STAND
        if hasattr(I, 'bow'): I.bow.root.matrix_basis = Matrix.Translation((.30 * I.meta['body_length'] / .356 * .8, 0, 0)) @ STAND @ Matrix.Rotation(math.radians(90), 4, 'Z')
        a, b = bounds(I); c = (a + b) / 2; r = (b - a).length / 2; az, el = VIEW.get(k, (18, 10)); lens = 70; fov = min(W, H) / max(W, H) if W < H else 1; tall = (b.z - a.z) / 2; wide = max(b.x - a.x, b.y - a.y) / 2; need = max(tall * 1.10 + .10 * wide, wide * H / W * 1.08); dist = need / (18 / lens) * 1.0 + wide * .4; studio((W, H), 32, max(.35, r), None if held or (k, v) == ('cymbals', 1) else 0., c); camera(c, az, el, dist, lens)
        with quiet(): bpy.context.scene.render.filepath = os.path.abspath(tmp); bpy.ops.render.render(write_still=True)
        x, y = W * (i % cols), (H + 34) * (i // cols); S.paste(Image.open(tmp).convert('RGB'), (x, y)); d.text((x + W / 2, y + H + 16), f'{k} {v}' if ins.KINDS[k] > 1 else k, font=f, fill=(235, 225, 205), anchor='mm')
    S.save(out); os.remove(tmp); print(out, S.size, f'{time.time() - t0:.0f} s')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('kind', nargs='?'); ap.add_argument('out', nargs='?'); ap.add_argument('--az', type=float, default=20); ap.add_argument('--el', type=float, default=20); ap.add_argument('--dist', type=float, default=1.6); ap.add_argument('--at', default='0,0,0'); ap.add_argument('--lens', type=float, default=60); ap.add_argument('--marks', action='store_true'); ap.add_argument('--size', default='960x540'); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--scale', type=float, default=1); ap.add_argument('--roll', type=float, default=0); ap.add_argument('--r', type=float, default=1.); ap.add_argument('--do', default='')
    a = ap.parse_args(); sz = tuple(int(x) for x in a.size.split('x')); at = Vector([float(x) for x in a.at.split(',')])
    if a.cmd == 'numbers': clear(); numbers(a.kind.split(',') if a.kind else None)
    if a.cmd == 'sheet': sheet(a.kind if a.kind.endswith('.png') else a.out, None if a.kind.endswith('.png') else a.kind.split(','))
    if a.cmd == 'shot':
        clear(); k, v = split(a.kind); t = time.time(); I = ins.build(k, v, a.scale); held = k in ins.HELD; print(a.kind, f'built in {time.time() - t:.2f} s,', len(I.objs), 'objects,', sum(len(o.data.polygons) for o in I.objs if o.data), 'faces')
        if held: I.root.matrix_world = Matrix.Rotation(math.radians(a.roll), 4, 'Y') @ STAND
        if hasattr(I, 'bow'): I.bow.root.parent = I.root; I.bow.root.matrix_local = I.at('bow_frame', 2, .45)
        exec(a.do)
        if a.marks: marks(I)
        c = I.root.matrix_world @ at if held else at; studio(sz, a.samples, a.r, None if held else 0., c); camera(c, a.az, a.el, a.dist, a.lens); render(a.out)
