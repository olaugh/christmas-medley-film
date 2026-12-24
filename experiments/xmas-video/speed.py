"""speed.py - the same pictures in a fraction of the time. The film asks for it (director.Film, unless XMAS_FAST=0).
    Fast(film) once after everything is loaded;  .cut(q, c) at every cut;  render(film, i0, n, path, done) = consecutive frames in one go
What a frame cost, and what is done about it (measured 2026-12-23):
 - One mesh, XS_lamps, holds all posts, garlands, lanterns and their glass. The glass is blended, and Eevee asks for shadow maps in the whole bounding box of a blended object, here the whole stage, at every sample: half of
   the GPU's time. The glass is cut off into small objects, one for each lantern.
 - Things that no frame of the shot can show (2200 trees, presents ...) are hidden, at the cut. What throws a shadow stays if its shadow could be seen (the trees' light stand-ins too).
 - Spectacle lenses (blended too, nearly clear) are drawn only in shots that need the full detail of their wearer: a quarter of the GPU's time in a wide shot.
 - Bodies have 40,000 faces before subdivision; the subdivision (rebuilt for every frame) is switched off for people far from the camera.
Everything is chosen at a cut, never within a shot."""
import os, re, math, time
import numpy as np, bpy
ON = os.environ.get('XMAS_FAST', '1') != '0'
FIXED = re.compile(r'XS_(p\d|psleigh|fir[ABC]|deco|canes|cabin$|sleigh|snowman|lampglass|lanternpart)')       # may be hidden; what apply() moves, the ground and the stage are left alone


def split_glass():
    """the lanterns' glass out of XS_lamps, one object for each piece"""
    o = bpy.data.objects.get('XS_lamps')
    if o is None or bpy.data.objects.get('XS_lampglass0'): return 0
    me = o.data; k = next((i for i, m in enumerate(me.materials) if m and m.name.startswith('XS_glass')), None)
    if k is None: return 0
    nf = len(me.polygons); mi = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', mi); st = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', st); tot = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', tot); lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv); co = np.empty(3 * len(me.vertices), np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    F = [lv[a:a + n] for a, n in zip(st[mi == k], tot[mi == k])]; up = {}
    def root(a):
        while up.setdefault(a, a) != a: up[a] = up[up[a]]; a = up[a]
        return a
    for f in F: r = root(int(f[0])); [up.__setitem__(root(int(v)), r) for v in f[1:]]
    P = {}; [P.setdefault(root(int(f[0])), []).append(f) for f in F]
    # pieces of one lantern (rings that do not share vertices) belong together
    G = []
    for p in P.values():
        c = co[np.concatenate(p)].mean(0)
        for g in G:
            if np.linalg.norm(g[0] - c) < .25: g[1].extend(p); break
        else: G.append((c, list(p)))
    for i, (c, p) in enumerate(G):
        v, inv = np.unique(np.concatenate(p), return_inverse=True); n = [len(f) for f in p]; e = np.cumsum([0, *n]); m = bpy.data.meshes.new(f'XS_lampglass{i}'); m.from_pydata((co[v] - c).tolist(), [], [inv[a:b].tolist() for a, b in zip(e, e[1:])]); m.materials.append(me.materials[k]); m.polygons.foreach_set('use_smooth', np.ones(len(p), bool)); m.update()
        q = bpy.data.objects.new(f'XS_lampglass{i}', m); q.location = c.tolist(); q.matrix_parent_inverse = o.matrix_world.copy(); q.visible_shadow = False
        for col in o.users_collection: col.objects.link(q)
    import bmesh; b = bmesh.new(); b.from_mesh(me); bmesh.ops.delete(b, geom=[f for f in b.faces if f.material_index == k], context='FACES'); b.to_mesh(me); b.free(); me.materials[k] = me.materials[0]          # Eevee looks at the slots, used or not
    return len(G)


class Fast:
    def __init__(s, film):
        if os.environ.get('XMAS_FINE') == '1': e = film.scene.eevee; e.shadow_ray_count = 2; e.shadow_step_count = 16          # render.py --fine: with 4 steps shadows end too early (light leaks under feet and ears), and more samples do not help
        s.f = film; s.lazy = False; s.lens = {n: [o for o in bpy.data.objects if re.match(n + r'_(glasses_lens|lenses)', o.name)] for n in film.names}; [setattr(o, 'visible_shadow', False) for L in s.lens.values() for o in L]; s.n = split_glass(); bpy.context.view_layer.update(); s.set = []
        for o in bpy.data.objects:
            if o.type == 'MESH' and FIXED.match(o.name): B = np.array(o.bound_box); M = np.array(o.matrix_world); W = B @ M[:3, :3].T + M[:3, 3]; m = (W.min(0) + W.max(0)) / 2; r = float(np.linalg.norm(W - m, axis=1).max()); s.set.append((o, m, r * (3. if o.visible_shadow else 1.)))      # a shadow is at most about twice as long as its thing
        s.shade = []; d = np.array([26., -34., -30.]); d /= np.linalg.norm(d)          # the moon's direction (stage.lights)
        for o in bpy.data.objects:
            if o.name.startswith('XS_shade'):
                M = np.array(o.matrix_world); W = np.array(o.bound_box) @ M[:3, :3].T + M[:3, 3]; m = (W.min(0) + W.max(0)) / 2; r = float(np.linalg.norm(W - m, axis=1).max())
                if math.hypot(m[0], m[1] + 2.) > 17.: s.shade.append((o, np.array([m + d * k for k in np.arange(0, (W[:, 2].max() - W[:, 2].min()) / -d[2] + 2.5, 2.5)]), r))         # nearer ones also stand before the film lamps: they stay
        s.P = np.array([m for _, m, _ in s.set]).reshape(-1, 3); s.R = np.array([r for *_, r in s.set])
    def views(s, c, steps=13):
        import director as D; cam = D.Camera(c); return [cam.at(u) for u in np.linspace(0, 1, steps)]
    def seen(s, E, P=None, r=None, margin=.06, aspect=16 / 9):
        """which of the fixed things reach into the picture at one of these moments (margin: the wide ends of the depth of field and the glow)"""
        P, r_ = (s.P, s.R) if P is None else (P, r); o = np.zeros(len(P), bool)
        for C, R, lens, _ in E:
            X = (P - np.asarray(C)) @ np.asarray(R); t = 18. / lens * (1 + margin); z = -X[:, 2]; o |= (z > -r_) & ((np.abs(X[:, 0]) - z * t) / math.hypot(1, t) < r_) & ((np.abs(X[:, 1]) - z * t / aspect) / math.hypot(1, t / aspect) < r_)
        return o
    def cut(s, q, c):
        if not s.lazy:
            s.lazy = True
            for n in s.f.names:           # from the first picture on (not while cameras are solved: their rays need the posed bodies) the view layer need not deform the meshes a second time: the render has its own copy
                for o in getattr(getattr(s.f.by.get(n), 'chars', {}).get(n), 'objects', []):
                    for m in getattr(o, 'modifiers', []): m.show_viewport = False
        E = s.views(c); see = s.seen(E)
        for (o, *_), v in zip(s.set, see):
            if o.hide_render == bool(v): o.hide_render = not v
        for o, P, r in s.shade:
            v = bool(s.seen(E, P, r).any())
            if o.hide_render == v: o.hide_render = not v
        s.bodies(c); return int(see.sum())
    def bodies(s, c):
        d = c.get('detail', {})
        for n in c['see']:
            ch = getattr(s.f.by.get(n), 'chars', {}).get(n); b = getattr(ch, 'body', None)
            if b is None: continue
            for m in b.modifiers:
                if m.type == 'SUBSURF': m.show_render = d.get(n, 0) < 1
            for o in s.lens.get(n, []): o.hide_render = d.get(n, 0) > 0           # nearly clear glass


def roll(film, frames, path):
    """render these frames (all of one shot, evenly spaced) in one go: Eevee keeps what it has built from frame to frame, which halves the time outside the GPU. path(i) -> where frame i belongs; every file appears there complete.
    Returns the seconds of each frame"""
    sc = film.scene; r = sc.render; film.frame(frames[0]); step = frames[1] - frames[0] if len(frames) > 1 else 1; assert all(b - a == step for a, b in zip(frames, frames[1:])); p0 = path(frames[0]).parent; tmp = f'tmp-{os.getpid()}-'; T = [time.time()]; bad = []; H = bpy.app.handlers
    def pre(s, dg=None):
        try: film.frame(s.frame_current)
        except BaseException as e: bad.append(e)          # Blender would go on with a wrong pose
    def post(s, dg=None):
        i = s.frame_current; f = p0 / f'{tmp}{i:05d}.png'
        if bad: f.unlink(missing_ok=True); return
        with open(f, 'rb') as h: h.seek(-12, 2); ok = h.read()[4:8] == b'IEND'
        if ok: os.replace(f, path(i))
        else: bad.append(OSError(f'frame {i} was not written'))
        T.append(time.time())
    sc.frame_start, sc.frame_end, sc.frame_step = frames[0], frames[-1], step; r.filepath = str(p0 / (tmp + '#####')); r.use_file_extension = True; r.use_persistent_data = True; H.frame_change_pre.append(pre); H.render_write.append(post)
    try: bpy.ops.render.render(animation=True)
    finally: H.frame_change_pre.remove(pre); H.render_write.remove(post)
    if bad: raise bad[0]
    return [b - a for a, b in zip(T, T[1:])]
