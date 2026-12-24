"""Four elves of the cute cast: nutmeg (glockenspiel), birch (sleigh bells, bass drum), holly (cymbals), clove (viola).   people.build(name) finds them through BUILD"""
import people as PP
from people import *


def spots(c, *q):
    """points on (or above) the head: (azimuth, elevation, lift)"""
    return K.spot(c, *np.array(q, float).T)


def rigid(c, loop, bone):
    """a loop that rides on one bone, so that a band at the knee doesn't fold when the leg bends"""
    loop.W = np.zeros((len(loop.P), len(B.base().order)), np.float32); loop.W[:, B.base().idx[bone]] = 1; return loop


def iron(c, *shells):
    """takes two small points out of the chest of a tight top: there the body's mesh has knots of tiny faces, and offsetting them makes bumps"""
    for g in shells:
        P = g.P; E = np.array(list(B._edges(g.F))); L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); ml, k = np.zeros(len(P)), np.zeros(len(P)); sz = c.j('upperarm01.L')[2]
        for j in (0, 1): np.add.at(ml, E[:, j], L); np.add.at(k, E[:, j], 1)
        ml /= np.maximum(k, 1); front = (P[:, 1] < c.j('spine03')[1]) & (P[:, 2] < sz) & (P[:, 2] > sz - .20 * c.height)
        for sg in (1, -1):
            m = front & (P[:, 0] * sg > .03) & (P[:, 0] * sg < .11); i = np.nonzero(m)[0]; q = P[i[np.argsort(ml[i])[:12]]].mean(0); d = np.linalg.norm((P - q)[:, [0, 2]], axis=1); ring_ = front & (d > .022) & (d < .046); u = lambda X: np.stack([np.ones(len(X)), *(X[:, [0, 2]] - q[[0, 2]]).T, (X[:, 0] - q[0]) ** 2, (X[:, 2] - q[2]) ** 2, (X[:, 0] - q[0]) * (X[:, 2] - q[2])], 1)
            a = np.linalg.lstsq(u(P[ring_]), P[ring_, 1], rcond=None)[0]; n = front & (d < .028); w = B.smoothstep(.028, .018, d[n]); P[n, 1] = P[n, 1] * (1 - w) + (u(P[n]) @ a) * w
        v = P.astype(np.float32).ravel(); g.obj.data.vertices.foreach_set('co', v); g.obj.data.attributes['rest'].data.foreach_set('vector', v); g.obj.data.update()


def plaster(c, x, z, mat, pad, size=(.078, .029), turn=22.):
    """a sticking plaster on the cheek; it moves with the skin"""
    a = math.radians(turn); n, m = 25, 11; u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, m), indexing='ij'); r = size[1] / size[0]
    def piece(name, s, lift, thick, mt, rnd):
        X = u * s[0]; Y = v * s[1]; e = np.maximum(0, np.abs(X) - (s[0] - rnd)) / rnd; Y = Y * np.sqrt(np.clip(1 - (e * min(1, rnd / s[1])) ** 2, 0, 1)); k = np.maximum(np.abs(u), np.abs(v)); P = K.face_spot(c, x + (X * math.cos(a) - Y * math.sin(a)).ravel(), z + (X * math.sin(a) + Y * math.cos(a)).ravel(), lift + thick * np.sqrt(np.clip(1 - k.ravel() ** 6, 0, 1)) - .004 * (k.ravel() > .99))
        F = [[i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1] for i in range(n - 1) for j in range(m - 1)]; N = B.normals(P, F); F = F if N[:, 1].mean() < 0 else [f[::-1] for f in F]; B.make_object(c, name, P, F, B=K.skin_rows(c, P), mat=mt)
    piece('plaster', size, .0015, .0065, mat, size[1]); piece('plasterpad', (size[0] * .36, size[1] * .74), .0060, .0050, pad, size[1] * .3)


# ---------------------------------------------------------------- nutmeg

def knit_rows(h, inside, n=72, stitches=8 * .0055 * 1.55):
    """a soft_hat with a knitted pattern: the rows run parallel to the brim all the way round (soft_hat counts them along its middle line), and what one sees of its inside is dark. stitches: width of the drawing in metres; it goes round a whole number of times"""
    P = h.P.reshape(-1, n, 3); r = len(P); d = np.r_[np.zeros((1, n)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), axis=0)]; e = d.mean(1)[:, None]; w = B.smoothstep(.55, .95, e / e.max()); v = (d * (1 - w) + e * w).ravel(); me = h.obj.data; k = len(me.loops); i = np.zeros(k, np.int32); me.loops.foreach_get('vertex_index', i); uv = np.zeros(2 * k, np.float32); l = me.uv_layers[0].data; l.foreach_get('uv', uv); m = i < r * n; uv = uv.reshape(-1, 2); uv[m, 1] = v[i[m]]; x = uv[m, 0]; uv[m, 0] = x / x.max() * max(1, round(x.max() / stitches)) * stitches; l.foreach_set('uv', uv.ravel()); me.update()
    mat = me.materials[0]; nt = mat.node_tree; p = next(q for q in nt.nodes if q.type == 'BSDF_PRINCIPLED'); s = p.inputs['Base Color'].links[0].from_socket; g = B.G(nt); nt.links.new(g.mix(g('ShaderNodeNewGeometry', out=6), s, tuple(q * .16 for q in inside)), p.inputs['Base Color']); dk = B.simple('hatinside', tuple(q * .16 for q in inside), .95); next(q for q in dk.node_tree.nodes if q.type == 'BSDF_PRINCIPLED').inputs['Specular IOR Level'].default_value = 0; me.materials.append(dk); [setattr(f, 'material_index', 1) for f in me.polygons if max(f.vertices) >= r * n or v[list(f.vertices)].max() < .011]


def nutmeg():
    """the smallest and roundest: a cloud of dark curls under a bobble hat, a pattern-knit jumper, a plaster on the cheek, sheepskin boots"""
    hc = (.050, .021, .012); c = kid('nutmeg', dict(height=1.05, hip=.222, belly_w=.150, belly_d=.137, belly_front=.006, chest=.78, leg_r=.060, shin_r=.046, arm_r=.039), dict(w=1.13, cheek=.305, cheek_x=.248, cheek_z=-.200, chin=.200, eye_x=.226, eye_r=.160, nose=.046, nose_w=1.30, mouth_w=.160, mouth_z=-.300, ear_len=.26, ear_up=14., brow_z=.190, apple=.018), 'caramel', 'amber', scalp=hc); H = c.HH; hz = c.hz
    wine = (.40, .022, .028); cl = dict(a=ORANGE, b=CREAM, c=wine, d=(.016, .19, .20)); tr = legs(c, B.cloth('breeches', (.115, .046, .020), 'corduroy'), 'knee', .014, offset=.013, up=.055, push=puffed(c, 'leg', .012, .35, .24)); t = B.garment(c, 'jumper', [('wrist', -.012), ('hem', .012), ('neck', .006)], .015, pattern_knit('isle', PP.ISLE, cl, hz + .030, 1.42), loosen=9, folds=.0015, over=tr); iron(c, t); rib = B.cloth('rib', ORANGE, 'rib'); so = B.garment(c, 'socks', [('waist', -.050), ('ankle', .02)], .005, B.cloth('socks', (.016, .19, .20), 'knit', CREAM, stripes=.015), loosen=2)
    for x in 'LR': B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .016, .008, rib, 'band', along=.010); B.trim(c, 'knee' + x, rigid(c, tr.loops['knee.' + x], 'lowerleg01.' + x), .012, .007, B.cloth('kneeband', wine, 'rib'), 'band', along=.006)
    B.trim(c, 'hemrib', t.loops['hem'], .016, .007, rib, 'band', along=.012); B.trim(c, 'neckrib', t.loops['neck'], .020, .012, rib, 'tube', along=.006)
    bt = K.boots(c, 'boots', B.leather('boot', (.34, .135, .040), .42), B.leather('sole', CREAM), shaft=.028, toe=1.05, puff=1.04); [K.fluff(c, 'boottop' + x, bt.loops['ankle.' + x], .017, along=-.004, down=dict(mat=WHITEFUR(), count=1200, length=.008, width=.0020, curl=1., lift=.55)) for x in 'LR']
    h = K.soft_hat(c, c.sk, pattern_knit('hatisle', PP.ISLE[4:16], cl, .040, 1.55), [(0, .035, .47, .485), (0, .05, .61, .40), (.01, .06, .705, .25), (.02, .065, .735, .08)], z=.272, tilt=15, gap=.085); knit_rows(h, wine); B.trim(c, 'brim', h.brim.shift(.012), .032, .017, B.cloth('brim', wine, 'rib', scale=1.4), 'band', along=.012); K.cloud(c, 'bobble', h.tip[0] + [0, 0, .062 * H], .118 * H, K.wool_mat((.86, .78, .62), 'bobblewool'), lumps=40, size=.42, depth=.24, down=dict(mat=B.fur_mat('bobbledown', (.72, .62, .46), CREAM), count=4200, length=.013, width=.0021, curl=1., lift=.6))
    cu = K.soft_hair('curls', hc, (.135, .062, .034), rough=.8, curly=1., sheen=.3); dm = B.fur_mat('curldown', (.045, .019, .011), (.11, .050, .028), 1.); p_ = next(n for n in dm.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); p_.inputs['Sheen Weight'].default_value = 0; p_.inputs['Specular IOR Level'].default_value = .05
    line = {0: 40, 25: 38, 45: 30, 58: 16, 66: 2, 76: -6, 88: -8, 100: -20, 114: -36, 140: -46, 180: -48}; below = lambda u: B.smoothstep(-.02, -.16, u[:, 2] * .5 - .272 + u[:, 1] * .5 * math.tan(math.radians(15)))            # flat under the hat
    dn = dict(mat=dm, length=.0085, width=.0016, curl=1.2, lift=.6); K.hair_shell(c, 'hair', line, cu, .034, grooves=0, depth=0, edge=7., shape=lambda u: .050 * below(u) * B.smoothstep(-.35, .35, u[:, 1])); c.paint(scalp_shade(c, line))
    side = ((57, 21, .046, .084), (68, 7, .046, .088), (75, -7, .036, .074), (72, 25, .040, .088), (84, 12, .046, .092), (87, 27, .036, .092), (100, 14, .056, .108), (104, -30, .040, .092), (116, 1, .070, .125), (113, -20, .060, .115), (141, -2, .080, .140), (130, -30, .066, .130), (152, -25, .078, .140), (143, -47, .040, .110), (167, -3, .082, .140), (166, -45, .046, .125), (89, -3, .040, .092), (96, -17, .044, .104), (108, -8, .062, .112), (103, 25, .046, .100), (62, 31, .032, .074), (80, -15, .020, .066), (15, 39, .014, .062), (37, 34, .026, .074))
    for q, (a, e, l, r) in enumerate([(sg * a, e + sg * .8, l, r * (1 + .03 * sg)) for sg in (1, -1) for a, e, l, r in side] + [(178, -25, .080, .140), (-2, 40, .018, .060)]): K.cloud(c, f'curl{q}', K.spot(c, a, e, l), r * H, cu, lumps=int(12 + 80 * r), size=.60, depth=.42, seed=q, n=40, uneven=.25, down=dict(count=int(46000 * r * r), **dn))
    K.brows(c, K.soft_hair('brow', hc, (.09, .04, .024), lines=4, rough=.7, spec=.12), .027, .086, tilt=10., arch=.024, flat=.62); K.lash_line(c, CLASH(), .064, flicks=1); plaster(c, .345, -.222, B.simple('plaster', (.80, .47, .30), .6), B.simple('plasterpad', (.90, .72, .56), .8)); return finish(c, t, tr, bt, so)


# ---------------------------------------------------------------- birch

def long_beard(c, mat):
    """an old elf's beard: a broad bib that narrows to a soft point over the belly; its lower part hangs from the chest, so that it doesn't swing like a board when the head turns"""
    H = c.HH; mz = -.332; Q = []; rim = lambda az, el, l=0.: (K.spot(c, az, el, l) - c.D.C) / c.k; C0, R0 = np.array([0, -.10, -.55]), np.array([.500, .385, .47])
    def on(x, z, lift):
        a, b = (x - C0[0]) / R0[0], (z - C0[2]) / R0[2]; k = math.hypot(a, b); m = min(1., .97 / max(k, 1e-6)); n = np.array([a * m, -math.sqrt(max(0., 1 - (k * m) ** 2)), b * m]); p = C0 + n * R0; p[0], p[2] = (p[0], p[2]) if k <= .97 else (x, z); n = n / R0; return p + n / np.linalg.norm(n) * lift
    for sg in (1, -1):
        d = .02 * (sg > 0)
        Q.append(([on(sg * x, v, l) for x, v, l in ((.075, -.44, -.055), (.150, -.58 - d, -.020), (.150, -.78 - d, -.004), (.060, -.98 - d, .020))], .085, .112, .045))
        Q.append(([on(sg * x, v, l) for x, v, l in ((.250, -.385, -.060), (.330, -.52, -.022), (.310, -.70 + d, -.008), (.185, -.88 + d, .015))], .080, .115, .046))
        Q.append(([on(sg * x, v, l) for x, v, l in ((.400, -.250, -.055), (.460, -.37, -.022), (.440, -.54 - d, -.010), (.320, -.71 - d, .014))], .075, .108, .046))
        Q.append(([(sg * .46, -.06, -.12), (sg * .49, -.12, -.24), (sg * .47, -.16, -.37)], .06, .085, .07)); Q.append(([(sg * .46, .00, -.16), (sg * .51, .03, -.29), (sg * .49, .02, -.45), (sg * .40, -.06, -.58)], .080, .102, .048)); Q.append(([rim(sg * 88, 24, -.02), rim(sg * 81, 9, .015), rim(sg * 77, -7, .020), rim(sg * 79, -20, .015)], .042, .064, .055))
        Q.append(([(sg * .39, .24, -.20), (sg * .42, .27, -.32), (sg * .37, .26, -.45), (sg * .27, .20, -.52)], .09, .110, .06))
    Q.append(([on(x, v, l) for x, v, l in ((-.020, -.455, -.050), (.040, -.60, .004), (.030, -.86, .018), (-.030, -1.115, .040))], .070, .112, .040))
    o = K.sculpted(c, 'beard', Q, mat, blend=.050, hold=(.05, .34), blobs=[(C0 + [0, .02, .06], R0 * [.90, .93, .78]), ((0, .03, -.38), (.42, .25, .20))], cut=[((0, -.66, mz + .028), (.215, .42, .120))], step=.0120)
    n = len(o.data.vertices); v = np.zeros(3 * n, np.float32); o.data.vertices.foreach_get('co', v); X = v.reshape(-1, 3); e = np.zeros(2 * len(o.data.edges), np.int32); o.data.edges.foreach_get('vertices', e); S = B._smoother(B._adj(e.reshape(-1, 2), n)); Y = X
    for _ in range(4): Y = .4 * Y + .6 * (S @ Y); Y = Y + .35 * (Y - S @ Y)                   # takes the grid's fine steps out, keeps the locks
    for q in [o.data.vertices] + [k.data for k in (o.data.shape_keys.key_blocks if o.data.shape_keys else [])]: a = np.zeros(3 * n, np.float32); q.foreach_get('co', a); q.foreach_set('co', a + (Y - X).astype(np.float32).ravel())
    z = (v.reshape(-1, 3)[:, 2] - c.D.C[2]) / c.k; k = .72 * B.smoothstep(-.52, -.92, z); ix = B.base().idx                 # share of the chest
    g = {q.name: q for q in o.vertex_groups}; s = g.get('spine01') or o.vertex_groups.new(name='spine01'); hd = g['head']
    for i in np.nonzero(k > .004)[0].tolist(): hd.add([i], 1 - float(k[i]), 'REPLACE'); s.add([i], float(k[i]), 'REPLACE'); [g[q].remove([i]) for q in g if q not in ('head', 'spine01')]
    K.moustache(c, mat, ((-.004, -.246, .014), (.072, -.256, .044), (.152, -.265, .052), (.234, -.238, .052), (.298, -.170, .054)), .058, tip=1.7); return o


def snow_fur():
    """white down that stays white: roots nearly as light as the tips, and a blade seen from behind is shaded like its front (the renderer turns the normals of backs round, which made them dark specks along the upper edge)"""
    m = B.fur_mat('snowfur', (.88, .87, .85), (.95, .94, .92), vary=.07); g = B.G(m.node_tree); p = next(q for q in m.node_tree.nodes if q.type == 'BSDF_PRINCIPLED'); n = g('ShaderNodeNewGeometry').node.outputs
    m.node_tree.links.new(g('ShaderNodeVectorMath', n['Normal'], None, None, g.m('MULTIPLY_ADD', n['Backfacing'], -2., 1.), operation='SCALE'), p.inputs['Normal']); return m


def birch():
    """the oldest elf: thin and tall, a snow-white beard down to the belt, brows like snowdrifts, sleepy kind eyes, a very tall mustard hat, a long midnight-blue coat"""
    c = kid('birch', dict(height=1.17, head=.368, hip=.236, belly_w=.120, belly_d=.112, chest=.82, shoulder_x=.092, arm=.372, leg_r=.050, shin_r=.040), {**K.HEADS['egg'], **dict(w=1.0, cheek=.270, cheek_x=.205, cheek_z=-.165, eye_r=.140, eye_x=.192, eye_z=.004, nose=.078, nose_z=-.128, nose_w=1.10, nose_out=.72, mouth_z=-.317, mouth_w=.112, mouth_curve=.072, line=.030, line_open=.018, tache=1, muzzle=.030, apple=.024, ear_len=.42, ear_w=.19, ear_up=6., ear_back=14., ear_z=-.05, brow_z=.205, brow_x=.190, open=.80, lid=48., blush=1.2)}, 'milk', 'teal'); H = c.HH; hz = c.hz
    wh = (.83, .82, .80); m = K.soft_hair('hair', wh, (.95, .94, .92), lines=6, rough=.80, spec=.10, sheen=.45); wd = lambda n, l=.009: dict(mat=PP._once('snowfur', snow_fur), count=n, length=l, width=.0020, curl=1., lift=.45)
    coat = B.cloth('coat', (.022, .066, .135), 'wool'); rust = B.cloth('rust', (.46, .075, .020), 'velvet'); w = hz + .085; t = B.garment(c, 'coat', [('wrist', -.020), ('hem', .050), ('neck', .010)], .014, coat, loosen=10, folds=.003, push=puffed(c, 'arm', .010, .82, .24)); iron(c, t); tr = legs(c, B.cloth('trousers', (.17, .16, .165), 'corduroy'), 'ankle', -.012, up=.06, offset=.009); sk = skirt(c, 'coattails', w, hz - .092, .30, .017, waves=.007, n_waves=8, mat=coat, over=t)
    K.fluff(c, 'hemfur', sk.loops['hem'], .018, along=.004, down=wd(4000)); [K.fluff(c, 'cuff' + x, t.loops['wrist.' + x], .0175, along=.010, down=wd(1300)) for x in 'LR']; B.trim(c, 'collar', t.loops['neck'], .022, .011, rust, 'band', along=.006)
    belt = B.trim(c, 'belt', B.ring(c, sk, z=w - .022), .0165, .007, LEATHER((.13, .050, .020), 'belt'), 'band', lift=.002); buckle(c, 'buckle', 0, w - .022, .054, .052, .0050, (belt, sk), GOLD()); f = Front(t, sk); k = Kit(c, 'back'); h = f.at(0, w - .022, True); [k.add(*ball(h[0] + [x, .006, .014], .010, 14), GOLD(), over=t) for x in (.022, -.022)]; k.done()
    sh = K.boots(c, 'shoes', B.leather('shoe', (.19, .070, .026), .40), LEATHER((.06, .028, .014), 'sole2'), shaft=.012, curl=.85, toe=.98); k = Kit(c, 'toes'); [pp for pp in (k.add(*ball(sh.tips[x], .0125, 14), rust, 'foot.' + x) for x in 'LR')]; k.done()
    ha = K.soft_hat(c, c.sk, B.cloth('hat', (.66, .285, .030), 'felt', scale=1.4), [(0, .03, .50, .430), (.015, .055, .67, .315), (.035, .08, .85, .215), (.035, .10, 1.00, .138), (-.010, .13, 1.115, .084), (-.085, .16, 1.17, .048)], z=.262, tilt=14, gap=.070, folds=.05, seed=2); K.fluff(c, 'brim', ha.brim, .034, along=.014, down=wd(7000)); band = PP._head_shell(c, ha.P, ha.F); K.cloud(c, 'tip', ha.tip[0] + ha.tip[1] * .012, .030, K.wool_mat(), lumps=30, size=.45, depth=.24, n=48, down=wd(1600))
    K.hair_shell(c, 'hair', {0: 44, 40: 36, 58: 20, 74: 2, 90: -4, 108: -32, 135: -46, 180: -50}, m, .055, grooves=20, depth=.5, scallop=4)
    L = [spots(c, (sg * 156, -14, -.030), (sg * 158, -46, .070), (sg * 163, -64, .112), (sg * 168, -77, .090)) for sg in (1, -1)] + [spots(c, (a, 14, .0), (a + e * .3, -12, .045), (a + e * .7, -38, .080), (a + e, -58, .100)) for a, e in ((119, -8), (145, -9), (169, -6), (-166, 7), (-142, 9), (-119, 8))] + [spots(c, (180, 8, -.020), (180, -20, .020), (180, -46, .060), (180, -66, .092))] + [spots(c, (sg * 72, 40, .02), (sg * 76, 26, .05), (sg * 77, 12, .05), (sg * 74, 2, .04)) for sg in (1, -1)] + [spots(c, (sg * 96, 13, -.012), (sg * 94, -3, .020), (sg * 91, -18, .030), (sg * 89, -32, .020)) for sg in (1, -1)]; K.clumps(c, 'locks', L, np.array([.125, .125, .120, .140, .142, .142, .140, .120, .120, .070, .070, .070, .070]) * H, m, flat=[.42] * 9 + [.60] * 4, root=.75, tip=1.8)
    long_beard(c, m); K.brows(c, m, .052, .112, tilt=6., arch=.034, flat=.80); K.lash_line(c, CLASH(), .050); return finish(c, t, tr, sh)


# ---------------------------------------------------------------- holly

def plait(c, name, pts, r, mat, n=9, W=None, out=None):
    """a fat cute plait: soft lobes that lie over each other from left and right along a curve; rigid with the head"""
    C = spline(pts, 200); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; at = lambda q: np.stack([np.interp(q, s / s[-1], C[:, i]) for i in range(3)], -1); mid = C.mean(0) if out is None else out; T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; tn = lambda q: np.stack([np.interp(q, s / s[-1], T[:, i]) for i in range(3)], -1); L, R, U = [], [], []
    for i in range(2 * n):
        q = (i + .2) / (2 * n + .6); d = 1.9 / (2 * n); sg = 1 if i % 2 else -1; f = 1 - .22 * abs(2 * q - 1) ** 2; o = np.array(mid, float); S = np.cross(tn(q), o); S /= np.linalg.norm(S)
        L.append([at(max(0, q - d * .55)) + S * sg * r * .30, at(q) + S * sg * r * .62, at(min(1, q + d * .55)) + S * sg * r * .46, at(min(1, q + d * 1.15)) - S * sg * r * .16]); R.append(r * .66 * f); U.append(o)
    K.clumps(c, name, L, R, mat, flat=.95, root=.62, belly=.45, tip=2.0, sides=16, n=16, up=np.array(U)); k = Kit(c, name + '_core'); k.add(*tube(C[4:-4], r * .62, 12), mat, 'head'); k.done(); return C


def ribbon_bow(k, c, at, n, size, mat, up=(0, 0, 1)):
    """a soft bow with two short ends, facing along n"""
    M = PP.frame(n); X, Y, Z = M[:, 0], M[:, 1], M[:, 2]; at = np.array(at)
    for sg in (1, -1):
        t = np.linspace(0, 1, 12); k.add(*tube([at + X * sg * q * size * 1.15 + Y * size * .22 * math.sin(q * 2.2) + Z * size * .20 * math.sin(q * 3.1) for q in t], size * (.20 + .40 * np.sin(np.minimum(1, t * 1.12) * math.pi / 1.65)) * np.where(t > .97, .8, 1), 14, flat=.42, up=Z), mat, 'head')
        k.add(*tube([at + X * sg * q * size * .62 - Y * q * size * 1.05 + Z * size * .10 for q in np.linspace(0, 1, 7)], size * np.array([.12, .17, .20, .22, .235, .25, .24]), 12, flat=.34, up=Z), mat, 'head')
    k.add(*ball(at + Z * size * .14, size * .27, 14), mat, 'head')


def holly_elf():
    """the strong one: honey-blonde plaits looped up behind the ears with red bows, a green tunic with a red pointed collar and bells, striped stockings, holly on her hat"""
    hc = (.64, .265, .050); PP._once('leaf', lambda: B.simple('leaf', (.010, .085, .030), .55, coat=.15)); c = kid('holly', dict(height=1.17, hip=.240, belly_w=.142, belly_d=.124, chest=.86, shoulder_x=.100, arm_r=.043, wrist_r=.0285, leg_r=.060, shin_r=.047), {**K.HEADS['pear'], **dict(w=1.06, skull=.97, cheek=.300, cheek_x=.232, cheek_z=-.205, chin=.205, eye_x=.204, eye_r=.154, nose=.050, nose_w=1.25, mouth_w=.166, mouth_curve=.068, ear_len=.28, ear_up=26., brow_z=.188, blush=1.25)}, 'rosy', 'blue', scalp=tuple(v * .75 for v in hc)); H = c.HH; hz = c.hz; m = K.soft_hair('hair', hc, (.86, .43, .115), lines=6, rough=.66, spec=.14, sheen=.30)
    gr = B.cloth('tunic', (.022, .185, .060), 'felt'); rd = B.cloth('red', RED, 'felt'); w = hz + .090; t = B.garment(c, 'tunic', [('wrist', -.014), ('hem', .050), ('neck', .006)], .013, gr, loosen=9, folds=.002, push=puffed(c, 'arm', .010, .78, .24)); iron(c, t); sk = skirt(c, 'tunicskirt', w, hz - .055, .42, .016, waves=.010, n_waves=9, mat=gr, over=t)
    B.trim(c, 'hemband', sk.loops['hem'], .013, .006, rd, 'band', along=.010); points_collar(c, 'collar', t.loops['neck'], rd, (t,), .082, 7, bells=.0095, thick=.006); B.trim(c, 'neckroll', t.loops['neck'], .015, .010, rd, 'tube', along=.004)
    for x in 'LR': B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .019, .008, rd, 'band', along=.012)
    belt = B.trim(c, 'belt', B.ring(c, sk, z=w - .020), .0165, .007, LEATHER((.055, .024, .014), 'belt'), 'band', lift=.002); buckle(c, 'buckle', 0, w - .020, .052, .050, .0048, (belt, sk), GOLD())
    ti = tights(c, B.cloth('tights', RED, 'knit', CREAM, stripes=.0165), top=('waist', .045)); sh = K.boots(c, 'shoes', rd, LEATHER(), shaft=.016, curl=.9, toe=1.); k = Kit(c, 'toebells'); [bell(k, sh.tips[x] + [0, -.004, .010], .0135, GOLD(), INK(), 'foot.' + x) for x in 'LR']; k.done(); [B.trim(c, 'shoetop' + x, sh.loops['ankle.' + x], .011, .008, gr, 'band', along=-.004) for x in 'LR']
    h = K.soft_hat(c, c.sk, gr, [(0, .03, .50, .44), (-.02, .06, .66, .300), (-.09, .10, .80, .190), (-.20, .13, .87, .115), (-.32, .14, .84, .068), (-.40, .14, .74, .034)], z=.280, tilt=16, gap=.070, seed=4); B.trim(c, 'brim', h.brim, .027, .018, rd, 'tube', along=.012); k = Kit(c, 'hatbits'); bell(k, h.tip[0] + h.tip[1] * .022, .027, GOLD(), INK()); q = h.brim.P[np.argmin(np.abs(np.degrees(np.arctan2(h.brim.P[:, 0], -(h.brim.P[:, 1] - c.sk.ctr[1]))) - 40))]; n = (q - c.sk.ctr) * [1, 1, .15]; n = n / np.linalg.norm(n); PP.holly(k, q + n * .013 + [0, 0, .012], n + [0, 0, .25], .150 * H); k.done()
    ties = [(122, -4), (-122, -4)]; line = {0: 47, 18: 42, 38: 32, 55: 19, 70: 5, 82: -4, 95: -24, 110: -38, 135: -46, 160: -49, 180: -49}; K.hair_shell(c, 'hair', line, m, .056, grooves=20, depth=.46, centre=ties, part=0, scallop=1., edge=4.); c.paint(scalp_shade(c, line))
    L, R = [], []
    for sg in (1, -1): L += [spots(c, (sg * 2, 58, .0), (sg * 17, 47, .042), (sg * 38, 35, .046), (sg * 60, 19, .042), (sg * 78, 8, .026)), spots(c, (sg * 4, 66, .0), (sg * 28, 55, .050), (sg * 58, 40, .056), (sg * 86, 19, .050), (sg * 108, 2, .040))]; R += [.082, .100]
    back = [((176, 13), (158, 5), (138, 0), (121, -4)), ((178, -5), (163, -12), (143, -14), (123, -10)), ((178, -24), (164, -30), (145, -29), (124, -17)), ((177, -42), (163, -48), (144, -44), (122, -27))]
    for sg in (1, -1): L += [spots(c, *[(sg * az, el, l) for (az, el), l in zip(q, (.030, .052 + .006 * j, .062 + .006 * j, .050))]) for j, q in enumerate(back)]; R += [.102, .112, .116, .104]
    K.clumps(c, 'forelocks', [spots(c, (sg * 60, 27, .015), (sg * 73, 12, .042), (sg * 83, -3, .044), (sg * 89, -19, .022)) for sg in (1, -1)], .080 * H, m, flat=.46, root=.70, tip=3.2)          # down past the front of the ear
    K.clumps(c, 'sweeps', L, np.array(R) * H, m, flat=.40, root=.72, tip=1.8); k = Kit(c, 'bows'); rib = B.cloth('ribbon', RED, 'velvet')
    for x, sg in (('L', 1), ('R', -1)):
        s0 = K.spot(c, sg * 116, -9, .045); u = K.ball_dir(sg * 104, 0) ; e = np.array([sg * .72, -.70, 0]); out = np.cross(e, [0, 0, 1.]); out = out / np.linalg.norm(out) * np.sign(out @ [sg, 0, 0] or 1); a = np.radians(np.linspace(100, -250, 9)); R0 = .150 * H; ctr = s0 + np.array([sg * .115, .02, -.150]) * H
        pts = [s0 + np.array([-sg * .03, 0, .01]) * H, *[ctr + np.array([sg * math.cos(b) * R0 * .80, -math.cos(b) * R0 * .55, math.sin(b) * R0 * 1.25]) for b in np.radians([125, 60, 0, -60, -120, -175])], s0 + np.array([sg * .010, -.02, -.055]) * H]; plait(c, 'plait' + x, pts, .078 * H, m, 7, out=np.array([sg * .56, -.83, .0])); ribbon_bow(k, c, s0 + np.array([sg * .070, -.115, -.015]) * H, [sg * .45, -1, .1], .105 * H, rib)
    k.done(); K.brows(c, K.soft_hair('brow', tuple(v * .62 for v in hc), tuple(v * .8 for v in hc), lines=4, rough=.7, spec=.12), .032, .096, tilt=5., arch=.022, flat=.62); K.lash_line(c, CLASH(), .064, flicks=2); return finish(c, t, sh, ti)


# ---------------------------------------------------------------- clove

def round_glasses(c, mat, size=1.16, wire=.0135, out=.055):
    """big round spectacles before the eyes; the sides go into the hair. No lenses: whatever they mirrored lay over the eyes"""
    H = c.HH; k = Kit(c, 'glasses'); a = np.linspace(0, 2 * math.pi, 56, endpoint=False); inner, outer = {}, {}; r = c.head.f['eye_r']
    for x, sg in (('L', 1), ('R', -1)):
        e, X, Fw, Z = c.head.eyes[x]; X = np.array([math.cos(sg * .13), math.sin(sg * .13), 0]); Z = np.array([0, 0, 1.]); N = np.cross(X, Z); N = N * (1 if N[1] < 0 else -1); L = e + N * (r + out) + size * r * (np.cos(a)[:, None] * X + np.sin(a)[:, None] * Z); L = c.put(L); k.add(*tube(L, wire * H, 10, True), mat, 'head'); inner[x] = L[np.argmin(np.abs(L[:, 0]) - .25 * L[:, 2])]; o = L[np.argmax(np.abs(L[:, 0]) + .35 * L[:, 2])]
        k.add(*tube(spline([o, K.spot(c, sg * 57, 3, .050), K.spot(c, sg * 66, 3, .025), K.spot(c, sg * 78, 3, .015)], 24), wire * .85 * H, 8), mat, 'head')
    p, q = inner['L'], inner['R']; k.add(*tube(spline([p, (p + q) / 2 + np.array([0, -.012, .018]) * H, q], 16), wire * H, 8), mat, 'head'); obs = k.done()
    for o in obs: o.visible_shadow = False              # its shadow looked like dirt on the cheeks
    return obs


def soft_beret(c, mat):
    """a big felt beret: a soft round cushion pulled to one side, with its little stalk"""
    H = c.HH; sk = c.sk; n = 72; br = sk.outline(n, 19, c.D.C[2] + .310 * H, .092 * H); c0 = br.mean(0); up = np.array([0, math.sin(math.radians(19)), math.cos(math.radians(19))]); d = br - c0
    pr = np.array([(1., 0), (1.03, .012), (1.15, .035), (1.27, .075), (1.33, .125), (1.33, .175), (1.26, .225), (1.13, .262), (.95, .290), (.72, .310), (.48, .322), (.24, .328), (.05, .330)]); q = spline(np.c_[pr, 0 * pr[:, 0]], 40)[:, :2]; P = np.concatenate([c0 + d * w + up * h * H + (np.array([.20, .05, 0]) * h + np.array([0, 0, -.20]) * (d[:, :1] * w / H) * min(1, h / .10)) * H * min(1, h / .02) for w, h in q])
    F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(len(q) - 1) for j in range(n)] + [[(len(q) - 1) * n + j for j in range(n)]]; P[n:] = sk.out(P[n:], .075 * H); s = PP._head_shell(c, P, F); s.smooth(5, .5, pin_edges=True)
    if np.einsum('ij,ij->', s.normals(), s.P - s.P.mean(0)) < 0: s.F = [f[::-1] for f in s.F]
    s.obj = B.make_object(c, 'beret', s.P, s.F, W=s.W, mat=mat, uv=np.concatenate([s.P[f][:, :2] for f in s.F])); B.trim(c, 'beretband', B.Loop(br, s.normals()[:n], s.B[:n], s.W[:n]), .016, .010, mat, 'tube', along=.002); k = Kit(c, 'stalk'); q = s.P[-n:].mean(0); k.add(*tube([q - [0, 0, .010], q + [0, 0, .014], q + [.004, -.002, .028]], [.0095, .0070, .0064], 12), mat, 'head'); k.done(); return s


# slim(): the same as in people_b.py
def slim(c, g, z, k=.55):
    """the legs of tights are drawn thinner above height z, where a skirt hides them: bent knees would push through the cloth"""
    P = g.P; t = smoothstep(z - .030, z + .010, P[:, 2]) * (1 - k); d = np.zeros_like(P); a, b, e = c.j('upperleg01.L'), c.j('lowerleg01.L'), c.j('foot.L')
    for sg in (1, -1):
        zz = [e[2], b[2], a[2]]; m = P[:, 0] * sg > 0; C = np.stack([sg * np.interp(P[:, 2], zz, [e[0], b[0], a[0]]), np.interp(P[:, 2], zz, [e[1], b[1], a[1]])], 1); d[m, :2] = ((C - P[:, :2]) * t[:, None])[m]
    g.P = P + d; me = g.obj.data
    for q in ([me.vertices] + [x.data for x in (me.shape_keys.key_blocks if me.shape_keys else [])]): f = np.zeros(3 * len(P), np.float32); q.foreach_get('co', f); q.foreach_set('co', (f + d.ravel()).astype(np.float32))
    me.update(); return g


def seated(c, W):
    """how points with these weights stand when the thighs are lifted by 88 degrees, as in base.sit_drape(): matrices K and the point h they turn about, seated = K (rest - h) + h"""
    b = B.base(); W = W / W.sum(1, keepdims=True); w = W[:, sorted({i for x in 'LR' for i in B._desc(b, 'upperleg01.' + x)})].sum(1); t = math.radians(88); R = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]]); A = np.asarray(c.arm.data.bones['upperleg01.L'].matrix_local)[:3, :3]; return w[:, None, None] * (A @ R @ A.T) + (1 - w)[:, None, None] * np.eye(3), c.j('upperleg01.L') * [0, 1, 1]


def sit_key(s, K_, h, Y):
    """gives a garment and its loops the shape `sit` that puts it at Y when seated"""
    from scipy.spatial import cKDTree
    s.sit = np.linalg.solve(K_, (Y - h)[..., None])[..., 0] + h; k = s.obj.data.shape_keys; q = k.key_blocks.get('sit') if k else None
    if q: q.data.foreach_set('co', s.sit.astype(np.float32).ravel())
    else: B._sit_key(s.obj, s.P, s.sit)
    t = cKDTree(s.P)
    for l in s.loops.values(): l.sit = (s.sit - s.P)[t.query(l.P)[1]]


def lap(c, s, top, na=96, nz=26, wide=.034, front=.056, drop=.064):
    """how a short full skirt s and the cardigan `top` over it lie on a seated person (shape `sit`). The cardigan's hem slides up the belly and rests on the lap; the skirt comes out under it, lies flat over both thighs, goes over a round edge at the knees and hips and
    hangs straight down; behind it falls onto the seat. Every column of cloth keeps its place, so that ribs run straight. wide, front: how far the edge lies outside of hips and knees; drop: how far it hangs below the thighs' middle (metres at a height of 1.12)"""
    from scipy.interpolate import griddata
    b = B.base(); u = c.height / 1.12; hip, kn = c.j('upperleg01.L'), c.j('lowerleg01.L'); n0 = na * nz; th = c.P[:b.nbody][c.W[:b.nbody, b.idx['upperleg01.L']] + c.W[:b.nbody, b.idx['upperleg02.L']] > .8]; r0 = np.percentile(np.linalg.norm((th - hip)[:, :2], axis=1), 85); T = np.linalg.norm(kn - hip); G = s.P[:n0].reshape(nz, na, 3); a = np.linspace(-math.pi, math.pi, na, endpoint=False); sa, ca = np.sin(a), -np.cos(a); cy = G[0, :, 1].mean(); zt = hip[2] + r0 + .010 * u
    # the cardigan
    W = np.asarray(top.B @ c.W) if getattr(top, 'W', None) is None else top.W; K_, h = seated(c, W); Q = np.einsum('nij,nj->ni', K_, top.P - h) + h; arm = W[:, sorted({i for x in 'LR' for i in B._desc(b, 'upperarm01.' + x)})].sum(1) / W.sum(1); m = (arm < .2) & (Q[:, 2] < zt + .16 * u); az = np.arctan2(Q[:, 0], -(Q[:, 1] - cy)); r = np.hypot(Q[:, 0], Q[:, 1] - cy)
    F = np.concatenate([np.stack([az[m] + k, (Q[m, 2] - zt) * 12, r[m]], 1) for k in (-2 * math.pi, 0, 2 * math.pi)]); out = lambda A, z: griddata(F[:, :2], F[:, 2], np.stack([A, (z - zt) * 12 + 0 * A], 1), method='linear', fill_value=np.median(r[m]))
    low = np.array([Q[m & (np.abs((az - x + math.pi) % (2 * math.pi) - math.pi) < .16), 2].min() for x in a]); low = np.convolve(np.r_[low[-4:], low, low[:4]], np.ones(9) / 9, 'valid'); lo = np.interp(az, np.r_[a - 2 * math.pi, a, a + 2 * math.pi], np.tile(low, 3)); hem = zt + .015 * u; hi = zt + .075 * u
    q = m & (Q[:, 2] < hi); z = hem + (Q[:, 2] - lo) / (hi - lo) * (hi - hem); Y = Q.copy(); rr = np.maximum(out(az[q], z[q]), r[q] - .012 * u) + .003 * u; Y[q] = np.stack([np.sin(az[q]) * rr, cy - np.cos(az[q]) * rr, z[q]], 1); t = smoothstep(hi, hi - .02 * u, Q[:, 2])[:, None] * q[:, None]; sit_key(top, K_, h, Q * (1 - t) + Y * t)
    # the skirt
    R0 = out(a, hem + .004 * u) - .010 * u; top_ = np.stack([sa * R0, cy + ca * R0], 1); ex = max(abs(kn[0]), abs(hip[0])) + r0 + wide * u; yf, yb = hip[1] - T - front * u, max(G[0, :, 1].max() + .012 * u, hip[1] + r0 + .010 * u); ey, ry = (yf + yb) / 2, (yb - yf) / 2; p = 4.; k = (np.abs(sa) ** p + np.abs(ca) ** p) ** (-1 / p); E = np.stack([ex * k * sa, ey + ry * k * ca], 1)          # the edge seen from above: a rounded square
    zb = hip[2] - drop * u; X = np.zeros_like(G); o = np.linspace(0, 1, nz); rd = .030 * u
    for j in range(na):
        d = E[j] - top_[j]; L = np.linalg.norm(d); d = d / max(L, 1e-6); n = max(L - rd, .3 * L); f = np.linspace(0, math.pi / 2, 9); path = np.array([[0, hem], [.10 * n, zt + .003 * u], [.5 * n, zt + .001 * u]] + [[n + (L - n) * math.sin(x), zt - rd * (1 - math.cos(x))] for x in f] + [[L + .004 * u, (zt + zb) / 2], [L + .010 * u, zb]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; X[:, j, :2] = top_[j] + np.interp(o * l[-1], l, path[:, 0])[:, None] * d; X[:, j, 2] = np.interp(o * l[-1], l, path[:, 1])
    C = B._smoother(B._grid_adj(nz, na)); X = X.reshape(-1, 3); pin = np.arange(n0) < na
    for _ in range(3): X = np.where(pin[:, None], X, .5 * X + .5 * (C @ X))
    rad = np.linalg.norm(G[..., :2] - G[..., :2].mean(1, keepdims=True), axis=2); wav = rad - np.stack([np.convolve(np.r_[g[-6:], g, g[:6]], np.ones(13) / 13, 'valid') for g in rad]); X = X + .6 * (wav[..., None] * np.stack([sa, ca, 0 * sa], 1)[None] * smoothstep(.2, .7, o)[:, None, None]).reshape(-1, 3)          # its soft waves stay
    from scipy.spatial import cKDTree
    j = cKDTree(s.P[:n0]).query(s.P[n0:])[1]; K_, h = seated(c, s.W); sit_key(s, K_, h, np.concatenate([X, X[j] + (s.P[n0:] - s.P[:n0][j]) * [.6, .6, 1.]])); return s


def clove():
    """a neat black bob with a fringe, a red beret, large round red spectacles, a plum cardigan over a mustard frock"""
    hc = (.013, .011, .016); c = kid('clove', dict(height=1.09, hip=.232, belly_w=.130, belly_d=.118, leg_r=.051), {**K.HEADS['heart'], **dict(w=1.07, cheek=.258, cheek_x=.216, cheek_z=-.165, chin=.188, eye_x=.212, eye_r=.156, nose=.040, mouth_w=.138, mouth_z=-.288, mouth_curve=.060, ear_len=.30, ear_up=16., brow_z=.172)}, 'honey', 'brown', scalp=hc); H = c.HH; hz = c.hz; m = K.soft_hair('hair', hc, (.040, .036, .058), lines=6, rough=.48, spec=.28, sheen=.10)
    mus = B.cloth('frock', MUSTARD, 'corduroy'); w = hz + .057; t = B.garment(c, 'frock', [('wrist', -.030), ('hem', .034), ('neck', .004)], .009, mus, loosen=8); sk = skirt(c, 'frockskirt', w, hz - .070, .46, .018, waves=.009, n_waves=9, mat=mus, over=t); pl = B.cloth('cardi', (.200, .028, .135), 'knit', scale=1.15); pr = B.cloth('cardirib', (.29, .048, .205), 'rib'); cd = B.garment(c, 'cardigan', [('wrist', -.012), ('hem', .046), ('vneck', (.105, .046))], .015, pl, loosen=9, over=[t, sk], folds=.0015, push=puffed(c, 'arm', .006, .80, .24)); iron(c, cd); lap(c, sk, cd)
    for x in 'LR': B.trim(c, 'cuff' + x, cd.loops['wrist.' + x], .015, .007, pr, 'band', along=.010)
    B.trim(c, 'cardihem', cd.loops['hem'], .012, .010, pr, 'band', along=-.004); B.trim(c, 'cardineck', cd.loops['neck'], .010, .006, pr, 'band', along=.006); placket(c, cd, pr, hz + .058, cd.loops['neck'].P[:, 2].min() - .002, .024); buttons(c, 'buttons', np.linspace(hz + .078, cd.loops['neck'].P[:, 2].min() - .018, 3), (cd,), B.simple('btn', (.80, .56, .16), .3, coat=.6), .0125)
    cream = B.cloth('collar', CREAM, 'cotton'); l = t.loops['neck']; B.trim(c, 'collar', l, .013, .009, cream, 'band', along=.004)
    points_collar(c, 'roundcollar', l, cream, (cd, t), .062, 2, zig=.16, phase=.5, lift=.007, thick=.006)                          # a clean round collar, its two halves meeting in front
    ti = slim(c, tights(c, B.cloth('tights', RUST, 'rib', scale=.8), top=('waist', .045)), hz - .045); bt = K.boots(c, 'boots', B.leather('boot', (.20, .030, .022), .32), B.leather('sole', (.10, .05, .028)), shaft=.034, toe=.98); [B.trim(c, 'boottop' + x, bt.loops['ankle.' + x], .010, .007, B.cloth('sockroll', MUSTARD, 'rib'), 'tube', along=-.006) for x in 'LR']
    soft_beret(c, B.cloth('beret', (.52, .018, .024), 'wool'))
    line = {0: 36, 30: 34, 46: 28, 57: 10, 63: -12, 70: -28, 85: -36, 120: -44, 180: -47}; K.hair_shell(c, 'hair', line, m, .070, grooves=26, depth=.26, centre=(0, 84), scallop=2., edge=9., shape=lambda u: .030 * B.smoothstep(.35, -.45, u[:, 2]) * B.smoothstep(.55, .2, -u[:, 1])); c.paint(scalp_shade(c, {**line, 57: 16, 63: 4, 70: -10, 85: -20, 120: -36}))
    L = [spots(c, (a * .72, 60, .03), (a * .86, 46, .066), (a * .98, 33, .068), (a, e, .042)) for a, e in ((-37, 23), (-18.5, 25.5), (0, 26.5), (18.5, 25.5), (37, 23))]; R = [.112] * 5
    for sg in (1, -1): L += [spots(c, (sg * 52, 44, .02), (sg * 61, 18, .066), (sg * 63, -8, .072), (sg * 58, -30, .040))]; R += [.092]
    L += [spots(c, (a, 22, .03), (a, -6, .088), (a, -30, .108), (a, -49, .070)) for a in (112, 138, 163, -172, -146, -118)]; R += [.150] * 6; K.clumps(c, 'locks', L, np.array(R) * H, m, flat=[.36] * 5 + [.42] * 2 + [.36] * 6, root=.84, tip=4.2)
    K.brows(c, m, .020, .074, tilt=8., arch=.018); K.lash_line(c, CLASH(), .070); round_glasses(c, B.simple('redframe', (.60, .020, .022), .42, coat=.25)); return finish(c, cd, t, bt, ti)


BUILD = dict(nutmeg=nutmeg, birch=birch, holly=holly_elf, clove=clove)
