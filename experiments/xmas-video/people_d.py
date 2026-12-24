"""Three of the seven singing elves in the cute style: thistle, cocoa, maple. people.make() finds them here (BUILD)."""
import math
import numpy as np
import scipy.sparse as sp
import base as B
import cute as K
import people as P
from base import smoothstep


def _W(c, n, bone='head'): W = np.zeros((n, len(B.base().order)), np.float32); W[:, B.base().idx[bone]] = 1; return W


def plait(c, name, curves, r, mat, end=.62, wind=4.4, hang=None, n=64, sides=12, up=None):
    """fat soft three-strand plaits along curves (lists of points in metres), one mesh. They hang from the head; hang(points, s) -> (share, bone) hands them over to the body further down.
    Returns the curves' ends [(point, direction, radius, weights)]"""
    V, F, UV, tp, rn, gr, WW, ends = [], [], [], [], [], [], [], []; n0 = 0; a = np.linspace(0, 2 * math.pi, sides, endpoint=False); r = np.broadcast_to(r, (len(curves),))
    for k, pts in enumerate(curves):
        C = P.spline(pts, n * 4); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; s = np.linspace(0, 1, n); C = np.stack([np.interp(s * d[-1], d, C[:, i]) for i in range(3)], 1); T = K.unit(np.gradient(C, axis=0)); w = r[k] * (1 - (1 - end) * s ** 1.3) * (.55 + .45 * smoothstep(0, .12, s)); turns = max(1, round(d[-1] / (r[k] * wind) * 3) / 3)
        U = C - c.D.C if up is None else np.broadcast_to(np.array(up, float), C.shape); U = K.unit(U - T * (U * T).sum(1)[:, None])
        for _ in range(6): U = K.unit(np.pad(U, ((1, 1), (0, 0)), 'edge')[2:] + U + np.pad(U, ((1, 1), (0, 0)), 'edge')[:-2]); U = K.unit(U - T * (U * T).sum(1)[:, None])
        S = np.cross(T, U); W = _W(c, n)
        if hang: q, bone = hang(C, s); W = W * (1 - q)[:, None] + _W(c, n, bone) * q[:, None]
        for j in range(3):
            ph = 2 * math.pi * (j / 3 + turns * s); Q = C + (w * .56 * np.sin(ph))[:, None] * S + (w * .34 * np.sin(2 * ph))[:, None] * U; t = K.unit(np.gradient(Q, axis=0)); u = K.unit(U - t * (U * t).sum(1)[:, None]); v = np.cross(t, u); R = w * .60 * np.clip(1 - np.clip((s - .97) / .035, 0, 1) ** 2, .05, 1) ** .5
            X = Q[:, None] + R[:, None, None] * (np.cos(a)[None, :, None] * v[:, None] + .92 * np.sin(a)[None, :, None] * u[:, None]); V.append(X.reshape(-1, 3)); I = np.arange(n * sides).reshape(n, sides) + n0; F += np.stack([I[:-1], np.roll(I, -1, 1)[:-1], np.roll(I, -1, 1)[1:], I[1:]], -1).reshape(-1, 4).tolist() + [I[0][::-1].tolist(), I[-1].tolist()]
            ii, jj = np.repeat(np.arange(n - 1), sides), np.tile(np.arange(sides), n - 1); L = s * d[-1] / r[k] * .06; UV += [np.stack([np.stack([jj / sides, L[ii]], 1), np.stack([(jj + 1) / sides, L[ii]], 1), np.stack([(jj + 1) / sides, L[ii + 1]], 1), np.stack([jj / sides, L[ii + 1]], 1)], 1).reshape(-1, 2), np.zeros((2 * sides, 2))]
            tp.append(np.repeat(s * .7, sides)); rn.append(np.full(n * sides, (.31 * j + .17 * k) % 1)); depth = ((X - C[:, None]) ** 2).sum(2) ** .5 / w[:, None]; gr.append(np.clip(1.15 - 1.35 * depth, 0, 1).ravel()); WW.append(np.repeat(W, sides, 0)); n0 += n * sides
        ends.append((C[-1], T[-1], w[-1], W[-1]))
    X = np.concatenate(V); B.make_object(c, name, X, K._facing(X, F, V), W=np.concatenate(WW), mat=mat, uv=np.concatenate(UV), attrs={'tip': np.concatenate(tp), 'rnd': np.concatenate(rn), 'groove': np.concatenate(gr)}); return ends


def solid(c, name, parts, mat):
    """[(points, faces, weights of one point)] as one mesh"""
    n = 0; F = []
    for X, f, _ in parts: F += [[int(v) + n for v in q] for q in f]; n += len(X)
    return B.make_object(c, name, np.concatenate([q[0] for q in parts]), F, W=np.concatenate([np.repeat(np.asarray(w)[None], len(X), 0) for X, _, w in parts]), mat=mat)


def oval(side, front, back):
    """the flare of a skirt, narrow at the sides where the arms hang down, wide in front for the knees (for B.skirt's 96 directions)"""
    q = np.cos(np.linspace(-math.pi, math.pi, 96, endpoint=False)); return side + np.where(q > 0, front - side, back - side) * q ** 2


def frock(c, mat, w, hem, flare, waves=.006, n_waves=8, offset=.012, neck=.004, wrist=-.012, push=None, name='dress', loosen=8, over=None):
    """a frock without a gap at the waist: the bodice runs on under the skirt, the skirt lies tight on it. w: height of the waist, hem: of the hem (metres) -> bodice, skirt"""
    t = B.garment(c, name, [('wrist', wrist), ('hem', w - c.hz - .045), ('neck', neck)], offset, mat, loosen=loosen, folds=.0018, push=push); return t, P.skirt(c, name + '_skirt', w, hem, flare, .004, waves=waves, n_waves=n_waves, mat=mat, over=t)


def dots(c, name, pts, r, mat):
    """flat round spots on the face, (x, z) in head heights, moving with the skin"""
    Ps, F = [], []; a = np.linspace(0, 2 * math.pi, 14, endpoint=False)
    for i, (x, z) in enumerate(pts): q = np.concatenate([[[x, z]], np.stack([x + r * np.cos(a), z + r * np.sin(a)], 1)]); Ps.append(K.face_spot(c, q[:, 0], q[:, 1], .0014)); F += [[i * 15, i * 15 + 1 + j, i * 15 + 1 + (j + 1) % 14] for j in range(14)]
    X = np.concatenate(Ps); N = B.normals(X, F); F = F if N[0][1] < 0 else [f[::-1] for f in F]; return B.make_object(c, name, X, F, B=K.skin_rows(c, X[::15])[np.repeat(np.arange(len(pts)), 15)], mat=mat)


def paler(c, col, grow=1., cheeks=0.):
    """dark skin a little lighter round the mouth (and on the cheeks), so that the smile reads from far away: `col` in the patch that every cute head has there"""
    m = c.body.data.materials[0]; nt = m.node_tree; a = next(n for n in nt.nodes if n.type == 'ATTRIBUTE' and n.attribute_name == 'pale'); mix = next(l.to_node for l in nt.links if l.from_node == a); mix.inputs[7].default_value = (*col, 1.)
    d = c.body.data.attributes['pale'].data; v = np.zeros(len(d), np.float32); d.foreach_get('value', v); f = c.head.f; P = (c.P[c._skin_id] - c.D.C) / c.k; front = P[:, 1] < 0; q = (P - c.head.front(np.array([[0, f['mouth_z'] - .012]]))[0]) / (np.array([.235, .20, .135]) * grow); w = np.exp(-(np.abs(q) ** 2.6).sum(1))
    for sg in (1, -1): w = np.maximum(w, cheeks * np.exp(-(((P - c.head.front(np.array([[sg * .29, -.17]]))[0]) / [.15, .2, .12]) ** 2).sum(1)))
    ins = np.zeros(len(d), np.float32); c.body.data.attributes['inside'].data.foreach_get('value', ins); hd = np.linalg.norm(P, axis=1) < .72; d.foreach_set('value', np.where(front & hd & (ins < .05), np.maximum(v, w), v).astype(np.float32))


def off_ears(c, f):
    """a mask for Character.paint() without the ears: hair colour on them looks like soot"""
    m = np.ones(len(c.P)); [np.put(m, c.first + np.asarray(c.hmesh.ear[x][0]), 0) for x in 'LR']; return lambda P: f(P) * m[c._skin_id]


def ease_weights(c, sh, rows, m=128, times=60, keep=2):
    """the weights of a points_collar() melted along and across the cloth, so that it bends in a curve over a lowered or lifted arm and not in a step; the first `keep` rows stay with the neck"""
    A = B._smoother(B._grid_adj(rows, m)); W0 = sh.W[:rows * m].astype(float); t = np.repeat(smoothstep(keep - 1, keep + 4, np.arange(rows)), m)[:, None]; W = W0.copy()
    for _ in range(times): W = W0 * (1 - t) + (A @ W) * t
    sh.W = np.concatenate([W, W]).astype(np.float32); sh.obj.vertex_groups.clear(); B.set_weights(sh.obj, sh.W, B.base().order); return sh


def knot(c, name, at, size, mat, over, folds=5, turn=8.):
    """the knot of a scarf: a soft cushion with folds running over it from top to bottom, in the scarf's own stripes and stitches (UVs in metres). size: half width, depth, height"""
    n, m = 60, 26; t, a = np.meshgrid(np.linspace(.03, math.pi - .03, m), np.linspace(0, 2 * math.pi, n, endpoint=False), indexing='ij'); z = np.cos(t); s = np.sin(t) ** .72; g = np.abs(np.cos(folds * a + .35 * z)) ** .6; q = s * (1 - .15 * (1 - g)); X = np.stack([size[0] * q * np.sin(a), -size[1] * q * np.cos(a), size[2] * np.sign(z) * np.abs(z) ** .85], -1).reshape(-1, 3)
    e = math.radians(turn); X = X @ np.array([[math.cos(e), 0, math.sin(e)], [0, 1, 0], [-math.sin(e), 0, math.cos(e)]]) + at; F = [[i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n] for i in range(m - 1) for j in range(n)] + [list(range(n)), [(m - 1) * n + j for j in range(n)][::-1]]; N = B.normals(X, F); flip = ((X - at) * N).sum() < 0
    UV = lambda f: [((v % n + (n if v % n == 0 and max(w % n for w in f) == n - 1 else 0)) / n * .154, .010 + (v // n) / (m - 1) * size[2] * 2.6) for v in f]; F = [f[::-1] for f in F] if flip else F; uv = np.array([q for f in F for q in UV(f)]); j = ((over.P - at) ** 2).sum(1).argsort()[:6]; w = getattr(over, 'W', None); w = np.asarray(over.B[j] @ c.W) if w is None else w[j]
    return B.make_object(c, name, X, F, W=np.repeat(w.mean(0)[None], len(X), 0).astype(np.float32), mat=mat, uv=uv)


def earmuffs(c, band, wool, down, r=.168, az=92, el=-3, lift=.085):
    """two big woolly cushions over the ears (they hide the ears: a tip that looks out behind them reads as a thorn) and a padded band over the hair"""
    H = c.HH; q = np.linspace(-1, 1, 41); e = 90 - np.abs(q) * (90 - el - 8); C = np.stack([K.spot(c, az if v > 0 else -az, x, .068) for v, x in zip(q, e)]); C[20] = (C[19] + C[21]) / 2
    for _ in range(4): C[1:-1] = .5 * C[1:-1] + .25 * (C[2:] + C[:-2])
    k = P.Kit(c, 'muffband'); k.add(*P.tube(C, .034 * H, 14, flat=1.), band, 'head'); k.done()
    for x, sg in (('L', 1), ('R', -1)): u = K.ball_dir(sg * az, 0); a = K.spot(c, sg * az, el, lift); K.cloud(c, 'muff' + x, a, r * H, wool, lumps=30, size=.50, depth=.26, seed=2 + sg, squash=(.72, 1., 1.), down=down)


def thistle():
    """the smallest: a thistle flower of fat violet locks, long ears, plum tunic with leaves for a collar and a hem, odd striped tights, curly green shoes"""
    hc = (.150, .040, .300); tipc = (.62, .24, .70)
    c = P.kid('thistle', dict(height=1.05, head=.415, hip=.215, belly_w=.124, belly_d=.114, shoulder_x=.086, arm=.360), dict(K.HEADS['heart'], w=1.07, eye_r=.172, eye_x=.214, nose=.034, mouth_w=.136, mouth_z=-.284, chin=.188, chin_out=.034, cheek_z=-.160, ear_len=.40, ear_w=.18, ear_up=30., ear_back=30., brow_z=.200), 'milk', 'teal', scalp=tuple(v * .7 for v in hc)); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, tipc, lines=5, rough=.66, spec=.14, sheen=.35); plum = B.cloth('tunic', (.21, .024, .17), 'felt', scale=1.2); mo = B.cloth('moss', (.13, .24, .035), 'felt'); mo2 = B.cloth('moss2', (.060, .145, .028), 'felt')
    w = hz + .098; t, sk = frock(c, plum, w, hz - .022, .62, waves=.004, push=P.puffed(c, 'arm', .013, .78, .24)); P.points_hem(c, sk, mo, 11, .050, .006)
    P.points_collar(c, 'collar2', t.loops['neck'], mo2, (t,), .098, 8, phase=.5, lift=.004, thick=.005); P.points_collar(c, 'collar', t.loops['neck'], mo, (t,), .088, 8, lift=.010, thick=.006, bells=.0078); B.trim(c, 'neck', t.loops['neck'], .012, .009, mo, 'tube', along=.004)
    [B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .011, .008, mo, 'band', along=.007) for x in 'LR']; gold = B.cloth('cord', P.GOLDY, 'rib', scale=.6); B.trim(c, 'cord', B.ring(c, sk, z=w - .010), .0085, .008, gold, 'tube', lift=.002)
    ti = B.garment(c, 'tights', [('waist', .02), ('ankle', .02)], .0045, B.cloth('tights', (.40, .24, .60), 'knit', (.20, .035, .17), stripes=.017), loosen=2); P.odd(ti, B.cloth('oddtights', (.13, .24, .035), 'knit', P.CREAM, stripes=.017))
    sh = K.boots(c, 'shoes', mo2, P.LEATHER(), shaft=.020, curl=1., toe=.92); k = P.Kit(c, 'bits'); [P.bell(k, sh.tips[x] + [0, -.004, .010], .0125, P.GOLD(), P.INK(), 'foot.' + x) for x in 'LR']; k.done(); [B.trim(c, 'shoetop' + x, sh.loops['ankle.' + x], .010, .007, mo, 'band', along=-.004) for x in 'LR']
    # the flower: rows of fat locks that stand up and out, on a closed cap
    line = {0: 40.5, 25: 37.5, 45: 29, 62: 16, 76: 2, 88: 4, 98: -12, 112: -40, 135: -57, 180: -61}; K.hair_shell(c, 'hair', line, m, .055, grooves=18, depth=.40, centre=(0, 84), scallop=5, edge=4.); c.paint(off_ears(c, P.scalp_shade(c, {**line, 0: 44, 25: 41, 45: 33, 62: 20, 128: -52, 146: -89, 180: -89}, 1.5))); L, R, rng = [], [], np.random.RandomState(4)
    def lock(az, el, long, r, lift, lean=0.):
        u = K.ball_dir(az, el); a = K.spot(c, az, el, -.02); d = K.unit(u * [1, 1, .55] + np.array([lean, .10, lift])); q = long * H * (.92 + .16 * rng.rand()); L.append([a, a + (u * .55 + d * .45) * q * .36, a + (u * .30 + d * .70) * q * .70 + [0, 0, .01 * H], a + (u * .22 + d * .78) * q]); R.append(r)
    for el, n, long, r, lift, a0, a1 in ((84, 3, .42, .125, 1.3, 0, 360), (63, 7, .44, .135, .95, 0, 360), (43, 6, .40, .140, 1.00, 84, 276), (24, 7, .36, .138, .75, 90, 270)):
        full = a1 - a0 == 360
        for i in range(n): az = a0 + (a1 - a0) * ((i + .5) / n if full else i / (n - 1)); lock((az + 180) % 360 - 180, el + (3 if i % 2 else -3), long, r, lift)
    for sg in (1, -1): lock(sg * 57, 36, .36, .110, .95); L.append([K.spot(c, sg * q, el, l) for q, el, l in ((60, 28, .0), (69, 15, .046), (77, 2, .050), (81, -10, .030))]); R.append(.084)          # and a petal in front of the ear, over the cap's edge
    for row, (el, n, a0, a1, q) in enumerate(((16, 6, 100, 260, .150), (-13, 7, 104, 256, .140))):       # below that they lie over one another like tiles, the ends flicked out
        for i in range(n): az = a0 + (a1 - a0) * i / (n - 1); az = (az + 180) % 360 - 180; L.append([K.spot(c, az, el, .0), K.spot(c, az, el - 15, .055), K.spot(c, az, el - 29, .080), K.spot(c, az, el - 38 - 3 * (i % 2), .165)]); R.append(q)
    S = lambda *q: K.spot(c, *np.array(q, float).T); L += [S((16, 54, .0), (6, 48, .050), (-6, 40, .050), (-16, 33, .022)), S((24, 53, .0), (28, 45, .046), (36, 37, .044), (46, 32, .022)), S((-16, 52, .0), (-26, 45, .044), (-38, 37, .042), (-47, 29, .020))]; R += [.082, .076, .076]
    K.clumps(c, 'locks', L, np.array(R) * H, m, flat=.72, root=.80, belly=.34, tip=1.35)
    K.brows(c, K.soft_hair('brow', tuple(v * .8 for v in hc), hc, lines=4, rough=.7, spec=.12), .024, .082, tilt=10., arch=.022); K.lash_line(c, P.CLASH(), .066, flicks=2, flick=.22); dots(c, 'freckles', [(-.118, -.176), (-.092, -.146), (-.150, -.158), (.090, -.148), (.120, -.172), (.146, -.152)], .0068, B.simple('freckle', (.66, .17, .11), .6))
    return P.finish(c, t, sh, ti)


def cocoa():
    """the tallest: a curtain of fat plaits with gold beads, a cream cape with white fur and a star, a midnight-blue velvet frock (blue, because a brown one looked like bare arms) with a gold hem and sash"""
    hc = (.022, .012, .010); c = P.kid('cocoa', dict(height=1.17, head=.385, hip=.240, arm=.366), dict(K.HEADS['egg'], w=1.00, cheek=.262, eye_r=.153, eye_x=.198, nose=.049, nose_w=1.25, blush=.72, mouth_w=.164, mouth_curve=.066, line=.021, open=.94, ear_len=.35, ear_up=14., brow_z=.200), 'espresso', 'amber', scalp=hc); paler(c, (.330, .135, .066), 1.12, .45); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, (.060, .030, .020), lines=7, rough=.62, spec=.24, sheen=.14); vel = B.cloth('dress', (.018, .042, .185), 'velvet'); gd = B.cloth('gold', (.74, .40, .05), 'velvet'); cream = B.cloth('cape', (.80, .70, .52), 'felt'); wd = lambda n, l=.009: dict(mat=P.WHITEFUR(), count=n, length=l, width=.0020, curl=1., lift=.55)
    w = hz + .125; t, sk = frock(c, vel, w, hz - .064, oval(.21, .54, .38), waves=.006, push=P.puffed(c, 'arm', .010, .80, .24)); [B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .012, .008, cream, 'band', along=.008) for x in 'LR']; B.trim(c, 'hemband', sk.loops['hem'], .012, .006, gd, 'band', along=.012); B.trim(c, 'sash', B.ring(c, sk, z=w - .012), .013, .007, gd, 'band', lift=.001)
    cape = P.points_collar(c, 'cape', t.loops['neck'], cream, (t,), .135, 8, zig=0, drop=.80, lift=.013, thick=.006, rows=16); ease_weights(c, cape, 16); K.fluff(c, 'capefur', P.edge_loop(c, cape, 16), .019, down=wd(6000)); K.fluff(c, 'neckfur', t.loops['neck'], .019, along=.004, down=wd(2500))
    k = P.Kit(c, 'clasp'); f = P.Front(cape).at(0, t.loops['neck'].P[:, 2].min() - .040); P.star(k, f[0] + f[1] * .005, f[1], .028, B.simple('stargold', (.86, .50, .09), .34, metal=.35, coat=.4), None, over=cape); k.done()
    ti = B.garment(c, 'tights', [('waist', .02), ('ankle', .02)], .0045, B.cloth('tights', P.CREAM, 'rib', scale=.7), loosen=2); bt = K.boots(c, 'boots', B.leather('boot', (.110, .034, .016), .32), B.leather('sole', P.CREAM), shaft=.036); [K.fluff(c, 'boottop' + x, bt.loops['ankle.' + x], .015, along=-.002, down=wd(1200)) for x in 'LR']
    line = {0: 50, 18: 47, 38: 38, 55: 24, 70: 12, 90: 12, 106: -10, 128: -42, 155: -57, 180: -59}; K.hair_shell(c, 'hair', line, m, .044, grooves=26, depth=.55, centre=(180, 74), part=0, scallop=2., edge=3.); c.paint(off_ears(c, P.scalp_shade(c, line)))
    Q, R = [], []; ctr = c.D.C
    def fall(az, el, z, out, r):                   # from the cap down past the ear, hanging straight at `out` head heights from the axis, down to z
        u = K.ball_dir(az, 0); a = K.spot(c, az, el, .015); b = K.spot(c, az, el * .45, .055); e = lambda zz, o: ctr + (u * o + np.array([0, .02, zz])) * H; Q.append([a, b, e(-.18, out), e((z - .18) / 2, out + .01), e(z, out - .02)]); R.append(r)
    for az, z in ((114, -.57), (136, -.70), (158, -.78), (180, -.82), (-158, -.79), (-136, -.69), (-114, -.58)): fall(az, 20, z, .550, .090)
    for az, z in ((115, -.40), (133, -.47), (151, -.53), (170, -.57), (-170, -.56), (-151, -.54), (-133, -.46), (-115, -.41)): fall(az, 46, z, .660, .088)
    for sg in (1, -1): Q.append([K.spot(c, sg * 60, 33, .01), K.spot(c, sg * 70, 20, .045), K.spot(c, sg * 73, 0, .050), K.spot(c, sg * 72, -20, .045), K.spot(c, sg * 70, -34, .050)]); R.append(.060)
    for sg in (1, -1): Q.append([K.spot(c, sg * q, el, l) for q, el, l in ((2, 60, .015), (12, 55.5, .045), (30, 47, .048), (48, 36, .048), (64, 24, .046), (80, 17, .044), (98, 13, .030))]); R.append(.062)          # a crown of two plaits along the hairline
    E = plait(c, 'plaits', Q, np.array(R) * H, m); parts = []
    for p, d, r, W in E[:-2]:
        M = P.frame(d); X, F = P.ball(p, .052 * H, 16, (1, 1, .86), M=M); parts.append((X, F, W)); X, F = P.ball(p + d * .062 * H, .032 * H, 12, M=M); parts.append((X, F, W))
    solid(c, 'beads', parts, P.GOLD()); K.brows(c, m, .022, .088, tilt=7., arch=.024); K.lash_line(c, P.CLASH(), .070, flicks=2); return P.finish(c, t, bt, ti)


def maple():
    """a black side plait over the shoulder, fluffy white earmuffs, a maple-red coat with fur and a great striped scarf"""
    hc = (.020, .014, .016); c = P.kid('maple', dict(height=1.12, head=.40, belly_w=.140, belly_d=.126), dict(K.HEADS['pear'], cheek=.305, eye_r=.156, eye_x=.202, nose=.044, mouth_w=.160, ear_len=.10, ear_w=.12, brow_z=.180), 'caramel', 'hazel', scalp=hc); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, (.050, .032, .034), lines=7, rough=.56, spec=.28, sheen=.12); wd = lambda n, l=.009: dict(mat=P.WHITEFUR(), count=n, length=l, width=.0020, curl=1., lift=.55); co = B.cloth('coat', (.56, .062, .014), 'felt', scale=1.2)
    w = hz + .110; t, sk = frock(c, co, w, hz - .034, oval(.22, .56, .46), waves=.004, offset=.014, wrist=-.016, push=P.puffed(c, 'arm', .008, .7, .3)); K.fluff(c, 'hemfur', sk.loops['hem'], .021, down=wd(6000)); dark = B.cloth('edge', (.26, .022, .008), 'felt'); [B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .013, .008, dark, 'band', along=.008) for x in 'LR']
    B.trim(c, 'belt', B.ring(c, sk, z=w - .012), .014, .007, dark, 'band', lift=.001)
    ti = B.garment(c, 'tights', [('waist', .02), ('ankle', .02)], .0045, B.cloth('tights', P.NAVY, 'rib', scale=.7), loosen=2); bt = K.boots(c, 'boots', B.leather('boot', (.30, .125, .035), .36), B.leather('sole', P.CREAM), shaft=.036); [K.fluff(c, 'boottop' + x, bt.loops['ankle.' + x], .014, along=-.002, down=wd(1200)) for x in 'LR']
    sc = B.cloth('scarf', P.CREAM, 'knit', P.MUSTARD, stripes=.020, scale=1.6); P.scarf(c, (t, sk), sc, .036, (.13, .095), x=-.040, width=.064); B.trim(c, 'scarf2', t.loops['neck'].resample(64, 8).shift(.018, .030), .028, .024, sc, 'tube', wobble=.08)
    f = P.Front(t).at(0, t.loops['neck'].P[:, 2].min() - .024); knot(c, 'knot', f[0] + [0, -.030, .012], (.034, .024, .029), sc, t)
    root = (128, -34); line = {-180: -60, -135: -60, -112: -52, -98: -22, -88: 4, -76: 4, -62: 16, -45: 31, -25: 42, 0: 47, 25: 41, 45: 31, 62: 17, 76: 4, 88: 4, 98: -14, 112: -42, 135: -58, 160: -60}; K.hair_shell(c, 'hair', line, m, .052, grooves=30, depth=.42, centre=root, edge=4.); c.paint(P.scalp_shade(c, {**line, -180: -89, -146: -89, -128: -58, 128: -52, 135: -58, 146: -89, 160: -89, 180: -89}))
    S = lambda *q: K.spot(c, *np.array(q, float).T); L = [S((-19, 58, .0), (-2, 50, .050), (17, 43, .060), (36, 35, .055), (54, 23, .040)), S((-14, 63, .0), (10, 58, .055), (33, 48, .062), (54, 34, .055), (68, 18, .040)), S((-21, 58, .0), (-31, 47, .046), (-44, 35, .052), (-58, 21, .036)), S((-20, 64, .0), (-38, 56, .046), (-56, 42, .050), (-70, 24, .036)), S((-28, 76, .0), (-56, 64, .034), (-73, 44, .044), (-79, 18, .034))]; R = [.098, .110, .088, .100, .115]          # the last one lies over the place where the cap's grooves meet
    for sg in (1, -1): L.append(S((sg * 64, 24, .0), (sg * 70, 8, .040), (sg * 72, -8, .044), (sg * 67, -22, .030))); R.append(.066)
    L += [S((-92, 46, -.01), (-104, 43, .020), (-124, 36, .050), (-160, 14, .062), (160, -12, .055), (136, -30, .040)), S((-96, 14, .0), (-122, 4, .050), (-158, -14, .060), (164, -30, .052), (138, -36, .040)), S((-100, -12, .0), (-124, -28, .048), (-160, -42, .056), (164, -47, .048), (138, -40, .040)), S((-92, 74, -.01), (-118, 71, .024), (-178, 46, .054), (164, 18, .062), (144, -8, .055), (130, -28, .045)), S((90, 89, -.01), (166, 79, .026), (156, 56, .054), (143, 20, .060), (133, -10, .050), (128, -28, .040)), S((92, 68, -.01), (105, 61, .024), (117, 42, .046), (122, 14, .054), (126, -8, .046), (127, -26, .036))]; R += [.150, .150, .130, .150, .130, .115]          # the back: broad swathes that gather in the plait
    K.clumps(c, 'fringe', L, np.array(R) * H, m, flat=[.46] * 4 + [.36] + [.46] * 2 + [.34] * 6, root=.62, belly=.45, tip=1.9)
    s0 = K.spot(c, *root, .03); f = P.Front(t, sk); sz = c.j('upperarm01.L')[2]; r = .112 * H; g = lambda x, z, o: f.at(x, z)[0] + [0, -o * r, 0]
    E = plait(c, 'plait', [[K.spot(c, 140, -22, .0), s0 + [.01, .01, 0], [.150, .045, sz + .070], [.140, -.050, sz + .035], g(.100, sz - .040, 1.0), g(.092, sz - .11, 1.0), g(.088, w + .022, 1.12)]], r, m, hang=lambda C, s: (smoothstep(.10, .50, s), 'spine01'))
    p, d, q, W = E[0]; M = P.frame(d); q = max(q, .013); solid(c, 'brush', [(*P.lathe([(q * a, q * b) for a, b in ((.55, 0), (.95, .6), (1.18, 1.4), (1.05, 2.2), (.62, 2.9), (.06, 3.3))], 18, M, p, (1., 1., 1.)), W)], m); tie = P.tube([p - d * .014, p - d * .004, p + d * .006, p + d * .012], [q * .85, q * 1.05, q * 1.05, q * .85], 16); solid(c, 'tie', [(*tie, W)], B.cloth('ribbon', P.GOLDY, 'velvet'))
    earmuffs(c, P.GOLD(), K.wool_mat(), wd(5000, .011))
    K.brows(c, m, .023, .090, tilt=8., arch=.020); K.lash_line(c, P.CLASH(), .070, flicks=2); dots(c, 'mole', [(.300, -.215)], .0095, B.simple('mole', (.10, .025, .012), .5)); return P.finish(c, t, bt, ti)


BUILD = dict(thistle=thistle, cocoa=cocoa, maple=maple)
