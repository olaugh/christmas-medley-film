"""Three of the cute cast: fern (piano), tinsel (violin), bramble (violin, electric guitar). people.make(name) finds them in BUILD.

Built like people.pip() and juniper(): kid(), garments, hair, brows, lash line, finish()."""
import math
import numpy as np
import base as B, cute as K
from base import smoothstep
from people import *
from people import CLASH, _once


# ---------------------------------------------------------------- common parts

def on(c):
    """S((azimuth, elevation, lift), ...) -> points over the head, for K.clumps"""
    return lambda *q: K.spot(c, *np.array(q, float).T)


def hung(c, o, z1, z0, low):
    """what hangs from the head (a plait, ribbons): rigid with the head above height z1, below z0 it goes with the bones `low` {bone: share}"""
    ix = B.base().idx; v = np.zeros(3 * len(o.data.vertices), np.float32); o.data.vertices.foreach_get('co', v); t = smoothstep(z1, z0, v[2::3]); W = np.zeros((len(t), len(ix)), np.float32); W[:, ix['head']] = 1 - t
    for b, s in low.items(): W[:, ix[b]] += t * s
    o.vertex_groups.clear(); B.set_weights(o, W, B.base().order); return o


def plait(c, name, pts, r, mat, lobes=9, out=(0, 1., .15)):
    """a fat plait: soft lobes that come in from the left and the right by turns and lie over each other. r: half width at the top, middle, end (metres)"""
    C = spline(pts, 200); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; n = lobes; Q, R = [], []
    def at(s): s = np.clip(s, 0, 1) * L[-1]; return np.array([np.interp(s, L, C[:, i]) for i in range(3)]), np.array([np.interp(s, L, T[:, i]) for i in range(3)])
    for i in range(n):
        sg = 1 if i % 2 else -1; s0 = (i - .75) / (n + .6); rr = np.interp((i + .5) / n, [0, .4, 1], r); st = L[-1] / (n + .6); q = []
        for ds, side, up in ((.0, .55, -.15), (.55, .82, .22), (1.35, .55, .42), (2.1, .02, .38), (2.6, -.36, .10)):
            p, t = at(s0 + ds / (n + .6)); u = np.array(out, float); u -= t * (u @ t); u /= np.linalg.norm(u); q.append(p + np.cross(t, u) * sg * side * rr + u * up * rr)
        Q.append(q); R.append(rr * .74)
    return K.clumps(c, name, Q, np.array(R), mat, flat=.72, root=.70, belly=.45, tip=2.4, up=out)


def bow(c, name, at, n, size, mat, bone='head', up=(0, 0, 1.), tails=1.):
    """a soft ribbon bow: two fat loops, a knot and two tails; n: the way it faces"""
    k = Kit(c, name); M = frame(n, np.cross(up, n)); s = size; put = lambda P: at + np.asarray(P, float) @ M.T
    for sg in (1, -1):
        t = np.linspace(0, 1, 15); P, F = tube(put(np.stack([sg * t * s, .10 * s * np.sin(t * 3.1), .10 * s + .10 * s * np.sin(t * 3.1)], 1)), s * (.17 + .33 * np.sin(np.minimum(1, t * 1.12) * math.pi / 1.55) ** 1.3) * np.sqrt(np.clip(1 - np.clip((t - .86) / .15, 0, 1) ** 2, .02, 1)), 18, flat=.45, up=M[:, 2]); k.add(P, F, mat, bone)
        if tails: t = np.linspace(0, 1, 13); P, F = tube(put(np.stack([sg * s * (.10 + .42 * t), -s * 1.15 * tails * t, .06 * s + .12 * s * np.sin(t * 3)], 1)), s * (.12 + .16 * t) * np.where(t > .97, .8, 1), 12, flat=.22, up=M[:, 2]); k.add(P, F, mat, bone)
    P, F = ball(put([[0, 0, .14 * s]])[0], s * .22, 16, (1., 1.15, .9), M); k.add(P, F, mat, bone); return k.done()


SASH = [(-2.6, -.80), (.2, -.98), (.85, -.80), (1.02, -.4), (1.06, 0), (1.02, .4), (.85, .80), (.2, .98), (-2.6, .80)]          # a band whose edges run in to the body: no gap behind it from any side


def calm(c, g, x=.118, z=(.105, .365)):
    """the front of a bodice as one even curve (the body under it still has the points of a human chest)"""
    P, k = g.P, c.height / 1.12; u, v = P[:, 0] / (x * k), (P[:, 2] - c.hz - (z[0] + z[1]) / 2 * k) / ((z[1] - z[0]) / 2 * k); w = smoothstep(1., .70, np.abs(u)) * smoothstep(1., .70, np.abs(v)) * (P[:, 1] < np.median(P[:, 1])); fit = (np.abs(u) < 1.1) & (np.abs(v) < 1.1) & (P[:, 1] < np.median(P[:, 1])) & (np.arange(len(P)) < len(g.normals())); A = np.stack([u ** (2 * i) * v ** j for i in range(3) for j in range(5)], 1); q = fit.copy()
    for _ in range(4): co = np.linalg.lstsq(A[q], P[q, 1], rcond=None)[0]; e = P[:, 1] - A @ co; q = fit & (np.abs(e) < 2.2 * e[q].std() + 1e-5)
    from scipy.spatial import cKDTree
    d = np.zeros_like(P); d[:, 1] = (A @ co - P[:, 1]) * w; t = cKDTree(P); g.P = P + d; me = g.obj.data
    for l in g.loops.values(): l.P = l.P + d[t.query(l.P)[1]]
    for t in ([me.vertices] + [b.data for b in (me.shape_keys.key_blocks if me.shape_keys else [])]): f = np.zeros(3 * len(P), np.float32); t.foreach_get('co', f); t.foreach_set('co', (f + d.ravel()).astype(np.float32))
    me.update(); return g


def slim(c, g, z, k=.55):
    """the legs of tights are drawn thinner above height z, where a skirt hides them: bent knees would push through the cloth"""
    P = g.P; t = smoothstep(z - .030, z + .010, P[:, 2]) * (1 - k); d = np.zeros_like(P); a, b, e = c.j('upperleg01.L'), c.j('lowerleg01.L'), c.j('foot.L')
    for sg in (1, -1):
        zz = [e[2], b[2], a[2]]; m = P[:, 0] * sg > 0; C = np.stack([sg * np.interp(P[:, 2], zz, [e[0], b[0], a[0]]), np.interp(P[:, 2], zz, [e[1], b[1], a[1]])], 1); d[m, :2] = ((C - P[:, :2]) * t[:, None])[m]
    g.P = P + d; me = g.obj.data
    for q in ([me.vertices] + [x.data for x in (me.shape_keys.key_blocks if me.shape_keys else [])]): f = np.zeros(3 * len(P), np.float32); q.foreach_get('co', f); q.foreach_set('co', (f + d.ravel()).astype(np.float32))
    me.update(); return g


def knees(c, s, r=.067, back=.016):
    """a seated skirt gets room for the knees, also when they point a little outwards, and its back edge lies on the seat instead of in the cushion (r, back: metres at a height of
    1.12). Works on the shape `sit` as it stands after skinning, thighs lifted by 88 degrees like in base.sit_drape()"""
    from scipy.spatial import cKDTree
    b = B.base(); u = c.height / 1.12; hip, kn = c.j('upperleg01.L'), c.j('lowerleg01.L'); W = s.W / s.W.sum(1, keepdims=True); w = W[:, sorted({i for x in 'LR' for i in B._desc(b, 'upperleg01.' + x)})].sum(1); t = math.radians(88); R = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]]); h = hip * [0, 1, 1]
    A = np.asarray(c.arm.data.bones['upperleg01.L'].matrix_local)[:3, :3]; R = A @ R @ A.T; K_ = w[:, None, None] * R + (1 - w)[:, None, None] * np.eye(3); Y = np.einsum('nij,nj->ni', K_, s.sit - h) + h
    v = R @ (kn - hip); kx = max(abs(kn[0]), abs(hip[0])) + .016 * u; t = np.clip(((Y - hip)[:, 1:] @ v[1:]) / (v[1:] @ v[1:]), .4, 1.); q = Y - np.stack([np.clip(Y[:, 0], -kx, kx), hip[1] + t * v[1], hip[2] + t * v[2]], 1); d = np.linalg.norm(q, axis=1)          # one soft lap from knee to knee
    Y = Y + q / np.maximum(d, 1e-6)[:, None] * (np.log1p(np.exp(np.clip((r * u - d) / .008, -30, 30))) * .008 * smoothstep(-1., -.2, q[:, 2] / (r * u)))[:, None]
    seat = np.percentile(Y[Y[:, 1] > hip[1] + .02, 2], 5); m = smoothstep(hip[1] - .02, hip[1] + .06, Y[:, 1]) * smoothstep(seat + .06, seat + .01, Y[:, 2]); Y[:, 2] += back * u * m
    Y = np.linalg.solve(K_, (Y - h)[..., None])[..., 0] + h; s.sit = Y; q = s.obj.data.shape_keys.key_blocks['sit']; q.data.foreach_set('co', Y.astype(np.float32).ravel()); t = cKDTree(s.P)
    for l in s.loops.values(): l.sit = (Y - s.P)[t.query(l.P)[1]]
    return s


def sits(c, s):
    """the down of a fur roll on a skirt's hem sits down with it (fluff() gives the key `sit` only to the roll)"""
    from scipy.spatial import cKDTree
    o = next(o for o in c.extras if o.name.split('.')[0] == f'{c.name}_{s.name}_down'); v = np.zeros(3 * len(o.data.vertices), np.float32); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3); d, i = cKDTree(s.P).query(v, k=4); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True); B._sit_key(o, v, v + ((s.sit - s.P)[i] * w[..., None]).sum(1)); return s


def frock(c, mat, waist, hem, sash, flare=.30, waves=.010, push=None, offset=.012):
    """bodice with sleeves and a skirt that starts under a wide soft sash, so that nothing opens at the waist -> bodice, skirt, sash"""
    t = B.garment(c, 'bodice', [('wrist', -.012), ('hem', waist - c.hz - .035), ('neck', .004)], offset, mat, loosen=9, folds=.002, push=push); calm(c, t); sk = skirt(c, 'skirt', waist, hem, flare, offset + .003, waves=waves, mat=mat, over=t); knees(c, sk)
    return t, sk, B.trim(c, 'sash', B.ring(c, sk, z=waist - .014), .018, .007, sash, SASH, lift=.001)


# ---------------------------------------------------------------- the three

def fern():
    """the pianist: a great mop of auburn hair drawn back into a fat plait with a golden bow, holly over one ear, deep berry velvet with a golden pointed collar and little bells, cream tights (green with red stripes is holly's)"""
    hc = (.235, .046, .013); c = kid('fern', dict(height=1.12, belly_w=.136), {**K.HEADS['pear'], **dict(w=1.05, cheek=.300, nose=.044, ear_len=.29, ear_up=16., brow_z=.182, mouth_w=.152)}, 'rosy', 'hazel', scalp=tuple(v * .7 for v in hc)); H = c.HH; hz = c.hz; S = on(c); m = K.soft_hair('hair', hc, (.44, .115, .030), lines=5, rough=.64, spec=.17, sheen=.30)
    berry = B.cloth('velvet', (.235, .013, .024), 'velvet'); gold = B.cloth('gold', (.70, .36, .05), 'velvet'); rib = B.cloth('ribbon', (.70, .36, .05), 'velvet'); w = hz + .088
    t, sk, sa = frock(c, berry, w, hz - .080, gold, .34, .009, push=puffed(c, 'arm', .013, .12, .18, 0)); B.trim(c, 'hemband', sk.loops['hem'], .012, .005, gold, 'band', along=.018); points_collar(c, 'collar', t.loops['neck'], gold, (t,), .082, 8, bells=.0085, lift=.007, thick=.006)
    for x in 'LR': B.trim(c, 'cuff' + x, t.loops['wrist.' + x], .013, .006, gold, 'band', along=.009)
    ti = tights(c, B.cloth('tights', (.80, .70, .52), 'knit')); slim(c, ti, hz - .080); bt = K.boots(c, 'shoes', B.leather('shoe', (.17, .050, .018), .34), LEATHER((.05, .022, .010), 'sole'), shaft=.016, curl=.75, toe=.95); [B.trim(c, 'shoetop' + x, bt.loops['ankle.' + x], .010, .007, gold, 'band', along=-.004) for x in 'LR']
    # hair: a closed cap, over it broad locks from a parting on her left, round to the plait at the nape
    g = (180, -34); line = {-180: -63, -150: -62, -128: -57, -112: -46, -101: -24, -92: -4, -78: 4, -64: 16, -44: 31, -20: 42, 0: 47, 16: 50, 30: 45, 46: 32, 64: 16, 78: 4, 92: -4, 101: -24, 112: -46, 128: -57, 150: -62}; K.hair_shell(c, 'hair', line, m, .085, grooves=22, depth=.12, centre=g, edge=4.); c.paint(scalp_shade(c, line, 6.))
    L, R = [], []
    def lock(r, *q): L.append(S(*q)); R.append(r)
    for a in (150, -150): lock(.150, (a * .55, 72, .03), (a * .80, 40, .085), (a * .95, 5, .100), (a + (4 if a > 0 else -4), -26, .055))          # behind, from the crown down
    for a in (172, -170): lock(.180, (a * .62, 74, .02), (a * .87, 42, .070), (a * .96, 6, .086), (a + (4 if a > 0 else -4), -26, .055))          # they run in under the middle one
    lock(.200, (22, 60, .0), (30, 76, .042), (165, 80, .062), (181, 48, .098), (180, 8, .110), (180, -24, .062))
    for sg in (1, -1): lock(.150, (sg * 60, 66, .03), (sg * 98, 42, .080), (sg * 128, 12, .095), (sg * 156, -18, .080), (sg * 176, -34, .045)); lock(.135, (sg * 104, 4, .03), (sg * 116, -16, .070), (sg * 140, -34, .080), (sg * 170, -42, .050)); lock(.120, (sg * 100, -2, .02), (sg * 107, -26, .045), (sg * 124, -48, .050), (sg * 150, -59, .045), (sg * 178, -58, .030))
    lock(.140, (18, 66, .02), (-22, 60, .075), (-62, 42, .085), (-98, 20, .085), (-132, -4, .080), (-162, -26, .050)); lock(.130, (16, 54, .02), (-10, 50, .070), (-38, 38, .078), (-64, 22, .070), (-90, 9, .062), (-116, -6, .050), (-140, -20, .03))
    lock(.125, (24, 64, .02), (50, 50, .070), (78, 30, .080), (108, 10, .080), (138, -12, .070), (164, -28, .045)); lock(.100, (22, 53, .02), (38, 43, .060), (58, 27, .066), (78, 13, .060), (100, 2, .050), (126, -14, .03))
    K.clumps(c, 'locks', L, np.array(R) * H, m, flat=[.40] * 11 + [.44] * 4, root=.70, tip=1.9, sides=26, n=44)
    L, R = [], []
    for sg, q in ((-1, 0), (1, 3)): lock(.092, (sg * 62, 30 - q, .02), (sg * 73, 14, .040), (sg * 81, -1, .038), (sg * 91, -15, .018)); lock(.100, (sg * 74, 24 - q, .01), (sg * 86, 7, .026), (sg * 95, -9, .030), (sg * 106, -25, .024))          # before each ear two soft locks that sweep back into the hair behind it
    K.clumps(c, 'curls', L, np.array(R) * H, m, flat=.44, root=.70, tip=3.6, sides=26, n=36)
    n0 = K.spot(c, *g, .035); by = c.meta['back']; zb = n0[2]; pts = [n0 + [0, -.02, .02], n0 + [.004, .030, -.055], [.012, max(by + .050, n0[1] - .012), zb - .15], [.016, by + .048, zb - .25], [.018, by + .040, zb - .335]]; low = dict(spine01=.7, head=.3); z0, z1 = zb - .28, zb - .01
    hung(c, plait(c, 'plait', pts, (.066, .070, .046), m, 9), z1, z0, low); e = np.array(pts[-1]); hung(c, K.clumps(c, 'tuft', [[e + [d * .2, 0, .02], e + [d * .7, .008, -.02], e + [d * .8, .006, -.055], e + [d * .2, .0, -.088]] for d in (-.026, .028, .002)], np.array([.026, .026, .030]), m, flat=.75, root=.5, up=(0, 1., 0)), z1, z0, low)
    for o in bow(c, 'bow', e + [0, .038, .012], (0, 1, .1), .066, rib, tails=.8): hung(c, o, z1, z0, low)
    k = Kit(c, 'holly'); u = K.ball_dir(62, 40); q = K.spot(c, 62, 40, .115); holly(k, q, u + [0, -.55, .1], .115 * H, spin=.5); k.done()
    K.brows(c, K.soft_hair('brow', tuple(v * .75 for v in hc), hc, lines=4, rough=.7, spec=.12), .022, .088, tilt=9., arch=.022); K.lash_line(c, CLASH(), .066, flicks=2); K.freckles(c, B.simple('freckle', (.60, .20, .085), .6), 5, x=(.04, .13), z=(-.200, -.150), r=.0050, seed=9); return finish(c, t, bt, ti)


def tinsel():
    """the second violin: a silver bob, full on one side and tucked behind the ear on the other (room for the violin), a silver star in it, ice-blue velvet with white fur"""
    hc = (.52, .53, .60); c = kid('tinsel', dict(height=1.14, belly_w=.126, chest=.76), {**K.HEADS['heart'], **dict(w=1.05, chin=.165, mouth_z=-.288, ear_len=.33, ear_up=26., brow_z=.190)}, 'caramel', 'violet', scalp=(.30, .29, .33)); H = c.HH; hz = c.hz; S = on(c); m = K.soft_hair('hair', hc, (.82, .84, .92), lines=5, rough=.55, spec=.24, sheen=.35)
    ice = B.cloth('velvet', (.20, .46, .66), 'velvet'); sil = _once('lame', lambda: B.cloth('lame', (.62, .64, .72), 'velvet')); wool = K.wool_mat(); down = lambda n: dict(mat=WHITEFUR(), count=n, length=.007, width=.0018, curl=1., lift=.55); w = hz + .090
    t, sk, sa = frock(c, ice, w, hz - .075, sil, .32, .007, push=puffed(c, 'arm', .010, .14, .16, 0)); sits(c, K.fluff(c, 'hemfur', sk.loops['hem'], .019, along=.006, down=down(5000))); K.fluff(c, 'neckfur', t.loops['neck'], .017, along=.006, down=down(2200)); [K.fluff(c, 'cufffur' + x, t.loops['wrist.' + x], .0135, along=.006, down=down(1100)) for x in 'LR']
    ti = tights(c, B.cloth('tights', (.66, .68, .76), 'knit')); slim(c, ti, hz - .075); bt = K.boots(c, 'boots', B.cloth('boot', (.055, .135, .30), 'velvet'), B.leather('sole', (.55, .56, .62), .3), shaft=.034, toe=.95); [K.fluff(c, 'boottop' + x, bt.loops['ankle.' + x], .0135, along=-.002, down=down(900)) for x in 'LR']
    k = Kit(c, 'pin'); f = Front(sa); h = f.at(0, w - .014); st = B.simple('star', (.86, .88, .95), .28, metal=.45); star(k, h[0] + h[1] * .006, h[1], .034, st, None, over=sa); k.done(); k = Kit(c, 'flakes'); fb = Front(t); sl = B.simple('flake', (.80, .84, .94), .35, metal=.3)
    h = fb.at(0, hz + .200, True); snowflake(k, h[0] + h[1] * .003, h[1], .062, .0046, sl, t); pb = K.wool_mat()
    for z in np.linspace(hz + .150, hz + .255, 3): h = fb.at(0, z); k.add(*ball(h[0] + h[1] * .004, .0135, 16), pb, over=t)
    k.done()
    line = {-180: -60, -150: -58, -120: -53, -100: -27, -84: 1, -66: 18, -44: 35, -20: 46, 0: 51, 18: 54, 32: 49, 48: 35, 66: 17, 80: 4, 94: 2, 106: -20, 128: -48, 155: -58}; K.hair_shell(c, 'hair', line, m, .080, grooves=16, depth=.08, centre=(18, 86), edge=4.); c.paint(scalp_shade(c, {**line, 48: 40, 66: 26, 80: 15, 94: 10}, 4.)); L, R = [], []
    def lock(r, *q): L.append(S(*q)); R.append(r)
    for a, q, w, l, e in ((-114, -4, .152, .0, -55), (126, -6, .135, -.004, -50), (-172, 8, .150, -.006, -60), (-141, 9, .175, .012, -55), (152, 12, .180, .016, -58)): lock(w, (a * .75, 84, .02), (a - q, 52, .076 + l), (a - q * .4, 16, .095 + l), (a + q * .5, -18, .108 + l), (a + q, -42, .094 + l), (a + q * .7, e, .048))          # broad ones over narrow ones
    lock(.130, (60, 74, .02), (100, 54, .068), (126, 24, .078), (138, -8, .070)); lock(.130, (-60, 74, .02), (-98, 50, .078), (-112, 16, .095), (-112, -16, .098), (-108, -36, .060))
    lock(.140, (12, 62, .02), (-34, 54, .080), (-74, 28, .095), (-92, 2, .120), (-96, -22, .125), (-86, -40, .070)); lock(.120, (14, 55, .02), (-12, 50, .072), (-42, 35, .085), (-62, 12, .080), (-68, -10, .076), (-62, -28, .050))      # her right: a full curtain
    lock(.115, (24, 62, .02), (52, 48, .070), (80, 28, .078), (104, 14, .075), (122, -4, .070), (128, -26, .060)); lock(.105, (98, 6, .01), (106, -12, .050), (114, -32, .062), (112, -47, .045)); lock(.092, (22, 54, .02), (40, 42, .058), (60, 26, .062), (80, 15, .055), (100, 9, .045), (114, -4, .03))                     # her left: tucked behind the ear
    n = len(L)
    for a in (-128, -158, 169, 139, 117, -100): lock(.165, (a, 64, .0), (a, 44, .052), (a, 14, .070), (a, -18, .080), (a, -44, .054))          # a full layer under the gaps between the broad ones
    for a in (-162, -136, 172, 142, 117): lock(.120, (a, -14, .02), (a, -36, .052), (a, -56, .060), (a, -70, .030))          # short ones underneath: no skin at the nape
    K.clumps(c, 'locks', L, np.array(R) * H, m, flat=[.40] * 7 + [.46, .46, .44, .42, .48] + [.40] * (len(L) - n), root=.70, tip=1.9, sides=26, n=44)
    k = Kit(c, 'star'); u = K.ball_dir(58, 30); star(k, K.spot(c, 56, 30, .108), u + [0, -.35, .1], .090 * H, st); star(k, K.spot(c, 75, 20, .104), u + [.2, -.2, .0], .052 * H, st); k.done()
    K.brows(c, K.soft_hair('brow', (.24, .22, .25), (.40, .38, .42), lines=4, rough=.7, spec=.12), .019, .088, tilt=5., arch=.026); K.lash_line(c, CLASH(), .072, flicks=3); P = K.face_spot(c, .245, -.232, .001); k = Kit(c, 'spot'); k.add(*ball(P, .0095 * H, 12, (1, .45, 1)), B.simple('beauty', (.050, .016, .010), .6), 'head'); k.done(); return finish(c, t, bt, ti)


def bramble():
    """the rocker: a tall dark quiff with wine-red ends over short sides, a tuft on the chin, a ring in the ear, studded leather waistcoat, checked shirt with rolled sleeves"""
    hc = (.040, .024, .028); c = kid('bramble', dict(height=1.14, belly_w=.124, chest=.80, shoulder_x=.095), {**K.HEADS['egg'], **dict(w=1.0, cheek=.262, cheek_x=.205, eye_x=.198, eye_z=-.035, ear_len=.36, ear_up=10., mouth_w=.158, nose_w=1.25, brow_z=.170)}, 'honey', 'amber', scalp=(.050, .028, .024)); H = c.HH; hz = c.hz; S = on(c); m = K.soft_hair('hair', hc, (.27, .014, .032), lines=6, rough=.62, spec=.17, sheen=.25); short = K.soft_hair('short', (.030, .018, .016), (.045, .028, .024), rough=.85, spec=.10, curly=.7, sheen=.3)
    check = plaid('check', (.50, .018, .020), BLACK, GOLDY, .044); le = B.leather('vest', (.030, .024, .028), .40); t = B.garment(c, 'shirt', [('elbow', .030), ('hem', .02), ('neck', .004)], .012, check, loosen=8, folds=.003, push=puffed(c, 'arm', .008, .30, .20)); calm(c, t); tr = legs(c, B.cloth('jeans', (.045, .075, .15), 'cotton', rough=.9), 'ankle', -.030, up=.075, offset=.013, folds=.0025); v = B.garment(c, 'vest', [('shoulder', -.012), ('hem', .052), ('vneck', (.125, .055))], .015, le, loosen=9, over=[t, tr]); calm(c, v)
    for x in 'LR': B.trim(c, 'roll' + x, t.loops['elbow.' + x], .019, .010, plaid('check2', (.50, .018, .020), BLACK, GOLDY, .044), 'tube', along=.010, wobble=.04); B.trim(c, 'turnup' + x, tr.loops['ankle.' + x], .016, .008, B.cloth('turnup', (.13, .20, .32), 'cotton'), 'band', along=.010)
    edge = B.leather('edge', (.060, .040, .040), .4); B.trim(c, 'vhem', v.loops['hem'], .009, .006, edge, 'band', along=.006); B.trim(c, 'vneck', v.loops['neck'], .009, .006, edge, 'band', along=.005); armholes(c, v, edge, .008, .006); B.trim(c, 'collar', t.loops['neck'], .017, .009, check, 'band', along=.005); placket(c, v, edge, hz + .058, hz + .205, .006); f = Front(v); bz = hz + .036; be = B.trim(c, 'belt', B.ring(c, tr, z=bz), .015, .007, LEATHER((.16, .07, .025), 'belt'), 'band', lift=.003); buckle(c, 'buckle', 0, bz, .050, .040, .0045, (be, tr), SILVER()); buttons(c, 'snaps', np.linspace(hz + .085, hz + .185, 3), (v,), SILVER(), .0115, x=.012, holes=False); k = Kit(c, 'studs')
    def stud(x, z, r):
        h = f.at(x, z)
        if h is not None: k.add(*lathe([(r, 0), (r * .92, r * .45), (r * .55, r * .85), (.0005, r)], 14, frame(h[1]), h[0]), SILVER(), over=v)
    for sg in (1, -1): [stud(sg * (.062 + .013 * i), hz + .240 - .014 * i, .0078) for i in range(4)]
    h = f.at(0, hz + .200, True); star(k, h[0] + h[1] * .004, h[1], .062, SILVER(), None, over=v); k.done(); bt = K.boots(c, 'boots', B.leather('boot', (.030, .022, .020), .30), B.leather('sole', (.35, .20, .08)), shaft=.036); kb = Kit(c, 'buckles')
    for x, sg in (('L', 1), ('R', -1)): l = bt.loops['ankle.' + x]; st = B.trim(c, 'strap' + x, l, .010, .006, B.leather('strap', (.30, .020, .020), .3), 'band', along=-.012, lift=.002)
    line = {0: 47, 22: 44, 42: 34, 58: 20, 64: 4, 69: -13, 76: -13, 81: 5, 95: 5, 104: -14, 128: -38, 155: -45, 180: -46}; K.hair_shell(c, 'sides', line, short, .024, grooves=0, centre=(0, 88), edge=3.); sh = scalp_shade(c, {k: v + (7 if k < 30 else 0) for k, v in line.items()}, 6.); c.paint(lambda P: sh(P) * (np.abs(P[:, 0]) < .488 * H)); L, R = [], []
    def lock(r, *q): L.append(S(*q)); R.append(r)
    hump = lambda u: .165 * smoothstep(.62, -.40, u[:, 1]) * (1 + .25 * u[:, 0]); K.hair_shell(c, 'top', {0: 48, 20: 48, 36: 50, 58: 57, 90: 60, 120: 52, 145: 32, 165: 12, 180: 4}, K.soft_hair('quiffcap', hc, (.085, .012, .018), rough=.75, spec=.10, sheen=.1), .075, grooves=14, depth=.5, centre=(0, 36), shape=hump, edge=7.)          # a wave from the brow back over the head, short sides below it
    for a, b, h, r in ((-30, -45, .18, .120), (28, 50, .20, .120), (-9, -14, .27, .130), (12, 28, .29, .125)): lock(r, (a, 46, -.02), (a * 1.03, 48, h * .55), (b, 62, h), (b * 1.25, 80, h * .93), (180 - (30 if b > 0 else -44), 78, .175), (180 - (4 if b > 0 else -34), 54, .125), (180 + (10 if b > 0 else 26), 34, .075))
    lock(.150, (30, 74, .10), (150, 82, .200), (176, 60, .150), (186, 36, .105), (183, 10, .066), (178, -8, .030)); lock(.115, (120, 74, .10), (150, 58, .125), (163, 36, .090), (170, 16, .045))          # they fall together at the back, over the end of the wave
    for sg in (1, -1):          # the sides of the wave: thick locks from the hairline to the back, no wall of the cap to be seen
        lock(.115, (sg * 38, 46, .00), (sg * 58, 54, .070), (sg * 98, 57, .090), (sg * 140, 45, .075), (sg * 162, 26, .040)); lock(.110, (sg * 34, 48, .03), (sg * 50, 62, .160), (sg * 92, 71, .180), (sg * 142, 60, .145), (sg * 166, 38, .080)); lock(.110, (sg * 30, 48, .06), (sg * 42, 66, .225), (sg * 82, 79, .235), (sg * 150, 70, .185), (sg * 170, 46, .110))
    up = []
    for q in L: C, u = K.curve(q, 48); e = smoothstep(.10, .55, u)[:, None]; d = C - c.D.C; up.append((1 - e) * [0, -1., .25] + e * d / np.linalg.norm(d, axis=1)[:, None])          # they rise straight out of the brow: there `out of the head` is along the lock
    K.clumps(c, 'quiff', L, np.array(R) * H, m, flat=.42, root=.75, belly=.35, tip=2.0, sides=28, n=48, up=up)
    p = K.face_spot(c, 0, -.384, .0); K.clumps(c, 'chin', [p + H * np.array([(0, .006, .026), (.001, -.022, -.002), (.002, -.040, -.032), (0, -.048, -.066)])], .054 * H, m, flat=.50, root=.72, belly=.38, tip=1.7, rows='root', sides=24, n=30)
    fc = c.head.f; up, bk = math.radians(fc['ear_up']), math.radians(fc['ear_back']); D = np.array([math.cos(up) * math.cos(bk), math.cos(up) * math.sin(bk), math.sin(up)]); e = c.put(np.array([fc['w'] / 2 * .90, fc['ear_y'], fc['ear_z']]) + D * fc['ear_len'] * .52 + [0, .010, -.062]); k = Kit(c, 'ring'); a = np.linspace(0, 6.2832, 24, endpoint=False); k.add(*tube(e + (np.cos(a)[:, None] * [.8, -.6, 0] + np.sin(a)[:, None] * [0, 0, 1.]) * .034 * H, .0080 * H, 8, True), GOLD(), 'head'); k.done()
    K.brows(c, m, .031, .100, tilt=3., arch=.020, flat=.62); K.lash_line(c, CLASH(), .058); return finish(c, v, tr, t, bt)


BUILD = dict(fern=fern, tinsel=tinsel, bramble=bramble)
