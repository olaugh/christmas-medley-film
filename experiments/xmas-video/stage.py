"""The set: a snowy clearing at night with a stage, decorated trees, presents, a sleigh, a cabin, mountains, stars, falling snow and the lights.

    st = stage.load()                    # append the cached set (build/xmas-anim/assets/stage.blend); builds it when it is missing or stale
    stage.setup_render(scene, samples=24)
    stage.lights('wide')                 # or stage.lights('close', target=(x, y, z), cam=(x, y, z)); see LIGHTS
    stage.apply(t, cam=camera_object)    # falling snow, twinkle, beat, smoke, stars: a pure function of t (and the camera)
    aurora.build(); aurora.apply(t)      # the sky
    stage.SEATS['violin1/1'].matrix      # where a musician stands: feet (or the chair's floor), facing -Y local

Coordinates as in DESIGN.md: stage floor z=0, the snow round the stage about z=-0.4, conductor at (0, -3.2) facing +Y.
Run as a script: python stage.py [--build] [--views wide,santa,low,...] [--out DIR] for test renders."""
import bpy, numpy as np, os, sys, json, math, hashlib, time
from dataclasses import dataclass, field
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_geo as G, stage_mat as M
from stage_geo import Geo, fbm, noise2, smooth, unit, rotx, roty, rotz, TAU

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); OUT = os.path.join(ROOT, 'build/xmas-anim'); ASSET = os.path.join(OUT, 'assets/stage.blend')
import stage_plan as PL
C = np.array(PL.PODIUM); SNOW_Z = -.42; LEVEL = PL.LEVEL


# ---------------------------------------------------------------- places (the table is SEAT in cast.py; stage_plan.py, without bpy, adds the height of the floor)
@dataclass
class Seat:
    name: str; instrument: str; pos: tuple; yaw: float; pose: str; riser: int
    @property
    def matrix(self):
        from mathutils import Matrix
        return Matrix.Translation(self.pos) @ Matrix.Rotation(self.yaw, 4, 'Z')
    @property
    def facing(self): return (math.sin(self.yaw), -math.cos(self.yaw), 0.)
    def beside(self, right=.55, back=.25):
        """a spot at the player's right hand (negative: left), a little behind: for an instrument that is put down"""
        c, s = math.cos(self.yaw), math.sin(self.yaw); x, y = -right, back      # facing -Y, the player's right hand is at -X
        X, Y = self.pos[0] + c * x - s * y, self.pos[1] + s * x + c * y; z = PL.floor_z(X, Y); return (X, Y, self.pos[2] if z is None else z)


SEATS = {k: Seat(k, p['instrument'], (*p['pos'], p['z'] or 0.), p['yaw'], p['pose'], p['riser']) for k, p in PL.seats().items()}       # keys and places as in cast.json's stations, plus 'podium'
floor_z = PL.floor_z
# free for cameras: no trees or props here (x0, x1, y0, y1, z0, z1); lower than z0 there are presents and drifts
CAMERA_ZONE = dict(front=(-5., 5., -19., -5.6, .3, 9.), crane=(-9., 9., -12., 6., 4.6, 9.))


# ---------------------------------------------------------------- the ground
PATH = np.array([[0, -5.9], [.3, -9], [1.6, -14], [4.2, -20], [7.4, -27], [9.8, -34.5]]); CABIN = np.array([10.5, -38.0])
SLEIGH = np.array([-5.4, -16.5]); SLEIGH_YAW = 24.; SNOWMAN = np.array([4.9, -11.2])
POND = None


def path_dist(x, y):
    d = np.full(np.shape(x), 1e9)
    for a, b in zip(PATH[:-1], PATH[1:]):
        ab = b - a; t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / (ab @ ab), 0, 1); d = np.minimum(d, np.hypot(x - a[0] - t * ab[0], y - a[1] - t * ab[1]))
    return d


def r_back(a):
    d = np.abs(np.degrees((np.asarray(a, float) + np.pi) % TAU - np.pi)); return 8.75 - .20 * smooth(22, 36, d) - 1.75 * smooth(66, 94, d)


def r_edge(a):
    """outline of the stage, distance from C at angle a from +Y"""
    a = np.asarray(a, float); s, c = np.sin(a), np.cos(a); R = r_back(a); r = R.copy()
    for _ in range(14):       # the front edge bulges a little toward the audience
        x = r * s; yf = -1.75 - .65 * np.clip(1 - (x / 6.6)**2, 0, 1); q = np.where(c < -1e-3, yf / np.minimum(c, -1e-3), R); r = .5 * r + .5 * np.minimum(R, q)
    return r


def ground(x, y, detail=True):
    x, y = np.asarray(x, float), np.asarray(y, float); d = np.hypot(x, y + 3.2)
    h = SNOW_Z + .16 * fbm(x * .16, y * .16, 3, 5) * smooth(8, 14, d) + .05 * fbm(x * .7, y * .7, 3, 9) * smooth(8.2, 10, d)
    a = np.arctan2(x, y + 3.2); e = d - r_edge(a); h = h + .22 * np.exp(-(e / .55)**2) * (.6 + .5 * noise2(a * 6, 0, 3)) * (y > -4.4)      # blown against the back of the stage
    h = h + .10 * np.exp(-(e / .4)**2) * (y <= -4.4) * (.5 + .5 * noise2(x * 1.3, 0, 8))
    h = h - .13 * np.exp(-(path_dist(x, y) / .75)**4) + .05 * np.exp(-((path_dist(x, y) - 1.05) / .3)**2)
    # the land rises round the clearing; a valley stays open behind the stage
    az = np.arctan2(x, y); valley = np.exp(-(az / .30)**2); far = np.maximum(d - 20, 0)
    h = h + (1 - .75 * valley) * (.0042 * far**1.55) * (1 + .35 * fbm(x * .02, y * .02, 3, 21)) * smooth(18, 60, d)
    flat = np.exp(-(np.hypot(x - CABIN[0], y - CABIN[1]) / 9)**4); h = h * (1 - flat) + (SNOW_Z + .9) * flat
    return h


def _ground_objs(col):
    na, r = 1300, np.concatenate([np.linspace(1., 7., 8), np.geomspace(7.4, 26, 330), np.geomspace(26.5, 460, 150)])
    a = np.arange(na) / na * TAU; rr, aa = np.meshgrid(r, a, indexing='ij'); x, y = rr * np.sin(aa), rr * np.cos(aa) - 3.2; z = ground(x, y)
    # footprints: trails of pairs of dents, and the sleigh's two grooves
    rng = np.random.default_rng(4); pts = []
    def trail(P, step, L, W, dep, wob=.05):
        P = np.asarray(P, float); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); u = np.arange(0, s[-1], step)
        for i, q in enumerate(u):
            p = np.array([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])]); p1 = np.array([np.interp(q + .1, s, P[:, 0]), np.interp(q + .1, s, P[:, 1])]); t = unit(p1 - p) if q + .1 < s[-1] else t
            n = np.array([-t[1], t[0]]); pts.append((*(p + n * (step * .22 * (1 if i % 2 else -1) + rng.normal() * wob)), t[0], t[1], L, W, dep))
    trail([[-.9, -6.3], [-2.4, -9], [-4.2, -12.4], [-4.6, -14.6]], .55, .30, .125, .11); trail([[1.2, -6.4], [2.6, -8.2], [4.1, -10.2]], .34, .19, .08, .07); trail([[2.3, -6.4], [4.4, -8.3], [7.2, -11.2]], .33, .18, .08, .07)
    trail([[-3.2, -6.3], [-5.2, -8.1], [-7.6, -9.4]], .35, .19, .08, .07); trail([[4.6, -11.8], [2.2, -13], [1.2, -15]], .34, .19, .08, .07); trail([[-6.8, -5.8], [-9.6, -4.5], [-10.4, 0], [-8.8, 4.8]], .36, .19, .08, .07)
    for px, py, tx, ty, L, W, dep in pts:
        i = np.where((np.abs(x - px) < .5) & (np.abs(y - py) < .5)); dx, dy = x[i] - px, y[i] - py; l, w = (dx * tx + dy * ty) / L * 2, (-dx * ty + dy * tx) / W * 2
        q = np.sqrt(np.abs(l)**2.6 + np.abs(w)**2.6); z[i] += -dep * (1 - smooth(.75, 1.15, q)) + .022 * np.exp(-((q - 1.35) / .3)**2)
    a = math.radians(SLEIGH_YAW); q, w = (x - SLEIGH[0]) * math.cos(a) + (y - SLEIGH[1]) * math.sin(a), -(x - SLEIGH[0]) * math.sin(a) + (y - SLEIGH[1]) * math.cos(a); w = w + .010 * np.minimum(q, 0)**2
    for e in (-.50, .50): z -= .07 * np.exp(-((w - e) / .055)**4) * smooth(1.2, .9, q) * smooth(-22, -18, q)
    g = Geo(); g.add(np.stack([x, y, z], -1), G.grid_faces(len(r), na, closed_v=True, flip=True)); _obj(col, 'XS_ground', g.mesh('XS_ground', [M.snow('XS_snow_ground', ground=True)]), shadow=False)
    # mountains: a ring of ridges, high in the north
    na, r = 900, np.linspace(250, 560, 90); a = np.arange(na) / na * TAU; rr, aa = np.meshgrid(r, a, indexing='ij'); x, y = rr * np.sin(aa), rr * np.cos(aa); u = np.clip((r - 250) / 310, 0, 1)[:, None]
    north = .62 + .38 * np.cos(aa) + .30 * np.exp(-((aa - .40) / .15)**2) + .34 * np.exp(-((aa - TAU + .34) / .13)**2); wx, wy = x + 30 * fbm(x * .01, y * .01, 3, 61), y + 30 * fbm(x * .01, y * .01, 3, 62)
    rid = np.clip(.52 + .5 * fbm(wx * .0062, wy * .0062, 6, 31, ridged=True, gain=.46), 0, 1); h = 4 + 98 * north * rid**1.7 * np.sin(np.pi * np.clip(u * .82 + .02, 0, 1))**1.1
    g = Geo(); g.add(np.stack([x, y, h - 14 * (1 - u)], -1), G.grid_faces(len(r), na, closed_v=True, flip=True)); _obj(col, 'XS_mountains', g.mesh('XS_mountains', [_mountain_mat()]), shadow=False)


def _mountain_mat():
    m, n = M.material('XS_mountain')
    if not n: return m
    nz = n.sep(n.geo('Normal'))[2]; p = n.geo('Position'); f = n.add(nz, n.mul(n.noise(p, .05, 6., .65), .34)); s = n.rng(f, .80, .98)
    c = n.mix(s, (.035, .045, .075), (.72, .80, .95)); M.out(n, M.haze(n, M.bsdf(n, c, .9, normal=n.bump(n.noise(p, .09, 6., .65), .8, 3.)), 1 / 420., .86)); return m


# ---------------------------------------------------------------- trees
def fir(seed, lod=0, H=5., q=1.):
    """a stylised fir of height H: drooping boughs with real needles (lod 0), jagged fans (1) or cones (2), snow lying on them. q: needle density (fewer needles are wider).
    materials 0 fir, 1 snow, 2 bark. returns Geo, boughs [(points along the stem, length, angle, height)]"""
    rng = np.random.default_rng(seed); g = Geo(); B = []; Rm = H * .30
    g.add(*G.cyl(H * .022, H * .006, H * .95, 10), mat=2)
    nl = {0: 19, 1: 13, 2: 7}[lod]
    if lod == 2:
        for i in range(nl):
            f = i / nl; z = H * (.10 + .84 * f); r = Rm * (1 - f)**.85 + .10; n = 18; a = np.arange(n) / n * TAU + rng.random(); jag = r * (1 + .16 * (np.arange(n) % 2 * 2 - 1) + rng.normal(size=n) * .05); top = H * .24 * (1 - f * .45)
            rim = np.stack([jag * np.cos(a), jag * np.sin(a), z - r * .28 + rng.normal(size=n) * .03 * H / 5], 1); mid = np.stack([jag * .45 * np.cos(a), jag * .45 * np.sin(a), np.full(n, z + top * .38)], 1); v = np.concatenate([rim, mid, [[0, 0, z + top]]])
            j = np.arange(n); k = (j + 1) % n; g.add(v, [np.stack([j, k, k + n, j + n], 1), np.stack([j + n, k + n, np.full(n, 2 * n)], 1)], 0, [(1, 1, 1, .75)] * n + [(1, 1, 1, .3)] * n + [(1, 1, 1, .2)])
            jj = jag * (.80 + .1 * rng.random(n)); s1 = np.stack([jj * np.cos(a), jj * np.sin(a), z - r * .28 * .75 + .055 * H / 5 + 0 * a], 1); s2 = mid * [.98, .98, 1] + [0, 0, .10 * H / 5]; keep = rng.random(n) < .72
            g.add(np.concatenate([s1, s2, [[0, 0, z + top + .05]]]), [np.stack([j, k, k + n, j + n], 1)[keep], np.stack([j + n, k + n, np.full(n, 2 * n)], 1)], 1)
        return g, B
    for i in range(nl):
        f = (i + .25) / nl; z = H * (.085 + .875 * f**.94); rad = Rm * (1 - f)**.80 * (1 + .07 * (i % 2 * 2 - 1)) + .05 * H / 5; nb = int({0: 7.5, 1: 6}[lod] * (.55 + .9 * (1 - f))) + 2; a0 = rng.random() * TAU
        for b in range(nb):
            a = a0 + (b + rng.normal() * .12) / nb * TAU; L = rad * (1 + rng.normal() * .09); zz = z + rng.normal() * .025 * H / 5; s = np.linspace(0, 1, 9 if lod == 0 else 5); droop = .62 * (1 - f) - .48 * f
            r = L * s * (1 - .05 * s); h = -droop * L * s**1.25 * .75 + .20 * L * np.maximum(s - .55, 0)**2 * 2.2; d = np.array([np.cos(a), np.sin(a), 0]); w = np.array([-np.sin(a), np.cos(a), 0]); P = r[:, None] * d + np.array([0, 0, 1.]) * (zz + h)[:, None]; B.append((P, L, a, zz))
            half = lambda s: L * (.42 if f < .8 else .3) * np.sin(np.pi * np.clip(s * .86 + .10, 0, 1))**.8      # outline of the frond
            if lod == 0:
                nw, ln = .0125 * (H / 5) / q**.62, .085 * (H / 5) / q**.12
                v, t, tip = G.needles(P[1:], 210 * q / (H / 5), ln, nw, rng, .1); o = np.clip(np.linalg.norm(v[:, :2], axis=1) / L, 0, 1); g.add(v, t, 0, np.stack([o, o, o, .25 + .35 * o + .4 * tip], 1))
                nt = max(4, int(L / (.105 * H / 5)))
                for k in range(nt):
                    s0 = .14 + .82 * (k + rng.random() * .5) / nt; p0 = np.array([np.interp(s0, s, P[:, c]) for c in range(3)]); tw = half(s0)
                    for sg in (-1, 1):
                        e = unit(w * sg * .85 + d * .62 + [0, 0, -.10 - .25 * droop]); u = np.linspace(0, 1, 4)[:, None]; Q = p0 + e * u * tw * (.85 + .3 * rng.random()) + np.array([0, 0, -.16 * tw]) * u**2
                        v, t, tip = G.needles(Q, 165 * q / (H / 5), ln * .92, nw, rng, .1); o = np.clip(np.linalg.norm(v[:, :2], axis=1) / L, 0, 1); g.add(v, t, 0, np.stack([o, o, o, .2 + .4 * o + .4 * tip], 1))
            else:
                n = len(s); hw = half(s) * np.where(np.arange(n) % 2, 1.15, .72); hw[-1] = 0
                v = np.concatenate([P, P + w * hw[:, None] - [0, 0, 1] * hw[:, None] * .35 + d * hw[:, None] * .3, P - w * hw[:, None] - [0, 0, 1] * hw[:, None] * .35 + d * hw[:, None] * .3]); k = np.arange(n - 1); al = np.concatenate([.2 + .3 * s, .6 + .4 * s, .6 + .4 * s])
                g.add(v, [np.concatenate([np.stack([k, k + 1, k + n + 1, k + n], 1), np.stack([k + 1, k, k + 2 * n, k + 2 * n + 1], 1)])], 0, np.stack([al] * 4, 1))
            if rng.random() < (.80 if f < .9 else .5):          # the snow: a puffy leaf on the frond
                m, ns = ((9, 11) if q > .3 else (6, 7)) if lod == 0 else (5, 5); lo, hi = .10 + .12 * rng.random(), .90 + .07 * rng.random(); ss = np.linspace(lo, hi, ns); mid = np.stack([np.interp(ss, s, P[:, c]) for c in range(3)], 1); e = np.sin(np.pi * np.linspace(.02, .98, ns))**.55
                wd = half(ss) * (.62 if lod == 0 else .74) * e * (1 + .30 * noise2(ss * 9 + b * 3.7, i * 1.7, seed)) + .004; th = (.055 + .06 * L / Rm) * (H / 5) * e * (.85 + .4 * rng.random()); ph = np.linspace(0, np.pi, m)
                cx = np.cos(ph)[None] * wd[:, None]; cz = np.sin(ph)[None]**.7 * th[:, None] * (1 + .25 * noise2(ss[:, None] * 14 + i, ph[None] * 2.2 + b, seed + 5)) - np.abs(np.cos(ph))[None]**2 * wd[:, None] * .28 + .030 * (H / 5)
                v = mid[:, None] + w * cx[..., None] + np.array([0, 0, 1.]) * cz[..., None]; v2 = mid[:, None] + w * cx[..., None] + np.array([0, 0, 1.]) * (np.minimum(cz, -np.abs(np.cos(ph))[None]**2 * wd[:, None] * .28) - .004)[..., None]
                g.add(v.reshape(-1, 3), G.grid_faces(ns, m, flip=True), 1); 
                if lod == 0: g.add(v2.reshape(-1, 3), G.grid_faces(ns, m), 1)
    if lod == 0:
        v, t, tip = G.needles(np.array([[0, 0, H * .90], [0, 0, H * .95], [0, 0, H * 1.0]]), 500, .08, .012, rng); g.add(v, t, 0, np.stack([tip * 0 + .5] * 4, 1))
    return g, B


PALETTE = {
    'classic': ([(.55, .012, .02), (.60, .30, .05), (.02, .20, .07), (.02, .07, .35)], [(1., .16, .06), (1., .60, .16), (.12, 1., .28), (.12, .34, 1.), (1., .16, .55)]),
    'gold': ([(.62, .30, .05), (.70, .45, .20), (.45, .02, .02)], [(1., .50, .15)]),
    'red': ([(.60, .012, .02), (.75, .70, .66)], [(1., .62, .26), (1., .12, .06)]),
    'fairy': ([], [(1., .58, .22), (1., .66, .32), (1., .74, .46)]),
    'ice': ([(.55, .62, .75), (.05, .13, .42), (.70, .72, .78)], [(.55, .76, 1.), (.9, .95, 1.)]),
}


def ornaments(B, seed, scheme, H=5., n=640, turns=15, inner=220, plain=False):
    """baubles, string lights and a garland for a fir's boughs (plain: only the lights). materials: 0 bauble, 1 bulb, 2 gold metal, 3 star, 4 wire"""
    rng = np.random.default_rng(seed + 900); g = Geo(); balls, bulbs = PALETTE[scheme]; k = H / 5
    bv, bf = G.sphere(1., 20, 13); cap = G.cyl(.24, .24, .24, 10)
    for P, L, a, z in B:
        if plain or z > H * .90 or z < H * .12: continue
        if rng.random() < .50:
            r = k * rng.choice([.058, .072, .088]) * (1.1 - .3 * z / H); s = .80 + .15 * rng.random(); i = s * (len(P) - 1); p = P[int(i)] + (P[min(int(i) + 1, len(P) - 1)] - P[int(i)]) * (i % 1); p = p + np.array([np.cos(a), np.sin(a), 0]) * .02 * k - [0, 0, r + .05 * k]
            g.add(bv * r, bf, 0, balls[rng.integers(len(balls))], at=p); g.add(cap[0] * r + [0, 0, r * .96], cap[1], 2, (.8, .5, .2), at=p)
    # the lights wind round the tree in a spiral, sitting on the boughs
    pts = []
    tips = np.array([P[int(.86 * (len(P) - 1))] for P, *_ in B]); prof_z = np.linspace(0, H, 40); rr = np.hypot(tips[:, 0], tips[:, 1]); o = np.argsort(tips[:, 2]); env = np.interp(prof_z, tips[o, 2], np.convolve(np.pad(rr[o], 6, 'edge'), np.ones(13) / 13, 'valid'))
    for i in range(n):
        f = (i / n)**.80; zz = H * (.055 + .87 * f); a = turns * TAU * f + rng.normal() * .03; r = np.interp(zz, prof_z, env) * (1.0 + .05 * rng.normal()); pts.append((r * np.cos(a), r * np.sin(a), zz + rng.normal() * .03 * k))
    for i in rng.integers(len(B), size=inner):          # and more, deeper in the boughs, so the tree glows from inside
        P = B[i][0]; q = P[min(int(rng.uniform(.35, .85) * len(P)), len(P) - 1)]
        if H * .06 < q[2] < H * .93: pts.append((*(q + rng.normal(size=3) * .03 * k),))
    n = len(pts); pts = np.array(pts); c = np.array([(*bulbs[i % len(bulbs)], rng.random()) for i in range(n)]); rad = .021 * k * rng.choice([.8, 1., 1.25], n)
    if plain: v, f = G.many_ico(pts, rad); g.add(v, f, 1, np.repeat(c, 12, 0))
    else:
        bv, bf = G.sphere(1., 10, 7)          # round: some shots come close to these
        for q, r, cc in zip(pts, rad, c): g.add(bv * r, bf, 1, tuple(cc), at=q)
    if plain: return g
    # the star
    a = np.arange(10) * np.pi / 5 + np.pi / 2; q = np.where(np.arange(10) % 2 == 0, .22, .095) * k; rim = np.stack([q * np.cos(a), 0 * a, q * np.sin(a)], 1); v = np.concatenate([rim, [[0, -.055 * k, 0], [0, .055 * k, 0]]]); j = np.arange(10); l = (j + 1) % 10
    g.add(v, np.concatenate([np.stack([j, l, 0 * j + 10], 1), np.stack([l, j, 0 * j + 11], 1)]), 3, flat=True, at=(0, 0, H * 1.0 + .17 * k)); return g


# decorated trees: x, y, height, scheme, star
DECO = [(-6.9, 7.2, 7.6, 'classic'), (7.3, 6.9, 6.7, 'gold'), (-3.3, 9.9, 4.7, 'red'), (3.7, 10.4, 5.0, 'ice'), (-11.3, 3.0, 6.0, 'gold'), (11.4, 2.4, 5.5, 'classic'), (-11.2, -5.6, 5.0, 'ice'), (11.3, -5.9, 5.3, 'red'),
        (-8.4, -13.2, 5.4, 'gold'), (9.0, -13.6, 5.8, 'classic'), (-9.6, -21.5, 6.4, 'classic'), (3.2, -24.5, 4.4, 'gold'), (13.5, -22.5, 5.6, 'ice'), (-3.4, -28.5, 5.2, 'red'), (5.6, -36.6, 4.6, 'classic'), (16.6, -36.8, 5.0, 'gold')]


def _forest(col):
    fm, sm, bm = M.fir(), M.snow(), M.simple('XS_bark', (.045, .026, .016), .85, bump=.5, bscale=14.); ffm, fsm = M.fir('XS_fir_far', True), M.snow('XS_snow_far', True)
    hero = [fir(11 + i, 0, q=.45) for i in range(4)]; hm = [g.mesh(f'XS_firA{i}', [fm, sm, bm]) for i, (g, _) in enumerate(hero)]
    near_ = [fir(21 + i, 0, q=.13) for i in range(4)]; near = [g.mesh(f'XS_firN{i}', [fm, sm, bm]) for i, (g, _) in enumerate(near_)]; proxy = [fir(90 + i, 2)[0].mesh(f'XS_firS{i}', [fm, sm, bm]) for i in range(2)]
    def shade(name, x, y, z, h):          # a light stand-in casts the tree's shadow
        o = _obj(col, name, proxy[len(name) % 2], (x, y, z), x, h / 5 * .93); o.visible_camera = False; o.visible_glossy = False; o.visible_diffuse = False
    mid = [fir(40 + i, 1)[0].mesh(f'XS_firB{i}', [ffm, fsm, bm]) for i in range(5)]; low = [fir(70 + i, 2)[0].mesh(f'XS_firC{i}', [ffm, fsm, bm]) for i in range(4)]
    om = [M.bauble(), M.bulb(), M.simple('XS_gold', (.80, .47, .16), .28, 1.), M.star(), M.simple('XS_wire', (.01, .02, .01), .6)]; orn = {}; lit = [ornaments(B, 50 + i, 'fairy', n=420, turns=11, inner=120, plain=True).mesh(f'XS_ornN{i}', om) for i, (_, B) in enumerate(near_)]       # lights alone for some of the trees near by
    rng = np.random.default_rng(8); taken = []
    for i, (x, y, h, sch) in enumerate(DECO):
        k = i % 4; z = float(ground(x, y)) - .05; rot = math.atan2(x, -7. - y) + rng.normal() * .15; o = _obj(col, f'XS_deco{i}', hm[k], (x, y, z), rot, h / 5, shadow=False); shade(f'XS_shade_d{i}', x, y, z, h)
        if (k, sch) not in orn: orn[k, sch] = ornaments(hero[k][1], k, sch).mesh(f'XS_orn_{k}_{sch}', om)
        _obj(col, f'XS_deco{i}_orn', orn[k, sch], (x, y, z), rot, h / 5, shadow=False); taken.append((x, y, h * .34))
    b = Geo(); b.add(np.zeros((4 * len(DECO), 3)), np.arange(4 * len(DECO)).reshape(-1, 4), 0, uv=np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (len(DECO), 1, 1))); o = _obj(col, 'XS_starburst', b.mesh('XS_starburst', [M.starburst()]), shadow=False)
    o['centres'] = [float(q) for x, y, h, _ in DECO for q in (x, y, ground(x, y) - .05 + h * 1.034)]; o['sizes'] = [.42 * h for _, _, h, _ in DECO]
    def free(x, y, r):
        d = math.hypot(x, y + 3.2)
        if d < 12.6 + r: return False
        if y < -3 and abs(x) < 6.2 + .22 * (-3 - y) + r and y > -21: return False                     # the cameras' lawn
        if path_dist(np.array(x), np.array(y)) < 2.2 + r: return False
        if math.hypot(x - CABIN[0], y - CABIN[1]) < 7.5 + r or (abs(x - CABIN[0]) < 4 + r and -36 > y > CABIN[1] - 3) or math.hypot(x - SLEIGH[0], y - SLEIGH[1]) < 3.4 + r: return False
        if abs(math.atan2(x, y)) < .20 and d < 75: return False                                        # the valley behind the stage
        return all((x - a)**2 + (y - b)**2 > (r + q)**2 * .8 for a, b, q in taken)
    for n, r0, r1, h0, h1, meshes, tag in ((74, 13.5, 35, 4.6, 8.8, near, 'A'), (500, 33, 105, 6., 11., mid, 'B'), (1300, 100, 235, 7.5, 11.5, low, 'C')):
        k = tries = 0
        while k < n and tries < n * 40:
            tries += 1; a = rng.random() * TAU; r = math.sqrt(rng.random() * (r1**2 - r0**2) + r0**2); x, y = r * math.sin(a), r * math.cos(a) - 3.2; h = h0 + (h1 - h0) * rng.random()**1.4
            if not free(x, y, h * (.24 if tag == 'A' else .20)): continue
            if tag == 'C' and noise2(x * .018, y * .018, 77) < -.25: continue
            j = rng.integers(len(meshes)); o = _obj(col, f'XS_fir{tag}{k}', meshes[j], (x, y, float(ground(x, y)) - .08), rng.random() * TAU, h / 5, shadow=False); o.rotation_euler[0] = rng.normal() * .02
            if tag == 'A' and k % 3 == 0: q = _obj(col, f'XS_firA{k}_lights', lit[j], o.location, 0., h / 5, shadow=False); q.rotation_euler = o.rotation_euler
            taken.append((x, y, h * (.24 if tag == 'A' else .20)))
            if tag == 'A' or (tag == 'B' and math.hypot(x, y) < 40): shade(f'XS_shade_{tag}{k}', x, y, o.location.z, h)
            k += 1


# ---------------------------------------------------------------- the stage
def _arc(r, a0, a1, n=80): a = np.linspace(a0, a1, n); r = np.broadcast_to(r, a.shape); return np.stack([C[0] + r * np.sin(a), C[1] + r * np.cos(a)], 1)


def TIERS():
    """(inner radius at each angle, angles from-to, height below, height)"""
    e = lambda a: np.array([PL.riser1_edge(q) for q in np.degrees(a)]); r = np.radians
    return [(e, r(PL.RISER1[0]), r(PL.RISER1[1]), 0., LEVEL[1]), (lambda a: 0 * a + PL.R2, r(PL.RISER2[0]), r(PL.RISER2[1]), LEVEL[1], LEVEL[2]), (lambda a: 0 * a + PL.R3, r(PL.RISER2[0]), r(PL.RISER2[1]), LEVEL[2], LEVEL[3])]


def _platform(g, inner, outer, z0, z1, top, side):
    """a slab between two polylines (inner may be None: a fan to the centroid); side walls on the outline"""
    n = len(outer); O = np.c_[outer, np.full(n, z1)]
    if inner is None:
        c = [[*outer.mean(0), z1]]; j = np.arange(n); g.add(np.concatenate([O, c]), np.stack([(j + 1) % n, j, 0 * j + n], 1), top, flat=True); loop = outer
    else:
        I = np.c_[inner, np.full(n, z1)]; g.add(np.concatenate([I, O]), np.stack([np.arange(n - 1) + n, np.arange(n - 1) + n + 1, np.arange(n - 1) + 1, np.arange(n - 1)], 1)[:, ::-1], top, flat=True); loop = np.concatenate([outer, inner[::-1]])
    m = len(loop); j = np.arange(m); k = (j + 1) % m; g.add(np.concatenate([np.c_[loop, np.full(m, z0)], np.c_[loop, np.full(m, z1)]]), np.stack([k, j, j + m, k + m], 1), side, flat=True)


def _stage(col):
    # 0 floor, 1 panel wood, 2 trim, 3 snow, 4 garland, 5 bulb, 6 dark
    mats = [M.planks('XS_floor', snowy=1.), M.planks('XS_panel', .14, ((.085, .012, .010), (.17, .026, .018)), polar=6., rough=.5), M.simple('XS_trim', (.62, .36, .13), .35, .85, bump=.1), M.snow(), M.fir('XS_garland'), M.bulb(), M.simple('XS_rope', (.02, .02, .02), .8),
            M.simple('XS_ribbon_red', (.42, .010, .016), .38, Sheen_Weight=.5, Coat_Weight=.2)]
    g = Geo(); a = np.linspace(-np.pi, np.pi, 361)[:-1]; rim = np.c_[C[0] + r_edge(a) * np.sin(a), C[1] + r_edge(a) * np.cos(a)]; _platform(g, None, rim, SNOW_Z - .4, 0., 0, 1)
    edges = []
    for i, (r, a0, a1, z0, z1) in enumerate(TIERS()):
        n = 160; aa = np.linspace(a0, a1, n); I = _arc(r(aa), a0, a1, n); O_ = _arc(r_edge(aa) - .02, a0, a1, n); _platform(g, I, O_, z0, z1, 0, 1)
        side = lambda p, q: p + (q - p) * np.linspace(0, 1, 30)[:, None]; full = np.concatenate([side(O_[0], I[0])[:-1], I, side(I[-1], O_[-1])[1:]]); edges.append((np.c_[full, np.full(len(full), z1)], z1 - z0))
    v, f = G.tube(np.c_[rim, np.full(len(rim), -.02)], .028, 6, closed=True); g.add(v, f, 2)
    for P, h in edges: v, f = G.tube(P + [0, 0, -.018], .020, 6); g.add(v, f, 2)
    rng = np.random.default_rng(3)
    # garlands with lights: swags along the front, straight on the risers
    def garland(P, every, sag, r=.075, bulbs=15, bow=True):
        P = np.asarray(P, float); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); k = max(1, round(s[-1] / every)); u = np.linspace(0, s[-1], k * 14 + 1); f = u / s[-1] * k % 1; Q = np.stack([np.interp(u, s, P[:, c]) for c in range(3)], 1); Q[:, 2] -= sag * 4 * f * (1 - f)
        v, t, tip = G.needles(Q, 520, r, .010, rng); g.add(v, t, 4, np.stack([tip * 0 + 1, tip, tip, .35 + .6 * tip], 1))
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); w = np.arange(.05, L[-1], 1 / bulbs); b = np.stack([np.interp(w, L, Q[:, c]) for c in range(3)], 1); n = unit(np.c_[b[:, :2] - C, np.zeros(len(b))]) if abs(P[len(P) // 2][1] + 3.2) < 0 else 0
        b = b + unit(rng.normal(size=b.shape)) * r * .62; c = np.array([(*(1., .46, .13), rng.random()) for _ in b]); v, f_ = G.many_ico(b, .0125); g.add(v, f_, 5, np.repeat(c, 12, 0))
        if bow and sag:
            for q in np.linspace(0, s[-1], k + 1): _bow(g, np.array([np.interp(q, s, P[:, c]) for c in range(3)]) + [0, -.05, 0], .17, 7, facing=(0, -1, 0))
    for P, h in edges:
        T = unit(np.gradient(P, axis=0)); Q = P + np.cross([0, 0, 1.], T) * -.05 * np.sign(np.cross([0, 0, 1.], T)[len(P) // 2] @ (P[len(P) // 2] - np.r_[C, 0])) + [0, 0, -.045]; garland(Q, 1.25, .15 if h > .3 else .04, r=.055, bow=False)
    front = rim[(rim[:, 1] < -4.4)]; front = front[np.argsort(front[:, 0])]; e = np.c_[front, np.full(len(front), -.05)] + [0, -.06, 0]; garland(e, 1.45, .17)
    # snow along the front lip and round the back rim, uneven
    def lip(P, w, h, seed, inward):
        n = len(P); ph = np.linspace(0, np.pi, 9); u = np.arange(n) * .11; amp = np.clip(.62 + .75 * noise2(u, 0, seed) + .3 * noise2(u * 3.1, 0, seed + 1), 0.02, 1.3); amp[:4] *= np.linspace(0, 1, 4); amp[-4:] *= np.linspace(1, 0, 4)
        d = unit(np.c_[(np.r_[C, 0] - P)[:, :2], np.zeros(n)]); ww = w * (.55 + .45 * amp); v = P[:, None] + d[:, None] * (inward * ww[:, None] + np.cos(ph)[None] * ww[:, None])[..., None] + np.array([0, 0, 1.]) * (np.sin(ph)[None]**.75 * (h * amp)[:, None] * (1 + .2 * noise2(u[:, None] * 4, ph[None] * 1.7, seed + 2)))[..., None]; g.add(v.reshape(-1, 3), G.grid_faces(n, 9, flip=inward < 5), 3)
    fine = lambda P, n: np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(P)), P[:, c]) for c in range(3)], 1)
    lip(fine(np.c_[front, np.full(len(front), -.004)], 420), .15, .085, 51, .72)
    # a rail round the back, with snow on it
    n = 288; aa = np.linspace(-96, 96, n); ar = np.radians(aa); rr = r_edge(ar) - .10; xy = np.stack([C[0] + rr * np.sin(ar), C[1] + rr * np.cos(ar)], 1); base = np.array([PL.floor_z(*(C + (q - C) * .985)) or 0. for q in xy]); k = np.hanning(25); top = np.convolve(np.pad(base, 12, 'edge'), k / k.sum(), 'valid') + .74
    P = np.c_[xy, top]; v, f = G.tube(P, .045, 8); g.add(v, f, 1); v, f = G.tube(P - [0, 0, .33], .025, 6); g.add(v, f, 1); garland(fine(P - [0, 0, .06], 400), 1.6, .20, r=.07, bow=False)
    lip(fine(P + [0, 0, .035], 700), .062, .075, 77, 0.)
    for i in range(0, n, 13): v, f = G.bevel_box(.07, .07, top[i] - base[i] + .06, .01)[:2]; g.add(v, f, 1, M=rotz(-ar[i]), at=(*xy[i], base[i]))
    # steps at the front left and right corner
    for sx in (-1, 1):
        for k in range(2): v, f = G.bevel_box(1.3, .32, .14, .012)[:2]; g.add(v, f, 0, at=(sx * 4.6, -5.62 - .30 * k, -.16 - .15 * k)); 
        for q in (-.6, .6): v, f = G.bevel_box(.07, .62, .42, .01)[:2]; g.add(v, f, 1, at=(sx * 4.6 + q, -5.73, SNOW_Z - .14))
    _obj(col, 'XS_stage', g.mesh('XS_stage', mats))


def _bow(g, p, size, mat, facing=(0, -1, 0), up=(0, 0, 1), tails=True, loops=2):
    """a ribbon bow; loops=2 a flat bow, more: a rosette"""
    p = np.asarray(p, float); n = unit(np.asarray(facing, float)); u = np.asarray(up, float); u = unit(u - n * (u @ n)); r = np.cross(u, n); s = np.linspace(0, 1, 13)
    lay = [0., np.pi] if loops == 2 else [k * TAU / loops for k in range(loops)] + [k * TAU / loops + np.pi / loops for k in range(loops)] + [0.4, 0.4 + np.pi]
    for i, a in enumerate(lay):
        k = 1. if i < loops else .72 if i < 2 * loops else .35; el = (.12 if loops == 2 else .30) + (0 if i < loops else .5 if i < 2 * loops else 1.05); d = r * np.cos(a) + u * np.sin(a); out = d * np.cos(el) + n * np.sin(el); lift = -d * np.sin(el) + n * np.cos(el); w = np.cross(out, lift)
        th = np.pi * 2 * s; L = size * k; P = p + n * size * .05 + out[None] * (L * np.sin(np.pi * s)**.8 * (1. - .06 * np.cos(th)))[:, None] + lift[None] * (L * .30 * np.sin(th))[:, None]
        v, f = G.ribbon_strip(P, w, size * (.42 if loops == 2 else .34) * (.45 + .55 * np.sin(np.pi * s)**.6)); g.add(v, f, mat)
    if tails and loops == 2:
        for sg in (-1, 1): q = np.linspace(0, 1, 7)[:, None]; P = p + n * (.03 + .05 * np.sin(q * 3)) * size + (r * sg * .42 - u * .95) * q * size; v, f = G.ribbon_strip(P, r, size * .30); g.add(v, f, mat)
    v, f = G.sphere(size * .15, 10, 7); g.add(v, f, mat, at=p + n * size * .08)


# ---------------------------------------------------------------- lamps, strings of lights
POSTS = [math.radians(a) for a in (-103, -68, -33, 33, 68, 103)]


def _lantern(g, p, s=1., mats=(0, 1, 2)):
    """a small storm lantern hanging from p. mats: metal, glass glow, flame"""
    p = np.asarray(p, float); m, gl, fl = mats
    for prof, mm in (([(.001, 0), (.085, 0), (.095, .015), (.09, .035), (.001, .035)], m), ([(.001, .30), (.10, .285), (.105, .30), (.06, .355), (.03, .37), (.028, .40), (.001, .405)], m), ([(.066, .035), (.076, .10), (.078, .20), (.066, .288)], gl), ([(.001, .06), (.020, .085), (.024, .115), (.012, .165), (.001, .19)], fl)):
        v, f = G.lathe(prof, 16); g.add(v * s, f, mm, at=p - [0, 0, .46 * s])
    for a in np.arange(4) * TAU / 4 + .4: v, f = G.tube(np.array([[.088 * np.cos(a), .088 * np.sin(a), .03], [.092 * np.cos(a), .092 * np.sin(a), .16], [.088 * np.cos(a), .088 * np.sin(a), .29]]) * s, .005 * s, 5); g.add(v, f, m, at=p - [0, 0, .46 * s])
    a = np.linspace(0, np.pi, 11); v, f = G.tube(np.stack([.05 * np.cos(a), 0 * a, .395 + .065 * np.sin(a)], 1) * s, .005 * s, 5); g.add(v, f, m, at=p - [0, 0, .46 * s])


LANTERNS = []       # world positions of flames, filled by _lamps


def _lamps(col):
    mats = [M.simple('XS_iron', (.025, .024, .026), .45, .8), M.halo('XS_glass') if False else _glass_mat(), M.glow('XS_flame', (1., .52, .16), 30.), M.simple('XS_post', (.060, .030, .016), .75, bump=.5, bscale=9.), M.snow(), M.bulb('XS_festoon', 8., .10, .22), M.simple('XS_rope', (.02, .02, .02), .8), M.fir('XS_garland'), M.simple('XS_ribbon_red', (.42, .01, .016), .38), M.bulb()]
    g = Geo(); rng = np.random.default_rng(12); L = []; tops = []
    for a in POSTS:
        r = float(r_edge(a)) + .30; x, y = C[0] + r * math.sin(a), C[1] + r * math.cos(a); z = float(ground(x, y)) - .3; H = 4.3 if abs(a) > 1.7 else 4.7; v, f = G.cyl(.075, .058, H - z, 12); g.add(v, f, 3, at=(x, y, z)); tops.append(np.array([x, y, H - .10])); v, f = G.sphere(.12, 14, 9, .75); g.add(v, f, 4, at=(x, y, H + .02))
        s = np.linspace(0, 1, 90)[:, None]; w = s[:, 0] * TAU * 7; P = np.array([x, y, z + .5]) + np.stack([.085 * np.cos(w), .085 * np.sin(w), s[:, 0] * (H - z - .8)], 1); v, t, tip = G.needles(P, 620, .085, .011, rng); g.add(v, t, 7, np.stack([tip * 0 + 1, tip, tip, .35 + .6 * tip], 1)); b = P[::2] + rng.normal(size=(45, 3)) * .012 + unit(P[::2] - [x, y, 0] - np.c_[0 * P[::2, :2], P[::2, 2]]) * .022; v, f = G.many_ico(b, .013); g.add(v, f, 9, np.repeat(np.c_[np.tile([1., .46, .13], (45, 1)), rng.random(45)], 12, 0))
        inn = unit(np.r_[C, 0] - np.array([x, y, 0])); inn = inn if abs(a) < 1.7 else np.array([-np.sign(x), -.25, 0]); arm = np.array([x, y, H - .62]); q = np.linspace(0, 1, 9)[:, None]; P = arm + inn * q * .48 + np.array([0, 0, 1.]) * .16 * np.sin(q * np.pi * .8); v, f = G.tube(P, .014, 6); g.add(v, f, 0); _lantern(g, P[-1] - [0, 0, .01], 1.0); L.append(P[-1] - [0, 0, .34]); _bow(g, np.array([x, y, H - .75]) - np.array([0, .09, 0]), .16, 8)
    def festoon(a, b, sag, n):
        s = np.linspace(0, 1, 40); P = a + (b - a) * s[:, None]; P[:, 2] -= sag * 4 * s * (1 - s); v, f = G.tube(P, .006, 5); g.add(v, f, 6); s = (np.arange(n) + .5) / n; Q = a + (b - a) * s[:, None]; Q[:, 2] -= sag * 4 * s * (1 - s)
        for q in Q: v, f = G.cyl(.012, .013, .04, 8); g.add(v, f, 6, at=q - [0, 0, .045])
        for q in Q: v, f = G.sphere(.030, 12, 8, 1.15); g.add(v, f, 5, (1., .47, .14, rng.random()), at=q - [0, 0, .078])
    for i in range(5): d = np.linalg.norm(tops[i + 1] - tops[i]); festoon(tops[i], tops[i + 1], .10 * d, int(d / .42))
    for i, (tx, ty, th, _) in ((0, DECO[6]), (5, DECO[7]), (2, DECO[2]), (3, DECO[3])): e = np.array([tx, ty, th * .72]); d = np.linalg.norm(e - tops[i]); festoon(tops[i], e, .11 * d, int(d / .42))
    # lamp posts along the path and lanterns standing in the snow
    for x, y, h in ((-1.9, -9.6, 2.3), (3.3, -14.4, 2.5), (2.5, -20.5, 2.5), (8.4, -25.2, 2.5), (6.6, -31.5, 2.5)):
        z = float(ground(x, y)); 
        if x == -1.9: x = -7.4; y = -8.6; z = float(ground(x, y))
        v, f = G.cyl(.05, .04, h + .3, 10); g.add(v, f, 3, at=(x, y, z - .3)); s = np.linspace(0, 1, 13); a = s * np.pi; sg = 1 if x < 0 else -1; P = np.stack([x + sg * (.17 - .17 * np.cos(a)), 0 * s + y, z + h + .24 * np.sin(a)], 1); v, f = G.tube(P, .016, 6); g.add(v, f, 0); _lantern(g, P[-1], 1.15); L.append(P[-1] - [0, 0, .4]); v, f = G.sphere(.075, 12, 8, .7); g.add(v, f, 4, at=(x + sg * .17, y, z + h + .26))
    for x, y in ((-3.5, -6.45), (3.2, -6.6), (-6.9, -6.2), (6.8, -6.4), (-8.9, .8), (8.9, .2), (-5.2, 6.2), (5.4, 6.2), (-5.6, -12.9), (-3.5, -15.7)): z = float(ground(x, y)); _lantern(g, (x, y, z + .55), 1.25); L.append(np.array([x, y, z + .22]))
    LANTERNS[:] = [tuple(map(float, p)) for p in L]; _obj(col, 'XS_lamps', g.mesh('XS_lamps', mats))
    for i, p in enumerate(L):
        l = bpy.data.lights.new(f'XS_lantern{i}', 'POINT'); l.color = (1., .50, .20); l.energy = 16. if i < 6 else 20.; l.shadow_soft_size = .07; l.use_custom_distance = True; l.cutoff_distance = 9.; l.use_shadow = False; o = bpy.data.objects.new(f'XS_lantern{i}', l); o.location = p; col.objects.link(o)
    # halos: cards turned to the camera by apply()
    h = Geo(); n = len(L); h.add(np.zeros((4 * n, 3)), np.arange(4 * n).reshape(-1, 4), 0, np.repeat([(1.0 * .10, .48 * .10, .16 * .10, 1)], 4 * n, 0), uv=np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (n, 1, 1))); o = _obj(col, 'XS_halos', h.mesh('XS_halos', [M.halo()]), shadow=False); o['centres'] = np.array(L).ravel().tolist()


def _glass_mat():
    m, n = M.material('XS_glass')
    if not n: return m
    f = n.new('ShaderNodeLayerWeight', None, Blend=.4).outputs['Facing']; e = n.new('ShaderNodeEmission', None, Color=(1., .47, .14), Strength=n.mul(n.prop('xs_lights'), n.mixf(f, 2.6, .5))).outputs[0]; tr = n.new('ShaderNodeBsdfTransparent').outputs[0]
    M.out(n, n.new('ShaderNodeMixShader', None, _0=.55, _1=tr, _2=e).outputs[0]); m.surface_render_method = 'BLENDED'; return m


# ---------------------------------------------------------------- presents
def _presents(col):
    pap = M.papers(); np_ = len(pap); sat = [M.simple(f'XS_satin{i}', c, .30, .15, Sheen_Weight=.6, Coat_Weight=.25) for i, c in enumerate([(.50, .012, .02), (.70, .40, .10), (.78, .76, .72), (.02, .16, .07), (.03, .08, .32)])]; sn = M.snow(); mats = pap + sat + [sn]; S0, SN = np_, np_ + 5
    names = [m.name.replace('XS_paper_', '') for m in pap]; pair = dict(redstripe=1, candy=3, greendot=0, golddot=0, navystar=1, redstar=1, blueflake=2, whiteflake=4, greentree=0, tealtree=1, redplaid=1, greenplaid=0)
    sizes = [(.46, .46, .34), (.62, .42, .24), (.34, .34, .40), (.30, .30, .26), (.70, .50, .30), (.26, .20, .16), (.40, .28, .12), (.50, .50, .50), (.22, .22, .22), (.36, .36, .20), (.80, .24, .16), (.30, .22, .44)]
    kinds = []; rng = np.random.default_rng(5)
    for i, k in enumerate(names):
        w, d, h = sizes[i]; g = Geo(); u = .34; rb = S0 + pair[k]; rw = .055 if w > .3 else .036; e = .0035
        if i in (8, 3):       # a round box
            r = w / 2; prof = [(1e-3, 0), (r, 0), (r, h * .76), (r, h * .76)]; v, f = G.lathe(prof, 40); a = np.arange(40) / 40 * TAU * r / u
            U = np.zeros((40, 4, 2)); U[:, 0] = np.c_[a, 0 * a]; U[:, 1] = np.c_[a, 0 * a + h / u]; g.add(v, f, i, uv=np.stack([np.stack([v[f][:, c, :2].sum(1) * 0 + np.arctan2(v[f][:, c, 1], v[f][:, c, 0]) % TAU * r / u + ((c in (1, 2)) & (f[:, 1] < 4)) * TAU * r / u, v[f][:, c, 2] / u], 1) for c in range(4)], 1)); v, f = G.lathe([(r * 1.05, h * .70), (r * 1.05, h - .01), (r * 1.03, h), (1e-3, h)], 40); g.add(v, f, S0 + 2 if pair[k] != 2 else S0)
            for a in (0, np.pi / 2): d_ = np.array([np.cos(a), np.sin(a), 0]); P = np.array([d_ * r * 1.055 + [0, 0, 0], d_ * r * 1.055 + [0, 0, h + e], -d_ * r * 1.055 + [0, 0, h + e], -d_ * r * 1.055]); v, f = G.ribbon_strip(P, [-d_[1], d_[0], 0], rw); g.add(v, f, rb, flat=True)
        else:
            lid = i % 3 == 0; v, f, uv = G.bevel_box(w, d, h * (.8 if lid else 1), .010, u); g.add(v, f, i, uv=uv); ow, od = w, d
            if lid: v, f, uv = G.bevel_box(w * 1.045, d * 1.045, h * .26, .010, u); g.add(v, f, S0 + (2 if pair[k] != 2 else 0) if i % 2 else i, uv=uv, at=(0, 0, h * .74)); ow, od = w * 1.045, d * 1.045
            for ax, (a, c) in enumerate(((ow, 0), (0, od))):
                dv = np.array([a / 2 + e, c / 2 + e, 0]) * [ax == 0, ax == 1, 0]; P = np.array([dv, dv + [0, 0, h + e], -dv + [0, 0, h + e], -dv]); q = [P[0], P[1] - [0, 0, .006], P[1] - unit(dv) * .006, P[2] + unit(dv) * .006, P[2] - [0, 0, .006], P[3]]; v, f = G.ribbon_strip(q, [ax == 1, ax == 0, 0], rw); g.add(v, f, rb, flat=True)
        _bow(g, (0, 0, h), min(.17, .42 * min(w, d)), rb, facing=(0, 0, 1), up=(0, 1, 0), loops=5 if i % 2 else 6, tails=False)
        for sg in (-1, 1): q = np.linspace(0, 1, 8); P = np.stack([sg * .5 * w * .8 * q, .3 * d * q * (1 if i % 2 else -1), h + .01 + .03 * np.sin(q * np.pi * 2.5) * (1 - q * .5) + .004], 1); v, f = G.ribbon_strip(P, unit([-.3 * d, .4 * w * sg, 0]), rw * .8); g.add(v, f, rb)
        me = g.mesh(f'XS_present{i}', mats)
        # the same box with a little snow on it
        s = Geo().join(g); ax = np.concatenate([[-1.015, -1.], np.linspace(-.96, .96, 15), [1., 1.015]]); nx = len(ax); X, Y = np.meshgrid(ax, ax, indexing='ij'); rr = np.maximum(np.abs(X), np.abs(Y)); rnd = i in (8, 3)
        if rnd: q = np.maximum(np.hypot(X, Y), 1e-6); X, Y = X * rr / q, Y * rr / q       # the square grid pressed into a disc
        lump = np.clip(.62 + .55 * noise2(X * 2.1 + i, Y * 2.1, 3 + i) + .2 * noise2(X * 5.3 + i, Y * 5.3, 13 + i), .1, 1.2); e = np.clip(1 - np.clip((rr - .55) / .45, 0, 1)**3, 0, 1)**.6; sc = (1.05 if rnd else 1.045 if i % 3 == 0 else 1.) * 1.0
        Z = h + .007 + (.022 + .040 * lump) * e; Z = np.where(rr > 1.007, h - .012 - .022 * lump, Z); s.add(np.stack([X * w / 2 * sc, Y * d / 2 * sc, Z], -1), G.grid_faces(nx, nx), SN); kinds.append((me, s.mesh(f'XS_present{i}s', mats), sizes[i], i in (8, 3)))
    # heaps: a layer on the snow, then smaller ones resting on a lid below
    k = [0]
    def heap(cx, cy, r, n, seed, avoid=None, big=1.0, z0=None):
        rng = np.random.default_rng(seed); base = []
        for tr in range(n * 60):
            if len(base) >= n: break
            i = rng.integers(len(kinds))
            if i in [b[6] for b in base[-4:]]: continue
            w, d, h = kinds[i][2]; s = big * (.85 + .35 * rng.random()); q = math.hypot(w, d) * .5 * s; a = rng.random() * TAU; rr = r * math.sqrt(rng.random()); x, y = cx + rr * math.cos(a), cy + rr * math.sin(a) * .7
            if avoid and avoid(x, y, q): continue
            if any(math.hypot(x - b[0], y - b[1]) < (q + b[2]) * .93 for b in base): continue
            z = (float(ground(x, y)) if z0 is None else z0) - (.03 if z0 is None else 0); yaw = rng.random() * TAU; _obj(col, f'XS_p{k[0]}', kinds[i][1 if rng.random() < .55 and z0 is None else 0], (x, y, z), yaw, s); k[0] += 1; base.append((x, y, q, z + h * s, min(w, d) * s, yaw, i))
        for x, y, q, top, m, yaw, below in list(base):
            for lev in range(2):
                if rng.random() < (.62 if lev == 0 else .35):
                    j = [c for c in range(len(kinds)) if c != below and max(kinds[c][2][:2]) * .9 < m * .98]
                    if not j: break
                    i = below = j[rng.integers(len(j))]; w, d, h = kinds[i][2]; s = big * .88; yaw += .35 * rng.normal() + .3; _obj(col, f'XS_p{k[0]}', kinds[i][1 if rng.random() < .4 and z0 is None else 0], (x + rng.normal() * .02, y + rng.normal() * .02, top + .0), yaw, s); k[0] += 1; top += h * s; m = min(w, d) * s
                else: break
    stage_free = lambda x, y, q: math.hypot(x, y + 3.2) < float(r_edge(math.atan2(x, y + 3.2))) + q + .12
    for i, (x, y, h, _) in enumerate(DECO):
        if y < -23: continue
        heap(x, y, h * .30 + .55, 9 if h < 5.2 else 13, 100 + i, lambda a, b, q, x=x, y=y, h=h: stage_free(a, b, q) or math.hypot(a - x, b - y) < h * .10 + q)
    step = lambda a, b, q: abs(abs(a) - 4.6) < .75 + q and b > -7.0 - q
    heap(-4.4, -7.9, 1.5, 9, 201, lambda a, b, q: step(a, b, q) or stage_free(a, b, q) or path_dist(np.array(a), np.array(b)) < 1.7 + q or math.hypot(a + 3.5, b + 6.45) < .22 + q); heap(4.7, -7.9, 1.4, 8, 202, lambda a, b, q: step(a, b, q) or stage_free(a, b, q) or math.hypot(a - 3.2, b + 6.6) < .22 + q)
    heap(-6.6, -6.7, 1.1, 6, 203, lambda a, b, q: stage_free(a, b, q) or math.hypot(a + 7.4, b + 8.6) < .3 + q); heap(6.7, -6.7, 1.1, 6, 204, lambda a, b, q: step(a, b, q) or stage_free(a, b, q))
    heap(-2.9, -14.9, .8, 4, 205, None)
    # a few on the stage itself, in the empty front corners and behind the piano
    for x, y, i, yaw, s in ((-5.6, -4.3, 0, .4, .9), (-5.15, -4.45, 5, 1.2, 1.), (5.75, -4.1, 3, .2, 1.), (5.4, -4.35, 11, 1.9, .9), (5.85, -3.55, 7, .7, .8), (-5.95, -3.6, 2, .9, 1.)): _obj(col, f'XS_p{k[0]}', kinds[i][0], (x, y, 0.), yaw, s); k[0] += 1


# ---------------------------------------------------------------- props
def _props(col):
    red = M.simple('XS_red_lacquer', (.36, .010, .012), .25, .0, Coat_Weight=.8, Coat_Roughness=.08); gold = M.simple('XS_gold', (.80, .47, .16), .28, 1.); sn = M.snow(); wood = M.planks('XS_log', .30, ((.060, .028, .013), (.14, .068, .030)), axis=2, rough=.7); velvet = M.simple('XS_velvet', (.10, .012, .02), .8, Sheen_Weight=1., bump=.2)
    sack = M.simple('XS_sack', (.20, .115, .055), .9, bump=.7, bscale=60.); coal = M.simple('XS_coal', (.012, .012, .014), .5, bump=.6); carrot = M.simple('XS_carrot', (.75, .20, .025), .55, bump=.3); knit = _knit(); win = M.glow('XS_window', (1., .50, .16), 3.4); dark = M.simple('XS_darkwood', (.035, .018, .010), .7, bump=.4); garl = M.fir('XS_garland'); blb = M.bulb(); rib = M.simple('XS_ribbon_red', (.42, .01, .016), .38)
    rng = np.random.default_rng(21)
    # ---- the sleigh: side panels cut from a curled outline, a curved shell between them
    g = Geo(); hw = .62
    bot = np.array([[-1.25, .42], [-.9, .30], [-.3, .27], [.4, .28], [.95, .36], [1.30, .58], [1.42, .84], [1.36, 1.06], [1.20, 1.13], [1.10, 1.04]]); topc = np.array([[-1.42, 1.38], [-1.02, 1.24], [-.70, .98], [-.35, .80], [.05, .72], [.45, .72], [.75, .78], [.95, .88], [1.05, .97], [1.10, 1.04]])
    def sm(P, n=48): from_ = np.linspace(0, 1, len(P)); from scipy.interpolate import CubicSpline; return CubicSpline(from_, P)(np.linspace(0, 1, n))
    b, t = sm(bot), sm(topc); n = len(b)
    for s in (-1, 1):
        for th in (0, .045): v = np.stack([np.c_[b[:, 0], np.full(n, s * (hw + th)), b[:, 1]], np.c_[t[:, 0], np.full(n, s * (hw + .05 + th)), t[:, 1]]], 1); g.add(v.reshape(-1, 3), G.grid_faces(n, 2, flip=(s > 0) == (th == 0)), 0)
        v, f = G.tube(np.c_[t[:, 0], np.full(n, s * (hw + .072)), t[:, 1]], .032, 8); g.add(v, f, 1); v, f = G.tube(np.c_[b[:, 0], np.full(n, s * (hw + .03)), b[:, 1]], .022, 8); g.add(v, f, 1)
        ww = np.linspace(0, 2.6 * np.pi, 40); r = .20 * np.exp(-ww * .22); v, f = G.tube(np.stack([-.55 - r * np.cos(ww) * 1.2, 0 * ww + s * (hw + .078), .72 + r * np.sin(ww)], 1), .012, 6); g.add(v, f, 1); v, f = G.tube(np.stack([.35 + r * np.cos(ww) * 1.2, 0 * ww + s * (hw + .066), .52 + r * .8 * np.sin(ww)], 1), .011, 6); g.add(v, f, 1)
        run = sm(np.array([[-1.55, .02], [-.8, 0], [0, 0], [.9, 0], [1.45, .06], [1.80, .30], [1.86, .58], [1.68, .74], [1.52, .62], [1.60, .50]]), 60); v, f = G.tube(np.c_[run[:, 0], np.full(60, s * .50), run[:, 1]], .030, 8); g.add(v, f, 1)
        for x in (-.95, -.05, .85): a = np.linspace(0, 1, 8); v, f = G.tube(np.stack([x + .10 * np.sin(a * 3.1), s * (.50 + .08 * a), .02 + .32 * a], 1), .020, 6); g.add(v, f, 1)
    shell = np.concatenate([[[-1.42, 1.38]], b]); m = len(shell); v = np.stack([np.c_[shell[:, 0], np.full(m, -hw), shell[:, 1]], np.c_[shell[:, 0], np.full(m, hw), shell[:, 1]]], 1); g.add(v.reshape(-1, 3), G.grid_faces(m, 2), 0)
    v, f, _ = G.bevel_box(.52, 1.18, .24, .07); g.add(v, f, 2, at=(-.55, 0, .46)); v, f, _ = G.bevel_box(.16, 1.18, .62, .06); g.add(v, f, 2, M=roty(-.28), at=(-.90, 0, .60))
    p = [(1e-3, 0), (.36, .02), (.50, .20), (.52, .42), (.42, .64), (.24, .78), (.12, .86), (.10, .90), (.17, 1.0), (.20, 1.06), (.12, 1.05)]; v, f = G.lathe(p, 40); w = np.arctan2(v[:, 1], v[:, 0]); k = 1 + .05 * np.sin(w * 9 + v[:, 2] * 5) * smooth(.3, .8, v[:, 2]) + .05 * noise2(w * 2, v[:, 2] * 4, 3); v = v * np.stack([k, k, 1 + 0 * k], 1); g.add(v * 1.12, f, 4, at=(.22, 0, .30)); a = np.linspace(0, TAU, 25); v, f = G.tube(np.stack([.125 * np.cos(a), .125 * np.sin(a), 0 * a], 1) * 1.12, .022, 8); g.add(v, f, 1, at=(.22, 0, .30 + .88 * 1.12))
    # string lights along the sides, presents beside the sack
    for s in (-1, 1): q = t[6:-2:2]; v, f = G.many_ico(np.c_[q[:, 0], np.full(len(q), s * (hw + .11)), q[:, 1] - .05], .013); g.add(v, f, 5, np.repeat(np.c_[np.tile([1., .46, .13], (len(q), 1)), rng.random(len(q))], 12, 0))
    a = math.radians(SLEIGH_YAW); z = float(ground(*SLEIGH)) - .03
    for i, (x, y, h, yaw, sc) in enumerate(((-.52, -.33, .70, .2, .85), (-.50, .30, .70, .5, .8), (.68, .36, .33, .3, .9), (.72, -.34, .33, 1.1, .75), (-.52, -.30, .99, .9, .8))): k = (4, 0, 9, 2, 8)[i]; _obj(col, f'XS_psleigh{i}', bpy.data.meshes[f'XS_present{k}'], (SLEIGH[0] + x * math.cos(a) - y * math.sin(a), SLEIGH[1] + x * math.sin(a) + y * math.cos(a), z + h), a + yaw, sc * .8)
    o = _obj(col, 'XS_sleigh', g.mesh('XS_sleigh', [red, gold, velvet, sn, sack, blb]), (*SLEIGH, float(ground(*SLEIGH)) - .03), math.radians(SLEIGH_YAW))
    # ---- the snowman
    g = Geo(); r_ = np.random.default_rng(1)
    for z, r, sd in ((.38, .47, 1), (1.02, .345, 2), (1.53, .245, 3)): v, f = G.sphere(r, 40, 26, .93); k = 1 + .035 * noise2(v[:, 0] * 5 + sd, v[:, 1] * 5 + v[:, 2] * 4, sd); g.add(v * k[:, None], f, 0, at=(0, 0, z))
    v, f = G.cyl(.034, .002, .26, 12); g.add(v, f, 1, M=rotx(math.pi / 2 + .08), at=(0, -.22, 1.53)); 
    for x, z in ((-.085, 1.61), (.085, 1.61)): v, f = G.sphere(.030, 10, 7); g.add(v, f, 2, at=(x, -.215, z))
    for a in np.linspace(-.62, .62, 6): v, f = G.sphere(.016, 8, 6); g.add(v, f, 2, at=(.13 * np.sin(a) * 1.15, -.232 + .05 * a * a, 1.505 - .105 * np.cos(a)))
    for z, y in ((1.16, -.32), (1.02, -.345), (.88, -.325)): v, f = G.sphere(.028, 10, 7); g.add(v, f, 2, at=(0, y, z))
    a = np.linspace(0, TAU, 40); v, f = G.tube(np.stack([.225 * np.cos(a), .225 * np.sin(a), 1.325 + .015 * np.sin(2 * a)], 1), .052, 10); g.add(v, f, 3); s = np.linspace(0, 1, 9); v, f = G.tube(np.stack([.12 + .05 * s, -.21 - .13 * np.sin(s * 1.9), 1.31 - .42 * s], 1), np.linspace(.045, .055, 9), 10); g.add(v * [1, 1, 1], f, 3)
    v, f = G.lathe([(1e-3, 0), (.30, 0), (.305, .012), (.30, .024), (.185, .03), (.175, .30), (.182, .335), (1e-3, .345)], 32); g.add(v, f, 4, M=rotx(-.12) @ roty(.10), at=(0, .0, 1.725)); v, f = G.lathe([(.188, .035), (.186, .085)], 32); g.add(v, f, 3, M=rotx(-.12) @ roty(.10), at=(0, 0, 1.725))
    for s in (-1, 1):
        P = np.array([[s * .30, 0, 1.08], [s * .50, -.03, 1.20], [s * .72, -.05, 1.38]]); v, f = G.tube(P, [.018, .014, .009], 6); g.add(v, f, 5)
        for d in ((.10, -.02, .12), (.13, 0, .03), (.02, -.03, .14)): v, f = G.tube(np.array([P[-1], P[-1] + np.array(d) * [s, 1, 1]]), [.009, .005], 5); g.add(v, f, 5)
    _obj(col, 'XS_snowman', g.mesh('XS_snowman', [M.snow(), carrot, coal, knit, M.simple('XS_hat', (.02, .02, .025), .6, Sheen_Weight=.5), dark]), (*SNOWMAN, float(ground(*SNOWMAN)) - .05), math.radians(-158), 1.0)
    # ---- candy canes at the stage corners and along the path
    g = Geo(); can = _candy()
    for x, y, h, rt in ((-6.05, -5.45, 1.25, .3), (6.05, -5.45, 1.25, 2.8), (-1.75, -7.4, .85, .1), (2.05, -7.4, .85, 3.0), (-1.5, -10.6, .85, .2), (2.35, -10.4, .85, 2.9), (-.3, -14.6, .85, .2)):
        a = np.linspace(0, np.pi * 1.05, 22); r = h * .17; P = np.concatenate([np.stack([0 * np.linspace(0, 1, 20), 0 * np.linspace(0, 1, 20), np.linspace(-.25, h - r, 20)], 1), np.stack([r - r * np.cos(a), 0 * a, h - r + r * np.sin(a)], 1)[1:]]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); rad = .034 * h / .85; sg = 18; v, f = G.tube(P, rad, sg, caps=False)
        ang = np.tile(np.arange(sg) / sg, len(P)); g.add(v, f, 0, np.stack([np.repeat(s, sg) / .16 / (h / .85), ang, ang * 0, ang * 0 + 1], 1), M=rotz(rt), at=(x, y, float(ground(x, y)))); v, f = G.sphere(rad, 12, 8); g.add(v, f, 1, M=None, at=rotz(rt) @ P[-1] + [x, y, float(ground(x, y))]); _bow(g, np.array([x, y - rad - .005, float(ground(x, y)) + h * .55]), .12 * h / .85, 2)
        v, f = G.sphere(rad * 5.5, 22, 12, .42); v = v * (1 + .10 * noise2(v[:, 0] * 14 + x, v[:, 1] * 14 + y, 5))[:, None]; g.add(v, f, 3, at=(x, y, float(ground(x, y)) - .005)); v, f = G.sphere(rad * 1.5, 12, 8, .6); g.add(v, f, 3, at=rotz(rt) @ np.array([r, 0, h + rad * .75]) + [x, y, float(ground(x, y))])
    _obj(col, 'XS_canes', g.mesh('XS_canes', [can, M.simple('XS_cane_end', (.72, .69, .66), .3), rib, sn]))
    # ---- the cabin
    g = Geo(); W, D, Hw = 5.2, 4.2, 2.5; rl = .15
    for z in np.arange(rl, Hw, rl * 1.86):
        for (a, b_) in (((-W / 2 - .25, -D / 2), (W / 2 + .25, -D / 2)), ((-W / 2 - .25, D / 2), (W / 2 + .25, D / 2)), ((-W / 2, -D / 2 - .25), (-W / 2, D / 2 + .25)), ((W / 2, -D / 2 - .25), (W / 2, D / 2 + .25))): v, f = G.tube(np.array([[*a, z], [*b_, z]]), rl, 10); g.add(v, f, 0)
    pk = 1.95
    for s in (-1, 1): g.add([[s * W / 2, -D / 2, Hw - .1], [s * W / 2, D / 2, Hw - .1], [s * W / 2, 0, Hw + pk]], [[0, 1, 2]] if s > 0 else [[1, 0, 2]], 0, flat=True)
    # roof with a thick soft blanket of snow; the ridge runs along X
    nx, ny = 60, 21; X, Y = np.meshgrid(np.linspace(-W / 2 - .55, W / 2 + .55, nx), np.linspace(-1, 1, ny), indexing='ij'); yy = Y * (D / 2 + .65); zr = Hw + pk - np.abs(yy) * pk / (D / 2) + .05; g.add(np.stack([X, yy, zr], -1), G.grid_faces(nx, ny), 1)
    ed = np.minimum(1, np.minimum((1 - np.abs(Y)) * 9, (1 - np.abs(X) / (W / 2 + .55)) * 14))**.5; zz = Hw + pk - np.sqrt(yy**2 + .10) * pk / (D / 2) + .10 + (.30 + .05 * fbm(X * 1.1, yy * 1.1, 3, 4)) * ed; g.add(np.stack([X * 1.015, yy * 1.03, zz - .03 * (1 - ed)], -1), G.grid_faces(nx, ny), 2)
    v, f, _ = G.bevel_box(.62, .62, 2.0, .03); g.add(v, f, 3, at=(1.35, .45, Hw + .75)); v, f, _ = G.bevel_box(.74, .74, .20, .09); g.add(v, f, 2, at=(1.35, .45, Hw + 2.75))
    def window(x, y, z, w, h, ax=0):
        rot = rotz(ax); 
        v, f, _ = G.bevel_box(w, .04, h, .005); g.add(v, f, 4, M=rot, at=np.array([x, y, z]))
        for dx, dz, ww, hh in ((0, -.05, w + .18, .10), (0, h - .03, w + .18, .10), (-w / 2, -.05, .09, h + .1), (w / 2, -.05, .09, h + .1), (0, 0, .05, h), (0, h / 2 - .02, w, .05)): v, f, _ = G.bevel_box(ww, .10, hh, .008); g.add(v, f, 5, M=rot, at=np.array([x, y, z]) + rot @ np.array([dx, -.02, dz]))
        v, f, _ = G.bevel_box(w + .24, .16, .10, .045); g.add(v, f, 2, M=rot, at=np.array([x, y, z]) + rot @ np.array([0, -.09, .02 - .02]))
    for y, s in ((D / 2 + rl, math.pi), (-D / 2 - rl, 0.)):
        window(-1.55, y, .95, .85, .95, s); window(1.55, y, .95, .85, .95, s)
        rot = rotz(s); v, f, _ = G.bevel_box(.95, .08, 1.95, .02); g.add(v, f, 6, M=rot, at=(0, y, .0)); a = np.linspace(0, TAU, 40); P = np.stack([.24 * np.cos(a), 0 * a - .09, 1.35 + .24 * np.sin(a)], 1) @ rot.T + [0, y, 0]; v, t, tip = G.needles(P, 900, .07, .012, rng); g.add(v, t, 7, np.stack([tip * 0 + .5] * 3 + [.3 + .6 * tip], 1)); _bow(g, np.array([0, y, 1.12]) + rot @ np.array([0, -.15, 0]), .13, 8, facing=rot @ np.array([0, -1., 0]))
    window(-W / 2 - rl, 0, 1.0, .8, .9, -math.pi / 2); window(W / 2 + rl, 0, 1.0, .8, .9, math.pi / 2)
    for s in (-1, 1):
        q = np.arange(-W / 2 - .5, W / 2 + .5, .16); c = np.array([(*PALETTE['classic'][1][i % 5], rng.random()) for i in range(len(q))]); v, f = G.many_ico(np.stack([q, 0 * q + s * (D / 2 + .70), 0 * q + Hw + pk - (D / 2 + .65) * pk / (D / 2) - .02 - .05 * np.abs(np.sin(q * 3))], 1), .032); g.add(v, f, 9, np.repeat(c, 12, 0))
    rot = math.radians(14); o = _obj(col, 'XS_cabin', g.mesh('XS_cabin', [wood, dark, sn, M.planks('XS_stone', .22, ((.05, .05, .055), (.13, .12, .12)), axis=2, rough=.9), win, M.simple('XS_frame', (.30, .16, .08), .6), M.simple('XS_door', (.16, .020, .018), .5, bump=.3), garl, rib, blb]), (*CABIN, float(ground(*CABIN)) - .05), rot)
    for i, (x, y, e) in enumerate(((0, D / 2 + 1.0, 60.), (-1.5, D / 2 + .9, 40.), (1.5, D / 2 + .9, 40.))):
        l = bpy.data.lights.new(f'XS_cabinlight{i}', 'POINT'); l.color = (1., .50, .20); l.energy = e; l.shadow_soft_size = .3; l.use_shadow = False; o = bpy.data.objects.new(f'XS_cabinlight{i}', l); q = rotz(rot) @ np.array([x, y, 1.5]); o.location = (CABIN[0] + q[0], CABIN[1] + q[1], float(ground(*CABIN)) + 1.5); col.objects.link(o)
    n = 14; h = Geo(); h.add(np.zeros((4 * n, 3)), np.arange(4 * n).reshape(-1, 4), uv=np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (n, 1, 1))); o = _obj(col, 'XS_smoke', h.mesh('XS_smoke', [M.smoke()]), shadow=False); q = rotz(rot) @ np.array([1.35, .45, Hw + 2.9]); o['source'] = [float(CABIN[0] + q[0]), float(CABIN[1] + q[1]), float(ground(*CABIN)) + float(q[2])]


def _knit():
    m, n = M.material('XS_scarf')
    if not n: return m
    s = n.sep(n.obj()); st = n.math('FRACT', n.mul(n.add(s[0], n.mul(s[2], 1.3)), 6.)); c = n.mix(n.math('GREATER_THAN', st, .5), (.36, .014, .02), (.02, .13, .07)); h = n.mul(n.math('SINE', n.mul(s[2], 420.)), n.math('SINE', n.mul(n.add(s[0], s[1]), 300.))); M.out(n, M.bsdf(n, c, .9, normal=n.bump(h, .6, .004), Sheen_Weight=.6)); return m


def _candy():
    m, n = M.material('XS_candy')
    if not n: return m
    t = n.sep(n.attr('tint')); a = n.math('FRACT', n.add(t[0], t[1])); b = n.mul(n.rng(a, .50, .52), n.rng(a, .99, .97)); M.out(n, M.bsdf(n, n.mix(b, (.76, .73, .70), (.52, .010, .016)), .22, Coat_Weight=.7, Coat_Roughness=.08)); return m


# ---------------------------------------------------------------- sky, snowfall
STAR_N, FLAKES = 2600, 60000; BOX = np.array([26., 26., 13.])


def _stars(col):
    rng = np.random.default_rng(99); n = STAR_N; z = rng.random(n)**.85 * .98 + .015; a = rng.random(n) * TAU; band = np.exp(-((np.sin(a - .6) * .8 + z * .55 - .3) / .16)**2); keep = rng.random(n) < .45 + .55 * band; d = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)[keep]; n = len(d); mag = np.clip(rng.pareto(2.1, n) * .16 + .07, 0, 1.6)
    rad = 1500.; r = rad * .00052 * (.75 + .9 * np.clip(mag, 0, 1)); u = unit(np.cross(d, [0, 0, 1.])); w = np.cross(u, d); k = np.arange(6) * TAU / 6; v = d[:, None] * rad + (u[:, None] * np.cos(k)[None, :, None] + w[:, None] * np.sin(k)[None, :, None]) * r[:, None, None]; f = np.arange(6 * n).reshape(-1, 6)[:, ::-1]
    c = np.array([(.70, .82, 1.), (1., 1., 1.), (1., .88, .70)])[rng.choice(3, n, p=[.5, .35, .15])] * mag[:, None]; g = Geo(); g.add(v.reshape(-1, 3), f, 0, np.repeat(np.c_[c, rng.random(n)], 6, 0))
    m, nn = M.material('XS_stars')
    if nn:
        a = nn.attr('tint', 'Alpha'); tw = nn.add(1., nn.mul(nn.math('SINE', nn.add(nn.mul(nn.prop('xs_t'), nn.add(1.3, nn.mul(a, 2.6))), nn.mul(a, 251.))), .28)); M.out(nn, nn.new('ShaderNodeEmission', None, Color=nn.attr('tint'), Strength=nn.mul(tw, 3.6)).outputs[0])
    _obj(col, 'XS_stars', g.mesh('XS_stars', [m]), shadow=False)


def _flake_data():
    rng = np.random.default_rng(77); n = FLAKES
    return dict(p=rng.random((n, 3)) * BOX, v=.55 + .55 * rng.random(n), r=.0042 + .0085 * rng.random(n)**2.4, ph=rng.random((n, 2)) * TAU, w=.5 + 1.1 * rng.random((n, 2)), a=.05 + .16 * rng.random((n, 2)), u=rng.random(n), li=.75 + .5 * rng.random(n), sh=unit(rng.normal(size=(n, 3))))
_FL = None


_WX = None
SQUALLS, WEATHER = 1., 6          # WEATHER: the pattern (a seed; 6 blows before the Carol, when the band enters and at the end of Joy)
# SQUALLS 0: an even, light snow; 1: as designed; more: wilder


def _load_weather():
    """the weather, 30 values a second from -60 s on: how thick the snow is (0..1), the wind (m/s, x and y) and the sums of wind and fall, so that every flake's path is continuous however the wind turns.
    It has a mind of its own (slow noise: lulls, flurries, a few squalls, gusts and shifts of direction) and leans a little on the music: more likely to blow hard when it is loud, nearly still when it is soft"""
    global _WX; T = np.arange(-60, 260, 1 / 30); ns = lambda x, s: np.asarray(noise2(x, 0 * x + s * 7.7 + WEATHER * 13.3, 300 + s), float); ga = lambda x, s: np.convolve(np.pad(x, 400, 'edge'), (lambda w: w / w.sum())(np.exp(-.5 * (np.arange(-400, 401) / 30 / s)**2)), 'valid'); loud = np.full(len(T), .5)
    try: A = np.load(os.path.join(OUT, 'audio.npz')); loud = np.interp(T, A['t'], A['loud_slow'])
    except Exception as e: print('stage: the weather does not know the music:', e)
    z = lambda x: (x - x.mean()) / x.std(); m = .5 + .5 * np.tanh(1.1 * z(ns(T / 13., 1))); squall = smooth(.62, .92, .62 * m + .42 * ga(loud, 3.)); k = SQUALLS
    dens = np.clip(.10 + .16 * m + .12 * loud * k + .74 * k * squall, .05, 1.); gust = 1 + .40 * np.tanh(z(ns(T / 2.6, 2))) * (.3 + .7 * squall); speed = (.12 + .30 * m + 2.1 * k * squall) * gust
    turn = .5 + 1.15 * np.tanh(z(ns(T / 19., 3))) + .30 * np.tanh(z(ns(T / 5., 4))); side = np.tanh(3.2 * z(ns(T / 24., 5)))          # which way it blows: across the picture mostly, and now and then it turns round
    w = np.stack([side * np.cos(turn * .7), -.75 * np.sin(turn)], 1) * speed[:, None]; w = np.stack([ga(w[:, q], .35) for q in (0, 1)], 1); fall = 1 + .35 * k * squall; _WX = dict(t=T, dens=ga(dens, 1.2), wind=w, sum=np.cumsum(w, 0) / 30, fall=fall, fsum=np.cumsum(fall) / 30, squall=ga(squall, 1.))


def weather(t):
    if _WX is None: _load_weather()
    f = lambda k: np.interp(t, _WX['t'], _WX[k]); g = lambda k: np.array([np.interp(t, _WX['t'], _WX[k][:, q]) for q in (0, 1)]); return dict(dens=float(f('dens')), wind=g('wind'), sum=g('sum'), fall=float(f('fall')), fsum=float(f('fsum')), squall=float(f('squall')))


def snowfall(t, cam):
    """flake centres, radii and how far each moves while the shutter is open, at time t. The flakes fill a box round the camera, but each one's path is fixed in the world: positions repeat with the box."""
    global _FL
    if _FL is None: _FL = _flake_data()
    F = _FL; W = weather(t); p = F['p'].copy(); k = TAU / BOX[0]; wave = .45 * W['squall']          # the air doesn't move as one: neighbouring parcels run ahead or lag
    p[:, 2] -= F['v'] * W['fsum']; p[:, :2] += F['li'][:, None] * W['sum'] + F['a'] * (1 + 1.5 * W['squall']) * np.sin(F['w'] * t + F['ph'])
    p[:, 0] += wave * np.sin(k * F['p'][:, 1] * 2 + .9 * t); p[:, 2] += .6 * wave * np.sin(k * F['p'][:, 0] * 2 - 1.3 * t + 1.)
    c = np.asarray(cam, float); q = (p - c + BOX / 2) % BOX - BOX / 2; d = np.linalg.norm(q, axis=1); edge = 1 - smooth(.86, 1., np.max(np.abs(q) / (BOX / 2), axis=1)); there = smooth(0., .05, W['dens'] * 1.05 - F['u'])
    v = np.c_[F['li'][:, None] * W['wind'], -F['v'] * W['fall']]; return q + c, np.minimum(F['r'], .0020 * d) * smooth(.7, 1.4, d) * edge * there, v / 60.


def podium():
    """the conductor's platform. motion/ lifts Santa by .20 m; until 2026-12-23 20:00 nobody had built it, and he floated"""
    if bpy.data.objects.get('XS_podium_root'): return
    import instruments; I = instruments.build('podium'); I.root.name = 'XS_podium_root'; I.root.location = (*PL.PODIUM, .20 - I.meta['height']); bpy.context.view_layer.update()


def soft_flakes():
    """feathered edges for the flakes: the near ones looked like white pills. Dithered, so it costs nothing. The middle stays solid: with a see-through one the lens blur makes rings"""
    m = next((m for m in bpy.data.materials if m.name.startswith('XS_flake')), None); o = m and next(x for x in m.node_tree.nodes if x.type == 'OUTPUT_MATERIAL')
    if not m or o.inputs['Surface'].links[0].from_node.type == 'MIX_SHADER': return
    n = m.node_tree; sh = o.inputs['Surface'].links[0].from_socket; w = n.nodes.new('ShaderNodeLayerWeight'); w.inputs['Blend'].default_value = .5; r = n.nodes.new('ShaderNodeMapRange'); r.interpolation_type = 'SMOOTHSTEP'; n.links.new(w.outputs['Facing'], r.inputs['Value'])
    for k, v in (('From Min', .15), ('From Max', .78), ('To Min', 1.), ('To Max', 0.)): r.inputs[k].default_value = v
    x = n.nodes.new('ShaderNodeMixShader'); n.links.new(r.outputs[0], x.inputs[0]); n.links.new(n.nodes.new('ShaderNodeBsdfTransparent').outputs[0], x.inputs[1]); n.links.new(sh, x.inputs[2]); n.links.new(x.outputs[0], o.inputs['Surface']); m.surface_render_method = 'DITHERED'; me = bpy.data.objects['XS_snowfall'].data; me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); me.update()


def _snowfall_obj(col):
    n = FLAKES; g = Geo(); v, f = G.many_ico(np.zeros((n, 3)), np.ones(n)); rng = np.random.default_rng(1); g.add(v, f, 0)
    m, nn = M.material('XS_flake')
    if nn: M.out(nn, M.bsdf(nn, (.9, .94, 1.), .8, emit=(.55, .68, 1.), estr=.22, Specular_IOR_Level=.1))
    _obj(col, 'XS_snowfall', g.mesh('XS_snowfall', [m]), shadow=False)


def _cards(centres, sizes, cam, up_only=False):
    c = np.asarray(centres, float); d = unit(np.asarray(cam) - c); r = unit(np.cross([0, 0, 1.], d)); u = np.cross(d, r); s = np.broadcast_to(np.asarray(sizes, float), (len(c),))[:, None]
    return np.stack([c - r * s - u * s, c + r * s - u * s, c + r * s + u * s, c - r * s + u * s], 1).reshape(-1, 3)


# ---------------------------------------------------------------- lights
def _lights(col):
    def lamp(name, kind, color, energy, **kw):
        l = bpy.data.lights.new(name, kind); l.color = color; l.energy = energy
        for k, v in kw.items(): setattr(l, k, v)
        o = bpy.data.objects.new(name, l); col.objects.link(o); return o
    lamp('XS_moon', 'SUN', (.52, .68, 1.), 1., angle=math.radians(2.)); lamp('XS_aurora_sun', 'SUN', (.25, 1., .6), .2, angle=math.radians(70.), use_shadow=False); lamp('XS_aurora_south', 'SUN', (.25, 1., .6), .1, angle=math.radians(70.), use_shadow=False)
    for n in ('key', 'fill', 'rimL', 'rimR'): lamp('XS_' + n, 'AREA', (1, 1, 1), 0., shape='DISK', size=1., use_shadow=n != 'fill')
    # shadow detail, m per texel: enough for faces and fingers near the key, coarse for the moon, so that the shadow pool never fills
    lamp('XS_drumtop', 'AREA', (1., .72, .42), 0., shape='DISK', size=3., use_shadow=False)
    for n, res in (('XS_moon', .02), ('XS_key', .003), ('XS_rimL', .006), ('XS_rimR', .006)): bpy.data.lights[n].shadow_maximum_resolution = res
    # the film lamps light the players and the stage, not the field of snow: that stays blue, with the lanterns' warm pools
    no = bpy.data.collections.new('XS_nokey'); no.objects.link(bpy.data.objects['XS_ground'])
    for n in ('key', 'fill'): bpy.data.objects['XS_' + n].light_linking.receiver_collection = no
    for c in no.collection_objects: c.light_linking.link_state = 'EXCLUDE'
    wood = bpy.data.collections.new('XS_noaurora'); wood.objects.link(bpy.data.objects['XS_stage'])          # green light on brown boards looks sick
    for n in ('aurora_sun', 'aurora_south'): bpy.data.objects['XS_' + n].light_linking.receiver_collection = wood
    for c in wood.collection_objects: c.light_linking.link_state = 'EXCLUDE'
    w = bpy.data.worlds.get('XS_world') or bpy.data.worlds.new('XS_world')
    if w.node_tree is None: w.use_nodes = True
    w.node_tree.nodes.clear(); n = M.N(w.node_tree); z = n.sep(n.obj('Generated'))[2]; sky = n.ramp(n.math('MULTIPLY_ADD', z, .5, .5), [(0, (.004, .008, .022)), (.5, (.0100, .0200, .0520)), (.56, (.0055, .0125, .0400)), (.72, (.0022, .0055, .0220)), (1., (.0012, .0028, .0130))])
    lp = n.new('ShaderNodeLightPath').outputs['Is Camera Ray']; amb = n.mix(n.math('MULTIPLY_ADD', z, .5, .5), (.030, .045, .085), (.045, .080, .190)); bg = n.new('ShaderNodeBackground', None, Color=n.mix(lp, amb, sky), Strength=1.).outputs[0]; n.new('ShaderNodeOutputWorld', None, Surface=bg)


LIGHTS = {
    # everything is seen: broad warm light from the front, cool moon from behind left
    'wide':   dict(moon=1.1, key=(900., 5.5, (1., .74, .50)), fill=(260., 6., (.55, .68, 1.)), rim=(420., 420., (.50, .68, 1.)), top=60., practical=1.),
    # looking from the orchestra at Santa: his key comes from the players' side
    'reverse': dict(moon=.8, key=(150., 1.8, (1., .76, .54)), fill=(38., 2.4, (.60, .72, 1.)), rim=(120., 90., (1., .62, .34)), top=0., practical=1.),
    # one player: a soft warm key, a cool rim, the set a little darker behind
    'close':  dict(moon=.7, key=(46., .9, (1., .78, .58)), fill=(11., 1.4, (.58, .70, 1.)), rim=(50., 26., (.52, .72, 1.)), top=0., practical=.9),
    'hands':  dict(moon=.6, key=(26., .6, (1., .80, .62)), fill=(8., 1., (.60, .72, 1.)), rim=(26., 14., (.55, .74, 1.)), top=0., practical=.85),
    # a section of three to eight players
    'group':  dict(moon=.9, key=(250., 2.4, (1., .76, .54)), fill=(60., 3., (.56, .70, 1.)), rim=(180., 120., (.50, .70, 1.)), top=20., practical=1.),
}


def _aim(o, p, t):
    from mathutils import Vector
    o.location = p; o.rotation_euler = (Vector(t) - Vector(p)).to_track_quat('-Z', 'Y').to_euler()


def lights(preset='wide', target=None, cam=None, side=None, gain=1.):
    """set the lamps for a shot; call it at every cut (or every frame: it is a pure function of its arguments).
    target: the face or the middle of the group; cam: camera position; side: +1 key from the camera's right, -1 left (default: from the stage's middle outwards)"""
    L = LIGHTS[preset]; s = bpy.context.scene; O = bpy.data.objects
    O['XS_moon'].data.energy = L['moon']; _aim(O['XS_moon'], (-26., 34., 30.), (0, 0, 0)); s['xs_lights'] = float(L['practical'])
    if preset == 'wide' or target is None:
        T = np.array([0., -.6, .9]) if target is None else np.asarray(target, float); K, F, RL, RR = T + [-5.5, -9.5, 7.2], T + [8., -8.5, 5.], T + [-9., 7.5, 6.5], T + [9., 7.5, 6.]
    else:
        T = np.asarray(target, float); c = np.asarray(cam if cam is not None else T + [0, -3, 0], float); v = c - T; v[2] = 0; d = max(np.linalg.norm(v), .3); v = v / d; r = np.array([-v[1], v[0], 0.])           # r: the camera's right hand as seen from the camera is +r when it looks at the target
        sd = side if side is not None else (1. if T[0] <= 0 else -1.); k = {'reverse': 2.6, 'close': 1.7, 'hands': 1.05, 'group': 4.}[preset]; z = np.array([0, 0, 1.])
        K = T + k * (v * .75 + r * sd * .72 + z * .62); F = T + k * 1.25 * (v * .8 - r * sd * .95 + z * .12); RL = T + k * (-v * .95 - r * sd * .75 + z * .75); RR = T + k * (-v * 1.05 + r * sd * .8 + z * .55)
    for name, p, (e, size, colr) in (('key', K, L['key']), ('fill', F, L['fill']), ('rimL', RL, (L['rim'][0], L['key'][1] * .8, L['rim'][2])), ('rimR', RR, (L['rim'][1], L['key'][1] * .8, L['rim'][2]))):
        o = O['XS_' + name]; o.data.energy = e * gain; o.data.size = size; o.data.color = colr; _aim(o, p, T)
    o = O['XS_drumtop']; o.data.energy = L['top'] * gain; _aim(o, (0., 1.6, 5.2), (0., 1.6, 0))


# ---------------------------------------------------------------- building, loading, per-frame state
def _obj(col, name, mesh, loc=(0, 0, 0), rot=0., scale=1., shadow=True):
    o = bpy.data.objects.new(name, mesh); o.location = loc; o.rotation_euler = (0, 0, rot); o.scale = (scale,) * 3; o.visible_shadow = shadow; col.objects.link(o); return o


def build(save=True):
    t0 = time.time(); old = bpy.data.collections.get('XS_set')
    if old:
        for o in list(old.objects): bpy.data.objects.remove(o)
        bpy.data.collections.remove(old)
    col = bpy.data.collections.new('XS_set'); bpy.context.scene.collection.children.link(col); M.ensure_props()
    for f in (_ground_objs, _forest, _stage, _lamps, _presents, _props, _stars, _snowfall_obj, _lights): t = time.time(); f(col); print(f'  {f.__name__:16s} {time.time() - t:5.1f} s')
    col['source_hash'] = _hash(); print(f'stage built in {time.time() - t0:.1f} s, {len(col.objects)} objects')
    if save:
        os.makedirs(os.path.dirname(ASSET), exist_ok=True); tmp = ASSET.replace('.blend', f'.{os.getpid()}.blend'); bpy.data.libraries.write(tmp, {col, bpy.data.worlds['XS_world']}, compress=False); os.replace(tmp, ASSET)
        with open(ASSET + '.hash', 'w') as f: f.write(_hash())
    _activate(col); return col


def _hash():
    h = hashlib.sha1()
    for f in ('stage.py', 'stage_geo.py', 'stage_mat.py', 'stage_plan.py'): h.update(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), 'rb').read())
    return h.hexdigest()[:16]


def _activate(col):
    s = bpy.context.scene; M.ensure_props(s); s.world = bpy.data.worlds['XS_world']
    if col.name not in s.collection.children: s.collection.children.link(col)


def load():
    """append the cached set; build it when there is no cache or the sources changed"""
    if bpy.data.collections.get('XS_set'): return bpy.data.collections['XS_set']
    if not os.path.exists(ASSET) or not os.path.exists(ASSET + '.hash') or open(ASSET + '.hash').read() != _hash(): return build()
    with bpy.data.libraries.load(ASSET, link=False) as (src, dst): dst.collections = ['XS_set']; dst.worlds = ['XS_world']
    col = bpy.data.collections['XS_set']; _activate(col); return col


_BEATS = None


def set_beats(times, strength=None):
    """beat times (perf.json's beats) for the faint lift of half of the lights"""
    global _BEATS; t = np.asarray(times, float); _BEATS = (t, np.ones(len(t)) if strength is None else np.asarray(strength, float))


def _load_beats():
    p = os.path.join(OUT, 'perf.json')
    if os.path.exists(p):
        try: b = json.load(open(p))['beats']; set_beats([q['t'] for q in b], [1. if q.get('beat', 0) in (0, 1) and q.get('beat') == min(z.get('beat', 0) for z in b[:16]) else .6 for q in b])
        except Exception as e: print('stage: no beats from perf.json:', e)


_SPARK = None
_FLARE = None


def flare(t):
    """0..1: how much the trees' stars blaze. Fully when a tune or its ending starts, half when a long phrase inside it does; up in a tenth of a second, gone in about four"""
    global _FLARE
    if _FLARE is None:
        _FLARE = []
        try: P = json.load(open(os.path.join(OUT, 'perf.json'))); new = {round(q['t0'], 1) for q in P['sections']}; _FLARE = [(q['t0'], 1. if round(q['t0'], 1) in new else .5) for q in P['phrases'] if round(q['t0'], 1) in new or q['t1'] - q['t0'] > 8.]
        except Exception as e: print('stage: the stars do not know the sections:', e)
    return max([a * float(smooth(-.10, .04, t - q)) * math.exp(-max(0., t - q - .15) / 1.3) for q, a in _FLARE if -.1 < t - q < 9.] or [0.])


def _load_spark():
    """how much the lights sparkle, 30 values a second: some always, more when it is loud, a little more for high attacks and most for bells. Soft on purpose"""
    global _SPARK; _SPARK = (np.arange(2) * 1e4, np.array([.3, .3]), np.ones(2))
    try:
        A = np.load(os.path.join(OUT, 'audio.npz')); P = json.load(open(os.path.join(OUT, 'perf.json')))['parts']; T = np.asarray(A['t'], float); ga = lambda x, s: np.convolve(np.pad(x, 90, 'edge'), (lambda w: w / w.sum())(np.exp(-.5 * (np.arange(-90, 91) / 30 / s)**2)), 'valid')
        bell = np.zeros(len(T)); [np.add.at(bell, min(len(T) - 1, max(0, round(q['t'] * 30))), q.get('vel', 64) / 127 if q.get('vel', 64) > 1.5 else q['vel']) for k in ('glock', 'chimes') for q in P.get(k, [])]
        n = lambda x: np.clip(x / max(np.percentile(x, 97), 1e-6), 0, 1.2); loud = n(ga(np.asarray(A['loud'], float), .6)); _SPARK = (T, np.clip(.16 + .42 * loud + .22 * n(ga(np.asarray(A['onset_high'], float), .22)) + .28 * n(ga(bell, .22)), 0, 1), .90 + .22 * n(ga(np.asarray(A['loud'], float), 1.)))
    except Exception as e: print('stage: the lights do not follow the music:', e)


def apply(t, cam=None):
    """everything on the set that moves, as a pure function of the time t and the camera"""
    s = bpy.context.scene; O = bpy.data.objects; cam = cam or s.camera
    if hasattr(cam, 'matrix_world'): c = np.array(cam.matrix_world.translation) if cam.parent or cam.constraints else np.array(cam.location)
    else: c = np.array(cam if cam is not None else (0, -12, 2.), float)
    if _BEATS is None: _load_beats()
    s['xs_t'] = float(t); b = 0.
    if _BEATS is not None and len(_BEATS[0]):
        i = np.searchsorted(_BEATS[0], t, 'right') - 1
        if i >= 0: d = t - _BEATS[0][i]; b = float(_BEATS[1][i] * (1 - math.exp(-d / .03)) * math.exp(-d / .28))
    s['xs_beat'] = b; b = s['xs_star'] = flare(t); o = O['XS_starburst']; q = np.array(o['centres']).reshape(-1, 3); o.hide_render = b < .004
    if b >= .004: q = q + unit(c - q) * .35; o.data.vertices.foreach_set('co', _cards(q, np.array(o['sizes']) * (.55 + .45 * b), c).astype(np.float32).ravel()); o.data.update()
    if _SPARK is None: _load_spark()
    s['xs_spark'] = float(np.interp(t, _SPARK[0], _SPARK[1])); s['xs_warm'] = float(np.interp(t, _SPARK[0], _SPARK[2]))
    p, r, mv = snowfall(t, c); v = G.ICO_V[None] * r[:, None, None] * [1, 1, .8]; L = np.linalg.norm(mv, axis=1); h = mv / L[:, None]; on = np.einsum('ijk,ik->ij', v, h) / np.maximum(r, 1e-9)[:, None]; v = p[:, None] + v + (on * (np.maximum(0, np.minimum(L, .038) - .010) * (r > 1e-6))[:, None] * .5)[..., None] * h[:, None]; me = O['XS_snowfall'].data; me.vertices.foreach_set('co', v.astype(np.float32).ravel()); me.update()
    o = O['XS_halos']; q = np.array(o['centres']).reshape(-1, 3); dist = np.linalg.norm(q - c, axis=1); sz = np.where(np.arange(len(q)) < 6, .75, .62) * smooth(.8, 3., dist); o.data.vertices.foreach_set('co', _cards(q, sz, c).astype(np.float32).ravel()); o.data.update()
    o = O['XS_smoke']; src = np.array(o['source']); n = len(o.data.vertices) // 4; u = (np.arange(n) / n + t * .045) % 1; k = np.floor(np.arange(n) / n + t * .045); q = src + np.stack([u * 2.6 + .5 * u * np.sin(k * 2.4 + 5 * u), .5 * u * np.cos(k * 1.7), u * 6.2], 1); q[:, :2] += .14 * (weather(t)['sum'] - np.stack([np.interp(t - u / .045, _WX['t'], _WX['sum'][:, z]) for z in (0, 1)], 1)); o.data.vertices.foreach_set('co', _cards(q, .30 + 1.35 * u, c).astype(np.float32).ravel()); a = np.repeat(.50 * np.sin(np.pi * u**.55)**1.3, 4)
    o.data.color_attributes['tint'].data.foreach_set('color', np.stack([a * 0 + 1] * 3 + [a], 1).astype(np.float32).ravel()); o.data.update()
    s.update_tag()


def setup_render(scene=None, samples=24, glow=True, shadows=True):
    """EEVEE settings and a soft glow in the compositor. Call once a process"""
    s = scene or bpy.context.scene; s.render.engine = 'BLENDER_EEVEE'; e = s.eevee; e.taa_render_samples = samples; e.use_shadows = shadows; e.shadow_ray_count = 1; e.shadow_step_count = 4; e.shadow_pool_size = '1024'; e.light_threshold = .01; e.use_raytracing = False; e.use_fast_gi = False
    s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'; s.view_settings.exposure = .55; s.render.film_transparent = False; s.render.use_compositing = glow
    if glow and s.compositing_node_group is None:
        g = bpy.data.node_groups.new('XS_comp', 'CompositorNodeTree'); g.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor'); rl = g.nodes.new('CompositorNodeRLayers'); o = g.nodes.new('NodeGroupOutput'); gl = g.nodes.new('CompositorNodeGlare'); i = gl.inputs; i['Type'].default_value = 'Bloom'; i['Quality'].default_value = 'Medium'; i['Threshold'].default_value = 1.1; i['Smoothness'].default_value = .4; i['Maximum'].default_value = 14.; i['Strength'].default_value = .42; i['Size'].default_value = .5
        g.links.new(rl.outputs['Image'], i['Image']); g.links.new(gl.outputs['Image'], o.inputs[0]); s.compositing_node_group = g


# ---------------------------------------------------------------- test renders
VIEWS = {   # camera, target, lens, light preset, light target
    'wide': ((0, -16.5, 2.9), (0, 0, 2.25), 28, 'wide', None), 'wide2': ((-6.5, -13.5, 3.6), (.6, 0, 1.6), 30, 'wide', None), 'crane': ((3., -13., 7.2), (0, .5, .8), 28, 'wide', None),
    'santa': ((.5, .1, 1.5), (0, -3.2, 1.55), 40, 'reverse', (0, -3.2, 1.55)), 'south': ((0, -2.0, 1.9), (1.0, -20, 2.2), 28, 'reverse', (0, -3.2, 1.55)), 'south2': ((-2.4, 1.8, 2.3), (1.6, -12, 1.6), 32, 'wide', None),
    'low': ((-2.6, -10.2, .05), (-5.2, -5.8, .55), 35, 'wide', None), 'low2': ((1.2, -9.6, -.05), (5.4, -5.6, .75), 30, 'wide', None), 'player': ((-1.9, -3.6, 1.25), (-1.27, -.8, 1.15), 50, 'close', (-1.27, -.8, 1.25)),
    'sleigh': ((-1.2, -11.2, 1.3), (-5.4, -16.5, .7), 40, 'wide', None), 'cabin': ((4.5, -22., 1.8), (10.5, -38., 3.), 40, 'wide', None), 'choir': ((0., -4.4, 3.1), (0, 4.2, 1.75), 45, 'group', (0, 4.1, 1.9)), 'tree': ((-4.5, 1.0, 2.6), (-6.9, 7.2, 3.6), 35, 'wide', None), 'sky': ((0, -13, 1.6), (0, 30, 17), 22, 'wide', None), 'plan': ((0, -1.5, 34), (0, -1.49, 0), 45, 'wide', None),
}


def stand_ins(instruments=True):
    """grey-brown figures at the seats and the real standing instruments, for judging scale and room"""
    from mathutils import Matrix, Vector
    m = M.simple('XS_dummy', (.30, .15, .10), .7, Sheen_Weight=.5); h = M.simple('XS_dummyhead', (.55, .34, .24), .6); big = dict(podium=1.7, rhythm=1.6, lead=1.7, dbass=1.65, bass=1.65, drums=1.6, organ=1.6, timpani=1.6, chimes=1.6); done = []
    try: import instruments as ins
    except Exception as e: print('stage: no instruments.py for the test:', e); instruments = False
    for s in SEATS.values():
        if any(math.dist(s.pos, q) < .1 for q in done): continue
        done.append(s.pos); H = big.get(s.name.split('/')[0], 1.15); H = H * (.78 if s.pose == 'sit' else 1); g = Geo(); v, f = G.lathe([(1e-3, 0), (.16, .0), (.20, .25 * H), (.17, .60 * H), (.06, .68 * H), (1e-3, .69 * H)], 20); g.add(v, f, 0); v, f = G.sphere(.145 * (H / 1.15)**.4, 20, 13, 1.1); g.add(v, f, 1, at=(0, 0, .83 * H)); v, f = G.cyl(.04, .004, .10, 8); g.add(v, f, 1, M=rotx(math.pi / 2), at=(0, -.12, .83 * H))
        o = bpy.data.objects.new('DUMMY_' + s.name, g.mesh('DUMMY_' + s.name, [m, h])); o.matrix_world = s.matrix; bpy.context.scene.collection.objects.link(o)
        if instruments and s.instrument in ('drumkit', 'piano', 'organ', 'timpani', 'glock', 'chimes', 'bassdrum', 'cymbals'):
            i = ins.build(s.instrument); a = i.at('reach' if 'reach' in i.anchors else 'bench').translation; i.root.matrix_world = s.matrix @ Matrix.Translation((-a.x, -a.y, 0.))


def camera(name='XS_testcam'):
    o = bpy.data.objects.get(name)
    if not o: o = bpy.data.objects.new(name, bpy.data.cameras.new(name)); bpy.context.scene.collection.objects.link(o); o.data.clip_end = 3000.; o.data.clip_start = .05
    bpy.context.scene.camera = o; return o


def main():
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--build', action='store_true'); p.add_argument('--views', default='wide'); p.add_argument('--out', default=os.path.join(OUT, 'stage/checks')); p.add_argument('--t', type=float, default=20.); p.add_argument('--scale', type=float, default=.5); p.add_argument('--samples', type=int, default=16); p.add_argument('--empty', action='store_true'); p.add_argument('--tag', default='')
    a = p.parse_args(); bpy.ops.wm.read_factory_settings(use_empty=True); t0 = time.time(); build() if a.build else load(); print(f'ready in {time.time() - t0:.1f} s'); s = bpy.context.scene
    try: import aurora; aurora.build()
    except ImportError: aurora = None
    if not a.empty: stand_ins()
    setup_render(s, a.samples); s.render.resolution_x, s.render.resolution_y = 1920, 1080; s.render.resolution_percentage = round(100 * a.scale); cam = camera(); os.makedirs(a.out, exist_ok=True)
    for v in a.views.split(','):
        c, tg, lens, pre, lt = VIEWS[v]; _aim(cam, c, tg); cam.data.lens = lens; lights(pre, lt, c); apply(a.t, cam)
        if aurora: aurora.apply(a.t)
        s.render.filepath = os.path.join(a.out, f'{v}{a.tag}.png'); t1 = time.time(); bpy.ops.render.render(write_still=True); print(f'VIEW {v}: {time.time() - t1:.2f} s')


if __name__ == '__main__': main()
