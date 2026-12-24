"""Arms beside their own trunk, not in it.   clear(p) turns the elbows out while the hands stay where they are (plan.bake calls it).
How deep do the arms lie in their own chest, belly and clothes?   sleeves.py [NAME,NAME..] [--every .25] [--worst 12]
Evaluated on the drawn meshes: every vertex of sleeve, forearm and hand is carried back to the body's rest with the trunk it is next to and looked up in the trunk's distances (solid.py). The ball at the shoulder, where arm and trunk belong together, does not count. Times: the shots in which the player is seen (shots.json)."""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [p for p in (str(HERE.parent),) if p not in sys.path]
import bpy
from scipy.spatial import cKDTree
from motion import ik
ARMS = ('upperarm', 'lowerarm', 'wrist', 'metacarpal', 'finger'); SKIP = ('_fur_', '_down', 'lash', 'brow', 'teeth', 'tongue', 'line', 'bell', 'nail', 'button', 'eyes', 'lids', 'stud', 'gold', 'silver', 'chain', 'embroid', 'patch', 'armhole', 'vneck', 'vee', 'vestedge')


def trunk(char, rig):
    """chest and belly with their clothes at rest as distances, negative inside (hands.Field). solid.Solid's trunk is hollow round the armholes, which does not matter for instruments; here every slice is closed by its hull"""
    from motion import hands, solid
    from scipy.ndimage import distance_transform_edt as edt, binary_dilation
    from scipy.spatial import Delaunay
    P, K = solid.surface(char, .003 * rig.H); P = P[K == 0]; h = .005 * rig.H; sig = hashlib.sha1(P[::7].astype('f').tobytes() + b'trunk1').hexdigest()[:16]; path = os.path.join(hands.OUT, 'fields', f'trunk-{sig}.npz')
    if os.path.exists(path): z = np.load(path); return hands.Field(z['lo'], float(z['h']), z['G'])
    lo = P.min(0) - 10 * h; n = np.ceil((P.max(0) + 10 * h - lo) / h).astype(int); full = np.zeros(n, bool); k = (P[:, 2] - lo[2]) / h; X = np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing='ij'), -1).reshape(-1, 2) * h + lo[:2]
    for z in range(n[2]):
        q = P[np.abs(k - z) < .75, :2]
        if len(q) > 30 and np.ptp(q, 0).min() > 3 * h: full[:, :, z] = (Delaunay(q).find_simplex(X) >= 0).reshape(n[0], n[1])
    out = binary_dilation(~full, iterations=2); j = np.rint((P - lo) / h).astype(int); P = P[out[tuple(j.T)]]; D = np.where(full, edt(full) - .5, .5 - edt(~full)) * h; near = np.argwhere(np.abs(D) < 5 * h); d, _ = cKDTree(P).query(near * h + lo, workers=2); G = -D; t = tuple(near.T); G[t] = np.where(np.abs(d - np.abs(D[t])) < 2.5 * h, np.where(full[t], -d, d), G[t]); G = G.astype('f')
    tmp = path + f'.{os.getpid()}.npz'; np.savez(tmp, lo=lo, h=h, G=G); os.replace(tmp, path); return hands.Field(lo, h, G)


def carried(rig, P, i=slice(None)):
    """f(p (n,m,3)): places beside the bent spine carried back to the body at rest"""
    B = ('root', 'spine04', 'spine03', 'spine02', 'spine01'); z = np.array([rig.head(b)[2] for b in B[1:]] + [rig.head('neck01')[2]]); mid = np.r_[-9., .5 * (z[1:] + z[:-1])]; I = [np.linalg.inv(P.fk(b)[i] @ np.linalg.inv(rig.M[rig.i[b]])) for b in B]
    def f(p):
        R = np.stack([(p @ np.swapaxes(M[:, :3, :3], 1, 2)) + M[:, None, :3, 3] for M in I]); h = R[2][..., 2]; u = np.interp(h, mid[1:], np.arange(1, 5)); u = np.where(h < mid[1], np.clip(1 - (mid[1] - h) / (.05 * rig.H), 0, 1), u); k = np.minimum(u.astype(int), 3); w = (u - k)[..., None]; g = lambda k: np.take_along_axis(R, k[None, ..., None], 0)[0]; return g(k) * (1 - w) + g(k + 1) * w
    return f


SPAN, STEP, RATE = 1.35, .09, 15                      # how far an elbow may turn about the line from shoulder to wrist, in what steps, and how often a second that is decided
MOST = {('santa', 'R'): .10}                         # radians in each of the two looks: the arm with the baton stays a conductor's: seen from behind, an elbow at shoulder height is a white stump
def clear(p, acting):
    """turns each elbow (p.arms, already placed) about the line from shoulder to wrist until upper arm and forearm lie beside chest and belly: as little as possible, slowly, with an easy wrist, and not into the instrument or the head. The middle of a change of instrument stays as it is"""
    from . import rest, strings, tracks
    nrm, mv, rotvec = ik.nrm, ik.mv, ik.rotvec
    rig, P, T = p.rig, p.P, p.T; F = trunk(p.char, rig); a1, a2 = rig.meta['arm']; st = tracks.RATE // RATE; i = np.arange(0, p.n, st); n = len(i); an = np.arange(-round(SPAN / STEP), round(SPAN / STEP) + 1) * STEP; zero = len(an) // 2; home = np.zeros(p.n)
    for w in p.swaps: home = np.maximum(home, tracks.window(T, [(w.t0 + .2, w.t1 - .7)], .3))          # the hands' ways are laid out there; the last half second is already on the picture
    for q in p.stints: home = np.maximum(home, tracks.window(T, [(q.a, q.b)], .5) * (q.kind in ('voice', 'piano', 'organ')))          # singers stand elbow to elbow: theirs belong to voices.py; at the keys the elbows stay low, in sleeves of the dress's colour (keys.py)
    home = home[i] > .01; G = P.fk('head')[i] @ np.linalg.inv(rig.M[rig.i['head']]); iH = np.linalg.inv(G)
    for x in 'LR':
        face = strings.Sleeve(rig, p.cloud, x); M, Q, pole = p.H[x]
        for turn in range(2):          # the collar bone follows the elbow: a second look
            r = p.arms[x]; back = carried(rig, P, i); S = P.fk(f'upperarm01.{x}')[:, :3, 3]; W = P.fk(f'wrist.{x}')[:, :3, 3]; E = r['elbow']; u = nrm(W - S); q = nrm(E - S - u * ((E - S) * u).sum(-1, keepdims=True)); Si, Wi, ui, qi = S[i], W[i], u[i], q[i]; D = np.clip(np.linalg.norm(Wi - Si, axis=1), abs(a1 - a2) + 1e-4, .998 * (a1 + a2)); ca = (a1 * a1 + D * D - a2 * a2) / (2 * a1 * D); sa = np.sqrt(np.maximum(0, 1 - ca * ca)); ru, rf = rest.radii(rig, p.cloud, x); tu, tf = np.linspace(.42, 1, 6), np.linspace(.12, .95, 7); rad = np.r_[ru(tu), rf(tf)]; C = np.zeros((n, len(an))); cut = np.zeros_like(C)
            for k, a in enumerate(an):
                e = Si + ui * (a1 * ca)[:, None] + mv(rotvec(ui * a), qi) * (a1 * sa)[:, None]; A = np.concatenate([Si[:, None] + (e - Si)[:, None] * tu[:, None], e[:, None] + (Wi - e)[:, None] * tf[:, None]], 1); d = np.maximum(0, .96 * rad - .002 - F(back(A))); C[:, k] = (d.max(1) / .012) ** 2 + 2 * (d.mean(1) / .012) ** 2 + .8 * (a / .6) ** 2; head = np.maximum(0, rad - p.solid.head((A @ np.swapaxes(iH[:, :3, :3], 1, 2)) + iH[:, None, :3, 3])).max(1); cut[:, k] = np.maximum(head, face.deep(Si, e, Wi, G))
                for c in acting:
                    if hasattr(c, 'unit') and hasattr(c, 'X'):
                        j = i - c.i[0]; ok = (j >= 0) & (j < len(c.i)) & (T[i] > c.q.a - .3) & (T[i] < c.q.b + .3); X = c.X[j[ok]]; s_ = c.inst.scale
                        if ok.any(): cut[ok, k] += np.maximum(0, rad - c.unit.F(((A[ok] - X[:, None, :3, 3]) @ X[:, :3, :3]) / s_) * s_).max(1)
            w_ = ik.arm_cost(Thin(P, rig, S[i]), x, Wi, M[i, :3, :3], qi, an); C += np.maximum(0., w_ - w_[:, [zero]]) + np.minimum(60, (np.maximum(0, cut - cut[:, [zero]] - .001) / .003) ** 2); C += 400 * (np.abs(an) > MOST.get((p.name, x), 9.) + 1e-6); C[home] = 400 * (np.abs(an) > 1e-6); C = tracks.gaussian_filter1d(C, 1.2, axis=0); go = 5. * (np.subtract.outer(an, an) * RATE) ** 2 / RATE; V = C[0]; way = np.empty((n, len(an)), int)          # the calmest way through all moments
            for k in range(1, n): t_ = V[:, None] + go; way[k] = t_.argmin(0); V = t_.min(0) + C[k]
            b = np.empty(n, int); b[-1] = V.argmin()
            for k in range(n - 1, 0, -1): b[k - 1] = way[k, b[k]]
            a = tracks.smooth(np.interp(np.arange(p.n), i, an[b]), .28)
            if np.abs(a).max() < .02: break
            pole = mv(rotvec(u * a[:, None]), q); p.H[x][2] = pole; p.arms[x] = ik.limb(P, x, M[:, :3, 3], M[:, :3, :3], pole); p.report[f'elbow {x} turned ({turn})'] = f'{np.degrees(np.abs(a)).mean():.0f} degrees in the mean, most {np.degrees(np.abs(a)).max():.0f}'


class Thin:
    """what ik.arm_cost needs of a pose: the shoulders"""
    def __init__(s, P, rig, S): s.rig, s.S, s.n = rig, S, len(S)
    def fk(s, b): return ik.mat(np.broadcast_to(np.eye(3), (s.n, 3, 3)), s.S)


class Meter:
    def __init__(s, char, rig):
        s.char, s.rig = char, rig; s.F = trunk(char, rig); s.A, s.B = [], []; s.bones = [b.name for b in char.arm.data.bones]; k = {b: i for i, b in enumerate(s.bones)}
        for o in char.objects:
            if o.type != 'MESH' or len(o.data.vertices) < 30 or any(q in o.name for q in SKIP): continue
            g = [q.name for q in o.vertex_groups]; n = len(o.data.vertices); w = np.zeros((n, len(s.bones)), 'f')
            for i, v in enumerate(o.data.vertices):
                for q in v.groups:
                    if g[q.group] in k: w[i, k[g[q.group]]] += q.weight
            if not w.any(): continue
            w /= np.maximum(1e-9, w.sum(1, keepdims=True)); arm = np.array([b.startswith(ARMS) for b in s.bones]); leg = np.array([b.startswith(('upperleg', 'lowerleg', 'foot', 'toe')) for b in s.bones]); hd = np.array([b.startswith(('head', 'neck', 'jaw')) for b in s.bones])
            a = w @ arm; i = np.nonzero(a > .5)[0]; j = np.nonzero((a < .02) & (w @ leg < .5) & (w @ hd < .5) & (w @ np.array([b.startswith(('spine', 'root', 'pelvis', 'hip', 'breast', 'clav', 'shoul')) for b in s.bones]) > .5))[0]
            if len(i): s.A.append((o, i, w[i]))
            if len(j): s.B.append((o, j, w[j]))
        arm_i = [i for i, b in enumerate(s.bones) if b.startswith(ARMS)]; s.side = [np.array([s.bones[arm_i[q]][-1] for q in w[:, arm_i].argmax(1)]) for _, _, w in s.A]; s.part = [np.array([s.bones[arm_i[q]][:5] for q in w[:, arm_i].argmax(1)]) for _, _, w in s.A]
        s.names = np.concatenate([[o.name] * len(i) for o, i, _ in s.A]); s.side = np.concatenate(s.side); s.part = np.concatenate(s.part); s.Wb = np.vstack([w for _, _, w in s.B]); st = max(1, len(s.Wb) // 6000); s.st = st; s.Wb = s.Wb[::st]
    def verts(s, o, dg, iA): e = o.evaluated_get(dg); m = e.to_mesh(); a = np.empty(3 * len(m.vertices), 'f'); m.vertices.foreach_get('co', a); M = iA @ np.array(e.matrix_world); e.to_mesh_clear(); return a.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]
    def now(s, ball=1.):
        """(depth in trunk (n,), points in armature space (n,3), points carried back to rest) of all vertices of the arms in the pose last applied"""
        dg = bpy.context.evaluated_depsgraph_get(); iA = np.linalg.inv(np.array(s.char.arm.matrix_world)); pb = s.char.arm.pose.bones; K = np.array([np.array(pb[b].matrix) for b in s.bones]) @ np.linalg.inv(np.array([np.array(b.matrix_local) for b in s.char.arm.data.bones])); V = {}
        for o, *_ in s.A + s.B:
            if o.name not in V: V[o.name] = s.verts(o, dg, iA)
        P = np.vstack([V[o.name][i] for o, i, *_ in s.A]); B = np.vstack([V[o.name][j] for o, j, _ in s.B])[::s.st]; d, k = cKDTree(B).query(P, 4, workers=2); u = 1 / (d + 1e-4); u /= u.sum(1, keepdims=True); W = (s.Wb[k] * u[..., None]).sum(1); M = np.einsum('nb,bij->nij', W, K); iM = np.linalg.inv(M); R = (iM[:, :3, :3] @ P[..., None])[..., 0] + iM[:, :3, 3]; D = -s.F(R)
        S = {x: np.array(pb[f'upperarm01.{x}'].matrix)[:3, 3] for x in 'LR'}; E = {x: np.array(pb[f'lowerarm01.{x}'].matrix)[:3, 3] for x in 'LR'}; s.sh = np.linalg.norm(P - np.array([S[x] for x in s.side]), axis=1); L = np.linalg.norm(E['L'] - S['L']); s.L = L; return np.where(s.sh < .42 * L * ball, 0, D), P, R


def seen(SHOTS, CAMS, name, every):
    """times at which somebody is on the picture: 'who' first, then 'see' (cameras.json: those whom the camera has in its frame)"""
    o = []
    for q in SHOTS:
        w = 'who' if name in q.get('who', ()) else 'see' if name in CAMS.get(q['id'], ()) else None
        if w: o += [(q['id'], w, t) for t in np.arange(q['t0'] + every / 2, q['t1'], every)]
    return o


def main():
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='?', default=''); a.add_argument('--every', type=float, default=.25); a.add_argument('--worst', type=int, default=4); a.add_argument('--who', action='store_true'); a.add_argument('--out'); a = a.parse_args()
    import extract, cast; from motion import show as SH
    P, C = extract.load(), cast.load(); names = a.names.split(',') if a.names else [c['name'] for c in C['characters']]; SHOTS = json.loads((SH.OUT / 'shots.json').read_text()); res = {}; f = SH.OUT / 'cameras.json'; CAMS = {q['id']: [k for k, v in q['detail'].items() if v < 2] for q in json.loads(f.read_text())['cams']} if f.exists() else {}
    for n in names:
        S = SH.Show(P, C, names=[n], verbose=False)
        for o in S.chars[n].objects:
            for m in o.modifiers:
                if m.type == 'SUBSURF': m.show_viewport = False
        M = Meter(S.chars[n], S.players[n].rig); rows = []
        for sh, w, t in seen(SHOTS, CAMS, n, a.every):
            if a.who and w != 'who': continue
            S.apply(t, [n]); d, p, r = M.now()
            for x in 'LR':
                for part in ('upper', 'lower', 'wrist'):
                    m = (M.side == x) & ((M.part == part) if part != 'wrist' else ~np.isin(M.part, ('upper', 'lower')))
                    if m.any(): k = np.nonzero(m)[0][d[m].argmax()]; rows.append((float(d[k]), sh, w, round(float(t), 2), x, part, M.names[k], [round(float(q) / M.rig.H, 3) for q in r[k]], round(float(M.sh[k] / M.L), 2), int((d[m] > .004).sum())))
        res[n] = rows; print(f'{n}: H {M.rig.H:.2f}, arm {M.L * 1000:.0f} mm')
        for x in 'LR':
            for part in ('upper', 'lower', 'wrist'):
                q = sorted((r for r in rows if r[4] == x and r[5] == part), reverse=True)
                if q: v = np.array([r[0] for r in q]) * 1000; print(f'   {x} {part}: worst {max(0, v[0]):.0f} mm, 90 % {max(0, np.percentile(v, 90)):.0f}, half {max(0, np.median(v)):.0f};  ' + ';  '.join(f'shot {r[1]}{"" if r[2] == "who" else "s"} {r[3]}: {r[0] * 1000:.0f} {r[6].split("_", 1)[1]} at {r[7]} arm {r[8]} n{r[9]}' for r in q[:a.worst] if r[0] > .003))
        sys.stdout.flush()
        if a.out: Path(a.out).write_text(json.dumps(res))
if __name__ == '__main__': main()
