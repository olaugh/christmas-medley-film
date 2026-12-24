"""Standing instruments set to their player where one part is not enough: loose pieces of the drawn meshes are moved once, when the instrument is built (Show.stand; replayed from a cached plan)."""
import numpy as np


def pieces(me):
    """loose pieces of a mesh: (coordinates, label of each vertex, number)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(me.vertices); co = np.empty(3 * n, 'f'); me.vertices.foreach_get('co', co); e = np.empty(2 * len(me.edges), 'i'); me.edges.foreach_get('vertices', e); e = e.reshape(-1, 2); c, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))); return co.reshape(-1, 3).astype(float), l, c
def repaint(me, co): me.vertices.foreach_set('co', co.astype('f').ravel()); me.update()
def moved(I, name, f):
    """an anchor whose place is changed by f(point in unscaled units, first argument)"""
    old = I.anchors[name]
    def new(*a, **k): m = old(*a, **k); m = m.copy(); p = f(np.array(m.translation) / I.scale, a[0] if a else None); m.translation = [float(v) * I.scale for v in p]; return m
    I.anchors[name] = new


def set_kit(I, stool, snare, hat=0.):
    """the drummer's stool (x, y, height) and the snare stand (dx, dy, height of the head, depth of the shell) moved to suit legs and belly, the hi-hat lowered by `hat`; unscaled units"""
    from mathutils import Matrix
    sx, sy, sz = stool; dx, dy, top, deep = snare; me = I.parts['kit'].data; co, l, c = pieces(me); n = np.bincount(l, minlength=c); lo = np.full((c, 3), 9.); hi = -lo; [(np.minimum.at(lo[:, k], l, co[:, k]), np.maximum.at(hi[:, k], l, co[:, k])) for k in range(3)]; mid = (lo + hi) / 2
    throne = mid[:, 1] > .66; stands = np.array([(.185, .40), (.515, .375), (-.425, .40), (.60, -.10), (-.52, -.29), (-.68, .02)]); d = np.linalg.norm(mid[:, None, :2] - stands, axis=2); brace = (abs(lo[:, 2] - .10) < .015) & (abs(hi[:, 2] - .20) < .015); pedal = (hi[:, 2] < .24) & ~brace & ((abs(mid[:, 1] - .366) < .03) | ((hi - lo)[:, 1] > .2)); sn = (d.argmin(1) == 0) & (d[:, 0] < .26) & ~throne & ~pedal & ~((mid[:, 1] < .24) & (lo[:, 2] < .30)) & ~((hi[:, 1] < .19) & (lo[:, 2] > .3) & (lo[:, 1] < .1))
    v = throne[l]; z = co[v, 2]; co[v, 0] += sx - .02; co[v, 1] += sy - .90; co[v, 2] = np.where(z < .45, z * (sz - .07) / .45, z + sz - .52)
    zm = lambda z: np.where(z > .45, top - (.655 - z) * deep, z * (top - .205 * deep) / .45); v = sn[l]; co[v, 0] += dx; co[v, 1] += dy; co[v, 2] = zm(co[v, 2])
    zh = lambda z: np.where(z > .45, z - hat * np.clip((z - .45) / .30, 0, 1), z); v = ((d.argmin(1) == 1) & (d[:, 1] < .24) & ~sn & ~throne & ~pedal)[l]; co[v, 2] = zh(co[v, 2]); repaint(me, co)
    for k in ('hat', 'hat_bottom'): R = I.rest[k].copy(); R.translation.z -= hat; I.parts[k].matrix_basis = R; I.rest[k] = R
    from instruments import DRUM_ID
    def f(p, w): w = DRUM_ID.get(w, w); w = DRUM_ID.get(w, w); return np.array([p[0] + dx, p[1] + dy, float(zm(p[2]))]) if w in ('snare', 'rim_snare') else np.array([p[0], p[1], p[2] - hat]) if str(w).startswith('hat') else p
    moved(I, 'hit', f); I.anchors['bench'] = Matrix.Translation([v * I.scale for v in (sx, sy, sz)]); I.anchors['reach'] = Matrix.Translation((sx * I.scale, sy * I.scale, 0))


def set_height(I, above, drop):
    """shorter legs or stand: what is over `above` comes down by `drop`, what is below is squeezed; unscaled units"""
    f = lambda z: np.where(z > above, z - drop, z * (above - drop) / above)
    for k, o in I.parts.items():
        R = I.rest[k].copy()                                               # the anchors may hold the same matrix
        if R.translation.z > .05: R.translation.z = float(f(np.array(R.translation.z))); o.matrix_basis = R; I.rest[k] = R
        elif o.type == 'MESH': co, _, _ = pieces(o.data); co[:, 2] = f(co[:, 2]); repaint(o.data, co)
    moved(I, 'hit', lambda p, w: np.array([p[0], p[1], float(f(np.array(p[2])))]))
STAND = dict(kit=set_kit, height=set_height)


