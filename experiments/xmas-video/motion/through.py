"""Does an instrument go through its player?   through.py NAME [T,T,..]   (one name per process: several can run side by side)
For some moments of every part the player has: how deep points of the instrument lie inside the body and the clothes (closed or thick surfaces only), and its size against the player. Exit code 1 if deeper than LIMIT."""
import sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import extract, cast
from motion import show as SH
LIMIT = .004                                     # metres: what cloth gives way
SKIP = ('fur', 'lash', 'brow', 'eyes', 'teeth', 'tongue', 'line', 'patch', 'bowtie', 'button', 'rib', 'lock', 'strapband', 'buckle')
RAY = [Vector(v).normalized() for v in ((.31, .52, .795), (-.7, .2, .68), (.1, -.9, .42), (-.35, .6, -.72), (.85, .3, -.43), (-.2, -.45, -.87), (.6, -.78, .15))]          # clothes are open at the neck, the cuffs and the hem: a point counts only when most of the ways out cross the cloth an odd number of times
def inside(bv, p):
    n = 0
    for r in RAY:
        k, o = 0, p.copy()
        for _ in range(20):
            h = bv.ray_cast(o, r)
            if h[0] is None: break
            k += 1; o = h[0] + r * 1e-4
        n += k % 2
    return n >= 6
def mesh(o, dg): e = o.evaluated_get(dg); m = e.to_mesh(); M = e.matrix_world; V = [M @ v.co for v in m.vertices]; F = [tuple(p.vertices) for p in m.polygons]; e.to_mesh_clear(); return V, F
def main():
    name = sys.argv[1]; P, C = extract.load(), cast.load(); S = SH.Show(P, C, names=[name], verbose=False); ch = S.chars[name]; H = ch.meta['height']; bad = 0
    for r in C['roles']:
        if r['char'] != name or r['instrument'] in ('voice', 'baton'): continue
        T = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [a + f * (b - a) for a, b in r['spans'][:: max(1, len(r['spans']) // 3)][:3] for f in (.2, .7)]
        T = [t for t in T if r['t0'] <= t <= r['t1']]; key = next((k for k in S.D[name]['order'] if r['instrument'] in k and not any(w in k for w in ('.bow', 'stand', 'pick', 'stool', 'seat'))), None)
        if not key or not T: print(f"{name} {r['instrument']}: nothing held to check"); continue
        I = S.I[key]; worst = {}
        for t in T:
            S.apply(t, [name]); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); X = []
            for o in I.objs:
                if o.type == 'MESH' and not any(w in o.name for w in ('strapband', 'string')): V, _ = mesh(o, dg); X += V[::max(1, len(V) // 700)]
            A = np.array(X); far = A[np.linalg.norm(A - A.mean(0), axis=1).argmax()]; L = float(np.linalg.norm(A - far, axis=1).max())
            for o in [ch.body] + ch.extras:
                if not o or o.type != 'MESH' or any(w in o.name for w in SKIP): continue
                V, F = mesh(o, dg)
                if len(V) < 40: continue
                bv = BVHTree.FromPolygons(V, F)
                for p in X:
                    q, n, i, d = bv.find_nearest(p, .15)
                    if q is not None and d > .0015 and (p - q).dot(n) < 0 and inside(bv, p):
                        w = worst.setdefault(o.name, [0., 0, 0.]); w[1] += 1
                        if d > w[0]: w[0], w[2] = d, t; w[3:] = [tuple(round(x / I.scale, 2) for x in I.root.matrix_world.inverted() @ p)]
        hd = H - ch.meta['chin'][2]; print(f"{name} {r['instrument']}: scale {I.scale:.2f}, {L:.3f} m long = {L / H:.2f} of the height, {L / sum(ch.meta['arm']):.2f} of the arm, {L / hd:.2f} of the head's height")
        for k, w in sorted(worst.items(), key=lambda x: -x[1][0])[:6]: over = w[0] > LIMIT; bad += over; print(f"   {'THROUGH' if over else 'touches'} {k}: {w[0] * 1000:.0f} mm at {w[2]:.1f} s, {w[1]} points in {len(T)} moments, deepest at {w[3]} of the instrument (full size, m)")
        if not worst: print('   clear of the player')
    return bad
if __name__ == '__main__': sys.exit(1 if main() else 0)
