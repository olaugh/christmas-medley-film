"""Where instruments sit on a body: scale from the player's arms and hands, contact with the real torso (clothes included)."""
import numpy as np
from . import ik
from .ik import nrm, mat, basis
ARMS = ('clavicle', 'shoulder', 'upperarm', 'lowerarm', 'wrist', 'metacarpal', 'finger'); HEAD = ('head', 'jaw', 'neck', 'eye', 'special', 'orbic', 'oris', 'oculi', 'temporal', 'levator', 'risorius', 'tongue')


def cloud(char):
    """points of the character as drawn, at rest, in armature space: {'torso': (n,3), 'head': (n,3), 'legs': (n,3), 'face': the bare head, 'face_n': its normals}"""
    out = {k: [] for k in ('torso', 'head', 'legs', 'arms', 'face', 'face_n')}; A = np.linalg.inv(np.array(char.arm.matrix_world))
    for o in char.objects:
        if o.type != 'MESH' or not len(o.data.vertices): continue
        n = len(o.data.vertices); a = np.empty(3 * n, 'f'); o.data.vertices.foreach_get('co', a); M = A @ np.array(o.matrix_world); P = a.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; kind = np.empty(n, dtype=object); names = [g.name for g in o.vertex_groups]; cls = ['arms' if g.startswith(ARMS) else 'head' if g.startswith(HEAD) else 'legs' if g.startswith(('upperleg', 'lowerleg', 'foot', 'toe')) else 'torso' for g in names]
        step = max(1, n // 30000); idx = np.arange(0, n, step); vs = o.data.vertices; k = []
        for i in idx:
            g = vs[int(i)].groups; b, w = None, 0.
            for q in g:
                if q.weight > w: b, w = q.group, q.weight
            k.append(cls[b] if b is not None else ('head' if o.parent_bone.startswith('head') else 'torso'))
        k = np.array(k)
        for q in ('torso', 'head', 'legs', 'arms'): out[q].append(P[idx][k == q])
        if o is char.body or (o.name.split('.')[0].endswith('_head') and '_fur_' not in o.name): v = np.empty(3 * n, 'f'); o.data.vertices.foreach_get('normal', v); v = v.reshape(-1, 3) @ M[:3, :3].T; out['face'].append(P[idx][k == 'head']); out['face_n'].append(nrm(v)[idx][k == 'head'])
    return {k: np.vstack(v) if v else np.zeros((0, 3)) for k, v in out.items()}


def against(P, R, o, half, back, gap=.003, q=99.7, y0=None):
    """slide an instrument (axes R, origin o) along its own Z until its back (z = back) rests on the points P under the footprint |x| < half[0], y in half[1]"""
    L = (P - o) @ R; m = (np.abs(L[:, 0]) < half[0]) & (L[:, 1] > half[1][0]) & (L[:, 1] < half[1][1])
    if not m.any(): return o
    return o + R[:, 2] * (np.percentile(L[m, 2], q) + gap - back)


def guitar(rig, I, P, el=30., swing=14., tilt=.12, bridge=(-.075, .115), kind='egtr'):
    """matrix of a guitar on a strap, in armature space at rest. el: how steeply the neck rises, swing: how far the neck points forward, bridge: its place in body heights from (0, hip)"""
    H, m = rig.H, rig.meta; e, s = np.radians(el), np.radians(swing); y = np.array([np.cos(e) * np.cos(s), -np.sin(s) * np.cos(e), np.sin(e)]); R = basis(y, np.array([0, -1., tilt])); z0, sc = I.meta['body_z'][0], I.scale
    o = np.array([bridge[0] * H, 0, m['hip_z'] + bridge[1] * H]); return mat(R, against(P, R, o, (.13 * sc, (-.17 * sc, .24 * sc)), z0))
