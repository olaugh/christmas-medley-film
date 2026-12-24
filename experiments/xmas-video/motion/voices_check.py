"""The designed poses of the singers' mouths, drawn:   voices_check.py NAME[,NAME..] [OUT.png] [--px 300]      (start it through one_blender.py)
One row from the front and one from 40 degrees per singer: the resting face, then a o u e i as in style 'voice' (poses or snout). Judge them by eye at the size of the film; the printed width and gap (of the mouth's line, from its shape keys) only show that no two are the same."""
import os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent)]
import bpy
from mathutils import Vector
import base
from motion import acts, voices, check as CK


def main():
    from PIL import Image, ImageDraw
    a = sys.argv[1:]; px = 300
    if '--px' in a: i = a.index('--px'); px = int(a[i + 1]); del a[i:i + 2]
    names = a[0].split(','); out = a[1] if len(a) > 1 else str(CK.OUT / 'poses.png'); CK.stage(px, 8); sc = bpy.context.scene; cam = sc.camera; S = Image.new('RGB', (px * 6, px * 2 * len(names))); tmp = str(CK.OUT / f'_p{os.getpid()}.png')
    for r, n in enumerate(names):
        c = base.load(n); M = voices.Mouth(c); W = np.array(c.arm.matrix_world); c.set_mouth(); ctr = M.shape(0, 0, 0, 0).mean(0); ctr = W[:3, :3] @ ctr + W[:3, 3]; h = 5.5 * M.size(0, 0, 0, 0)[0]; ctr = ctr + [0, 0, .22 * h]
        for k, v in enumerate(('rest', 'a', 'o', 'u', 'e', 'i')):
            q = (0., 0., 0., 0.) if v == 'rest' else tuple(M.vowel[v]); w, g, up = M.size(*q); print(f'{n:9s}{v:5s} width {1e3 * w:5.1f} mm   gap {1e3 * g:5.1f} mm   corners {up:+.2f}   controls {np.round(q, 2)}'); c.rest(); c.set_lids(); c.set_mouth(*q)
            for j, az in enumerate((0., np.radians(40.))):
                d = Vector((np.sin(az), -np.cos(az), 0.)); cam.data.type = 'ORTHO'; cam.data.ortho_scale = h; cam.data.clip_end = 20; cam.location = Vector(ctr) + 2. * d; cam.rotation_euler = (np.pi / 2, 0, az); sc.render.filepath = tmp; bpy.ops.render.render(write_still=True)
                im = Image.open(tmp).convert('RGB'); ImageDraw.Draw(im).text((6, 5), f'{n} {v}', fill=(255, 235, 120)); S.paste(im, (px * k, px * (2 * r + j)))
        c.hide()
    os.path.exists(tmp) and os.remove(tmp); S.save(out); print(out)
if __name__ == '__main__': main()
