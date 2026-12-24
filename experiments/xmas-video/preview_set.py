"""A clip of the set alone, with the mix: preview_set.py FROM TO OUT.mp4 [--scale .5 --samples 12]"""
import sys, os, subprocess, argparse; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, stage, aurora, json
a = argparse.ArgumentParser(); a.add_argument('t0', type=float); a.add_argument('t1', type=float); a.add_argument('out'); a.add_argument('--scale', type=float, default=.5); a.add_argument('--samples', type=int, default=12); a = a.parse_args()
bpy.ops.wm.read_factory_settings(use_empty=True); stage.load(); aurora.build(); s = bpy.context.scene; stage.setup_render(s, a.samples); s.render.resolution_x, s.render.resolution_y = 1920, 1080; s.render.resolution_percentage = round(100 * a.scale); cam = stage.camera(); n = round((a.t1 - a.t0) * 30); d = a.out[:-4] + '-frames'; os.makedirs(d, exist_ok=True)
for i in range(n):
    t = a.t0 + i / 30; u = i / n; c = (-5.6 + 1.0 * u, -8.6 + .7 * u, 1.9 + .15 * u); stage._aim(cam, c, (-3.6, 5., 2.7)); cam.data.lens = 30; stage.lights('wide', None, c); stage.apply(t, cam); aurora.apply(t); s.render.filepath = f'{d}/{i:04d}.png'; bpy.ops.render.render(write_still=True)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '30', '-i', f'{d}/%04d.png', '-ss', str(a.t0), '-t', str(a.t1 - a.t0), '-i', json.load(open(os.path.join(stage.OUT, 'perf.json')))['audio'], '-c:v', 'libx264', '-crf', '17', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '224k', '-movflags', '+faststart', a.out], check=True); print('CLIP', a.out, n)
