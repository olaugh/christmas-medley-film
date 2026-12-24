"""Queues commands that render:  one_blender.py CMD...
Two queues, one command at a time in each (2026-12-23 15:00): "cast" for pictures of characters and singing (cute_test, people*, reindeer*, anything under a folder 'sing' or 'mz'), "motion" for everything else: the owner asked for one rendering Blender at a time in the motion work.
XMAS_QUEUE=cast|motion chooses by hand. Not more queues: the machine has 18 cores and 48 GB, and the motion solvers need the cores."""
import fcntl, os, re, subprocess, sys, time
from pathlib import Path
cmd = ' '.join(sys.argv[1:]); q = os.environ.get('XMAS_QUEUE') or ('cast' if re.search(r'cute_test|people|reindeer|choir|/sing/|/mz/|/[a-e]/go\.sh', cmd) else 'motion')
f = open(Path(__file__).resolve().parents[2] / ('build/xmas-anim/.one_blender' + ('' if q == 'motion' else '.' + q)), 'w'); t = time.time(); fcntl.flock(f, fcntl.LOCK_EX); w = time.time() - t
if w > 1: print(f'waited {w:.0f} s for another render (queue {q})', file=sys.stderr)
sys.exit(subprocess.call(sys.argv[1:]))
