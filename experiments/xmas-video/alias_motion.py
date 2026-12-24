"""alias_motion.py <name> <old asset.blend>: the asset of a character changed only in its looks -> its finished motion is kept under the new asset's key (motion/show.py names the cache by the bytes of the asset)"""
import sys, json, hashlib, shutil; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import cast as K, director as D; from motion import show as S
n, old = sys.argv[1:3]; P, C = D.load_perf(), K.load(); from motion import score; P = score.written(P); H = HERE / 'motion'; OUT = S.OUT; d = S.digest
code = d(*sorted(H.glob('*.py')), HERE / 'instruments.py', HERE / 'instruments_geo.py', HERE / 'cast.py', OUT / 'audio.npz', OUT.parent / 'xmas-overlay/fingering.json', OUT.parent / 'xmas-overlay/edits.json') + P['source_hash'] + hashlib.sha1(json.dumps(C, sort_keys=True).encode()).hexdigest()[:10]
key = lambda f: S.CACHE / f'{n}-{hashlib.sha1((code + d(f)).encode()).hexdigest()[:14]}.pkl'; a, b = key(old), key(OUT / 'assets' / f'{n}.blend'); print(a.name, a.exists(), '->', b.name, b.exists())
if a.exists() and not b.exists(): shutil.copy2(a, b); print('copied')
