# Christmas medley film

The source of a 2:53 computer-animated film: Santa conducts an orchestra of elves and reindeer, with Mrs. Claus and Rudolph on guitar, playing a medley of *God Rest Ye Merry, Gentlemen*, *Carol of the Bells*, *Greensleeves* and *Joy to the World*.

This is the version of 2026-12-24 (v3): 1920x1080, 30 fps, 5,192 frames, 49 shots.

Everything on screen is worked out from the score. The code decides who plays what, places fingers, bows and sticks on the right notes, cuts between the cameras, and draws the tab and notation over the picture.

## What is here

| Folder | Contents |
|---|---|
| `experiments/xmas-medley/` | The music: `medley.py` is the arrangement, `xlib.py` the players and the hall, `mix.py` the mix |
| `src/core/pf_orch.c`, `.h` | Choir, organ, bells, timpani and other percussion, by synthesis |
| `scores/` | The band's parts as PFRock songs (see below) |
| `experiments/xmas-video/` | The film: characters, instruments, set, northern lights, casting, editing, cameras, rendering |
| `experiments/xmas-video/motion/` | How everybody moves: guitars, strings, keys, percussion, singers, conductor, blinks, walking |
| `experiments/xmas-overlay/` | The scrolling score laid over the picture |
| `data/cameras.json` | The final cameras. Several were placed by hand, so they can't be made again by running the code |
| `docs/` | Working notes, the motion studies and the prompts that asked for them |

Start with [`experiments/xmas-video/DESIGN.md`](experiments/xmas-video/DESIGN.md), and [`motion/READ_FIRST.md`](experiments/xmas-video/motion/READ_FIRST.md) for the motion.

## The scores

- `experiments/xmas-medley/medley.py` is the complete final score, written as code. The tunes are in LilyPond-like notation.
- `scores/band.rock`: the final parts for rhythm guitar, lead guitar, bass and drums.
- `scores/band2.rock`: the two extra guitars in *Joy to the World*.
- `scores/medley-draft2-all-parts.rock`: every part in one song, but from **draft 2**. The final choir and the two extra guitars are not in it.

The `.rock` files open in PFRock, the riff editor of [pfsynth](https://github.com/olaugh/pfsynth).

## What is not here

No sound, character files, baked motion, frames or films: the programs make those, in `build/`. To make the film again you also need these, which are not in this repository:

- **pfsynth**, in a working copy that has the December 2026 guitar, violin, piano and PFRock work. The scripts use its `src/`, `tools/` and `research/` folders, and two programs of its `build/` folder (`piano-refit/render_r1` and `guitar-refit/common.py`).
- **MakeHuman** base mesh, rig and shape targets (CC0). [`SOURCES.md`](experiments/xmas-video/SOURCES.md) names the exact version.
- **FFmpeg**, Node.js, a C compiler and macOS (the overlay uses its system fonts).

The folders have the same places as in pfsynth, so the contents can be copied over a pfsynth working copy. `PFSYNTH` names that copy for the music scripts (default `~/sources/jun04-pfsynth`).

## Making it again

1. **Music.** `medley.py` and `mix.py` render the orchestra and mix it. The band is played by PFRock in the browser: `export3.js` runs in its page and sends the parts to `recvf.py`.
2. **Film.** With the packages of `requirements.txt` in `build/xmas-anim/venv-3.13`:

   ```
   build/xmas-anim/venv-3.13/bin/python experiments/xmas-video/make_video.py --workers 3
   ```

   It takes the score from the music, casts the players, builds missing characters, plans the shots, renders and adds the score overlay and the sound. The overlay runs in a second environment, `build/body-venv`, with NumPy and Pillow; the music scripts run there too and also need SciPy and PyGuitarPro (a pfsynth tool they use imports it). The whole film takes about 2 hours 20 minutes on the Mac it was made on.

**Keep the hand-placed cameras.** `make_video.py` solves all cameras anew when anything they depend on has changed. To keep the ones of the film, build the characters and shots first, then run this from `experiments/xmas-video` and render:

```
../../build/xmas-anim/venv-3.13/bin/python ../../tools/sign_cameras.py ../../data/cameras.json
```

This has not been tried on a fresh machine.

## Credits

- Tunes: traditional; *Shchedryk* (*Carol of the Bells*) by Mykola Leontovych, 1916; *Joy to the World* as set by Lowell Mason, 1839. Own arrangement.
- Sound: pfsynth, by synthesis. No sampled instruments.
- Picture: Blender. Bodies start from MakeHuman's CC0 base mesh.
- Music symbols in the overlay: outlines from [Leland](https://github.com/MuseScoreFonts/Leland), SIL Open Font License 1.1 (`experiments/xmas-overlay/LICENSE-Leland-OFL.txt`).
- Motion studies (`docs/motion-study/`): made with Astra 6.3 from public videos, which are linked there.
- Code written with Claude Code.

## License

[MIT](LICENSE), like pfsynth. The exception is the music symbols in `experiments/xmas-overlay/smufl.py`: they come from Leland and stay under the [SIL Open Font License 1.1](experiments/xmas-overlay/LICENSE-Leland-OFL.txt).
