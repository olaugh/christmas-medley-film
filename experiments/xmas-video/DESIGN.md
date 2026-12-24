# Christmas medley video: design contract

A 3D animated film for the Christmas medley (`experiments/xmas-medley`, about 173 s; God Rest Ye Merry / Carol of the Bells / Greensleeves / Joy to the World).
Owner's brief: Santa conducts; Mrs. Claus and Rudolph play guitar; elves and other reindeer play the rest of the orchestra, **switching instruments as needed**;
a winter scene with snow, presents, decorated trees and northern lights that **subtly** follow the music; **several cameras**, cutting between highlighted players and
sections, with **tab or score overlaid** for whoever is featured. Due 2026-12-24. **The arrangement and the audio are not final.**

## Rules
1. **Everything is derived from the score and the audio.** No hand-typed times, bar numbers or note lists in animation, casting, shots or overlays. Shots and casting may name sections, parts and characters;
   times come from `perf.json`. A changed medley must need only `make_video.py` again.
2. `experiments/xmas-medley/` and `build/xmas/` belong to another session that is editing them now: **read only**. `medley.py`'s `song()`, `guitars()` and `tracker()` write to `W` (build/xmas): run them from a snapshot copy with `W` pointed at our own folder.
3. Our source lives in `experiments/xmas-video/`, all output, caches and downloads in `build/xmas-anim/` (git-ignored). Don't commit, don't touch other files in the repo.
4. Run with `build/xmas-anim/venv-3.13/bin/python` (bpy 5.3.1, numpy, scipy, pillow). Add pure-Python packages there with `uv pip install --python build/xmas-anim/venv-3.13/bin/python ...` if needed; no system installs.
5. Original designs. The red-nosed reindeer must not resemble the 1964 TV film, the store booklet or any other known version; no logos or brand headstock shapes on instruments. Assets: our own geometry, or CC0 (record the source and licence in `SOURCES.md`).
6. The machine is shared: at most one Blender process per agent at a time; test renders at 640x360 to 960x540 with 8-16 samples; a check should take about a minute or less. Never render the whole film in a test. Stop only processes you started.
7. **Look at your renders** (Read the PNG) from several angles and fix what you see. The owner judges by eye. On an earlier video they rejected: hidden or clipping fingers, fingers off the strings, bows that warp or jump between frames, limbs moving implausibly fast.

## Look
Feature-animation stylization: appealing, rounded, slightly caricatured (big heads and hands, expressive eyes), with rich materials: knit, felt, velvet, fur, lacquered wood, brushed metal. Not realistic people, not flat toys.
Night, deep blue ambient light, warm practical lights (string lights, lanterns), soft snow, green-violet aurora. Warm key on faces, cool rim.

## Units and axes
Metres, Z up. The stage centre is the origin; the audience is toward -Y; players face -Y toward the conductor, who stands at about (0, -3.2) on a small podium facing +Y. Adult human 1.7 m, elves 1.05-1.25 m, reindeer (standing upright) 1.6-1.8 m without antlers.

## The body and rig (shared by every character)
Base: MakeHuman hm08 (CC0) with its default 163-bone skeleton and weights, already in `research/arrange/fiddle/makehuman/` (see SOURCE.md there; `tools/fiddle_anim/makehuman_fiddler.py` parses the OBJ, targets, mhclo and weights). More CC0 targets
(pointed ears, noses, cheeks, eyes) come from the makehuman GitHub repo (`makehuman/data/targets`), downloaded into a new folder under `build/xmas-anim/`. Every character, reindeer included, keeps the **same bone names** (`upperarm01.L`, `lowerarm01.L`, `wrist.L`, `finger1-1.L` .. `finger5-3.L`,
`jaw`, eyelids ...), so one animation library drives everyone. Proportions change per character. Every character has a thumb and four fingers on each hand; reindeer have furry hands with dark hoof-like fingertips.

`base.py`:
    make_body(name, shape: dict, proportions: dict) -> Character
    class Character: .name .arm (armature object) .body (mesh) .extras (list) .height .meta (dict: seat height, eye bones, mouth controls, finger lengths)
      .rest()                        back to the rest pose
      .hand_frame(side)              matrix of the palm (fingers, palm normal) in the wrist's frame
      .set_mouth(open, wide, round)  0..1 each, by bones or shape keys
      .set_lids(l, r)  .look(target_world)  .brow(raise_, frown)
      .hide(bool)
Characters are saved as `build/xmas-anim/assets/<name>.blend` and appended, so scenes load quickly.

`people.py`: santa, mrs_claus, elf(variant 0..n: hair, hat, outfit colours, build, age, gender, skin tone vary widely). `reindeer.py`: rudolph, reindeer(variant). Each exposes `build(name) -> Character` and `build_all()`.

## Instruments (`instruments.py`)
    build(kind, variant=0) -> Instrument: .root (empty), .objs, .kind, .anchors (dict name -> function or 4x4 matrix in root space)
Real dimensions, scaled by `scale` for small players. Required anchors:
- fretted (`egtr` two different original body shapes, `bassgtr`, `nylon`): `fret(string, fret)` (string 1 = highest; just behind the fret), `pluck(string)`, `strap_a`, `strap_b` / `lap`, `neck_axis`, `string_dir`, `normal`
- bowed (`violin`, `viola`, `cello`, `dbass`): `stop(string, semitones)`, `bow_contact(string)`, `bow_dir(string)`, `chin` or `endpin`, plus a separate bow object with `frog`, `tip`, `hair_length`. Violin geometry can be ported from `tools/fiddle_anim/violin.js`, which the owner called flawless.
- keyboards (`piano` grand, `organ` small console with pipes): `key(midi)`, `pedal`, `bench`; keys are separate objects or bones that can be pressed
- percussion (`drumkit`: `kick snare hat tom1..n floor crash1 crash2 ride`, foot pedals; `timpani` set, `glock`, `chimes`, `sleigh`, `bassdrum`, `cymbals`): `hit(what)` a matrix with its normal, `reach` a good standing or sitting place; moving parts (hat, cymbals swing, bar flash) are separate objects. Drum numbers follow the `.rock` format (`src/rock/README.md`).
- `baton`, `podium`, `mic`, `amp` (cabinets with a glowing tube and snow on top), `music_stand`

## Score data (`extract.py` -> `build/xmas-anim/perf.json`)
    {duration, audio, source_hash, sections:[{name,t0,t1,bpm,beats,bars}], beats:[{t,bar,beat,section}],
     parts:{<part>:[{t,end,midi,vel, ...}]}}
Parts: `rhythm lead mid high` (guitars) and `bass`: `string, fret, pm (palm mute), slide, vib, accent`; `nylon`: `string, fret`; `drums`: `what`; `violin1 violin2 viola cello dbass`: `art` (plain, short, trem), chords as notes with the same time; `solo_cello piano organ glock chimes sleigh timpani bassdrum cymbal`;
`choir_s choir_a choir_t choir_b`: consonant, vowel, then-vowel. Times are those of the mix (`mix.py` documents the offsets). Parts missing from the medley are just absent. Also `build/xmas-anim/audio.npz`: loudness, band energies, onsets, per frame at 30 fps, from the mix.
`extract.py --check` proves the sync by comparing score onsets with onsets in the stems / mix, and reports the offsets in ms.

## Casting (`cast.py` -> `cast.json`)
Santa: conductor. Mrs. Claus: rhythm guitar, changing to the nylon guitar for Greensleeves. Rudolph: lead guitar (his nose glows with his notes). Everyone else by a small solver: a character may hold several parts if they never overlap and leave time to change instruments (2.5 s, less for neighbouring percussion); it writes changes as
`{char, from, to, t0, t1}`. Prefer visible changes (e.g. a player idle in one tune taking up another instrument in the next). About 24-28 characters: strings in pairs, eight singers (two a part), one or two each of the rest. If the arrangement changes, the solver adapts; impossible cases are reported, not hidden.

## Motion (`motion/`)
Frames are rendered by several processes in any order, so **pose is a pure function of time**: planners compute smooth curves up front (arrays, cached as npz), `apply(t)` only reads them.
- `motion/ik.py`: two-bone arms with twist shared to the forearm, finger solver (each fingertip to a target point), spine and head look, foot planting. `motion/plan.py`: per part, a planner that turns notes into targets.
- Hands arrive **before** the note and move on minimum-jerk paths; left hands shift by position, unused fingers hover, never clip the neck. Fast picking: the wrist, not the arm. Drum sticks rebound; hands alternate; reach sets a speed limit. Bows: continuous strokes, never jump; strokes begin where the last ended.
- Singers' mouths follow the vowels. Everyone breathes, blinks, looks (at Santa, at the featured player, at their hands), sways with the beat a little differently, and reacts at the ends of sections. Santa's beat pattern follows the metre and tempo and his size follows the loudness, with cues to entering sections.
- Instrument changes are acted out: put down, take up. If the camera is elsewhere they still happen.

## Set (`stage.py`)
A snowy forest clearing: soft snow with drifts and footprints, a low semicircular stage with risers, decorated trees with lights, heaps of presents, lanterns, a cosy cabin far away, mountains, stars, gentle falling snow. `aurora.py`: curtains whose brightness, height and drift follow slow loudness (1-2 s smoothing) and whose hue moves with section and harmony; small ripples on strong
accents. Subtle: a viewer should feel it, not see a visualizer. String lights may twinkle on beats, faintly. The aurora also tints the snow.

## Film (`director.py`, `shots.py`, `overlay.py`, `render.py`, `make_video.py`)
- Cameras: wide, crane, conductor front (from the orchestra), over Santa's shoulder, and per player: portrait, left hand, right hand, instrument close-up; per section: a slow dolly.
- The editor picks who is featured from the score (the lead line at that time, entries, solos, fills), cuts on bar lines or strong beats, holds 2-7 s by tempo, avoids cutting to someone who is not playing or is changing instruments, and shows everyone at least once. `shots.json` can be overridden by hand per section.
- Overlay (now made by another session, see CHANGES at the end): for featured fretted players a scrolling **tab**; for bowed, keyboard, choir and pitched percussion a **staff** score; for drums a drum staff. Same notes, strings and frets as the hands use. Clear, large enough for a phone, lower third, translucent, the current notes lit, a small label (instrument only). No overlay in wide shots, except the tune's title at the start of each section.
- Output 1920x1080, 30 fps, EEVEE; `render.py --from --to --scale --samples --shot`; resumable frames; several processes; ffmpeg muxes the mix.

## Motion reference (added 2026-12-23)
The owner is getting measured motion of real players from a video model. It will arrive as `build/xmas-anim/motion-ref/*.json` (format: `build/xmas-anim/astra-motion-prompt.txt`). So keep every timing, amplitude, joint share and body-sway number of `motion/` in **one table per technique** (`motion/style.py`), not spread through the code, so that
the measurements can replace ours. Don't wait for it. Treat its entries as data, prefer those marked `measured`, and ignore any that make contact or speed checks fail.

## CHANGES, 2026-12-23 12:05: these override everything above and the wording of your task
1. **The audio is final**: `build/xmas/final/christmas-medley.wav` (173.04 s) with its code, songs and stems in `build/xmas/final/source/` (`VOX=words`; the choir stem is `stem-choir-words.npy`). `extract.py` must use this mix and this source by default, with vox `words`, and check sync against these stems. Never write there. Everything stays derived from the data all the same.
2. **The score overlay is made by another session**, in `experiments/xmas-overlay/` (output `build/xmas-overlay/`; both read only for us). Don't write `overlay.py`, no engraving, no tab. The film is rendered **picture only**; the overlay goes on last. Its interface: `frame(t, parts, label, w=1920, h=1080)` -> RGBA array, transparent outside the panel, plus its own ffmpeg step.
   The film builder's time goes to cameras, the edit, the render pipeline and the animatic instead. `make_video.py` lays the overlay on if that module exists and works without it.
3. **`build/xmas-anim/shots.json`** (written by `shots.py`) is what the overlay reads. A list in time order, without gaps or overlaps, from 0 to the end:
   `{"id": 12, "t0": 31.5, "t1": 35.6, "section": "carol", "kind": "portrait|left_hand|right_hand|instrument|section|conductor|wide|crane", "wide": false, "char": "rudolph", "instrument": "egtr", "parts": ["lead"], "label": "Lead guitar", "title": null, "panel": "bottom|top|none", "why": "..."}`
   `parts` are keys of `perf.json` (empty when there is nothing to show, as for Santa or a wide shot). `title` is the tune's name on the first shot of each tune. `t0`, `t1` lie on frame times (n / 30).
4. **Room for the panel**: in shots with `panel: "bottom"` faces, playing hands and the contact point of bow, pick or stick stay above 68 % of the frame's height, measured from the top (the lowest 32 % is the overlay's). If a framing can't manage that, use `"top"` with the top 32 % free, or `"none"`. The film builder checks this by projecting the points through the camera.

## Notes: base.py
Usable now; interfaces below are stable. `base_test.py` shows every helper (`dress()` = three quick outfits). No CPU trouble: a body builds in 0.2 s, a dressed character in 1-2 s.

**Runtime (animation)** `char = base.load('santa')` or `make_body(...)`. All pose bones use quaternions. **Bone axes: +X rotation always bends** (finger curl, elbow, knee, thigh lift, spine/neck/head bow
forward, jaw open, lids close, eyes up, clavicle shrug, toes up); **Y is along the bone = twist**; Z is sideways. The rest pose is MakeHuman's A pose, elbows bent about 60 degrees forward. Forearm twist goes on `lowerarm02`, upper-arm twist on `upperarm02`.
- `char.rot(bone, x, y, z)` degrees; `char.curl(side, finger 1..5, a, b, c, spread)`; `char.rest()`; `char.set_mouth(open, wide, round, smile=0)`; `char.set_lids(l, r)` 0 open 1 closed, slightly negative = wide; `char.look(world_point)` (call after posing the head and `view_layer.update()`);
  `char.brow(raise_, frown, sad)`; `char.key({...})` raw shape keys on body and attached parts: smile wide round part sad upper press browL_up browR_up browL_in browR_in browL_down browR_down squintL squintR nose_up; `char.hide(True)`.
- `char.hand_frame('L')`: Matrix in the wrist bone's space. Origin on the palm skin, Y along the fingers, Z out of the palm, X = Y x Z.
- `char.meta`: height, scale, arm [upper, fore], leg [thigh, shin], fingers {side: [[l1, l2, l3 incl. fingertip] x5]}, finger_radius {side: [5]}, shoulder_z, hip_z, ankle_z, seat (seat height with level thighs), belly_front (y), belly_z, back (y), chin, nose, eye_radius, palm.

**Building** `make_body(name, shape, proportions, skin=material, eyes=dict for eye_mat)`: shape words are in `SHAPES` (-1..1, may exceed), plus gender, age (0 child .25 .5 young 1 old), weight, ethnic {'african','asian','caucasian': share}, smooth {torso, limbs, face, hands, skull}, `sculpt(P, info) -> P`,
or any raw MakeHuman target path. Proportions: see `PROPORTIONS`. `muzzle=1` turns the lower face into a snout with a working mouth.
- `garment(c, name, limits, offset, mat, ...)`, `skirt()`, `trim(c, name, loop, ...)` with `garment.loops['wrist.L' | 'hem' | 'neck' | ...]` or `ring(c, shell, z=... | mark='wrist.L')`; then `c.hide_covered(shell, ...)`.
- `bind(c, obj, bone='head')` rigid parts (hats, antlers, glasses), `bind(c, obj)` skin-following parts; `fit(c, points, offset, over=shell)` shrinkwrap.
- `fur()`, `scalp()` + `sample()` + `groom()` or `locks()`, `eyebrows()`, `eyelashes()`; materials `skin eye_mat cloth(kind=felt|wool|velvet|corduroy|cotton|knit|rib) leather fur_mat hair_mat simple`.
- `c.save()` writes `build/xmas-anim/assets/<name>.blend`; `load(name)`.
5. **The overlay exists** (12:07). `make_video.py` calls `build/body-venv/bin/python experiments/xmas-overlay/overlay.py film PICTURE.mp4 OUT.mp4 [--from S --to S --shots FILE]`: it lays the panel on and adds the final mix itself. PICTURE.mp4: 1920x1080, 30 fps, bt709 limited range, no overlay.
   Panel: y 734-1064 with two staves or tabs, 774-1064 with one; at most two are drawn, the first two of `parts` (piano and organ count as two, the four choir parts together as two), so **order `parts` by importance**. Tune titles for 4.5 s at the top left (x from 66, y 56-150): keep faces out of there on a shot with a `title`.

## Notes: extract.py
`build/xmas-anim/venv-3.13/bin/python experiments/xmas-video/extract.py [--check]`: 2 s (28 s with the check); does nothing when the medley has not changed. `import extract; P = extract.load()`. Sources and mix are copied to `build/xmas-anim/src/<hash>/`; `P['audio']` is that copy. If the score
is newer than the mix, the last snapshot that belongs to the mix is used (and it says so); if their lengths differ it stops. The mix is the newest `build/xmas/final/*.wav` or `medley*.wav` (`--mix FILE`, `--vox words|ooh`).
- **perf.json**, added: top level `source_hash mix_name vox notes phrases tunings piano_pedal`, `active {part: [[t0,t1]..]}` (no rest over 1.5 s), `harmony [{t,end,root,mode,fit}]` per bar. `sections[]`: also `title` (for the screen), `tune` (False = a return, no title card), `bar0`, `meter` [6,8], `sub`, `key {tonic,mode,sharps}`. `beats[]`: also `i`, `down`. In 6/8 a beat is a dotted quarter.
- Every note: `t end vel` (1-127) as heard, and as written: `sec`, `bar` (in the section, from 0), `q` (beats from the section's start, on the grid), `qd` (written length in beats). Overlays should use `q`/`qd`, hands `t`/`end`.
- Fretted: `string fret midi down` (pick direction), and when they apply `pm dead accent ring tap harmonic`; `slide` = the fret it slides to by `end`; `from` = this note is reached by `slide|hammer|pull` (no pick stroke); `vib` = depth in semitones, `vib_t` start after `t`, `vib_rate` Hz. Chords are several notes a few ms apart. `nylon`: also `stop` = the hand lets go then, though it rings on.
- `drums`: `what` is always an anchor (`kick snare hat tom1 tom2 floor crash1 crash2 ride`), `how` = `open closed foot` (hat) or `bell` (ride), `num` the .rock number, `accent`, `ghost`.
- Bows: `art` plain/short/trem/pizz; `desk` = place in a chord (0 on top); `dt` [player 1, player 2] = their own few ms, add to `t`; `swell` [[t, 0..1]] inside a held note. Keys: `hand` L/R (organ also P = feet), `skip` = sounds, but no finger can reach it. Timpani: `roll`. `sleigh bassdrum cymbal`: no `midi`; a `cymbal` note is a roll that grows from `t` to `end`. Glock, chimes, drums: `end` = `t`.
- Choir: `cons` ('' or g r j l n m d), `vowel`, `then` (a e i o u; moves from one to the other during the note). Two notes at once in a part: one for each singer.
- **audio.npz**, frame i = i/30 s: `loud` 0..1 (0 = 40 dB below the loudest), `loud_db`, `loud_slow` (about 1.8 s wide), `bands` (n,7) 0..1 with `band_edges` in Hz, `onset onset_low onset_high` 0..1, `chroma` (n,12) from C.
- `--check` writes `sync.json` and `sync.png`.

## Notes: cast.py
`cast.py [--show]` (15 s) -> `cast.json`, and `cast.png` to look at. `import cast; C = cast.load()`; `cast.notes(P, C, name)` -> [(role, note)] already divided between desk partners and singers: **use this for hands, mouths and overlays**; `cast.sounding(C, name, t)` -> roles really playing at t; `cast.holding(C, name, t)` -> instrument kind, None during a change; `cast.players(C, part, t)`.
- `characters[]`: `name` (= asset name) `label kind` (santa mrs_claus rudolph elf reindeer) `variant parts instruments home gender`. The eight other reindeer have the names of Moore's poem (1823).
- `roles[]`: `char part chair of instrument look` (which electric guitar) `t0 t1 place {pos, face, riser} label spans` (rests over 2.5 s left out). `with` + `hand`: sleigh bells in the left hand while the right has the bass drum.
- `changes[]`: `{char, from, to, t0, t1}` (instrument kinds) + `from_part to_part next_note walk` (metres). `stations`: where each instrument stands or is played. `podium`. `info`, `problems`.
- The **stage plan** is `SEAT` in cast.py: angle and distance from the conductor, riser 0/1/2 (floor, back row, choir); `pos` is where the player stands or sits, the instrument is in front of them along `face`. Change positions there and everything follows.
6. **Places on stage**: one table only. `cast.json` (from `SEAT` in `cast.py`) says who stands where; `stage.py` fits its risers and furniture to it. If a real instrument doesn't fit, change `SEAT` in `cast.py`, re-run it, and keep at least 0.8 m between neighbours. Look characters up through `cast.json`, never by a fixed name except `santa`, `mrs_claus`, `rudolph`.

## Notes: director.py, shots.py, render.py, make_video.py
**What the film needs from `motion/`** (please keep to it; `director_standins.py` has a stand-in with the same interface, used for everybody `motion` can't do yet): a class `motion.show.Show`
- `Show(P, C, names=None)` appends the characters and builds their instruments into the current scene and reads (or makes) the cached curves; `.names` = who it can do.
- `.apply(t, names=None)` poses them and their instruments at time t (a pure function of t; None = all). `.visible(names)`: only these, with their instruments, are rendered. Everything they own is in `.objects(name)`.
- `.points(name)` -> world positions (3 floats each) for the pose last applied: `head` (centre of the face), `chin`, `hand_l`, `hand_r` (middle of the knuckles), `contact` (where bow, pick, stick or finger touches; None when it has no meaning), `tip_l`, `tip_r` (fingers at the strings or keys, stick heads), `instr` (list of points round the instrument), `chest`, `feet`.
- May be left out of `.points`: `radius` (of the head), `skull` (its middle), `top` (of the hat): estimated from `head` and `chin`. `Show.chars[name]` is the Character: the film calls `.mouth_line(k)` every frame (1 when the head is 1/6 of the picture's width, 2 at 1/30) and `detail` at each cut (0 the shot's own people, 1 middle, 2 far).

Cameras are solved from these points once a shot (`cameras.json`), so they fit whatever the characters' real sizes are.
- **Order:** `shots.py` (score, audio, cast -> `shots.json`, prints every shot with its reason) -> `director.py` (`cameras.json`) -> `render.py` (frames) -> `make_video.py` (all of it, plus the overlay step and the mix). Each redoes what is out of date. Render with Blender only through `one_blender.py`.
- **One command:** `make_video.py`. Parts: `--from S --to S`, `--shot 3,7-9`; `--animatic [--quick]`; `--view rudolph:left_hand --from S --to S [--look] [--around]` = one player in one kind of picture, for checking motion; `--no-overlay`; `--plan`.
- **To overrule the editor:** `shots_override.json`, a list of `{"section", "bar", "bars", "kind", "char" | "group" | "cam"}`, bars from 0. `shots.json` has three fields more than agreed: `cam`, `group`, `who`.
- **Resuming:** a frame's key is made of its shot's camera and the sources; a new take of one shot renders that shot only. Changing sources during a render marks its frames old: **for the film use `make_video.py --freeze`**, which works from a copy of the sources and characters in `build/xmas-anim/frozen/`. `render.py --status | --verify | --clean`.
- **Dolls:** `--standins` = everybody, `--standins maple,wren` = only these. If `motion/` raises an error the film stops; it never falls back to dolls by itself.
- **Subdivision:** `use_limit_surface` on a body's SUBSURF modifier costs 3-5 s a frame and per person, and changes nothing to be seen (measured on pip: 4.0 -> 0.27 s). The film switches it off on loading; `base.py` could save it switched off.
7. **No character names on screen** (owner, 2026-12-23): not in overlays, titles, credits, signs or on clothes and instruments. In `shots.json`, `label` is the instrument or section only: "Lead guitar", "Violins", "Choir". This replaces "Rudolph, lead guitar" in the example above. Tune titles stay.

## Notes: instruments.py (with `instruments_geo.py` meshes and materials, `instruments_check.py` tests and pictures)
`I = ins.build(kind, variant=0, scale=1.)`, kinds and numbers of variants in `ins.KINDS`; each builds in under a second, so no .blend cache is needed. `egtr` 0 = Mrs. Claus (red, holly), 1 = Rudolph (antlers, aurora sparkle, red jewel); 2 and 3 are the same bodies in green and frost for the other guitarists. `bassgtr` 0 is a gingerbread cookie.
- **Placing:** `I.place(M)` or `I.root.matrix_world = M` with a rigid M. The scale is inside the root: anchors and `meta` lengths are already in scene metres. `I.at(name, ...)` root space, `I.world(name, ...)` world space.
- **Anchor matrices:** origin on the thing touched, **Z = outward normal**, **Y = along the string to the head / away from the player / along the stick**. Directions (`normal`, `neck_axis`, `string_dir`, `bow_dir`) are Vectors.
- **Frames:** held instruments x -> highest string, y tail -> head, z out of the top (guitars: bridge at y = 0, top at z = 0; bowed: tail end at y = 0). Standing ones: floor z = 0, player at +Y facing -Y, bass keys and hi-hat at +X. `reach`, `bench`: put a character whose rest pose faces -Y there unrotated.
- **Fretted:** `fret(string, fret)` is the *pressed* point (`fret(s, f, False)`: the open string above it), `pluck(string, pos=None)`, `mute(string)`, `string_at(string, y)`, `thumb(fret)`, `neck_edge(fret, side)`, `strap_a/b`, `lap`, `forearm`, `back`, `whammy` (egtr 1, 3). `ins.strap(points, normals)` makes a strap.
- **Bowed:** `stop(string, semitones)` (fractions allowed), `bow_contact(string, pos)` with pos 0 bridge .. 1 fingerboard, `bow_dir`, `pizz`, `thumb(semitones)`, `chin`/`shoulder` or `endpin`/`chest`/`knee_l`/`knee_r`. `I.bow` is a separate Instrument (x frog -> tip, hair at y = 0): `I.bow.root.matrix_world = I.root.matrix_world @ I.at('bow_frame', string, s, pos, tilt, skew)` puts hair fraction s (0 frog, 1 tip) on the string. `I.bow.at('grip', 'thumb'|'index'|'middle'|'ring'|'pinky')`, `meta['hair_length']`.
- **Strings move:** `I.set_string(string, stop, amp, phase)` presses the drawn string at that fret or semitone and swings it by amp metres; `set_string(string)` rests it. Call it for close-ups.
- **Keys:** `key(midi, pressed=0..1, inset=metres from the front edge)`, organ also `manual=1|2` (36..96) and `pedal(midi)` 24..55 as sounding; piano `pedal`, `sostenuto`, `una_corda`. `I.press(midi, v, manual)`; organ pedals: `I.swing(f'p{midi}', -1.8 * v)`; `I.flash(I.meta['pipe_for'](midi), v)`.
- **Percussion:** `hit(what, side=0)`, side -1 / 1 for the two places of a roll. `drumkit` takes the `.rock` numbers or `kick snare hat hat_open hat_bow hat_bell crash crash1 crash2 ride bell tom1 tom2 tom3 floor rim_snare ...`, plus `foot('kick'|'kick2'|'hat', down)`. Moving: `I.hat(v)`, `I.beat(v, foot=1|2)`, `I.step(which, v)`, `I.swing('crash'|'crash2'|'ride', degrees, axis)`. `timpani`, `glock` (65..101) and `chimes` (52..77) take midi; notes outside fold by octaves. `ins.strike(I.at('hit', ..), tool, lift, turn)` gives the root matrix of a stick or mallet whose tip touches there.
- **In the hand:** `stick mallet_timpani mallet_glock mallet_bassdrum hammer_chime pick baton sleigh`: `grip`, `tip`, `butt`, `meta['grip_radius']`.
- **Glow:** `I.flash(part, v)`, 0 = rest: `jewel` (egtr 1, 3), `kick` emblem, `n{midi}` bars and tubes (`meta['bar_for'](midi)`), `tubes` (amp), `star` (baton), `emblem` (bassdrum), organ pipes.
- **Tests:** `instruments_check.py numbers` (every anchor against the drawn meshes, scaled and rotated), `shot kind out.png --marks`, `sheet out.png`.
8. **Fingerings exist** for the motion planners: `build/xmas-overlay/fingering.json` (made by the overlay session; read only), part -> list in the order of `perf.json`'s parts. Bowed: `string` (1 = highest), `semis`, `finger` (0 open), `thumb`, `pos`. Piano, organ: `hand` (L, R, P = pedal), `finger` 1-5, null for `skip` notes. Drums: `hand`, null for the kick and when no hand is free.
   Checked against the score: same lengths, every string + semis gives the written pitch, no string used twice at once. Use it as the starting point for left hands, keyboards and sticking; where the hand solver finds a better way, use that. Assert the lengths on loading; after a new `perf.json` rebuild with
   `cd experiments/xmas-overlay && ../../build/body-venv/bin/python finger.py`.
   Drum notes with no hand free (five, among them a second crash at three big hits): the cymbal player strikes a crash cymbal of their own there if they are free then (decided from `cast.json`, not by time); otherwise nobody mimes it. The kick needs a double pedal, one foot on each.

## Notes: base.py, additions (12:20)
- `shoes(c, name, mat, sole, toe=, curl=0..1, shaft=)`: closed shoes or boots on a last; `.loops['ankle.L']`, `.tips` (for bells). `finger_nails` are on by default (`make_body(nails=False)` for hoofs and gloves). `eyelashes(c, lower=True)`, `limb_flow(c)` as `fur(flow=)`, `c.paint(f)` with `skin(scalp=colour)` tints the scalp under hair.
- **Sitting**: skirts, and trims, belts and fur made on them *after* the skirt, have a shape key `sit`: `char.sit(1)` when the thighs are level (`upperleg01` about 88 degrees), 0 standing, in between for sitting down. Without it a skirt stands off the lap. Not made for `open_front` coats of extreme length: look at yours.
- `garment(..., over=other)` keeps a second layer outside the first. `('vneck', depth, width)` ends at the neck by itself. Gloves `('>wrist', -.02)`, hoof caps `('tips', .8)`.
- `shape['flat_chest']` True/False overrides the default (flat unless gender < .3).
- `fur()`: mask it off under clothes (`helpers()` in `base_test.py`): whole body 100 k/m2 = 565 k faces; masked at 60 k/m2 with wider blades = 69 k blades. Also mask it at `hoof.field`, or blades come through hoof caps.
- Instruments must follow the arm, not the height: arms (upper + fore) are in `meta['arm']`. A full-size violin was 7-8 cm out of an elf's reach; `sum(meta['arm']) / .52` as scale just reaches.
- `base_test.py bodies|faces|variants|dressed|poses|close|saved|helpers [santa elf reindeer lady]`; `hand_to` there is a quick two-bone IK for checks only.

## Notes: stage.py, aurora.py (with `stage_plan.py`, `stage_geo.py`, `stage_mat.py`)
Once a process: `stage.load()` (0.5 s from `assets/stage.blend`, rebuilt in 6 s when the sources change), `aurora.build()`, `stage.setup_render(scene, samples=16)` (EEVEE, AgX, soft glow in the compositor). At a cut: `stage.lights(preset, target=, cam=)`. Every frame: `stage.apply(t, cam)` and `aurora.apply(t)`, pure functions, 0.02 s together.
- **Cameras need `clip_end >= 2500`** (stars at 1500 m, curtains at 800-1000 m). `stage.apply` centres the falling snow on the camera: set the camera first.
- **Places:** `stage_plan.floor_z(x, y)` is the floor's height (no bpy): 0 the floor, .40 first riser, .95 / 1.20 the choir's two rows, None beside the stage, where `stage.ground(x, y)` is the snow. `stage.SEATS[key]` = `cast.json`'s stations + `podium`: `.pos .yaw .matrix .facing .pose .instrument`, `.beside(right, back)` = a spot for an instrument put down. `python stage_plan.py` checks places against risers. With the real instruments' sizes organ, chimes, glockenspiel and timpani stood in each other, so `SEAT` in cast.py was changed for these four.
- **Light presets** (`stage.LIGHTS`): `wide`, `group` (3-8 players), `close` (one player), `hands`, `reverse` (Santa from the orchestra). `target` = face or middle of the group; `side=+1/-1` puts the key at the camera's right or left; `gain`. Film lamps do not touch the snow field (light linking), so it stays blue.
- **Room for cameras:** nothing but low presents, canes and lanterns in x -5..5, y -19..-5.6, and nothing above 4.6 m over the stage except the string lights round its edge (4.3-4.7 m). Four posts stand at the stage's sides. Good wide: (0, -16.5, 2.9) looking at (0, 0, 2.25), 28 mm.
- **Aurora:** `aurora.FOLLOW` is the one table of how much it follows (brightness, height, drift, hue, ripple); `aurora.SECTION_HSV` the colours by section name. `python aurora.py` draws the plan to `stage/checks/aurora_plan.png`.
- **Tests:** `python stage.py [--build] --views wide,santa,low,... --t 60 [--scale 1] [--empty]` with stand-in figures and the real standing instruments; views in `stage.VIEWS`.
9. **Motion reference has arrived**: `motion/READ_FIRST.md` and `build/xmas-anim/motion-ref/handoff.md` (approved by the owner). Whoever assembles the film also makes the previews the handoff lists under "Prove it works".
10. The hands play the **written score** (`experiments/xmas-overlay/written.py`): see the last point of `motion/READ_FIRST.md`.

## THE CUTE REDESIGN (owner, 2026-12-23 12:35: "the characters should all be a lot cuter than they are")
The first drafts were small realistic adults. What replaces them, for **every** character:
- **Proportions**: a big round head, a small soft body, short legs. Elves 1.05-1.15 m tall and about 2.5 heads; Santa, Mrs. Claus and the reindeer about 3 heads (Santa 1.55, reindeer 1.45-1.6 m). Hardly any neck. A pear or bean body without anatomy (no chest, collarbones, knees, buttocks under the clothes).
- **Face**: designed, not human anatomy made bigger. Eyes very big (each about a quarter of the head's width), wide apart, at or below the middle of the head, big pupils, two highlights, friendly lids; a tiny button nose (Santa's is round and rosy); a small mouth with a smile at rest; full round cheeks with a blush; no lip volume, eye bags, brow ridge or cheekbones.
- **Hair, beards, brows**: a few thick, soft, rounded clumps with a clear outline. No strands or spikes.
- **Hands** still have a thumb and four fingers, chubby and short, on the same bones. Arms stay long enough to play: shoulder to wrist at least .36 of the height; check with a guitar and a violin of the right `scale` in a pose, also that a big head leaves room for a violin at the chin and for hands in front of the face.
- **Same rig, bone names and Character interface**: `motion/`, `director.py` and `cast.json` must go on working without changes. `meta` must describe the new sizes. Expressions, lids, `look()`, vowels must work on the new faces and stay cute.
- Concept pictures and `measurements.json` may arrive in `build/xmas-anim/concepts/` (made by the owner's Codex). When they do, they lead on style; this list is for the time until then.
- First drafts and their sources: `build/xmas-anim/before/chars-draft1/`. The costume ideas and the variety of the elves were good: keep them.
- **Weight** (measured 12:47): the cute Rudolph is 1.6 million vertices and 250 MB on disk, blitzen more. Nine reindeer like that won't fit a render process beside the set. Fur needs levels of detail: the full coat only within about 2.5 m of the camera or in portraits, a coat with at most a tenth of the hairs (thicker) for middle distance, and a furry-looking material with a few silhouette tufts for wide shots; `Character.detail(0|1|2)` switches them. Aim: under 60 MB a character, the whole cast in a wide shot under 4 million vertices.
- **OWNER, 12:48, having seen the cute Rudolph and drummer: "that's good."** Keep this style; the people must look like the same family. One change, for **every** character: **the line of the closed, smiling mouth must be a little thicker, so that the smile can still be read when zoomed out.**
  - Soft, dark, warm line (dark brown on fur, deep rose-brown on skin, never black), rounded ends, a touch thicker at the upturned corners. About 1.5 % of the head's width in a portrait ("a little thicker", not a cartoon marker stroke).
  - Fur must not grow over it. Under a moustache (Santa, old elves) let the smile show: a clear lower lip or a gap, and raised cheeks.
  - It belongs to the mouth: it follows the smile, `set_mouth` and the vowels, and becomes the edge of the lips when the mouth opens; no line left floating.
  - `Character.mouth_line(k)`: k = 1 portrait, up to about 2 for wide shots, so that the camera's distance can set it (smoothly within a shot, never a jump).
  - Test: a front view with the character 250 pixels tall, and one 150 pixels tall. The smile must be readable in the first and still visible in the second. Save these as `cute_far_<name>.png`.

## Notes: motion/voices.py (singers, conductor, everybody's face and gaze)
- **Few designed mouths** (2026-12-23, replaces the fitting to the second study's ratios, which gave every vowel the same grin): `TABLE['voice']['poses']` for drawn elf mouths, `['snout']` for reindeer (OWNER 14:05: small), each (open, wide, round, smile) of `set_mouth`. **smile 0 .. -1 = singing**: the corners leave the resting smile, and open / wide / round choose between the sung shapes. Elves have them as shape keys calm, ah, ee, purse, oh (`cute.mouths`, `cute.SUNG`; an asset built before has none and still grins: rebuild it), reindeer as part / round (`reindeer_head._sing`). At smile 0 nothing changed: the closed, smiling face is the same.
- **Phrase first**: `Voice` finds phrases, words and slurs; breath, lift, line and release come from the phrase, and the smile only after its end (`smile_after`). `moods()` = quiet / drive / joy from the score's tempo and level. Four separate curves for opening, width, roundness, corners. Accents reach their pose, weak fast syllables pass half way, between words the mouth nearly closes.
- **Eight people**: `TABLE['choir']`, one line each (lean, tilt, sway, bounce, lateness, lids, brows, whom they glance at, hands: folded / heart / sides / folder). A reindeer's lids close sooner than an elf's: his `lid` is 0. 17:50, after an independent look: everybody also has a **mouth of their own** (size, rnd, wid, between, early, rise, off); all open on the beat together, they close and let go differently. Raised inner brows and heavy lids over a round mouth look worried, not tender: keep `lid` and `inner` low. In every phrase two stay with the conductor and the others look into the hall (`toward`, to the left, where most choir cameras stand), to a friend or into the distance, each at their own moment; level, never steeply down. Lower lids and cheeks smile while the mouth sings (`eyes_*`); `warm` = how much the corners do.
- `cute.JUT`: the lower lip of a sung mouth comes forward. The face recedes to the neck, and without it every open mouth was a slanting gash from 30 degrees on. Judge mouths at 0, 30 and 50 degrees from above, not only from the front. State before: `build/xmas-anim/before/singing-3/`. Thistle and Figgy hold a folder (`props.folder`, blank pages).
- `voices_check.py NAMES OUT.png` (through one_blender.py) draws every pose from the front and at 40 degrees; judge by eye, the numbers only show that no two vowels are the same shape.
- Time: the vowel stands on the beat, its consonant before it for as long as in the choir's synthesis (`pre`); notes over 1.5 s go from `vowel` to `then` all the way, over 5 s there and back, shorter ones late in the note, as sung. Inside a word the mouth does not close, between words nearly.
- **Conductor**: `Baton.score()` finds beats, entrances (from the cast's spans), written swells and holds (10 parts striking a note of more than 4.5 beats) in the score; nothing is typed in. 4 / 1 / 2 / 4 / 1 / 4 in a bar. Low turns on the beat. Left hand: rest, cue, swell, hold, closing.
- **No two bars beaten alike** (OWNER 20:10; `Baton.vary`, table `conductor_vary`): size, place, loop, elbow and baton share three slow values per bar, low turns stay on the beat. In some strong four-bar phrases the left hand beats along, smaller; swells, cues and holds go before it. A wrist bent beyond `bend` takes the baton along.
- **Gaze for all**: an act asks with `p.gaze.append((t0, t1, what, weight))`; `what` = 'conductor' 'left' 'right' 'contact' 'down' 'audience' 'char:NAME' or a world point; own habits have weight .5, entrances 2. The eyes go first, the head follows (`p.look_at`, `p.head_at`), never round the back.
- `Round` (base class of Voice and Baton): keeps hands and elbows outside belly, beard, coat and head: `clear()`, `elbow()`, `front(z)`.
- `Act.set` now eases a hand in and out over the change next to the act (it jumped before).
- Faces after the review of study 2: lids follow a look down by at most .13 (`lid_low`, never over `lid_most` .22), brows rise a little with it, the frown is small. More than a quarter shut only in blinks and in closed eyes meant so. Singers keep their own formula (third study).

## Notes: motion/blinks.py (2026-12-23 17:18; OWNER 16:50: "the blinking is something i'm not sure if it's quite ready")
- What was wrong in the clips: the closed eye of the reindeer (the key that brings the skin forward made a bald white plate twice the size of the eye, up to the brow, with a grey ridge beside the nose, and it jumped there in one picture); every blink alike, nothing else in the face taking part; 18-30 blinks a minute, those of the singers always a multiple of .88 s apart, like a metronome.
- **Shape** (`dress`): only the formulas of the drivers in memory change, no asset. SKIN .45 of the old push, the lashes in a soft upward ARC as on the elves, RAMP: the closing starts sooner, so that half-shut lids are arched too. The squint keys of the reindeer's lids are muted: they pushed fur over the line of the lashes. voices.py, show.py and style.py as before: build/xmas-anim/before/blinks/.
- **How** (`KINDS`): pictures of the film, not seconds. quick, normal, soft, double; at least two pictures fully shut, at most one near half shut on the way down and one on the way up. Values are how far the eye LOOKS shut; `drawn` and `back` convert for `set_lids`. With it: a little wider before and after, cheeks and lower lids up, brows down a little later, eyes dip, sometimes a small nod (singers and people who are not playing, never with a violin at the chin).
- Trutoiu et al. 2011 (Disney Research / CMU, ACM TAP) agrees: viewers found blinks that shut fully and open more slowly than they close the most natural, on a cartoon face too; best at nine pictures long; how the lower lid moves made no difference to them; slow closing and reopening goes with drowsiness.
- **When** (`when`): from one blink to the next the best reason near the person's own time: turns of the eyes over 20 degrees, ends of phrases, rests; never on an accent of their own or in a fast run if it can be helped. `turns` deals the time out in a new order every round: no two singers have their eyes shut together, and few of the others.
- Everybody 9-14 times a minute.
- **Second round, 18:07-18:24** (after a critic's look at 20 blinks frame by frame). No picture between .45 and 1 any more: at .72 the reindeer's pupil shrank to a dot in a pale disc, others looked drunk; the half blink is gone for the same reason. Under fully shut lids the reindeer's eyes point straight ahead: turned aside, white came through the lid (32 of the blinks of rudolph, cupid, prancer and dasher; now none). CUTS: nobody whom the shot before or after a cut features has the eyes shut within 8 pictures of it (a copy of the times in shots.json: renew it if shots move). At cuts to the whole orchestra only 40 % blink at the turn or rest that all share. For half a second after a blink lids that rest low are raised towards .08. Lids are otherwise as before.
- Tried and dropped: ARC .95 (a larger round pouch under the lashes), eyeball drawing back only at the very end (white over the lashes when looking down). Before: build/xmas-anim/before/blinks-2/.

## Notes: motion/keys (piano and organ)
- `Keys(Act)` plays both, `Board` has the keyboard as formulas, `Hand` one hand's part, `Feet` the organ's pedals. Everything is solved in the instrument's space, from the player's own measurements. Measured numbers come from the second study (pn-q, pn-f, pn-b, pn-tail, pn-hold), all others are marked `us` in `style.TABLE['keys']`. The organ has no study data at all.
- **Size**: the instrument is scaled so that an octave fits the hand, the ends of the keyboard the arms and the pedals the legs (`report['scale']`). Then the bench goes to the player's height and place (`Show.adjust`), and at the piano the feet stand on a wrapped present with a plate and rod to the right pedal (`props.footbox`, through `Show.prop`), since the legs don't reach the floor.
- **Fingering** is our own (Viterbi, for these hands); the overlay's fingering is only a mild preference. A key held longer than the hand can stay is let go early, never struck late; at the piano the pedal carries most of these. `keys.states()` decides.
- **Contact**: a key's depth is read from the finished fingertip (`Act.finish()`, after the arms are solved), so a key can't move by itself.
- **Organ**: left hand on the lower manual, right hand on the upper one, always: their parts cross and share pitches. Feet follow the score's L / R except where that leg can't reach.
- **Ending**: the last chord is short, the study's release from a held chord takes a second. What we do is an adaptation: the wrists rise about .45 F (piano) and .4 F (organ) within .20 s of the release, scaled by loudness from pn-tail's .65 F, the right hand to the lap first, the left .45 s later.
- Views in check.py: `seat seat2 keys keys2 keys3 pedals pedals2`. `tests.py` calls `measure()`: `key` tip off the key's bottom at the note, `slide` while it is held, `neck` hand inside keys or fallboard, `foot`.
- **Alike**: hand postures that follow within about .35 s are fitted again, drawn toward each other (turn, place and fingers), so the hand does not flip in quick chords; a refit counts only if fingertips and depth stay as good. One finger on two different keys in a row costs more (`JUMP`).
- The wrist wanders and floats more at the piano (`drift`, `float_`, `lift`) toward the spans of pn-q, pn-f; the organ gets .14 of it (`organ_arm`). Wide stretches with a sunk wrist pay: the little finger's key is 26 % short of the bottom at 122.16.

- **Runs and places** (2026-12-23 20:48; OWNER 20:06: "the right arm motions are too repetitive"). `groups()`: single notes closer than `run` s, never one key twice in a row, are a run: no lift per note, the arm makes one gesture per bar (`gesture`, `group`), its size by the bar of the phrase (`phrase`) and a little seeded chance (`vary`). Stretches of a run under one hand are a *place*: one posture for all its keys, a finger of its own for each, only fingers move. Repeated keys, chords and leaps keep their lifts; quick chords get their weight by the metre (`metre`). At the organ a run needs one key down at a time, and variation is scaled by `organ_arm`.
- **Two hands close together**: the right hand plays from the thumb when free thumbs would meet (`apart`); a hand whose keys the other one takes over leaves early and outward (`make_room`, `room_x`; 87.8-88.0 s). At the piano the gaze rests a little beyond the followed hand (`look_out`): a look straight at a hand under the face swung the head round at 88 s.

## Changing instruments off camera

**OWNER, 13:10: bramble changes from violin to electric guitar OFF CAMERA** (129.67-132.53 s, one shot long: shot 35, the two front guitars). No strap or handover to be made convincing there: play the violin to the last note, have the guitar on, hands in place, before 132.53.
- Shots and cameras: bramble must not be in any picture between 129.67 and the cut at 132.53, not in the background either, and that cut must stay. After every new solve of the cameras run `off_camera.py` (it fails if bramble can be seen).
- The other nine changes stay visible where the shots show them and the time allows. If one can't be made convincing, move it into a time when that player is out of every shot, before the next note (dasher 46.1-53.2, comet 58.4-62.4, mrs_claus 87.98-91.1 and 122.2-128.5, donner 93.3-101.8, dancer 110.4-114.6), and say so.


# OWNER, 14:05: the singing reindeer
"The reindeer singing mouth movements are too extreme, they should be a bit smaller. Also they will probably always look a little uncanny so we should avoid prolonged closeups."
- comet's vowels are now `style.TABLE['voice']['snout']`: chosen, about half as open, narrower than the closed smile. The study's vowel ratios (ch-v) hold for human faces only; **don't open the jaw further, don't widen, don't fit a snout to them.** The same moderation for any open mouth of a reindeer (grins, laughs).
- Cameras: no close-up of a singing reindeer. comet sings only within the choir or in the background, the head at most an eighth of the picture's width, and no shot in which comet is the main thing. This holds for every new solve of shots and cameras.


# OWNER, 14:12: hair
"Fern's hair looks too sparse, we need it thicker to not see scalp" (seen on the stand-in body in fern_piano_end.mp4; it holds for the real fern and for everybody with hair).
- Full, thick hair in the soft big clumps of the cute style, overlapping like roof tiles from the crown down, with a closed cap of the hair's own colour under it. No skin between clumps from any side: also not from above, from behind, at the parting's edges, at the nape, or with the head bent forward (the pianist is mostly seen from behind and above).
- Scalp under hair is painted in the hair's colour, darker, never in skin colour, in case a gap opens in motion.
- Test: pictures from the back, the top and 45 degrees above, head bent 30 degrees forward.

- **OWNER, 14:20: no sung syllables on screen.** The choir's staves show notes only, no lyrics ("leave that to the imagination"). The overlay belongs to the other session, which has been asked; check a choir shot (62.5-66.5 s) before the final render.

## Notes: motion/changes (instrument changes, walking, rests)

- `changes.retime(p)` (end of `Player.__init__`) gives each change its real length, last note to next note, from `style['swap']` or `style['walk']`; cast.json's t0/t1 are only a hint. A note that starts in the last .05 s of a role and sounds on is left to the desk partner (bramble 129.63).
- Between carried instruments (`Swap`): bow into its holder, instrument to its stand, new one from its stand, strap clipped at horn, then at hip. A changing player wears one strap (`NAME.strap`) all evening; it opens at both ends, so nothing goes over head, ears or antlers. Its band is bent at playback (`changes.play`, a pure function of t).
- Stands, bow holder, perches and the seat (`NAME.stand-*`, `.quiver`, `.perch-*`, `.seat`) are placed by search from arm ease, reach and what is in the way, for the body that is loaded. One dot in the key: `points()['instr']` does not count them.
- An instrument on its way is held out from head and body (`clear`); a hand goes round the guitars (`around`); violin and bow follow the hand, so the forearm does not turn the long way.
- `Walk` (comet, donner): (12-24, OWNER: he walked through the timpani) out backward from between the drums, turn where there is room (`back_timpani`), steps square to the riser at 20 degrees (`stairs_at`), hands and elbows over the rims while near (`near`, `over`); `retime` puts the timpani and their player 20 cm nearer to the conductor (`forward`), or no reindeer fits between drums and riser; comet leaves for the choir only at 58.40 (`leave`), when shot 15 is on. sticks on perches, feet planted in turn (`p.foot_plan`), hips as low as the farther foot asks. The choir's riser is .55 m, too high for a reindeer's leg (.33 m): comet has two small steps (`comet.steps`) against its edge, on stage all evening. Perches keep clear of where the player walks, and the timpani perches show with the timpani of whoever is nearer in time (`hide`).
- Rests over 3.2 s (`style['idle']`): right hand on the guitar's top, left fingers loose, eyes to whoever plays loudest within 80 degrees.
- The study (sw-s, sw-m) gives order and rough lengths only, all estimated from video; what we took says e:, the rest is ours (us). Departure from sw-m: each hand lays and takes its own mallet; nobody passes one over. Strap clipped at both ends instead of going over the head.
- Hurried: bramble has 2.74 s (129.69 to 132.43) for what wants 4.46, 1.63 times as fast; meant for off camera. If it should be seen, a casting change is needed: dancer, idle since 91.1, takes the second guitar and bramble stays on violin. Donner's way back to the chimes (123.4 to 129.4) has 6.0 s for 7.1.
- 17:35: `elbow_to` carries the elbow's direction round the shoulder without a pole (no more flips); a hand that holds a neck slides down it as far as the arm asks (`slide`, nothing is missed any more) and lets go of the old neck before the body turns to the new one; the headstock is turned 27 degrees away while it goes up (`neck_out`), so it passes beside the face; the head ducks out of the strap in .45 s and back in .55 s; the pouf sinks into the floor while its player stands (`seat_away`).
- Known: right wrist bent 116 degrees at 47.4 (dasher) and 108 at 90.7 (mrs_claus), a hand 13 mm in the violin's neck at 125.6 (juniper) and 25 mm in the viola's and violin's at 88.1 and 90.85 (dancer), all of it out of every shot; mrs_claus's right elbow 4.7 m/s at 112.1, seen.
- 22:05, **the arm at the strap** (OWNER 21:18: Mrs. Claus's arm in her neck). Only the hand's points had been tested, and against a head at rest. Now forearm and upper arm in their sleeves count as balls (`sleeve`, `arm_near`), for the grip (`easy`), the way (`around`, `arm_on_way`) and the elbow (`ik.swivel(avoid=off_arm)`), against head, trunk and guitars. `run` goes twice over the changes of a guitarist: the first round only tells where the head will be (`head_seen`). The eyes rest on the clip instead of following the hand, the chin rises 9 degrees (`chin_up`; the old duck under the strap is gone, nothing goes over the head), the loose end hangs lower (`strap_front`), the old guitar comes forward and down a little (`yield_`), the new one is held farther out (`off_body`), and a strap end is drawn up to .02 H off the clothes while fingers hold it (`slack`). Changes without a guitar are as before. 22:43: the hand has one turn at the clip and another with the loose end on the chest (`easy` is asked twice, the way between is a slerp), and `around` refines its best ways three times and may swing out on one side and back on the other. Measured on the meshes, right forearm and hand in the head, worst mm before -> after: mrs_claus 129 (112.6) -> 0, dasher 70 (47.9) -> 4 (48.06), juniper 67 (128.1) -> 0, bramble 75 (131.5) -> 5. Left: her hand 45 mm in the nylon at 90.7 (49 before), fingernails 6.5 mm in the vest at 91.15, right elbow 4.8 m/s at 112.1.
- 23:35, the arm at the strap, second part: the elbow stays under the shoulder on its way (`elbow_low`; a raised one laid the sleeve against the jaw at 112 s), the hand stays low beside the body; the elbow's whole way is chosen at once with its speed in the price (`elbow_way`, `rush`, also in `arm_on_way`) instead of frame by frame and smoothed; `around` prices the hand as it is really turned on a bent way (`turned`); the hand sets off to the horn .1 s early; the old guitar is held out and down for the arm that comes for its neck (`make_room`, `arm_room`); the hand leaves the hip clip outward (`hip_off`) and passes round the stand. Left over: mrs_claus's forearm 25-33 mm in the nylon's upper bout 113.10-113.30, her left hand in the nylon's body 91.1-92.4 (it slides 22 cm down the neck, the arm is short), right hand in it at 90.4-90.73, before the shot.
- `ik.settle_turns`: a forearm that wound up once round while the wrist was sharply bent comes back within .2 s.
- Walking: elbows bent (`elbow`), arms against the legs (`swing`), and over the stairs the hands go up and out (`balance`), 60 mm clear of comet's steps. The head goes down to the perches by half (`bow`).

## Notes: motion/perc (drum kit, timpani, glockenspiel, chimes, bass drum, cymbals, sleigh bells)
- `perc.py`: a stroke is built back from its contact. The contact pose of the wrist is chosen once per struck place (grid over the stick's turn, lift and roll in the hand; cost: bent wrist, arm through trunk, hand in the head or over a plate); between contacts the hand glides, the wrist turns the stick, the fingers let it bounce. `Grip` fits the closed hand round the stick of each body.
- Contacts are put on the nearest film frame (at most 1/60 s from the note), otherwise most of them would fall between two pictures.
- `stands.py` moves loose pieces of the drawn kit (stool, snare, hi-hat height) and shortens stands; the anchors follow. It is replayed from the cached plan (`Show.stand`).
- `sticking` shares strokes between hands (short ways, no crossing, a hand not too soon again). The hi-hat is mostly played by the left hand, open-handed; both hands strike only what the score has together. Kick doubles closer than .06 s are one stroke. In a run the feet alternate strictly.
- The timpani set is one object per player of it; only the one of the player nearer in time is shown (track `hide`).
- The hands stay out of the head by lifting less (`Beating.finish`): on a big head a loud stroke is therefore lower than the style asks.
- Holly has a second cymbal on her right, `<key>.crash`, for the crashes and the ride notes given to her.
- Score limits: the 16ths at 53.9-54.2, 78.5-78.8, 86.7-86.9 and 161.5-162.3 come .083 s apart with a floor tom on every other one, so one hand has to play the snare 12 times a second there.
- **Faces stay clear**: `perc.Head` is a distance grid of the real head. An act with `sees = True` is solved twice, the second time with the head where gaze and nod put it (`plan.bake`, `head_now`); between blows hand and stick are pushed `face` x H away from it (`Beating.apart`), at a blow nothing moves. `bow` = share of the usual nod; at the chimes the head goes up instead and the face shows over the rail.
- `elbows()` picks the turn of the arm for the whole song at once (least travel of the elbow) instead of frame by frame. Crossings: `sticking` counts the way of the estimated wrist, not of the tip; the high crash is now always the left hand's.
- Damping a drum (`mute`): .95 s for the way, low arc.
- Views `kick`, `kick2` in check.py: the feet from between the drums, and from behind the stool.
- **Repeats differ** (OWNER 20:10; table `strikes`): `Own` gives every blow its size, waiting height, lift, a turn of the stick round its contact point (elbow and shoulder follow) and a way between blows, one value a bar plus a slow drift; time, drum, hand and tip stay. Between bass drum and belly there is no room, so there only sideways and up (`close`).
- `bounce`: the lift starts at least .12 s before the arm comes down (`dh`), or the height jumps within one sample (donner at the chimes, 52-85 mm; the speed limit of tests.py does not see it). `Body.close` (0..1; timpani: `close`) holds back the drift of weight and chest where an instrument stands close to the clothes.
- The wrist never goes farther than .955 of the arm between blows (`settle`); the bells lean away from the beard, the resting beater stays nearer the drum (it stood in the coat before).
- 22:10, **the drummer hits hard** (OWNER 21:45; class `Rock`, table `drums`; only the kit uses it). Every blow has a *top* of its own: `seek` looks for a wrist pose beside the head as it is at that moment (stick up, tip at ear height or over it; clear of head, ears, antlers, plates, trunk, also on the way down). `power` (velocity, section loudness; `keep` .26 to `keep_loud` .55 for hi-hat and ride) says how much of the way to the top a blow gets, `rate` and `way` what a short gap allows. The hand comes down first, the stick last and fastest (`whip`), then the arm springs back (`follow`).
- `Kit.drive`: trunk, shoulders and head rise before a loud blow and drop into it (`rise`, `dig`, `nod`, `shrug`, `roll`); smaller in quick runs. The seat stays.
- **Flourishes** (OWNER 21:49; `Rock.shows`): crashes from .6 s of free time, other loud hits when both hands rest or, seeded, when that hand is free for 1.3 s: high, arc, twirl, sky, aim, point; both arms in a V with twirls when the kit rests for over 2 s (87.0, 162.3, 166.6 s). The list is in the bake's report (`rings`). No choke: no cymbal in the score is stopped. `p.mouth` and `p.act_face` carry the grin; lids and blinks are untouched.
- Quick runs on the floor tom go from hand to hand (126.1-127.5 s). In the shots of the drummer (`seen`, a copy of shots.json 14, 33, 44: renew it if shots move) he looks out over the kit in every bar, elsewhere in about every other.
- Snare and tom heads are part of the mesh `kit`: they can't quiver without cutting it up.

## Notes: motion/fretted.py (guitars, bass guitar)
- **Study used**: ny-l, ny-r, eb-live, eb-f, eb-p; tables `nylon`, `bassgtr`, `fret_hand` in `style.py`. The study leaves finger order, drum phase and wrist clearance open: finger order on the nylon (p i m a by string) and strict index-middle alternation on the bass are our choice, from the score's times only.
- **Fretting hand** (`Neck.solve`): the pose comes from `handshape.py` (next section), the same for all bodies.
- **Thick fingers** (`Neck.crowd`, `short`, `ban`): two tips need room, so one finger takes two neighbouring strings at a fret. A grip that misses by more than 2.2 mm is given up and the part is fingered again (8 rounds). A finger over several strings counts what its outer strings lie beyond the fingertip; before that a "barre" of strings 1 and 5 passed as reached while 7 mm off.
- **Shifts**: at most .62 of the gap between notes, the finger lets go as the hand leaves, `shift_lift` eases the hand off the neck.
- **Plucking** (`Plucking`): the finger is on the string before the note, pulls through, reopens. Bass: rest strokes, thumb planted on the neck pickup. Nylon: thumb free. Where a finger can't reach, the wrist gives.
- **Nylon**: neck at 26 degrees, not steeper: her big head hangs over it (`in head` in `tests.py`).
- `hands.Field`: inside is counted over shells (`inside`); the nearest face alone is wrong in necks built of several parts.

## Notes: motion/handshape.py (the shape of the guitarists' hands)
- What for: hands read as fists although the fingertips were right. A pose found by eye (tables `shape_fret`, `shape_pick`, `shape_pluck`, `shape_bass` in `style.py`: knuckle / middle / last joint per finger, palm direction, fan) is the start and the prior of `hands.fit`; the solver leaves it only as far as the note needs.
- Fretting (`fretting`): only the pressing finger is held to its string and fret, the other three hover in a fan; the fingers are too thick for one per fret. A second fit keeps the hand still within one position. `held`, `let_go`: a finger leaves its string before the hand takes a grip without it. `firm`: the string pulls a finger only over the last bit, else shifts throw the fingers about. `clear`: a hand that travels or shakes (vibrato) is pushed out of neck and body.
- Picking (`picking`): pick between thumb and the side of the index, tip beyond the thumb (`pick_size` 1.4), three fingers open. `plucking`: the hand lies flat over the top so that the fingers are seen side by side; ring and little finger fan out and come to their strings only for their notes (`hold`, `on`); the bass has its own table.
- 19:20, which finger (`fretted.choices`, `finger`, only with `crowd`, so not the violins): a lone little finger costs 4 (it is hidden behind the others), a single note longer than 1.4 s goes to the middle finger (nothing hides it: shot 38), and leaps of more than a fret cost more between notes under .3 s apart (the jump at 71.4 s: 110 -> 78 mm in a frame). `part`: the idle fingers lean away from the one that presses.
- `breathe`, `give`: idle fingers wander a few mm, the hand sinks a mm at chords and accents. `shape_pick` `by`: mrs_claus opens her free fingers more. Every pick is pearl now (red on her red guitar could not be seen).
- `check.py numbers`, `neck`: measured with the hand and the guitar as drawn, also while instruments change (it used to put the playing fingers on a wrist that had already left: 14-27 mm that nobody could see).
- 21:19, the same notes again (OWNER 20:10; class `Again`, table `again`, made from `vary.py`): in every bar each hand turns a few degrees about the pick or the fingertips and works a little elsewhere along the strings, every stroke goes more or less far and high, a shift lifts more or less, thumb and idle fingers settle elsewhere, and the pick hand lifts after the last stroke before a rest.
- Notes, strings, frets and contacts stay. `turn` rolls the hand out of the wood where the turn would press it in (`press`) and turns less where a fingertip would miss (`miss`); fast bars and single muted strokes get less. Nothing starts before the first note of a part: bramble's hidden change (129.67-132.44) stays as it was to 0.3 mm. The neck rises and sinks only with the chest (body.py).
- 22:31, `lead`: rudolph's pick hand has a range of only 15-18 mm in his riffs, so its repeats looked alike in shots 15 and 22; its turns are 1.9 times and its rise between strokes 1.7 times as large now (range 18-22 mm).

## For the final assembly (from the character builders, 14:35)
- Shadows are grainy with EEVEE's defaults: `eevee.shadow_ray_count = 3`, `shadow_step_count = 8` (7.0 s instead of 4.9 s in one close-up: weigh it against the time for 5192 frames, perhaps only for close shots).
- Santa's smile needs `mouth_line` near 2 in wide shots. vixen's far level of detail still has 293,000 vertices: the fur trim needs a light version.
- About 1.1 m between reindeer standing side by side.

## Seen in the first real film clip (previews/56.9-60.4.mp4), 15:00
- Shot 14 (drums and bass): Rudolph's head stands in the middle of the foreground and hides the timpani; Santa's red sleeve cuts into the left. Move the camera or choose another side.
- Shot 15 (Rudolph's left hand): the forearm sinks into the belly (it must lie outside the waistcoat), the waistcoat's edge at the arm is ragged, the fingers look like a fist: the played finger must be seen on the string.
- Tabs, set, snow and lights look right.
- 15:10: `director.py` counts strangers' heads near the lens much more (ears and antlers included): summed over 17 shots 75 % -> 37 % of a picture, `heads_check.py` measures it. Left for the final cut: shot 14 (drums and bass stand too far apart: make it two shots with shots_override.json) and shot 40 (a neighbour's head at the left edge).

## OWNER, 15:05: the choir stands closer together, with uneven gaps
- Places: `CHOIR_AT` in `cast.py` (side, distance, turn). `SEAT` no longer says where singers stand, it only shares out the parts: change `CHOIR_AT`, not `SEAT`. cast.json is new, and nothing in it changed except the singers' places. Neighbours are .7-1.1 m apart (they were 1.55 in a row).
- The back row's step is 1.45 m high now (was 1.20), so that its faces look over the front row: the stage has to be built again.
- Choir cameras: from the left or the middle, a little above, over the drummer; comet at the right end must stay under an eighth of the picture's width (`off_camera.py`).
- For whoever works on the singing: elbows, folders and hats now stand close to the neighbours. Check that nobody goes through anybody else.

## Notes: reindeer_head.py, the singing muzzle (2026-12-23)
- Dimensions in `MOUTH` (ours, by eye). `part` = shorter, calm lip line; `round` = oh/oo; `upper` = the upper lip arches with the opening; `press` = the opening reaches the corners (laugh). `_sing` moves skin, fur and lip line together over the muzzle, nose and eyes fixed. The jaw bone opens at most 10 degrees.
- `set_mouth(open, wide, round, smile)` takes this path when `meta['snout']` is set: smile -1 = corners at rest while singing, > 0 = grin or laugh. All nine assets have it; the older ones are in build/xmas-anim/before/singing-2/.
- `cover` (keys shutL, shutR) brings the skin round the eye level with the closed lid. A shallower push (-.33 and less) lets the skin cut into the lid's inner corner; a narrower slope gives a grey ridge there.
- At rest the head is unchanged. After any edit compare the closed face with the older asset.

## Notes: motion/clip.py
`clip.py NAME[,NAME..] T0 T1 OUT.mp4 --view VIEW[,VIEW2]`: a review clip at 30 fps with the mix, several views side by side, fixed camera. `--sheet` also writes the frames as one picture; OUT.png gives only that. The skins' subdivision is off (0.07 s instead of 3 s per frame; `--fine` keeps it). It bakes first and holds one_blender.py's lock only while rendering.

## Notes: motion/strings.py (second study)
- **Tremolo.** One stroke is one direction; a full sine is two strokes. The first version ran at 25.7-26.2 turns/s, almost one per film frame. `Tremolo` now gives violins 12.3-13.0, violas 11.9-12.8, cello 11.8-11.9, basses 10.3-10.5 (no reference: our choice). The phase runs through the whole piece; each player has an own phase and rate. Settings and origins: style.py, table 'tremolo'.
- The synthesizer plays 14.0 strokes/s in every part. We stay with the study's rate, about 10 % slower.
- Travel follows the swell; bow place, elbow (`steady`) and yielding wrist (`yield_`) belong to it.
- **Bow arm and face.** `Sleeve` measures arm and head on the character (normals of the head mesh give inside and outside); the elbow and `swing_bow` use it; where the instrument sits is rest.py's now (`settle` is not called any more).
- **Bow at rest.** `rest_bow` searches a waiting pose, `swing_bow` one place to pass by on the way to the strings.
- **Grip.** Fingers stand on the stick as far apart as the hand's own knuckles (`grip_span`).
- **Left hand.** `Board.clear` moves the hand out of the neck in shifts; the fit looks for another posture when the wrist bends past 58 degrees.
- `hands.tidy` repairs cells of the distance field whose inside and outside were swapped.
- The real reindeer have the head as its own mesh: `place.cloud` counts `<name>_head` as face.
- **Repeats differ** (OWNER 20:10; style.py, table 'vary_bowed'): `Free` (a `vary.Vary` for one player and stint) varies per bar the length of strokes, their part of the bow, contact point, tilt and skew of the bow and height of the right elbow, all from the channels 'more' and 'where'; per stroke a little more; per note the vibrato. The note times and the tremolo's rate are untouched, only its width and place drift.
- **Vibrato** (OWNER 22:12: "Do the string players do enough finger vibrato?"; style.py, table 'vib_bow'). `Board.sing` is one curve for the whole stint: a sine that never restarts, times its size (longer and louder notes more, starts a little after the note, at once on accents, grows, fades at the end, or goes on at a smaller size through a change of finger). Each seat has its own rate. `Board.rock` moves the wrist along the string and turns the hand about the stopped place by a part of it; the finger flattens and curls for the rest, its ball only rolls about 1 mm to either side. For every posture it tries how far the fingers on the string and the thumb can follow and takes the largest motion that keeps contact, so a stretched fourth finger vibrates less. The guitars keep their old branch in `fretted.py`.
- **Long notes are stopped, not open** (`refinger`): plain notes from .45 s that the given fingering leaves on an open string go to the next lower string; up to three notes on either side may take another finger or string. Violin and viola also avoid the little finger on notes from 1.05 s where that is near. Only `note['fing']` changes, in the player's own copy, when the motion reads the notes: bow, string and finger follow it; `fingering.json` and `cast.json` are untouched.
- The left hand turns about its own fingertips (`Board.settle`, called by `clear` before the fingers are solved), less where it already touches the neck; everything is 0 at both ends of a stint, where instruments change hands. Another player gets another seed, so desks don't vary alike.
- 'own' in that table holds factors for single players (`strings.own`): tinsel and bramble, small at the back of shot 13, vary bow length and place a third more; tinsel's and marzipan's elbow and cupid's left hand less, because face and neck are near; pip's, tinsel's, marzipan's and cupid's vibrato differs less from note to note (its mean size is untouched).

## Notes: review of study 2 (independent, 2026-12-23; code and assets as at 15:36)
- **Holds:** tremolo turns counted from posed 30 fps frames: violins 12.2-12.9 /s, violas 11.9-12.8, cello 11.5-11.8, basses 10.0-10.5 (one stroke is one direction). Shuffled, cached and rebuilt motion are identical for all 28 characters (difference 0).
- **Does not hold:** scroll and neck of cello and bass stand in the head (cupid 68 mm, prancer 84, dasher 109, marzipan stand-in 113; medians, every moment tested). `strings.py` tests only the bow arm against the face. `through.py` finds no violin, viola, guitar or bass within the owner's 4 mm.
- Lids are more than a quarter shut for 50-66 % of the film for the string players, fern and mrs_claus: `lid_low` in style.py 'face' turns every look down into heavy lids.
- With the final models the standing feet miss the floor point: dasher 10.7 mm (79.43 s), rudolph 8.3 (58.90, 65.03). donner's face goes down behind the chimes' top bar in the last chord (164.0-165.6 s).
- mrs_claus, marzipan and the elf singers were still stand-ins; the clips of 13:45-15:11 show older models.
- 17:12, after looking at all 48 shots with the real cast (previews/film-stills-*.png): the solver now knows where a face looks (`Film.points()['facing']`) and pays for the backs of heads; clutter near the lens costs more than twice as much; choir only from the left (comet farthest away). Shot 14 no longer needs to be split.

## Notes: motion/rest.py, motion/solid.py (where the instruments rest on the bodies)
- `solid.Solid` makes the drawn body (skin, clothes, hair, hat, ears; no fur, bells or nails) into distances with an inside: trunk, head, legs, each moved by its own bone. Trees of surface points cannot say "inside": tinsel's hand and bow used to wait in her dress.
- `rest.chin`, `rest.pin`, `rest.strap` search yaw, rise, roll, place, size and the head's posture for one body at once: nothing in trunk, head or legs, jaw on the chin rest, both hands within easy reach, wrists little bent, bow arm past the face, scroll beside the head and not before the eye. Wishes (38 degrees to the left, 4 degrees up, 11 percent larger violins, 17 percent violas) are in style.py, tables 'hold', 'hold_cello', 'hold_dbass', 'hang'. Results are kept in `build/xmas-anim/fields/rest-*.pkl`.
- `rest.Around` keeps an arm out of a field while its elbow is chosen; `rest.guard` holds back a turn of the head that would touch the instrument.
- Left arm under a violin: a straight wrist costs forearm turn and the other way round. As it is: wrist 55-64 degrees in the middle of the time, forearm turned 105-125.
- `through.py` counts the hand on the neck as body: 4-8 mm at a neck or a string is the grip. Real rests: clove's cardigan 7 mm, dancer's bell collar 14 mm.

## Notes: speed.py (2026-12-23, 18:55), the full render
- **`render.py --scale 1 --samples 24 --fine --workers 3`** (the same options go to `make_video.py`). About 2 s a frame all in on the crowded machine, 9.5 GB for each worker with everybody loaded: not more than three workers. `--slow` (or `XMAS_FAST=0`) is the old way, frame by frame; both kinds of frames lie in folders of their own.
- `director.Film` calls `speed.Fast` after loading and `.cut(q, c)` at every cut; `speed.roll()` renders a block of frames in one call to Blender, which keeps Eevee's data from frame to frame. Nothing changes within a shot.
- **Blended materials are dear**: Eevee renders shadow maps for the whole bounding box of a blended object, at every sample. The lanterns' glass inside the one big `XS_lamps` mesh cost half of the GPU's time. Never put a blended material on something large that also has other materials; keep blended objects small, or let them be few.
- Set things that no frame of the shot shows are hidden (`FIXED` lists the names: a new fixed thing of the set must match it to be left out). Bodies are subdivided only at detail 0; lenses of spectacles are drawn only there.
- `--fine`: 2 shadow rays, 8 steps. With 4 steps shadows end too early (light under feet, ears and chins), and more samples don't mend that; with 8 they are right and the grain is half, for 5 % more time.
- `Film.frame` poses twice at a cut: `visible()` used to show, for one frame after every cut, what the pose had put away (a second set of timpani, spare sticks). Stills made one by one before 18:30 have such ghosts.
- Pictures: `build/xmas-anim/film/speed/` (`before-after-1..4.png` all 48 shots, `worst-places.png`, `shadows-shot11/43.png`).

## Cameras, 18:50
Obstacles are now looked for at three moments along the camera's real path (they were judged once, in the middle), and in pictures of several players the worst-hidden one counts extra: Santa stood in front of Mrs. Claus in shot 46. Close-ups of fretting hands stay 0-48 degrees from the front (from 60-72 the guitar was seen edge-on). A player who must change instruments unseen (off_camera.HIDDEN) costs 12 if in the picture. off_camera.py measures the real frame, not the wide margin of `see`. `final.py prepare` does everything from freeze to checks and stills.

## No big titles (owner, 20:03)
`shots.py` TITLES = False: no tune names over the picture, and the cameras no longer keep room for them. The small line in the corner of the score panel stays.
- 2026-12-23 20:18, cameras: portraits of rudolph and mrs_claus at the guitar come from eye height (`director.LOW`, el -6..11): sky and trees behind them instead of floorboards. bramble (shot 40) keeps the higher camera, who sits behind others. The podium (`stage.podium`) was checked in shots 5, 8, 11, 13, 20, 21, 22, 24, 40, 46.

# Notes: beard.py (2026-12-24, OWNER: "santa's beard clips into his clothing")
- Beards (santa, birch, alder, sorrel) hang on the head; `beard.lay(ch)`, called by `Film.frame` for everybody in the picture, bends the part below the chin with a lattice (9 x 7 x 11, B-spline, modifier 'rest' behind the armature) until its front lies on vest and sleeves. Mouth, moustache and chin lie above the lattice's free part (`s.free`).
- Solved for each picture by itself from the pose (5 rounds of a soft least-squares fit, .05-.11 s for each bearded character); no state, so frames may be rendered in any order. The assets, the motion and its cache are untouched. `rest(out=True)` gives the numbers for checks.
- Clothes count by name (`_waistcoat _coat _rollneck _scarf`, sleeves `_shirt _coat _rollneck _rollL _rollR`); skin, hands, baton and fur are not looked at. The underside may still sink into a raised sleeve, unseen.

## Notes: motion/sleeves.py (arms beside the trunk, owner's note 1 of 2026-12-24)
- `clear(p, acting)`, called at the end of the arms in `plan.bake`: turns each elbow about the line from shoulder to wrist until upper arm and forearm lie beside chest and belly (`trunk`: the clothed trunk at rest as closed distances, bent with the spine). Hands and instruments don't move. It pays for bent wrists, for going into the held instrument, head or face, and for speed of the elbow (`go`); where nothing touches it changes nothing. Singers (kind 'voice') and the middle of a change of instrument are left alone.
- `sleeves.py [NAMES] [--who] [--every .25]` measures the drawn meshes at the times a player is on the picture. The ball round the shoulder joint (.42 of the upper arm) does not count: there sleeve and armhole belong together.
- Not covered: hands that lie idle in the lap or hang (fern at the piano, donner behind the timpani), because the wrist itself is inside; they are behind furniture or far back.

## Notes: vibrato and faces (owner's notes 3 and 7 of 2026-12-24)
- `style.py` 'vib_bow': the wrist travels a quarter of what it did (violin, viola), about .4 (cello, bass); a negative `turn` makes the hand rock in the wrist instead of the forearm. The roll of the fingertip on the string is unchanged.
- `style.py` 'ending': each of the 28 people has their own last smile (mouth opens / closes / never, how much, when it settles, a glance at whom). 'face' `brief`: a laugh on a ringing hit closes after .85 s.
- Merged state (07:45): the elbow step leaves the players at piano and organ alone as well (sleeves of the dress's colour, no fault to be seen; raised elbows looked worse), and Santa's baton arm may turn by .10 rad in each of its two looks (`sleeves.MOST`): higher, it was a white stump in shot 9 from behind.
- `beard.tuck(ch)` (called once by `Film`): Santa's shirt stays under the waistcoat when an arm goes up (it came through below the armhole at 160.6 s). `render.py` counts `beard.py` among the sources of every picture.
- 2026-12-24, second round: `armhole.py` replaces the modifiers of `tuck`. Santa's arms stay as they are; shirt and waistcoat are posed by hand and moved per picture by a small sparse system (shape key `armhole` on both and on the rolled edges), so the sleeve lies on the waistcoat and leaves it through the armhole. `beard.tuck` makes it, `beard.lay` solves it (about .2 s a picture). The hidden shirt stays 5 mm under the drawn waistcoat (`tuck`, shrinkwrap); both cloths are subdivided (`round`).
- Shot 10's camera moved by (-.085, -.181, 0) m with the timpani, so that its picture is the approved one.
