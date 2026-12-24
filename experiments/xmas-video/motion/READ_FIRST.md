# For whoever builds or changes motion/ (2026-12-23 12:19)
The owner's study of real players has arrived. Read `build/xmas-anim/motion-ref/handoff.md` completely (the owner asked us to execute it), then the overview of `build/xmas-anim/motion-ref/players.md`; the data are in `build/xmas-anim/motion-ref/motion.json` (23 observations). `cast-guide.json` maps roles to observations and is only a snapshot.
- The score, cast, instrument anchors and rig always win over the study. Scale and character from the central ranges of `measured` values; never replay traces, never add response delays or timing noise to contacts.
- Settings, with the reference id and "measured / estimated / our choice", go in `motion/style.py`. Style values are part of the cache key.
- DESIGN.md's section CHANGES, items 6 to 8 (places, no names, fingerings, drum notes without a hand), still hold.
- Before you finish: contact, speed, jump and reach checks over every note; a shuffled-order test of apply(t); short previews you have looked at, at speed and frame by frame.
- **Written score** (12:25, approved by the owner): `build/xmas-overlay/edits.json`, 16 changes the overlay shows; sound and `perf.json` unchanged. `experiments/xmas-overlay/written.py` `apply(parts)` makes them on a copy of the parts: plan the hands from that copy, so picture and score agree. For us it means: three low tubular bells are struck an octave higher
  (A3 -> A4, B3 -> B4), and the five drum hits without a hand (ride twice, second crash three times) belong to the cymbal player, on a cymbal of their own, also when it falls at the end of a swell. `fingering.json` was rebuilt to match: reload it, don't keep an older copy.

# Second study (2026-12-23 13:00): the owner asked for all of it
`build/xmas-anim/motion-ref/handoff-2.md` is the owner's request, complete; `motion-2.md` and `motion-2.json` (23 records) are the data. The first study stays in use. The study folder itself is read-only, and nothing may depend on its path.
- **A stroke is ONE direction; a sine's full cycle is TWO strokes; its amplitude is HALF the travel.** `trem_hz=13` in `sin(2 pi 13 t)` was 26 strokes/s: wrong by two (`strings.py`, as of `build/xmas-anim/before/motion-study1/`, the state before this round).
- The film has two tremolo passages: 39.00-41.95 s (written dip .8 -> .2 -> 1) and 127.51-129.63 s (no dip).
- Several builders work here at once, one module each: `strings.py` + `Bowed` in acts.py (tremolo); `fretted.py` + `Guitar` (plucked); `voices.py` (choir, conductor, faces, gaze); `keys.py` (piano, organ); `perc.py` (drums, timpani, glock, chimes, sleigh, bass drum, cymbals); `changes.py` (instrument changes). In shared files (`acts.py PLAY`, `style.py`, `show.py`, `plan.py`, `body.py`, `hands.py`, `ik.py`, `tests.py`) make small edits, read the lines again right before, keep the others' work, and check afterwards that everything still imports. Everyone's style entries go in their own table.
- Render only through `one_blender.py` (`venv/bin/python experiments/xmas-video/one_blender.py venv/bin/python ...`), small and short; let numbers do most of the work.
- The previous motion builder's log, if you need to know why something is as it is: `(session log, not in this repository)` (search it, don't read it whole).
- **13:15, all hands: `Rig` now measures the fingertips on the drawn mesh** (`ik.Rig.feel`: `rig.tip`, `rig.rad`, plus `rig.flesh`, `rig.pad` = spheres of fingers and palm for `hands.points`). `meta['fingers']` was 34 mm too long on the cute people and 5-8 mm on the reindeer, so every fingertip ended that far in front of its string, key or stick while the numbers said 0.1 mm. Contacts planned with `rig.tip` / `rig.rad` are right now without changes; don't use `meta['fingers'][..][2]` for contacts, only for sizes. Palms are thicker than before too: look at your grips again.

# Changing instruments off camera

**OWNER, 13:10: bramble changes from violin to electric guitar OFF CAMERA** (129.67-132.53 s, one shot long: shot 35, the two front guitars). No strap or handover to be made convincing there: play the violin to the last note, have the guitar on, hands in place, before 132.53.
- Shots and cameras: bramble must not be in any picture between 129.67 and the cut at 132.53, not in the background either, and that cut must stay. After every new solve of the cameras run `off_camera.py` (it fails if bramble can be seen).
- The other nine changes stay visible where the shots show them and the time allows. If one can't be made convincing, move it into a time when that player is out of every shot, before the next note (dasher 46.1-53.2, comet 58.4-62.4, mrs_claus 87.98-91.1 and 122.2-128.5, donner 93.3-101.8, dancer 110.4-114.6), and say so.

# OWNER, 14:05: the singing reindeer
"The reindeer singing mouth movements are too extreme, they should be a bit smaller. Also they will probably always look a little uncanny so we should avoid prolonged closeups."
- comet's vowels are now `style.TABLE['voice']['snout']`: chosen, about half as open, narrower than the closed smile. The study's vowel ratios (ch-v) hold for human faces only; **don't open the jaw further, don't widen, don't fit a snout to them.** The same moderation for any open mouth of a reindeer (grins, laughs).
- Cameras: no close-up of a singing reindeer. comet sings only within the choir or in the background, the head at most an eighth of the picture's width, and no shot in which comet is the main thing. This holds for every new solve of shots and cameras.

# OWNER, 14:15: the singing isn't good enough, neither the reindeer nor the elf
Both look uncanny: a fixed open grin whatever the vowel, unchanged wide eyes, a still body, every syllable alike. A third study by Astra on singing is requested (`build/xmas-anim/astra-motion-prompt-3.txt`; the answer will come as `motion-ref/motion-3.*`). Until then: don't spend time on fitting mouths more exactly to the ch-v ratios. What helps without the study: corners down while singing (smile only at the line's end), a clearly round oh / oo, nearly closed between words, merged fast syllables, lids softer on quiet lines, brows and head with the phrase, a visible breath and sway.

# Third study: singing (14:25)
`motion-ref/handoff-3.md`, `motion-3.md`, `motion-3.json`. The owner rejected both singers. A team of its own now works on it: **the Voice act in voices.py, the sung mouths in cute.py and the mouth and jaw in reindeer_head.py belong to that team.** Everybody else, also the review and fix round of study 2, leaves singing alone (conductor, faces and gaze of the others stay with study 2). State before: `build/xmas-anim/before/singing-2/`.
Its shapes and curves are Astra's design estimates, not measurements: starting points to be judged by eye on renders at the film's size.

# hands.Field: inside and outside are now right (guitars' builder, 14:45)
My rule of 13:15 ("most rays leave through a back face") was wrong for instruments built of overlapping shells (neck + fingerboard + body, violins): checked against the winding number, it called about 80 % of the points inside a guitar neck and 64 % of those inside a violin "outside", so "neck 0 mm" could be false. `Field.of` now counts shells along three axes (`hands.inside`; wrong at 0-22 of 4000-5000 test points per instrument) and measures depth from the outer surface. `tidy()` is gone: it was a patch for my wrong signs, and on right ones it turned thin necks inside out. Grids rebuild by themselves (a new key); hands on necks are fitted anew, so **rerun your numbers**. The `unit-*.pkl` files that strings.Unit keeps still hold old grids: bump the `b'3'` in its key when it suits you. Measured with it: pip's violin neck 99 % 2.8 mm, worst 11.9 mm at 33.67 s, stops worst 1.7 mm.

# Found by the character builders on the finished models (14:35); for the review and fix round of study 2
- **Violin and viola**: pip's violin sits low on the chest with a gap under the chin; the hold comes from meta['chin'] and an old, smaller head. It must be under the jaw or on the collar bone, visibly held, and not hidden by the big head.
- juniper stands before a red stool (pouf) that belongs to a seated player: hide it or move it while a player stands. The strumming sleeve cuts the guitar's upper edge: elbow further out and forward (seen at 144.6 s).
- Eyes down at the guitar: rudolph (62, 72.5 s) looks sleepy and cross, juniper shows white above the iris. Turn the head down more and the eyes less, lids lower only a little, brows neutral or up.
- Standing knee drop is a share of the body's height: use the length of the legs, they are short now.
- All nine reindeer, juniper, pip and santa are final models in assets/; mrs_claus and 15 elves follow during the afternoon.

# OWNER, 14:45: "are the violins 1. undersized? 2. clipping into bodies or clothing?"  Yes, both. First thing to fix for everyone who plays violin or viola
Measured (pip, juniper, dancer): the violin suits the arms (its length is that of the arm, as with people), but next to these big heads it looks like a toy; its body lies 26-47 mm deep in waistcoat, jersey or bodice in every moment, and the left arm crosses in front of and through it. See people-test/cute_pip_pose.png.
- **Hold**: the end of the violin at the left side of the neck, on the collar bone, its chin rest touching the jaw or cheek from below; the head turned a little to it and tilted onto it; the violin free of the chest, pointing about 35-45 degrees to the player's left and level or slightly rising to the scroll; the **left arm goes UNDER it**, elbow below the body of the violin, hand coming up round the neck from below. Bow, bridge and strings in open view of the cameras.
- **Size**: 12 to 20 % larger if the left hand still reaches first position with a bent elbow and the bow arm its strokes; the bow grows with it. viola in proportion.
- **Test**: `motion/through.py NAME` (one name per process, a few side by side): nothing deeper than 4 mm in body or clothes. Run it also for cellos, basses and all guitars. Then look: front, 45 degrees left, from above.
- First numbers, 14:50: viola of dancer 54 mm, violins 33-37 mm deep in the clothes. marzipan's cello (still a mannequin) seems to pass through the head as well: check with the real model.
- Guitars, 14:55 (depth in body or clothes): rudolph's guitar 22 mm into the chin at 62.5 s and 37 mm into the body; juniper's 124 mm at 144.6 s (few points: the strumming arm goes through the upper edge); mrs_claus (mannequin) 30-35 mm. All to be under 4 mm: hold the guitar lower or further out under big chins, elbow of the strumming arm outside the body of the guitar.
- `through.py` takes 1-2 minutes per name when the curves have to be baked again; give it two or three moments (`through.py juniper 120,144.6`) while you work.

# Render queues (15:00)
`one_blender.py` has two queues now: characters and singing on one, motion on the other (see its first lines). Keep each job short (a minute or two): stills and contact sheets of a few frames first, a clip only when those are right.

# Seen by the coordinator in the 14:40-15:00 clips
- The instrument changes (juniper, dasher) are convincing: keep them. While the guitar goes up, its headstock passes right before the face: let it pass beside it.
- **Eyes**: whenever a player looks down or aside, lids at half height and drawn-in brows make them sly or cross (dasher through the whole change, blitzen at the fill, comet at the timpani, cupid in the tremolo). For everyone: lids follow the gaze by at most a quarter, brows neutral or a little raised, head turns more than eyes. Happy concentration, not a grudge.
- perc-kit-fill-crash: at the lift for the crash the stick goes through blitzen's mouth. Sticks and hands must keep clear of big heads and snouts.
- bowed-violin-tremolo: the violin still sits in the waistcoat (see OWNER, 14:45).

# 16:00: who does what, and the clock
- **Hands on the guitars** (review item 3: rudolph's fists; and the picking hands of mrs_claus, juniper, bramble, dasher) now belong to a team of their own, in `motion/handshape.py` with one small hook in `fretted.py`. "fix bows, guitars, changes" leaves the SHAPE of guitar hands alone and keeps the rest: where every instrument sits (nothing deeper than 4 mm, scrolls out of heads), violin hold, wrists, changes.
- Order of importance for the film: what the 48 shots show. Violins, cellos, basses and guitars resting right on the body come first; changes that no camera sees (`off_camera.py`) last.
- Merge by small patches into the current files, never by copying whole files back: several people work here.
- **19:00: motion code is frozen** for the full render. What isn't better than before by then stays out.
- 16:47: hands.Field saves its cache under a name of its own per process (two bakes at once used to break each other).

# OWNER, 16:50, on the new singing reindeer: "much much improved. the blinking is something i'm not sure if it's quite ready"
Blinks now belong to a team of their own: `motion/blinks.py` with a small hook in `voices.face()`. Everybody else leaves the blink loop in `face()` alone (lids outside blinks, brows and mouth stay with whoever has them).

# 17:12, how instruments rest on the bodies (bows, guitars, changes; merged)
- New: `solid.py` (a body as distances: trunk, head, legs) and `rest.py` (search for the place of violin, viola, cello, bass, guitars on *this* body; results are kept in `build/xmas-anim/fields/rest-*.pkl`, the first bake after a change of rest.py, solid.py or a hold table takes 30-60 s longer).
- `body.build(plan)`: standing hips come down as far as the farther foot asks, sitters stay on their seat. `body.head(..., guard)`: a turn of the head is held back where it would touch the instrument in hand (`rest.guard`), so gaze and nods need no care for that.
- `through.py` counts a point as inside only by six of seven rays; the old single-parity test called up to 138 mm where nothing was.
- 17:18: the new blinks are in (`motion/blinks.py`; `face()` ends with `blinks.add(p)`, `Show` calls `dress` once per character and `cheeks` for every picture). `facec` has a tenth column, the cheeks. All cached curves are baked anew once because of it.
- 17:25: `final.py prepare` = freeze, bake, cameras, checks, 48 stills in one command (coordinator, about 19:00).

# 17:35: don't delete temporary folders
The owner gets a permission question for `rm -rf` with variables or wildcards, and refused one. Disk space is plentiful (494 GB free): give each new working copy a new name and leave the old ones; the coordinator clears up after the film is done, with the owner's OK. A refused deletion is not to be tried another way.
- 18:24: second round of blinks.py is in (nothing else changed; `CUTS` there is a copy of the cut times in shots.json, renew it if shots move). Details in DESIGN.md, Notes: motion/blinks.py.

# 18:58: rehearsal of the whole film passed; the clock
- All 28 bake, 48 cameras OK, through.py: nothing deeper than 9 mm anywhere. Rendering now costs about 2 s a frame, so the final copy is taken when the last fixes are in, at the latest **20:15** (was 19:00).  (now 21:30, see the end) Small, safe patches only; bake and test before you merge.
- Worth fixing if it is yours: bramble's bow hand in the chin at 38.1-38.3 s (25 mm); rudolph's resting forearm in the guitar's edge, 0-54 s; mrs_claus' hand in the nylon neck at 91.6-92 s; dancer's knee fur through the skirt; rudolph a little cross between blinks in 70.6-74.7 and 152.5-155.4 (inner brows low, eyes aside).
- 19:20: `body.head`: the eyes roll at most 23 degrees (was 30), softly limited: the sly look of rudolph, dasher and blitzen. Eyes only, nothing else moves.

# 19:42: a complete film is being rendered from the copy of 19:17
It uses 2 workers until about 23:00, so test renders are slower: keep them few and small. Finishing teams: merge what is ready by **21:30**; a second render with your last fixes follows overnight. After that nothing goes in.
- 19:48, guitar hands: merged at 19:20, so **not** in the copy of 19:17 (fretted.py, handshape.py, style.py, acts.py; see DESIGN.md, Notes: motion/handshape.py). Fingerings changed: solve the cameras again with the second render (`final.py prepare` does).
- 20:03: the render of 19:40 was STOPPED (Santa's podium was missing). One final render instead: everything you have ready must be merged by **21:00** (not 21:30); then the final copy is taken. The machine is free again until then.
- 20:12: `keys.py` and the 'keys' table of `style.py` belong to a team of their own (OWNER, 20:06: the pianist's right arm is too repetitive: it hops before every note). Final copy now at about **21:20**.
- 20:14: a team for **variation in repeats** (OWNER, 20:10: exactly repeating patterns ought to have some variation in the motion, any instrument): body.py, fretted.py, strings.py, perc.py, conductor; new repeat.py, vary.py. Final copy when they and the piano are in, about **22:00**.
- 21:26: `changes.py` and the 'swap' table belong to a small team of their own (OWNER, 21:18: Mrs. Claus's arm must not clip into her neck when she puts the strap on). Final copy at about **22:15**. The machine is overloaded (load 50): fewer bakes at once, please, and only the players you need.
- 21:44: the pianist is finished (keys.py merged 21:35). Shot 23's camera is fine: `build/xmas-anim/cameras.json` is an old file from noon, the final copy solves its own cameras (az -67, both hands visible).
- 21:47: the **drum kit** (class Kit in `perc.py`, tables 'drums', 'kick', 'plates') belongs to a small team: OWNER, 21:45: "the drummer should be hitting the skins a lot harder". Whoever finishes the variation of percussion: leave the kit's stroke size alone, patch small. Final copy at about **22:45**.
- 21:51: OWNER, 21:49: "there should be flourishes on hits that ring out too": the drum kit team does the kit. Final copy at about **23:00**.
- 22:15: **vibrato and fingering of the bowed players** (strings.py, the vibrato in fretted.py's left hand, 'vib_bow') belong to a small team (OWNER, 22:12: do the string players do enough vibrato?). Whoever finishes the variation of the strings: leave these alone, patch small. Final copy at about **23:15**.
- 22:24, drum kit: hard strokes and flourishes are merged (`Rock` in `perc.py`, tables `drums`; DESIGN.md, Notes: motion/perc). The sticks now go higher and wider: solve the cameras of 14, 33, 44 again with the final copy (`final.py prepare` does).
- 22:21: the character assets of 22:07 and before are final EXCEPT santa, marzipan, birch, sorrel, alder: their moustaches are being moved onto the mouth (OWNER, 22:18). These five bake once more afterwards. Final copy at about **23:20**.

# 22:46: variation of repeats is finished. Found on the way, for the teams still at work (measured with the live code of about 22:35)
- **changes.py (strap)**: mrs_claus since the new strap code: hand in the nylon neck 35 mm at 92.25 s (was 17), hand in the electric neck 36 mm at 116.57 s (was 1), right arm bent to 171 and twisted to 243 degrees at 112.3-112.7 s, elbow 6.7 m/s at 91.6 s (limit 4).
- **drum kit**: blitzen's left elbow steps 64-75 mm within 1/60 s at 126.25, 126.68, 133.97, 139.67, 145.40 s and the left wrist 86 mm at 54.22 s; right wrist bend 95 degrees at 54.20 s; head turns past its limit at 136.07 s; sleeve in the cymbal at 157.0 s (shot 44).
- **vibrato**: cupid's hand over 5 mm in the neck in 71 values (15.3, 64.9, 71.17, 83.6, 146.5, 165.1 s), tinsel's bow arm 7 mm at the face at 113.5-114 and 122.1 s: since the merge of 22:34.
- 22:58: `shots.json` has 49 shots now: the drummer gets 162.33-164.47 (both arms up while the hit rings), the guitars follow at 164.47; from there on numbers are one higher (the last is 48). CUTS in blinks.py and `seen` in the drums table are already changed. The drummer's cameras (33, 44) no longer cut off antlers and raised sticks.

# 22:52, OWNER on the moustache sheet: "Moving the mouth up was good but there seem to be multiple mouth shapes in conflict on each of these faces" (seen on B and C)
- Apply version A only. On every moustached face (santa, marzipan, birch, sorrel, alder) exactly ONE mouth may be visible, at rest, smiling, blinking and at every singing shape: never the drawn line ('mouthline') and the skin's own lip edge, crease or pink lip as two separate shapes, and no loose ends of the line under the moustache.
- Check it on enlarged pictures of the mouth, front and three-quarter, closed and at the widest singing shapes of sorrel and alder. If the line and the lips part, make the line follow the lips, or hide one of them.
- 22:55: OWNER chose moustache version **B** (mouth nearly hidden), refined; this replaces "apply version A" above. The one-mouth rule stays.
- 23:03: vibrato is finished and passed its check: strings.py, fretted.py, acts.py are closed. Still open: changes.py (check running), the drum kit (finishing), the moustache assets. Everything must be merged by 23:50.

# 23:39 FROZEN. The final copy is being taken now. NO more changes to motion/, people*.py, cute.py, stage*.py, director.py, shots.json or assets until the film is rendered; write findings to the end of this file instead.

# 2026-12-24 06:30: the film of 02:37 was seen by the OWNER; a last round of corrections
The freeze of 23:39 is lifted for this list only. Everything else in the film is approved: keep cameras, cuts, performance and looks as they are wherever the list doesn't ask for a change. State before this round: `build/xmas-anim/before/round-1224/`.
1. "at around 0:06 or 0:07, the cellist's arm (in a white sweater) clips into the vest. there are other places where this happens, it's most obvious when the arm and chest are different colors."
2. "at 0:22, santa's beard clips into his clothing"
3. "at 0:26, the violinists' arms vibrate too much while doing vibrato. i think less distance travelled on each movement would fix it"
4. "at 0:54 and elsewhere, don't have the kick drum's snowflake logo pulsate"
5. "at 0:56, the timpanist walks through the timpani"
6. "at 1:57, choir shot from the back, reindeer heads and arms clipping into each other and the body"
7. "at 2:50, everyone holds their smiles too long. some people should close their mouths sooner"
8. "when the glockenspiel's score is shown, it doesn't actually play its note, it just shows it as coming up. if a score is shown, it must play at least one note and finish its phrase"
Each item is worked on in a copy of its own (`build/xmas-anim/round-1224/<name>`), and comes back as a small patch.

# 2026-12-24 07:45: the last round is MERGED
- In: sleeves (new motion/sleeves.py), beards (new beard.py), vibrato and last smiles (tables 'vib_bow', 'ending', 'face' brief), snowflake and timpanist (perc.py, changes.py, 'walk'), shot 30's new camera, cuts and score panels (shots.py `settle`, `phrase`). Notes in DESIGN.md.
- Changed in merging: piano and organ are left out of sleeves.py and Santa's baton arm may turn only a little (both looked worse than before); Santa's shirt is tucked under his waistcoat (`beard.tuck`); shot 10's camera moved with the timpani.
- cameras.json is put together by hand (entries 40 and 43 are those of the film of 02:37) and signed. Do NOT run director.py or `final.py prepare`: they solve every camera anew. After any change to motion/*.py, director.py, cast, shots or assets sign it again (round-1224/editor/pictures/sign_cameras.py).
- The score overlay of the tubular bells is changed only in the frozen copy: experiments/xmas-overlay is read only here, so apply round-1224/overlay.patch in every new copy before its film is made.

# 2026-12-24 08:30: last check
- `make_video.py` turns `--fine` on by itself for every full-size render with 24 samples or more (live tree and frozen/1224-073241). Test clips at half scale don't have it: their shadows are too dark (bramble's arms, 132.6-135.3 s). Nothing in motion, cameras, shots or assets changed since 07:45.
