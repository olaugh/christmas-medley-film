# Working notes: the medley and the score overlay

Copied from the synthesizer project's `HANDOFF.md` on 2026-12-24. Paths under `build/` and pages named here are not in this repository.

## Medley drums (2026-12-22)
User: Climb's drums too hard too soon, step back there, the drums at the end should be the hardest. Climb is now half time with a soft closed hat (about 8 dB quieter), Runs builds from ghost notes, "Carol, all of it" has no double kick; sixteenths wait for Joy, and Bells again is the loudest. `build/xmas/medley.wav` still has the old drums: bounce the band again before the next mix. Open: Runs' lead (up 24) goes above fret 22, which the editor drops, so its second half is silent.
Same day: the tremolo before the Carol (Intro bar 14) is shaped, f away to pp and up to ff (`TREM` in medley.py, used by both the song and the mix render); measured dip 15-19 dB. The tremolo in Breath is still flat.

### 2026-12-22 late: every medley part in PFRock; full mix draft 2
- User on bells: "Glock and tubular bells are fine": no celeste, bell parts unchanged. Then: "I want all the parts displayed in pfrock please".
- PFRock parts added (src/rock both trees, deployed to release `docs/riffs`, nothing published): `cello` (solo), `nylon` (classical guitar, voted strings/pluck, body g05), `choir` (SATB, mark `o` = ooh), `organ`, `bells` (glock + tubular), `perc` (sleigh, bass drum, cymbal roll; a hit is note 60). `rock_orch.c` role 6 = anything from `pf_orch.c`, role 7 = nylon, role 4 line 5 = solo cello. `pf_orch.c` organ uses rotation instead of sin (difference 2e-9).
- Checks: demo songs perform as before, staff test well, whole medley live without a stall, all players together 74 % of one core, section levels within ~2.5 dB of the full mix (song level -5).
- `medley.py tracker` writes all parts. User's browser copy replaced after a check that it held no edits; backup in localStorage `pfrock-before-all-parts`.
- Full mix draft 2: `build/xmas/medley-draft2.{wav,m4a}` (draft 1 kept as `medley-draft1.wav`, its stems in `build/ux-before/draft1/`): voted violins, less drum hiss, calmer Climb, shaped tremolo, timpani only in quiet places, Runs lead down an octave. Unheard as of this note.

## Christmas medley, draft 3 (2026-12-23 midday)
Owner on draft 2: intro too loud, should start very quiet and build; choir more articulated, more vowel variety, less exactly on pitch; Greensleeves voicings wider in pitch and pan; two more guitars in Joy (high, middle, not busy); extra punch at the end; then: "ooh and ahh are probably the vowels we want but maybe the position should change and evolve within notes".
- `pf_orch_sing()` in `src/core/pf_orch.c` (main tree only so far): syllables (consonant, vowel moving to another), looser tuning, scoops, singers with fixed places. `medley.py`: `CHO`, `sing_bar`, `sing_joy`; `VOX=ooh` (moving ooh/ahh) or `VOX=words`. `guitars` writes `band2.rock` (Joy's middle and high guitar, in the audio only: PFRock has two guitars). `mix.py`: `ride()`, `boom()`; band stems now `band-*.f32`, bounced with `export3.js` + `recvf.py`, with the voted kick and crash.
- Outputs `build/xmas/medley-draft3{,-words}.{wav,m4a}`, page `build/xmas/draft3.html`; draft 2's code and stems in `build/ux-before/draft2/`. **Unheard.** Not done: `medley.py tracker` (medley.rock still draft 2), PFRock support for the new choir and extra guitars.
- **FINAL (owner, 2026-12-23): draft 3 with more vowels (`VOX=words`, now the default).** Frozen in `build/xmas/final/` (wav, m4a, `source/` with code, songs and stems): do not overwrite. Left: the video, and a shareable score that matches it.

## Christmas video: score overlay (2026-12-23)
`experiments/xmas-overlay/overlay.py` draws a PFRock-like scrolling score (tab, drum grid, staves, titles) over the medley film; output in `build/xmas-overlay/`. It only reads `build/xmas-anim/perf.json` and `shots.json`,
which belong to the session "Christmas medley animation characters" (film, `experiments/xmas-video/`, see its DESIGN.md; don't edit there). `overlay.py film PICTURE.mp4 OUT.mp4` lays it on last and adds the final audio; PICTURE `-` = plain preview with a stand-in shot list.
Checks: `build/xmas-overlay/check.sh` (pictures), `sync.py` (within 4 ms of the final mix), `col.sh` (colours unchanged; ffmpeg's `overlay=format=gbrp` darkens, use `rgb`).
Playability (2026-12-23, rule-based, no human player has checked it): `experiments/xmas-overlay/audit.py` (all parts) and `finger.py` (piano, organ and string fingerings, drum hands -> `build/xmas-overlay/fingering.json`, same note order as perf.json; run from its folder).
Not playable as written: 5 drum moments need a third hand (70.3, 87.0, 157.5, 162.3, 166.6 s); 4 inner notes in each of the two final piano chords (all doubled by the organ). Nylon guitar: attacks playable with the film's string choice, but 54 of 85 notes ring on after the hand must leave.
Approved 2026-12-23: the written score differs from the sound in 16 notes so that it can be played (`experiments/xmas-overlay/written.py`, list in `build/xmas-overlay/edits.json`): 8 piano notes left out, 3 tubular bells an octave up, 5 cymbal hits moved from the drummer to the cymbal player. The overlay applies it on reading perf.json.
The PFRock score JSON (still to be made from the final version) must use the same list. The audio is unchanged.
