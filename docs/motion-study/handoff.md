# Christmas medley motion handoff

Please implement and visually verify the performer motion in my existing Christmas medley film. The real-player study is ready. Use it to give the characters convincing preparation, weight, contact and recovery. Continue the current work in place and preserve other sessions’ changes. I want working motion and short previews, not just a plan.

Project root is <project folder>
Study directory is <study folder>

## Start here

Read AGENTS.md, CLAUDE.md, the relevant HANDOFF.md entries and especially experiments/xmas-video/DESIGN.md including its later amendments. Inspect the current motion code and git status. Work within the film’s motion responsibilities. If another session is already implementing a planner, integrate the measured style data through its interface and avoid replacing its work. Keep source in experiments/xmas-video/ and outputs in build/xmas-anim/. Use build/xmas-anim/venv-3.13/bin/python. Leave the audio, score, cast, overlay, character assets and camera work intact. Keep everything local. No commit, push or publication.

Read the overview of players.md in the study directory, then use motion.json, an array of 23 observations. Copy that file into build/xmas-anim/motion-ref/motion.json as anticipated in DESIGN.md if needed. Keep my study directory read-only and avoid hard-coding its location in the film. Put reusable technique settings and provenance in motion/style.py. The film should build without access to my personal study folder.

## Which data wins

1. Live build/xmas-anim/perf.json supplies musical events and times. Live cast.json supplies roles, chairs, changes and availability. Resolve roles by part and time. Read build/xmas-overlay/fingering.json in the original part order. Validate lengths, event alignment and pitches before use. Use the instrument anchors and the current rig. Preserve the motion.show.Show interface, including points() for cameras.
2. The study’s cast-guide.json maps roles to reference IDs. It is a snapshot. The study used perf hash bda51a4ad98f and casting may have changed independently. cues.csv groups events and retains the original indices. score.csv is the straight grid. Use these for checks only. Derive every animation cue from the live performance. No hard-coded song timestamps, bar numbers, note lists or character assignments.
3. For motion.json select by player, technique, source and window. In particular c7 has multiple demonstrations. Prefer measured over estimated. A null means unknown. Retain a documented, tunable fallback where evidence is absent. The study has one bowed bassist and no calibrated tremolo, pedal or palm-pressure measurements.
4. F means projected forearm length in that shot. The elbow measurement is the included angle with 180 degrees straight. The upper-arm angle is relative to screen vertical. Compare projections from similar views. Do not plug those directly into bone rotations. Use the central ranges for scale. traces.csv is shoulder-relative 2D evidence. Never replay the traces or copy a musician’s particular mannerisms.
5. Reference video ran at 24–30 fps. Check what each offset is relative to. A wrist reversal, sound onset, stick peak and silent visual impact are different events. Never add measured response delays or random timing noise to score contacts. Variation includes phrasing. Use it to vary preparation, size and recovery within reach limits.

## Implement these performances

- Rhythm guitar, ay / ax / g17. Keep the picking heel near the bridge on muted chains. Return clear of the string between repeated downstrokes. Use a wider wrist and forearm sweep on chord accents. Group the strings in one strum, retaining their tiny timing offsets. Let ringing chords breathe while the fret hand stays down. Follow the switch to nylon and back.
- Lead guitar, g11 / g10 / g6. Shift by hand position before the target note. Keep common fingers planted where possible. Support bends with adjacent fingers and thumb. Apply the score's vibrato onset, rate and depth when present. The broad 6.25 Hz example is a reference for one sustained bend. Avoid re-picking vibrato or shifting the torso for every note.
- Conductor, c7 / c24. Use four for the opening and Joy, one broad beat per fast Carol bar including the returning tag, and two dotted-quarter beats for Greensleeves. Show subdivisions selectively. Prepare entrances with eyes, breath and lift. Distinguish beating time from shaping dynamics. On the held ending, sustain with one hand, gather and close for the release, then prepare the final attack with the other through the fill.
- Bowed strings, u011 / u241 / u242 / u243 / u444 / u012 / u244 / bx / u385. Plan bow direction and available hair across phrases. Allow multiple pitches on one stroke. Use short strokes for separate notes, continuous reversals and smoothly led changes of string plane. Follow the written tremolo swell through its dip and return. Preserve rigid bow length, hair contact and grip using bow_frame. Support the instruments at chin, shoulder or endpin. Distinguish the solo cello from the desks. Check final desk pitches against the actual remaining players and playable double stops.
- Drums, d1 / d3 / a25. Separate stick lift, snap, rebound and cymbal decay. Respect travel time between drums. Follow the actual kick pattern and double pedals. Joy only goes into uninterrupted sixteenths in its later bars. Use live sticking for the final fill. The silent demonstration clips only constrain visible motion.
- IMPORTANT drum correction. The current DESIGN.md and fingering.json override the study’s suggested_visible pairs and hypothetical fill sticking. Five non-kick notes currently have hand=null. For an unassigned crash use the separate cymbal player if free under the live cast and score. Otherwise leave the extra sound unacted. Never invent a third stick or change audio. Kick notes with null hand use the feet.
- Across the cast, add restrained breathing, planted weight shifts, anticipation and gaze. Let the larger body motions follow phrases. Match the character’s proportions, keep planted contacts stable and avoid mechanical unison across desks.

## Prove it works

Precompute smooth deterministic curves. apply(t) must give the same result when frames are requested out of order. Include style changes in cache invalidation. Prioritize physically reachable contacts over matching a sample. Check the full event list numerically for contact error, bow travel and direction flips, stick conflicts, reach, foot sliding, collisions and speed spikes. Check a randomized frame order against sequential evaluation.

Render short synchronized previews covering the exposed cello, tremolo into Carol, muted pickup into chords, a lead shift and sustain, Joy’s kick transition and the hold–fill–last hit. Include the conductor and close views of hand contacts. Use the project’s light test settings and one Blender process at a time. Inspect the renders at speed and frame by frame, fix the worst defects and rerun. Keep the full film render out of this test.

Return the preview paths, code changed, reference IDs and parameters actually adopted, any measurements rejected and why, test results and remaining visible issues with times. Distinguish measurements from artistic choices.
