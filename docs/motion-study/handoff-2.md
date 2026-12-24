# Christmas medley · integrate the second real-player motion study

Continue the existing film in <project folder>. Implement and visually verify the second round of performance measurements. Keep the first round in use. Start with the bow-rate check and choir, then work through the remaining parts. Please deliver working changes and short synchronized previews.

## Work in the live motion system

Read experiments/xmas-video/motion/READ_FIRST.md, the current DESIGN.md amendments, and build/xmas-anim/motion-ref/handoff.md. Check git status and re-read the relevant code before editing. Other sessions are building the film. Coordinate overlapping edits with the current motion owner and preserve their work. Keep changes in the motion system and its tests. Leave character assets, cameras, cast, overlay, score, frozen audio and first study intact. Keep everything local. No commit, push or publication.

Read these two files beside this prompt, in order.

- <study folder>/motion-2.md
- <study folder>/motion-2.json

Copy just those two new files to build/xmas-anim/motion-ref/ alongside motion.json. Treat the study folder as read-only. Keep the build independent of that absolute path. The new JSON is an array of 23 records. Put reusable parameters in motion/style.py with its existing provenance convention. Use m:ID for measured values, e:ID for estimates and us for artistic choices or inferred rig settings. Keep nulls unknown. Verify that each setting actually affects the pose and invalidates the right caches.

Keep the existing motion.score.written path, live perf.json timings, written edits, current fingering.json and cast.notes assignments. Respect dt, skip, hand, instrument availability and the separate cymbal player. Use the rig and instrument anchors, preserve Show.apply(t) and points(), and derive cues from the live score. Reference times locate the source demonstration. Never paste them into the film timeline. F is projected forearm length. Compare like camera views and normalize to the character. Check the new proportions, especially the large heads, snouts, antlers and short fingers.

## Fix these in priority order

1. **Tremolo — tr-c, tr-v, tr-u.** First inspect motion/strings.py and style.py. At handoff, trem_hz=13 feeds sin(2π × trem_hz × time). That requests about 26 one-way strokes/s before sampling. The study counts ONE direction as a stroke. Start near 6–6.5 full cycles/s for violin and roughly 5.5–6 for cello. Cello audio modulation supports the visual estimate. Viola is a tentative upper-string adaptation. Keep phase continuous through the swell, including its dip. Vary the travel much more than the rate. Avoid a phase reset on adjacent tremolo notes or identical phase across desks.

   Estimated travel is the distance from one extreme to the next. A sine amplitude is HALF that distance. Violin travels about 6–8% of the projected stick when louder and 3–4% when softer, toward the tip. Cello goes from roughly 1–2% in a quiet stretch to 11–14% at a later crest near mid-bow. Treat these as view-dependent ranges. Convert carefully between full stick, usable hair and F. Keep the grip rigid, hair in contact and the wrist responsive. Let the elbow carry slower plane changes. Check both score passages independently. Only use the deep dip where written. Measure actual reversals and travel at planner and film frame rates before and after the change.

2. **Choir — ch-v, ch-h, ch-a, ch-b.** Drive each singer from cons, vowel and then. Blend through sustained vowels, preparing consonants without moving the voiced attack. Use set_mouth to tune width, opening and rounding independently. Estimated width and inner gap, both divided by that singer’s ee width, are oo/u 0.65 and 0.09, oh/o 0.74 and 0.35, ah/a 0.98 and 0.51, ee/i 1.00 and 0.14. Compare the rendered shapes. These ratios are image targets, not API arguments or jaw angles. Use an artistic interpolation for e. Keep high ee open through a fade. Avoid a synchronized shrug or brow lift. The breath start is unknown. Check the smile line follows the opening on both human and muzzle rigs.

3. **Nylon and electric bass — ny-l, ny-r, eb-live, eb-f, eb-p.** Inspect fretted.Plucking and the guitar act. For nylon, keep the wrist quiet near the soundhole while the thumb and individual treble fingers work. One seated example has wrist spans of 0.044 F horizontally and 0.077 F vertically across the central 80% of samples. Apply the hand mechanics to the existing staging. Preserve the fretting shifts. For bass, alternate index and middle where playable, support the thumb near the pickup or low string, and let the free fingers relax. Keep body rhythm broader than individual plucks. Exact finger order and drum phase are unresolved.

4. **Piano — pn-q, pn-f, pn-b, pn-tail, pn-hold.** Compare projected torso lean around 2° and 7° in the quieter and fuller examples. Wrist spans barely change. Preserve key contacts and use forearm weight. A compact rebound peaks about 0.20 s after a single note. The much larger asymmetric release follows a held chord. Choose a reachable short-chord release for the ending and label it as an adaptation.

5. **Double kick — dk-r, dk-i.** Use the actual kick events. At 5.6 combined strikes/s, alternating feet each repeat at 2.8/s. Hold the forefoot near the moving board, trade heel height and keep the trunk comparatively steady. Solve the knees and thighs from pedal contacts, seat and reach. The studies give no calibrated knee lift.

6. **Timpani and glockenspiel — ti-r, gl-b.** For rolls try about 10 total strokes/s, five per hand. Scale projected tip travel from about one or two felt diameters to eight or ten with the swell. Preserve rebound and use fingertips near the rim for an appropriate cutoff while retaining the mallet. Derive turns from the drum layout. On glock, lift clear and prepare the next bar independently. The study only confirms separate notes. Avoid transferring timpani dynamics or damping timings to glock.

7. **Changes — sw-s, sw-m.** Use changes[], stations and next_note. Maintain visible support through every handoff. The bass strap takes about 3.1 s from chin height to hand back on instrument. Duck the head, raise the instrument, let the shoulder take weight, then return the hand. Check for intersections with antlers and hair. The mallet pair takes about 2.4 s from grasp to first visible low stroke, including a transfer between hands. Both are partial actions. Fit them to the actual available rests and flag any impossible change rather than teleporting an instrument or delaying a note.

## Verify and return clips for independent review

Use build/xmas-anim/venv-3.13/bin/python and the existing motion checks. Test all affected notes for reach, contact timing, sliding, grip, collisions, speed spikes and discontinuities. Compare shuffled and sequential frame evaluation. Check both cached and rebuilt motion. If an act is still a placeholder, coordinate with its owner and report precisely what remains unwired.

Use light preview settings and one Blender process at a time. Save short synchronized clips in a new build/xmas-anim/previews/motion-2/ directory. Prioritize a side view of the tremolo dip and return, front-facing vowel transitions and a high fade, then exposed hands, feet, releases and changes. Include the playing contact and enough of the body to judge weight. Keep the full film render out of this pass.

Watch the clips at speed and frame by frame. Fix the largest visible defects and rerun. Return the clip paths with film start time, frame rate, player/part and matching study IDs so I can send them for frame-by-frame comparison. Report measured before/after bow rates and travel, other settings adopted, deliberate departures, test results, and remaining issues with times, worst first.
