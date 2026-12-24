# Singing · third motion study

Both current singers are rejected. Seven of eight singers are elves, so fix the elf first, then adapt the performance to the reindeer's muzzle. The study uses the 30 fps preview images and the score's nominal times. Clip frame 0 is the first frame. Film time is clip start plus frame / 30. I inspected contact sheets containing every frame. I did not establish the sound-to-picture offset by listening to isolated voice tracks.

[Measurements and proposed curves](motion-3.json) · [Claude handoff](claude-handoff-3.md) · [Previous study](motion-2.md)

## Do this first

1. Make rounded and open vowels read at the actual group-shot size. The elf needs a small rounded oo and oh, a taller ah, and a narrower ee. Release the permanent upturned corners during singing. Vary expression separately from articulation.
2. For the reindeer, anchor a short mouth seam to the muzzle and let the lower jaw and chin move below the nose. Check both front and side. The smile should follow the moving lip and cheek. Reduce the dark opening and visible teeth at the group-shot size.
3. Give each singer a reason to look somewhere. Change gaze before a small head turn toward the conductor. Make brows and lids respond to the phrase. Blinks already exist in both clips, so preserve them and vary their timing across singers.
4. Shape the quiet phrase with a quiet face, slow vowel changes, a small breath and a restrained head drift. Use stronger phrase-level posture and accents for the loud passage. Keep the voice attack at its score time.
5. Render all eight together at the actual camera sizes before refining tiny mouth details. Their timing, faces and body poses should vary. Keep the group coherent through shared musical cues.

## Your clips, worst first

**Elf, soft passage.** Frames 0–89, 0.00–2.97 s, film 104.00–106.97, retain a large dark upturned smile as the score moves from oh toward ah and into the next ah. The mouth narrows around frames 90–127, 3.00–4.23 s, and reopens around 128–140, so it does change size. The corners still make the same grin. The strongest discrepancy is shape and expression, rather than complete absence of motion. Frame 0 is already inside the preceding note, whose score onset is 103.9481 s. Avoid treating it as a new attack.

Frames 50–53, 100–104 and 170–174 include real blinks. Between them the pupils and upper face remain very similar, while the hands stay clasped and the upper body hardly changes. The expression reads as cheerful on a tender phrase. The right-hand view is a useful check that the head and torso are not moving together as one stiff unit.

**Reindeer, fast passage.** Frames 0–60, 0.00–2.00 s, film 63.40–65.40, carry an almost full-width U-shaped seam across the bottom of the muzzle during several different score vowels. The opening narrows at frames 64–73, 2.13–2.43 s, near the oo note at 65.5227, but stays broad. On the side view the seam reads as a cut rather than a jaw moving under a muzzle. Frame 25–31 includes a blink. The gaze, brows, hands and torso otherwise remain similar.

**Reindeer, soft passage.** Frames 0–59, 0.00–1.97 s, film 104.00–105.97, keep a similar upturned smile through the oh-to-ah note. Frames 48–51, 125–127 and 189–191 include blinks. The smaller rendering makes detailed lip movement hard to judge. This version is smaller than the rejected first still, but a size reduction alone leaves the seam and expression problems.

These are aesthetic judgments grounded in particular frames. The clips do not show an independently verified closed mouth, so the requested width relative to closed mouth cannot be measured from them. The JSON values are proposed targets to test.

## What the references suggest

- In [Donkey Sings! around 0:44–0:46](https://www.youtube.com/watch?v=210gFi-K5-8&t=44), the lower jaw drops and returns beneath the muzzle while lids narrow, briefly close and reopen. The head angle changes. The view is oblique and expressive, so it does not support a numeric template for the reindeer.
- In [Frozen around 0:30–0:50](https://www.youtube.com/watch?v=a5xhiV6viKI&t=30), the animated child's attention and body face the door. The face is often small or turned away. This is a staging reference, with insufficient visibility for numerical vowel ratios.
- The previous [vowel exercise](https://www.youtube.com/watch?v=vlQebEJdRC4&t=147) shows oo, oh, ah and ee as distinct shapes. The [sustained high vowel](https://www.youtube.com/watch?v=72Q1-fAj1y4&t=39) remains open through the fade. Two [ensemble singers](https://zenodo.org/records/17058101) barely lifted their shoulders at the sampled entrance. Their eye coverings and view limit what can be inferred about expression and breath. See ch-v, ch-h, ch-a and ch-b in motion-2.json.

## Timing and group staging

Use the live score for each singer. The first fast phrase begins at **62.4545 s**, before the requested 62.5 s viewing point. The note events are 62.4545 oh, 63.1364 ee, 63.4773 ah, 64.5000 ah, 65.1818 eh, 65.5227 oo, 65.8636 ah-to-oh. The soft sequence starts at 101.8052 with oo-to-oh, 103.9481 oh-to-ah, 106.0909 ah-to-oo and 108.2338 eh-to-ee.

The JSON contains four worked curves, one for each character and passage. Every shape value is an **estimated artistic starting point**, with width relative to a future measured closed mouth and opening relative to projected head height. They are not measurements from another character. The reindeer's opening is deliberately smaller as a first test. Calibrate the rig by rendering shapes and adjusting until they match the intended proportions. The curve times are relative to the phrase's first score event as well as absolute film time.

For initial lip anticipation, try reaching a consonant or next shape about 0.10–0.04 s before the score event. This is a design proposal, not a measured onset. For m, a brief lip closure helps. For l, n, g, r and y, favor the neighboring vowel and a small jaw or lip transition. Tongue articulation is often hidden at this scale. Do not add a full closure between every syllable or animate a separate peak for every consonant. No reliable count of skipped syllables or breath lead was measured.

For held notes, animate small, slow changes in the eyes, breath and direction of attention across the phrase. Do not oscillate the jaw with vibrato. Give some singers occasional relaxed eyelids or a brief glance toward a neighbor, while most can watch the conductor. Folders can help a few singers look purposeful if they fit the staging and do not cover faces. Neither folder count nor synchronization spread has been measured.

At 1/14–1/9 of frame width per head, a 1920-wide picture gives roughly 137–213 pixels across a head. Teeth, tongue and fine consonant detail are low priority. Test the actual final framing and resolution. Strong silhouettes, readable rounded versus open shapes, and asynchronous blinks carry more weight.
