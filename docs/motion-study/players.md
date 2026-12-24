# Christmas medley · playing motion

**Use the score for contact, the footage for what happens around it.** A chord can take one sweep. A bow can carry several pitches. A drumstick that has further to travel needs to leave the previous drum earlier. The examples below give ranges for those decisions. They are observations of individual performances.

[Player data](motion.json) · [Cast and references](cast-guide.json) · [Performance cues](cues.csv) · [Frame measurements](traces.csv) · [Straight band grid](score.csv)

## Put these moments on the timeline

The numbers in this section come from [perf.json](build/xmas-anim/perf.json), [cast.json](build/xmas-anim/cast.json) and [the final arrangement](build/xmas/final/source/medley.py). The animation mix matches the [173.039 s master](build/xmas/final/christmas-medley.wav) byte for byte. Motion choices here are recommendations. The video measurements follow.

| Time in seconds | What to animate |
|---|---|
| 0–42 | Santa conducts four at 750 ms per quarter. Fern’s first solo cello entry is **2.2469**, leaving time to set the bow and breathe. The section enters around **14.25**. Use a larger reach for the solo line and smaller, independent turns for the desks. |
| 39.00–41.95 | The tremolo starts emphatically. The score’s intensity goes **0.8 → 0.2 at 39.75 → 1 at 41.812**. Keep the bow moving through the dip. Let the conductor’s free hand shrink and reopen. Do not translate intensity directly into centimetres. |
| 42–91.091 | **Conduct Carol in one** as the default. The bar is 1,022.7 ms, roughly 58.7 broad gestures per minute. Use a small subdivision for a difficult entrance. The viola and cello enter around 46.09, the violins and bowed bass around 50.18. At 30 fps an eighth lasts 5.11 frames. Use continuous time so these do not drift. |
| 53.251–54.278 | Mrs. Claus plays four muted downstrokes at 53.2514, 53.4363, 53.6070 and 53.7791. Return over the string between them. Then open the arc for the two-string accent at 53.943 and the three-string chord at 54.2743. The latter spans only 3.6 ms across strings. Blitzen enters at 53.2632, Rudolph at 54.2816. |
| 91.091–129.662 | **Conduct Greensleeves in two** at 1,071.4 ms per dotted quarter. Give a small internal subdivision when needed. Suspend the electric-guitar motion while Mrs. Claus plays nylon. Fern resumes solo cello at 110.378. A second string tremolo bridges 127.51–129.63, with no explicit copy of the earlier dip. |
| 129.662–158.234 | Four at 714.3 ms. Marzipan takes middle guitar at 129.669 and Juniper takes high guitar at 132.531. Joy has a broken kick pattern for four bars, quarters for two, then continuous sixteenths starting at **146.8148**. If alternating pedals, consecutive kicks are nominally 178.6 ms apart and each foot repeats after 357.1 ms. Keep the chest quieter than the feet. |
| 158.234–162.325 | Four fast bars of Carol return. Go back to one and prepare a broader four-beat feel before the hold. |
| 162.325–165.975 | Let the conductor sustain with one hand. Rudolph holds fret 16 with score vibrato at 5.21 Hz, starting after 201 ms. Mrs. Claus sweeps five strings from 162.339 to 162.349 and leaves the fretting hand in place until 165.8812. Let the pick hand settle. The bowed release extends to about 165.97. |
| 165.900–166.622 | Blitzen plays **snare, snare, tom 1, floor** at 165.8996, 166.0794, 166.2677 and 166.4407. One workable sticking is right, left, right, left if the floor tom is reachable by the left. Otherwise free the right for the floor by starting left. During the fill, keep the conductor’s release hand closed and use the other hand to prepare the hit. |
| 166.59–end | The last bow attacks begin around 166.59. The band lands around 166.62, nearest frame **4999** counting from zero. Let the strings release around 167.03 and the guitars around 167.11–167.14. Let the cymbals and bodies settle through the tail. |

### Five places where two sticks cannot show every sound

The kit has three simultaneous hand targets at each of these score positions. The hits within a group are only a few milliseconds apart. Keep the audio. These are staging choices, assuming a conventional two-stick grip and separate cymbals.

| First kit event | Frame | Suggested visible contacts | Sound without separate stick contact |
|---|---:|---|---|
| 70.2839 | 2109 | snare + tom 1 | ride |
| 87.0007 | 2610 | both crashes | snare |
| 157.5374 | 4726 | snare + tom 1 | ride |
| 162.3212 | 4870 | both crashes | snare |
| 166.6196 | 4999 | both crashes | snare |

At both ending hits the kick remains a foot action. A cymbal choke is absent from the kit events. The first violin also has two desk pitches on the ending chords while only one first violinist remains. Treat B5 and E6 as a possible adjacent-string double stop and check the fingerboard and bow angle together before drawing it.

## How to read the measurements

- **Measured** means a frame position, a derived 2D quantity or an audio measurement. **Estimated** includes visual judgments and ambiguous contacts. **General knowledge** includes the animator mistakes and technique advice. Descriptions combine observations with suggested uses. Each block refers to its own source window. The source clock is separate from the medley clock.
- I reviewed selected passages and checked frame sequences, using MediaPipe pose landmarks, tracked image patches, audio levels, frequency peaks and spectral attacks. I used the [University of Rochester URMP](https://labsites.rochester.edu/air/projects/URMP.html) note annotations for the individual parts. Those players were recorded separately. Their relative timing is unsuitable for measuring ensemble reactions. The [ENST camera files](https://zenodo.org/records/7432188) used here are silent. The live backbeat example supplies a separate audio check.
- The usable footage is 24–30 fps. Allow at least **one frame, 33–42 ms**, for a visible event, often two for a blurred tip or a filtered wrist turn. Millisecond labels preserve anchors for calculation. They do not confer millisecond precision. Audio and video may have a fixed offset. A wrist turn is distinct from bow contact, a stick apex from impact and the start of a room decay from a release.
- **F** is the median projected elbow-to-wrist distance for the arm and window. X goes right and Y down. Spans are the 10th–90th percentile distance on each screen axis. The traces subtract the same-side shoulder first. A moving camera, foreshortening and landmark errors affect the measurements. The elbow angle is 180° at extension. Upper-arm angles use image vertical. Raw extrema can include mistracks, especially a raised drumstick or an obscured hand. Prefer the central range. Never set anatomical joint limits from these projections.
- Wrist turns use local extrema of a lightly smoothed track. The conductor’s onset reference is the rise of audible choir energy after the breath. The teacher’s gesture-to-sound offsets differ even within one video. Use the preparation shape independently of the ensemble response. The meter recommendations are interpretations of this score using [standard beat patterns](https://www.churchofjesuschrist.org/bc/content/shared/english/pdf/callings/music/conducting-course/ConductPatterns.pdf). The demonstrations were at different tempi.
- Variation gives population SD of successive turn intervals and coefficient of variation of stroke sizes. It includes musical differences, camera and tracking errors. It is **not** a random jitter control. No reliable same-note loud/soft calibration, finger versus wrist percentages, anatomical twist, exact eye tracking, finger clearance or foot contact pressure could be extracted. Blank or null fields mean unknown.
- Each priority role has at least two performers except bowed double bass, for which only one was usable. Repeated angles or pieces by the same person are identified. I did not verify loud tremolo speed, an isolated palm-muted 176 passage, clear pedal footage, a cymbal choke or an orchestral final hit. The electric bass, nylon, choir, keyboard and auxiliary percussion remain outside this pass.

### Data files

The cast guide maps current role intervals to reference IDs, including instrument changes. Several windows share the teacher ID c7. The cue CSV groups 2,565 performance events by part, section and score position into 2,079 rows. Pipe-separated values follow the zero-based indices into each part in perf.json. Use the actual times for contact. The file retains desk notes together. Read per-chair offsets and swell curves from the original performance. The separate band grid shows unshifted composition slots and a 30 ms peak check of the drum stem after the mix’s 12 ms trim. Its bar and beat counts start at one. Slots and frames start at zero.

The traces are evidence for checking the ranges. Use the ranges to shape original movement. The report does not prescribe copying a player’s gestures.

## Electric rhythm guitar · compact standing metal riff

The picking hand stays in a narrow band near the bridge. The elbow is comparatively still. The neck points steeply up, with the guitar supported against a wide, asymmetrical stance. The face turns while the hands keep playing. For Carol, keep the elbow quiet through a chain of muted attacks and reserve larger excursions for the chords. Use it for the scale of close picking. Palm contact is obscured.

[Malevolent Creation On The Stage -America -Europe -DeathMetal -ThrashMetal -Concert -HeavyMetal.webm](https://commons.wikimedia.org/wiki/File:Malevolent_Creation_On_The_Stage_-America_-Europe_-DeathMetal_-ThrashMetal_-Concert_-HeavyMetal.webm) · 0:00.500–0:05.000 · 30.0 fps · foreground, black angular guitar

Avoid lifting the heel of the hand for every mute, strumming all six strings for a one-string note, straightening both knees on each accent, moving the guitar independently of its strap.

```json
{
  "player": "electric rhythm guitar",
  "technique": "compact standing metal riff",
  "sources": [
    {
      "video": "Malevolent Creation On The Stage -America -Europe -DeathMetal -ThrashMetal -Concert -HeavyMetal.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Malevolent_Creation_On_The_Stage_-America_-Europe_-DeathMetal_-ThrashMetal_-Concert_-HeavyMetal.webm",
      "from": "0:00.500",
      "to": "0:05.000",
      "fps": 30.0,
      "view": "foreground, black angular guitar",
      "forearm_px": 116.6,
      "kept_frames": 135
    }
  ],
  "events": [],
  "amplitude": [
    {
      "what": "shoulder-relative wrist 10–90% horizontal and vertical span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.17,
        0.12
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.75,
        0.18
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.82,
        0.13
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 119,
      "min_deg": 110,
      "max_deg": 125,
      "p10_deg": 115,
      "p90_deg": 122,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 12,
      "min_deg": 8,
      "max_deg": 19,
      "p10_deg": 11,
      "p90_deg": 14,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "legs",
      "observation": "One knee higher, weight asymmetric.",
      "basis": "estimated"
    },
    {
      "part": "neck",
      "observation": "Roughly 40 degrees above horizontal at 3.0.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        1.16,
        0.25
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "face toward neck at 0.5, ahead around 1.4 and toward screen right around 4.1",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "medium",
  "gaps": "No isolated guitar audio, palm pressure, exact contact time, wrist rotation, dynamics or palm-mute identification. Camera movement affects screen spans. Legs partly hidden by monitor.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "lifting the heel of the hand for every mute",
      "strumming all six strings for a one-string note",
      "straightening both knees on each accent",
      "moving the guitar independently of its strap"
    ]
  },
  "id": "ay",
  "animator_note": "The picking hand stays in a narrow band near the bridge. The elbow is comparatively still. The neck points steeply up, with the guitar supported against a wide, asymmetrical stance. The face turns while the hands keep playing. For Carol, keep the elbow quiet through a chain of muted attacks and reserve larger excursions for the chords. Use it for the scale of close picking. Palm contact is obscured."
}
```

## Electric rhythm guitar · standing chord strokes

The guitar rides low with a shallower neck angle. At 3.7–4.1 the pick hand comes back up through the string plane and falls again. A change in stance takes much longer than that cycle. Let the guitar ride with the hips and let the arm complete its sweep. The wider motion includes repositioning, so it is an upper envelope for the phrase.

[Wikimedia Hackathon 2019 Punk band.ogv](https://commons.wikimedia.org/wiki/File:Wikimedia_Hackathon_2019_Punk_band.ogv) · 0:00.500–0:06.000 · 30.0 fps · black shirt, red strap, left of kit

Avoid lifting the heel of the hand for every mute, strumming all six strings for a one-string note, straightening both knees on each accent, moving the guitar independently of its strap.

```json
{
  "player": "electric rhythm guitar",
  "technique": "standing chord strokes",
  "sources": [
    {
      "video": "Wikimedia Hackathon 2019 Punk band.ogv",
      "url": "https://commons.wikimedia.org/wiki/File:Wikimedia_Hackathon_2019_Punk_band.ogv",
      "from": "0:00.500",
      "to": "0:06.000",
      "fps": 30.0,
      "view": "black shirt, red strap, left of kit",
      "forearm_px": 54.0,
      "kept_frames": 165
    }
  ],
  "events": [],
  "amplitude": [
    {
      "what": "shoulder-relative wrist 10–90% horizontal and vertical span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.85,
        0.33
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        2.16,
        0.6
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        2.25,
        0.65
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 130,
      "min_deg": 85,
      "max_deg": 176,
      "p10_deg": 117,
      "p90_deg": 146,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 21,
      "min_deg": 6,
      "max_deg": 44,
      "p10_deg": 11,
      "p90_deg": 36,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "legs",
      "observation": "Stance narrows near 2.7 and opens again by 3.8.",
      "basis": "estimated"
    },
    {
      "part": "neck",
      "observation": "Roughly 20 degrees up at 1.6.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        2.15,
        0.43
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "head angled down toward guitar through much of 0.5–3.8",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "low",
  "gaps": "No isolated guitar audio, palm pressure, exact contact time, wrist rotation, dynamics or palm-mute identification. Camera movement affects screen spans. Pole and cable cross the hand. Source has decode errors outside some frames.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "lifting the heel of the hand for every mute",
      "strumming all six strings for a one-string note",
      "straightening both knees on each accent",
      "moving the guitar independently of its strap"
    ]
  },
  "id": "ax",
  "animator_note": "The guitar rides low with a shallower neck angle. At 3.7–4.1 the pick hand comes back up through the string plane and falls again. A change in stance takes much longer than that cycle. Let the guitar ride with the hips and let the arm complete its sweep. The wider motion includes repositioning, so it is an upper envelope for the phrase."
}
```

## Electric rhythm guitar · gallop detail

In the longer stroke the wrist patch rises to its highest position before the attack, then travels down and back. The following smaller movement reverses without waiting for a neutral pose. Keep the short upstroke connected to the long downstroke. This is a strum example only.

[La galoppata strum chitarra - gallop guitar strum.webm](https://commons.wikimedia.org/wiki/File:La_galoppata_strum_chitarra_-_gallop_guitar_strum.webm) · 0:05.180–0:06.320 · 24.0833 fps · cropped hand, seated

Avoid lifting the heel of the hand for every mute, strumming all six strings for a one-string note, straightening both knees on each accent, moving the guitar independently of its strap.

```json
{
  "player": "electric rhythm guitar",
  "technique": "gallop detail",
  "sources": [
    {
      "video": "La galoppata strum chitarra - gallop guitar strum.webm",
      "url": "https://commons.wikimedia.org/wiki/File:La_galoppata_strum_chitarra_-_gallop_guitar_strum.webm",
      "from": "0:05.180",
      "to": "0:06.320",
      "fps": 24.0833,
      "view": "cropped hand, seated"
    }
  ],
  "events": [
    {
      "what": "upper turn",
      "at_s": 5.522,
      "anchor_s": 5.658,
      "anchor": "audio",
      "ms": -136,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "lower turn",
      "at_s": 5.689,
      "anchor_s": 5.658,
      "anchor": "audio",
      "ms": 31,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "next upper turn",
      "at_s": 5.813,
      "anchor_s": 5.778,
      "anchor": "audio",
      "ms": 35,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "tracked hand patch, 5.522–5.689",
      "forearms": null,
      "basis": "estimated",
      "px": 27
    },
    {
      "what": "following return, 5.689–5.813",
      "forearms": null,
      "basis": "estimated",
      "px": 25
    }
  ],
  "angles": [],
  "joint_share": null,
  "body": [],
  "gaze": [],
  "variation": null,
  "confidence": "low",
  "gaps": "No elbow scale or confirmed palm contact. Attack belongs to the strum, not an individual string.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "lifting the heel of the hand for every mute",
      "strumming all six strings for a one-string note",
      "straightening both knees on each accent",
      "moving the guitar independently of its strap"
    ]
  },
  "id": "g17",
  "animator_note": "In the longer stroke the wrist patch rises to its highest position before the attack, then travels down and back. The following smaller movement reverses without waiting for a neutral pose. Keep the short upstroke connected to the long downstroke. This is a strum example only."
}
```

## Electric lead guitar · position shift during run

The hand travels toward the body in stages. The first shift starts around 10.04 and reaches the next area around 10.24. Fingers spread and contract inside the new position. The head does not need to look down for each change. Use the shift as a separate motion under the individual fingertip targets.

[Ginda Bestari - overdrive on electric guitar (Lovepedal Kalamazoo, Providence Stampede OD).webm](https://commons.wikimedia.org/wiki/File:Ginda_Bestari_-_overdrive_on_electric_guitar_(Lovepedal_Kalamazoo,_Providence_Stampede_OD).webm) · 0:09.320–0:11.480 · 25.0 fps · standing, low camera

Avoid re-picking every change of pitch, moving just one fingertip for a large bend, rocking the entire guitar for vibrato, making the head chase every fret.

```json
{
  "player": "electric lead guitar",
  "technique": "position shift during run",
  "sources": [
    {
      "video": "Ginda Bestari - overdrive on electric guitar (Lovepedal Kalamazoo, Providence Stampede OD).webm",
      "url": "https://commons.wikimedia.org/wiki/File:Ginda_Bestari_-_overdrive_on_electric_guitar_(Lovepedal_Kalamazoo,_Providence_Stampede_OD).webm",
      "from": "0:09.320",
      "to": "0:11.480",
      "fps": 25.0,
      "view": "standing, low camera"
    }
  ],
  "events": [
    {
      "what": "starts moving toward body",
      "at_s": 10.04,
      "anchor_s": 10.192,
      "anchor": "audio",
      "ms": -152,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "reaches first new area",
      "at_s": 10.24,
      "anchor_s": 10.192,
      "anchor": "audio",
      "ms": 48,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "hand patch 10.00–10.24, flow estimate in frame",
      "forearms": null,
      "basis": "estimated",
      "px": 53
    }
  ],
  "angles": [],
  "joint_share": null,
  "body": [
    {
      "part": "neck",
      "observation": "Approximately 45° above horizontal. Strap holds body close.",
      "basis": "estimated"
    }
  ],
  "gaze": [
    {
      "at": "face mostly forward through shift",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "low",
  "gaps": "Audio contains several attacks. Reference is a nearby attack, not a verified destination fret. No distinguishable eye lead, thumb pressure or hover clearance.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "re-picking every change of pitch",
      "moving just one fingertip for a large bend",
      "rocking the entire guitar for vibrato",
      "making the head chase every fret"
    ]
  },
  "id": "g11",
  "animator_note": "The hand travels toward the body in stages. The first shift starts around 10.04 and reaches the next area around 10.24. Fingers spread and contract inside the new position. The head does not need to look down for each change. Use the shift as a separate motion under the individual fingertip targets."
}
```

## Electric lead guitar · bend into vibrato

The thumb comes over the edge of the neck. Several fingers gather behind the sounding string. The pitch falls, then climbs gradually into a sustained oscillation. Keep the picking hand out of that cycle. Animate the fretting hand as a connected group around a supporting thumb. Pitch width was measured from sound. Lateral displacement depends on string tension.

[Ginda Bestari - bending on electric guitar.ogv](https://commons.wikimedia.org/wiki/File:Ginda_Bestari_-_bending_on_electric_guitar.ogv) · 0:06.650–0:10.140 · 25.0 fps · same guitarist, neck close-up

Avoid re-picking every change of pitch, moving just one fingertip for a large bend, rocking the entire guitar for vibrato, making the head chase every fret.

```json
{
  "player": "electric lead guitar",
  "technique": "bend into vibrato",
  "sources": [
    {
      "video": "Ginda Bestari - bending on electric guitar.ogv",
      "url": "https://commons.wikimedia.org/wiki/File:Ginda_Bestari_-_bending_on_electric_guitar.ogv",
      "from": "0:06.650",
      "to": "0:10.140",
      "fps": 25.0,
      "view": "same guitarist, neck close-up"
    }
  ],
  "events": [
    {
      "what": "low part of bend around 234 Hz",
      "at_s": 7.15,
      "anchor_s": 6.668,
      "anchor": "audio",
      "ms": 482,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "pitch near 260 Hz",
      "at_s": 7.95,
      "anchor_s": 6.668,
      "anchor": "audio",
      "ms": 1282,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "regular oscillation window begins",
      "at_s": 8.12,
      "anchor_s": 6.668,
      "anchor": "audio",
      "ms": 1452,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "dominant tone 8.12–9.78",
      "forearms": null,
      "basis": "measured",
      "hz_p10": 252,
      "hz_p90": 272,
      "cents_p10_to_p90": 132,
      "rate_hz": 6.25
    }
  ],
  "angles": [],
  "joint_share": null,
  "body": [
    {
      "part": "left hand",
      "observation": "Thumb over edge by 7.0, fingers clustered, hand rocks as a unit.",
      "basis": "estimated"
    }
  ],
  "gaze": [],
  "variation": null,
  "confidence": "medium",
  "gaps": "No isolated finger force, 3D wrist rotation or exact contact onset. Vibrato example is unusually broad and is not a default for every note.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "re-picking every change of pitch",
      "moving just one fingertip for a large bend",
      "rocking the entire guitar for vibrato",
      "making the head chase every fret"
    ]
  },
  "id": "g10",
  "animator_note": "The thumb comes over the edge of the neck. Several fingers gather behind the sounding string. The pitch falls, then climbs gradually into a sustained oscillation. Keep the picking hand out of that cycle. Animate the fretting hand as a connected group around a supporting thumb. Pitch width was measured from sound. Lateral displacement depends on string tension.",
  "pitch_peaks_s": [
    8.29,
    8.44,
    8.615,
    8.765,
    8.93,
    9.095,
    9.25,
    9.41,
    9.57,
    9.73
  ]
}
```

## Electric lead guitar · standing melody

Here the neck is shallower. The player lifts his face and keeps the pick hand near the guitar while the left hand changes position. The right elbow stays bent near a right angle. A sustained phrase reads through the head and chest without broad strums. Much of the apparent rise in screen space also occurs at the shoulders.

[Baiju Dharmajan amazing Guitar Solo.webm](https://commons.wikimedia.org/wiki/File:Baiju_Dharmajan_amazing_Guitar_Solo.webm) · 1:34.000–1:37.500 · 24.0 fps · standing, red stage light

Avoid re-picking every change of pitch, moving just one fingertip for a large bend, rocking the entire guitar for vibrato, making the head chase every fret.

```json
{
  "player": "electric lead guitar",
  "technique": "standing melody",
  "sources": [
    {
      "video": "Baiju Dharmajan amazing Guitar Solo.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Baiju_Dharmajan_amazing_Guitar_Solo.webm",
      "from": "1:34.000",
      "to": "1:37.500",
      "fps": 24.0,
      "view": "standing, red stage light",
      "forearm_px": 70.6,
      "kept_frames": 83
    }
  ],
  "events": [],
  "amplitude": [
    {
      "what": "shoulder-relative pick wrist 10–90% span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.4,
        0.15
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.36,
        0.45
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.18,
        0.28
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 83,
      "min_deg": 77,
      "max_deg": 138,
      "p10_deg": 79,
      "p90_deg": 93,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 13,
      "min_deg": 5,
      "max_deg": 15,
      "p10_deg": 10,
      "p90_deg": 14,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "stance",
      "observation": "Wide legs, shoulders back, neck about 20° up in the frame near 95.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.13,
        0.41
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "face tipped up around 95.5–97.0",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "medium",
  "gaps": "Camera moves, rail masks lower body. Mixed band audio. No reliable bend width, slides or gaze lead.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "re-picking every change of pitch",
      "moving just one fingertip for a large bend",
      "rocking the entire guitar for vibrato",
      "making the head chase every fret"
    ]
  },
  "id": "g6",
  "animator_note": "Here the neck is shallower. The player lifts his face and keeps the pick hand near the guitar while the left hand changes position. The right elbow stays bent near a right angle. A sustained phrase reads through the head and chest without broad strums. Much of the apparent rise in screen space also occurs at the shoulders."
}
```

## Conductor · four pattern

The preparation starts from a low hand. The mouth opens on the rise. The first low turn comes before the audible choir entry. The following small rebounds make the next larger lift easy to read. At 80 or 84 use four clear destinations, with a more generous rise into the bar.

[Conducting choir- Allelulias - different patterns.webm](https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm) · 0:02.500–0:11.500 · 29.97 fps · same teacher in three demonstrations

Avoid mirroring both hands continuously, placing the preparation on the attack, bouncing every subdivision equally, dropping both hands during a held chord.

```json
{
  "player": "conductor",
  "technique": "four pattern",
  "sources": [
    {
      "video": "Conducting choir- Allelulias - different patterns.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm",
      "from": "0:02.500",
      "to": "0:11.500",
      "fps": 29.97,
      "view": "same teacher in three demonstrations",
      "forearm_px": 201.4,
      "kept_frames": 270
    }
  ],
  "events": [
    {
      "what": "low turn before preparation",
      "at_s": 2.669,
      "anchor_s": 3.56,
      "anchor": "audio",
      "ms": -891,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "preparation apex",
      "at_s": 2.97,
      "anchor_s": 3.56,
      "anchor": "audio",
      "ms": -590,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "first low turn",
      "at_s": 3.37,
      "anchor_s": 3.56,
      "anchor": "audio",
      "ms": -190,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "apex to low turn, vertical relative to shoulder",
      "forearms": 1.01,
      "basis": "measured"
    },
    {
      "what": "successive vertical drops, approximate",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        0.45,
        0.29,
        0.34,
        0.23,
        0.79,
        0.48,
        0.49,
        0.5
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.26,
        0.58
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.15,
        0.1
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 85,
      "min_deg": 57,
      "max_deg": 98,
      "p10_deg": 66,
      "p90_deg": 93,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 5,
      "min_deg": 0,
      "max_deg": 18,
      "p10_deg": 1,
      "p90_deg": 8,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "left hand",
      "observation": "Near abdomen through cue. Right hand traces the pulse.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.08,
        0.08
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "toward singers",
      "basis": "estimated"
    }
  ],
  "variation": {
    "timing_ms": 39,
    "size_percent": 36.0,
    "interval_count": 8,
    "stroke_count": 8,
    "basis": "measured"
  },
  "confidence": "medium",
  "gaps": "Demonstration tempo. No measured crescendo or final orchestral cutoff. Face angled to choir. Baton absent.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "mirroring both hands continuously",
      "placing the preparation on the attack",
      "bouncing every subdivision equally",
      "dropping both hands during a held chord"
    ]
  },
  "id": "c7",
  "animator_note": "The preparation starts from a low hand. The mouth opens on the rise. The first low turn comes before the audible choir entry. The following small rebounds make the next larger lift easy to read. At 80 or 84 use four clear destinations, with a more generous rise into the bar.",
  "low_turns_s": [
    3.37,
    3.937,
    4.505,
    5.038,
    5.572,
    6.139,
    6.773,
    7.307,
    7.941
  ]
}
```

## Conductor · two pattern

Watch the alternating small and large rebounds. Even with nearly equal time between beats the return toward the downbeat is larger. In Greensleeves put the two destinations on eighths one and four. Let the hand travel through the subdivisions without stabbing at all six.

[Conducting choir- Allelulias - different patterns.webm](https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm) · 0:50.500–0:59.800 · 29.97 fps · same teacher in three demonstrations

Avoid mirroring both hands continuously, placing the preparation on the attack, bouncing every subdivision equally, dropping both hands during a held chord.

```json
{
  "player": "conductor",
  "technique": "two pattern",
  "sources": [
    {
      "video": "Conducting choir- Allelulias - different patterns.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm",
      "from": "0:50.500",
      "to": "0:59.800",
      "fps": 29.97,
      "view": "same teacher in three demonstrations",
      "forearm_px": 190.9,
      "kept_frames": 279
    }
  ],
  "events": [
    {
      "what": "low turn before preparation",
      "at_s": 50.851,
      "anchor_s": 51.7,
      "anchor": "audio",
      "ms": -849,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "preparation apex",
      "at_s": 51.151,
      "anchor_s": 51.7,
      "anchor": "audio",
      "ms": -549,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "first low turn",
      "at_s": 51.585,
      "anchor_s": 51.7,
      "anchor": "audio",
      "ms": -115,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "apex to low turn, vertical relative to shoulder",
      "forearms": 1.14,
      "basis": "measured"
    },
    {
      "what": "successive vertical drops, approximate",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        0.52,
        1.34,
        0.88,
        1.12,
        0.46,
        0.93,
        0.46,
        0.81,
        0.46
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.39,
        0.92
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.36,
        0.25
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 79,
      "min_deg": 44,
      "max_deg": 109,
      "p10_deg": 60,
      "p90_deg": 97,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 7,
      "min_deg": 0,
      "max_deg": 30,
      "p10_deg": 2,
      "p90_deg": 12,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "left hand",
      "observation": "Near abdomen through cue. Right hand traces the pulse.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.1,
        0.06
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "toward singers",
      "basis": "estimated"
    }
  ],
  "variation": {
    "timing_ms": 34,
    "size_percent": 39.3,
    "interval_count": 9,
    "stroke_count": 9,
    "basis": "measured"
  },
  "confidence": "medium",
  "gaps": "Demonstration tempo. No measured crescendo or final orchestral cutoff. Face angled to choir. Baton absent.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "mirroring both hands continuously",
      "placing the preparation on the attack",
      "bouncing every subdivision equally",
      "dropping both hands during a held chord"
    ]
  },
  "id": "c7",
  "animator_note": "Watch the alternating small and large rebounds. Even with nearly equal time between beats the return toward the downbeat is larger. In Greensleeves put the two destinations on eighths one and four. Let the hand travel through the subdivisions without stabbing at all six.",
  "low_turns_s": [
    51.585,
    52.152,
    52.753,
    53.253,
    53.854,
    54.388,
    54.988,
    55.522,
    56.089,
    56.623
  ]
}
```

## Conductor · one pattern

The hand rises above the shoulder, then descends below the waist. The upper arm now moves appreciably. Low points are roughly 1.13 seconds apart, close to the Carol bar at 1.023 seconds. Use its single broad arc as a timing reference. Scale the height down for the quiet entry.

[Conducting choir- Allelulias - different patterns.webm](https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm) · 1:15.000–1:22.500 · 29.97 fps · same teacher in three demonstrations

Avoid mirroring both hands continuously, placing the preparation on the attack, bouncing every subdivision equally, dropping both hands during a held chord.

```json
{
  "player": "conductor",
  "technique": "one pattern",
  "sources": [
    {
      "video": "Conducting choir- Allelulias - different patterns.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm",
      "from": "1:15.000",
      "to": "1:22.500",
      "fps": 29.97,
      "view": "same teacher in three demonstrations",
      "forearm_px": 211.0,
      "kept_frames": 225
    }
  ],
  "events": [
    {
      "what": "low turn before preparation",
      "at_s": 75.142,
      "anchor_s": 76.01,
      "anchor": "audio",
      "ms": -868,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "preparation apex",
      "at_s": 75.542,
      "anchor_s": 76.01,
      "anchor": "audio",
      "ms": -468,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "first low turn",
      "at_s": 76.076,
      "anchor_s": 76.01,
      "anchor": "audio",
      "ms": 66,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "apex to low turn, vertical relative to shoulder",
      "forearms": 2,
      "basis": "measured"
    },
    {
      "what": "successive vertical drops, approximate",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        2.0,
        2.01,
        2.0,
        1.82,
        1.65,
        1.7
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.35,
        1.72
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.43,
        0.78
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 93,
      "min_deg": 56,
      "max_deg": 126,
      "p10_deg": 73,
      "p90_deg": 113,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 8,
      "min_deg": 0,
      "max_deg": 63,
      "p10_deg": 2,
      "p90_deg": 44,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "left hand",
      "observation": "Near abdomen through cue. Right hand traces the pulse.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.09,
        0.09
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "toward singers",
      "basis": "estimated"
    }
  ],
  "variation": {
    "timing_ms": 25,
    "size_percent": 8.0,
    "interval_count": 5,
    "stroke_count": 6,
    "basis": "measured"
  },
  "confidence": "medium",
  "gaps": "Demonstration tempo. No measured crescendo or final orchestral cutoff. Face angled to choir. Baton absent.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "mirroring both hands continuously",
      "placing the preparation on the attack",
      "bouncing every subdivision equally",
      "dropping both hands during a held chord"
    ]
  },
  "id": "c7",
  "animator_note": "The hand rises above the shoulder, then descends below the waist. The upper arm now moves appreciably. Low points are roughly 1.13 seconds apart, close to the Carol bar at 1.023 seconds. Use its single broad arc as a timing reference. Scale the height down for the quiet entry.",
  "low_turns_s": [
    76.076,
    77.177,
    78.312,
    79.479,
    80.614,
    81.715
  ]
}
```

## Conductor · front, baton and held gesture

The head and eyes come up with the lift. Both hands gather high. The baton descends while the other hand remains curved and open. There is a brief suspended interval before the next impulse. This is useful for the ending because it gives the free hand a separate job during a hold. The trailer edit does not establish an audio offset.

[Nelsons No. 5.webm](https://commons.wikimedia.org/wiki/File:Nelsons_No._5.webm) · 0:09.200–0:10.400 · 25.0 fps · Nelsons, rehearsal trailer

Avoid mirroring both hands continuously, placing the preparation on the attack, bouncing every subdivision equally, dropping both hands during a held chord.

```json
{
  "player": "conductor",
  "technique": "front, baton and held gesture",
  "sources": [
    {
      "video": "Nelsons No. 5.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Nelsons_No._5.webm",
      "from": "0:09.200",
      "to": "0:10.400",
      "fps": 25.0,
      "view": "Nelsons, rehearsal trailer"
    }
  ],
  "events": [],
  "amplitude": [
    {
      "what": "9.60–9.84 vertical travel of baton hand",
      "forearms": null,
      "basis": "estimated",
      "unit": "picture heights",
      "lower_bound": 0.4
    }
  ],
  "angles": [],
  "joint_share": null,
  "body": [
    {
      "part": "trunk",
      "observation": "Bent forward 9.20, rising 9.44–9.60. Hands nearly still about 9.84–10.16.",
      "basis": "estimated"
    }
  ],
  "gaze": [
    {
      "at": "head turns toward screen left around 9.52",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "low",
  "gaps": "No reliable sound synchronization. Extreme lift leaves frame. No claim of a fermata or cutoff.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "mirroring both hands continuously",
      "placing the preparation on the attack",
      "bouncing every subdivision equally",
      "dropping both hands during a held chord"
    ]
  },
  "id": "c24",
  "animator_note": "The head and eyes come up with the lift. Both hands gather high. The baton descends while the other hand remains curved and open. There is a brief suspended interval before the next impulse. This is useful for the ending because it gives the free hand a separate job during a hold. The trailer edit does not establish an audio offset.",
  "visual_only_s": {
    "basis": "estimated",
    "lift": 9.44,
    "high": 9.6,
    "settled": 9.84,
    "new_impulse": 10.24
  }
}
```

## Conductor · cutoff after the one pattern

The hand gathers while the sound is still present. The fingers close before the choir dies away. The fist then stays suspended well into the decay. For the medley let one hand close while the other prepares the last hit. The visible release is much smaller than the earlier beating pattern.

[Conducting choir- Allelulias - different patterns.webm](https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm) · 1:31.550–1:32.990 · 29.97 fps · same teacher, last chord

Avoid mirroring both hands continuously, placing the preparation on the attack, bouncing every subdivision equally, dropping both hands during a held chord.

```json
{
  "player": "conductor",
  "technique": "cutoff after the one pattern",
  "sources": [
    {
      "video": "Conducting choir- Allelulias - different patterns.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Conducting_choir-_Allelulias_-_different_patterns.webm",
      "from": "1:31.550",
      "to": "1:32.990",
      "fps": 29.97,
      "view": "same teacher, last chord",
      "forearm_px": 237.5,
      "kept_frames": 43
    }
  ],
  "events": [
    {
      "what": "open hand near top",
      "at_s": 91.83,
      "anchor_s": 92.5,
      "anchor": "level drop",
      "ms": -670,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "fingers appear closed",
      "at_s": 92.27,
      "anchor_s": 92.5,
      "anchor": "level drop",
      "ms": -230,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "still closed at least until",
      "at_s": 92.93,
      "anchor_s": 92.5,
      "anchor": "level drop",
      "ms": 430,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "wrist drop 91.83–92.29",
      "forearms": 0.13,
      "basis": "measured",
      "px": 32
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.1,
        0.12
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.09,
        0.13
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 65,
      "min_deg": 59,
      "max_deg": 79,
      "p10_deg": 59,
      "p90_deg": 70,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 13,
      "min_deg": 11,
      "max_deg": 22,
      "p10_deg": 12,
      "p90_deg": 19,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "free hand",
      "observation": "Stays against abdomen.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.04,
        0.01
      ],
      "basis": "measured"
    }
  ],
  "gaze": [],
  "variation": null,
  "confidence": "medium",
  "gaps": "The recording includes room decay. The acoustic reference is the start of a sustained level drop, not the exact instant the singers stop.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "mirroring both hands continuously",
      "placing the preparation on the attack",
      "bouncing every subdivision equally",
      "dropping both hands during a held chord"
    ]
  },
  "id": "c7",
  "animator_note": "The hand gathers while the sound is still present. The fingers close before the choir dies away. The fist then stays suspended well into the decay. For the medley let one hand close while the other prepares the last hit. The visible release is much smaller than the earlier beating pattern."
}
```

## Violin · long strokes and slurs

The hand is already at the string before the first note at 4.778. One outward stroke covers several pitches. Watch the reversal around 6.525. The wrist reaches its low outside corner around 6.51–6.54 and is coming back by 6.57. Across this passage the head travels a small fraction of the bow hand’s distance. Drive the bow from a phrase or slur group and change the left fingers independently.

[URMP · 01_Jupiter_vn_vc](https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Vid_01_Jupiter_vn_vc.mp4) · 0:04.000–0:11.000 · 29.97 fps · part 1 from left, burgundy shirt · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Notes_1_vn_01_Jupiter.txt)

Avoid restarting the bow on every pitch, lifting the shoulder on every reversal, locking wrist and elbow into one rigid line, sliding the chin with the bow.

```json
{
  "player": "violin",
  "technique": "long strokes and slurs",
  "sources": [
    {
      "video": "URMP · 01_Jupiter_vn_vc",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Vid_01_Jupiter_vn_vc.mp4",
      "from": "0:04.000",
      "to": "0:11.000",
      "fps": 29.97,
      "view": "part 1 from left, burgundy shirt",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Notes_1_vn_01_Jupiter.txt",
      "forearm_px": 117.4,
      "kept_frames": 210
    }
  ],
  "events": [
    {
      "what": "bow-hand reversal",
      "at_s": 5.606,
      "anchor_s": 5.66,
      "anchor": "URMP note 3",
      "ms": -54,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 6.506,
      "anchor_s": 6.525,
      "anchor": "URMP note 4",
      "ms": -19,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 7.307,
      "anchor_s": 7.332,
      "anchor": "URMP note 6",
      "ms": -25,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 8.242,
      "anchor_s": 8.243,
      "anchor": "URMP note 8",
      "ms": -1,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 9.009,
      "anchor_s": 9.009,
      "anchor": "URMP note 10",
      "ms": 0,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 9.776,
      "anchor_s": 9.723,
      "anchor": "URMP note 11",
      "ms": 53,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 10.544,
      "anchor_s": 10.582,
      "anchor": "URMP note 12",
      "ms": -38,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "six successive projected stroke lengths along principal wrist axis",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        1.52,
        1.6,
        1.59,
        1.47,
        1.42,
        1.57
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.58,
        1.17
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.38,
        0.33
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 64,
      "min_deg": 48,
      "max_deg": 143,
      "p10_deg": 50,
      "p90_deg": 114,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 19,
      "min_deg": 0,
      "max_deg": 34,
      "p10_deg": 5,
      "p90_deg": 33,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "bow arm",
      "observation": "Elbow opens on the outward stroke. The hand travels farther than the elbow.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.15,
        0.06
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "face oriented ahead and slightly down",
      "basis": "estimated"
    }
  ],
  "variation": {
    "timing_ms": 69,
    "size_percent": 4.3,
    "interval_count": 6,
    "stroke_count": 6,
    "basis": "measured"
  },
  "confidence": "medium",
  "gaps": "Finger pressure, exact gaze, wrist twist, contact force, calibrated dynamics, loud tremolo and string-by-string crossings unresolved.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "restarting the bow on every pitch",
      "lifting the shoulder on every reversal",
      "locking wrist and elbow into one rigid line",
      "sliding the chin with the bow"
    ]
  },
  "id": "u011",
  "animator_note": "The hand is already at the string before the first note at 4.778. One outward stroke covers several pitches. Watch the reversal around 6.525. The wrist reaches its low outside corner around 6.51–6.54 and is coming back by 6.57. Across this passage the head travels a small fraction of the bow hand’s distance. Drive the bow from a phrase or slur group and change the left fingers independently."
}
```

## Violin · short separated notes

The first notes last 145 and 140 ms. They need very little room. The bow hand is near the same patch of string at 0.93 and 1.23, then makes a more visible outward stroke. At 1.8 and 1.933 the pitch changes within a continuing movement. Preserve the little bends of the hand while the upper arm stays raised. The tempo is close enough to study a short stroke, without assigning this bowing to every Carol note.

[URMP · 24_Pirates_vn_vn_va_vc](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4) · 0:00.500–0:05.000 · 29.97 fps · part 1 from left, green shirt · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_1_vn_24_Pirates.txt)

Avoid restarting the bow on every pitch, lifting the shoulder on every reversal, locking wrist and elbow into one rigid line, sliding the chin with the bow.

```json
{
  "player": "violin",
  "technique": "short separated notes",
  "sources": [
    {
      "video": "URMP · 24_Pirates_vn_vn_va_vc",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4",
      "from": "0:00.500",
      "to": "0:05.000",
      "fps": 29.97,
      "view": "part 1 from left, green shirt",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_1_vn_24_Pirates.txt",
      "forearm_px": 118.4,
      "kept_frames": 135
    }
  ],
  "events": [
    {
      "what": "hand patch high near frog",
      "at_s": 1.23,
      "anchor_s": 1.225,
      "anchor": "URMP note 3",
      "ms": 5,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "outside turn",
      "at_s": 1.37,
      "anchor_s": 1.225,
      "anchor": "URMP note 3",
      "ms": 145,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "next outside turn",
      "at_s": 2.1,
      "anchor_s": 2.119,
      "anchor": "URMP note 7",
      "ms": -19,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "1.23–1.37 hand patch travel, optical flow",
      "forearms": 0.24,
      "basis": "estimated"
    },
    {
      "what": "1.63–2.10 longer travel",
      "forearms": 0.54,
      "basis": "estimated"
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.38,
        0.37
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.36,
        0.16
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 47,
      "min_deg": 38,
      "max_deg": 63,
      "p10_deg": 39,
      "p90_deg": 54,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 27,
      "min_deg": 13,
      "max_deg": 34,
      "p10_deg": 14,
      "p90_deg": 31,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "torso",
      "observation": "Seated upright. Right elbow stays away from ribs.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.23,
        0.1
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "forward past fingerboard",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "medium",
  "gaps": "Finger pressure, exact gaze, wrist twist, contact force, calibrated dynamics, loud tremolo and string-by-string crossings unresolved.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "restarting the bow on every pitch",
      "lifting the shoulder on every reversal",
      "locking wrist and elbow into one rigid line",
      "sliding the chin with the bow"
    ]
  },
  "id": "u241",
  "animator_note": "The first notes last 145 and 140 ms. They need very little room. The bow hand is near the same patch of string at 0.93 and 1.23, then makes a more visible outward stroke. At 1.8 and 1.933 the pitch changes within a continuing movement. Preserve the little bends of the hand while the upper arm stays raised. The tempo is close enough to study a short stroke, without assigning this bowing to every Carol note."
}
```

## Violin · long line over fast notes

In the same shot the second violin draws one large arc while the first violin plays several notes. Her bow hand falls and rises, with very little horizontal excursion of the head. The turns do not land at a fixed offset from the notes. Do not quantize the section to the leader’s elbow.

[URMP · 24_Pirates_vn_vn_va_vc](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4) · 0:01.000–0:07.000 · 29.97 fps · part 2 from left, white shirt · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_2_vn_24_Pirates.txt)

Avoid restarting the bow on every pitch, lifting the shoulder on every reversal, locking wrist and elbow into one rigid line, sliding the chin with the bow.

```json
{
  "player": "violin",
  "technique": "long line over fast notes",
  "sources": [
    {
      "video": "URMP · 24_Pirates_vn_vn_va_vc",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4",
      "from": "0:01.000",
      "to": "0:07.000",
      "fps": 29.97,
      "view": "part 2 from left, white shirt",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_2_vn_24_Pirates.txt",
      "forearm_px": 126.9,
      "kept_frames": 180
    }
  ],
  "events": [
    {
      "what": "bow-hand reversal",
      "at_s": 2.069,
      "anchor_s": 2.229,
      "anchor": "URMP note 2",
      "ms": -160,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 3.036,
      "anchor_s": 3.069,
      "anchor": "URMP note 3",
      "ms": -33,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 4.037,
      "anchor_s": 4.005,
      "anchor": "URMP note 4",
      "ms": 32,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 4.872,
      "anchor_s": 4.931,
      "anchor": "URMP note 5",
      "ms": -59,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 5.706,
      "anchor_s": 5.857,
      "anchor": "URMP note 6",
      "ms": -151,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 6.573,
      "anchor_s": 6.69,
      "anchor": "URMP note 7",
      "ms": -117,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "successive projected strokes",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        1.04,
        1.08,
        0.82,
        0.74,
        0.93
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.29,
        0.83
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.21,
        0.18
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 72,
      "min_deg": 59,
      "max_deg": 103,
      "p10_deg": 61,
      "p90_deg": 95,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 12,
      "min_deg": 0,
      "max_deg": 22,
      "p10_deg": 2,
      "p90_deg": 18,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "neck",
      "observation": "Chin remains on instrument while forearm opens.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.13,
        0.05
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "down the neck or just beyond it",
      "basis": "estimated"
    }
  ],
  "variation": {
    "timing_ms": 70,
    "size_percent": 13.9,
    "interval_count": 5,
    "stroke_count": 5,
    "basis": "measured"
  },
  "confidence": "medium",
  "gaps": "Finger pressure, exact gaze, wrist twist, contact force, calibrated dynamics, loud tremolo and string-by-string crossings unresolved.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "restarting the bow on every pitch",
      "lifting the shoulder on every reversal",
      "locking wrist and elbow into one rigid line",
      "sliding the chin with the bow"
    ]
  },
  "id": "u242",
  "animator_note": "In the same shot the second violin draws one large arc while the first violin plays several notes. Her bow hand falls and rises, with very little horizontal excursion of the head. The turns do not land at a fixed offset from the notes. Do not quantize the section to the leader’s elbow."
}
```

## Viola · alternating lengths

Watch the dark wristwatch. The hand moves obliquely with the elbow low. Between 3.303 and 5.672 the hand returns to almost the same two positions at different speeds. The shorter note does not need a proportionally shorter gesture. Let the elbow follow the wrist a little while the jaw and left shoulder support the instrument.

[URMP · 24_Pirates_vn_vn_va_vc](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4) · 0:01.000–0:06.000 · 29.97 fps · part 3 from left, white shirt and watch · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_3_va_24_Pirates.txt)

Avoid restarting the bow on every pitch, lifting the shoulder on every reversal, locking wrist and elbow into one rigid line, sliding the chin with the bow.

```json
{
  "player": "viola",
  "technique": "alternating lengths",
  "sources": [
    {
      "video": "URMP · 24_Pirates_vn_vn_va_vc",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4",
      "from": "0:01.000",
      "to": "0:06.000",
      "fps": 29.97,
      "view": "part 3 from left, white shirt and watch",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_3_va_24_Pirates.txt",
      "forearm_px": 146.2,
      "kept_frames": 150
    }
  ],
  "events": [
    {
      "what": "bow-hand reversal",
      "at_s": 3.303,
      "anchor_s": 3.349,
      "anchor": "URMP note 6",
      "ms": -46,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 3.971,
      "anchor_s": 3.982,
      "anchor": "URMP note 7",
      "ms": -11,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 4.304,
      "anchor_s": 4.336,
      "anchor": "URMP note 8",
      "ms": -32,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 4.805,
      "anchor_s": 4.911,
      "anchor": "URMP note 9",
      "ms": -106,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 5.172,
      "anchor_s": 5.195,
      "anchor": "URMP note 10",
      "ms": -23,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 5.672,
      "anchor_s": 5.805,
      "anchor": "URMP note 11",
      "ms": -133,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "stroke lengths along principal wrist axis",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        0.34,
        0.29,
        0.29,
        0.28,
        0.29
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.21,
        0.21
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.31,
        0.11
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 63,
      "min_deg": 58,
      "max_deg": 69,
      "p10_deg": 61,
      "p90_deg": 66,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 5,
      "min_deg": 0,
      "max_deg": 12,
      "p10_deg": 1,
      "p90_deg": 11,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "right arm",
      "observation": "Low elbow and diagonal wrist path. Alternating short and long time intervals.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.24,
        0.09
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "face down toward instrument",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "medium",
  "gaps": "Finger pressure, exact gaze, wrist twist, contact force, calibrated dynamics, loud tremolo and string-by-string crossings unresolved.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "restarting the bow on every pitch",
      "lifting the shoulder on every reversal",
      "locking wrist and elbow into one rigid line",
      "sliding the chin with the bow"
    ]
  },
  "id": "u243",
  "animator_note": "Watch the dark wristwatch. The hand moves obliquely with the elbow low. Between 3.303 and 5.672 the hand returns to almost the same two positions at different speeds. The shorter note does not need a proportionally shorter gesture. Let the elbow follow the wrist a little while the jaw and left shoulder support the instrument."
}
```

## Viola · paired short entries

The right hand is already up during the rest. At 7.46 the player uses a tiny piece of bow. The hand reverses around 7.77 and again near 8.04. The elbow stays near playing height into the silence. Leave a ready pose in the gaps. At this scale the landmark noise is a substantial fraction of the movement.

[URMP · 44_K515_vn_vn_va_va_vc](https://huggingface.co/datasets/Eredis02/URMP/blob/main/44_K515_vn_vn_va_va_vc/Vid_44_K515_vn_vn_va_va_vc.mp4) · 0:07.000–0:09.000 · 29.97 fps · part 4 from left, grey shirt, right of red shirt · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/44_K515_vn_vn_va_va_vc/Notes_4_va_44_K515.txt)

Avoid restarting the bow on every pitch, lifting the shoulder on every reversal, locking wrist and elbow into one rigid line, sliding the chin with the bow.

```json
{
  "player": "viola",
  "technique": "paired short entries",
  "sources": [
    {
      "video": "URMP · 44_K515_vn_vn_va_va_vc",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/44_K515_vn_vn_va_va_vc/Vid_44_K515_vn_vn_va_va_vc.mp4",
      "from": "0:07.000",
      "to": "0:09.000",
      "fps": 29.97,
      "view": "part 4 from left, grey shirt, right of red shirt",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/44_K515_vn_vn_va_va_vc/Notes_4_va_44_K515.txt",
      "forearm_px": 101.3,
      "kept_frames": 60
    }
  ],
  "events": [
    {
      "what": "wrist turns back",
      "at_s": 7.77,
      "anchor_s": 7.761,
      "anchor": "URMP note 2",
      "ms": 9,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "near next turn",
      "at_s": 8.04,
      "anchor_s": 8.069,
      "anchor": "URMP note 3",
      "ms": -29,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "wrist 7.77–8.04",
      "forearms": 0.16,
      "basis": "estimated"
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.23,
        0.2
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.09,
        0.26
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 60,
      "min_deg": 49,
      "max_deg": 68,
      "p10_deg": 52,
      "p90_deg": 65,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 4,
      "min_deg": 0,
      "max_deg": 9,
      "p10_deg": 1,
      "p90_deg": 7,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "upper body",
      "observation": "Right forearm nearly level. Instrument supported continuously.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.09,
        0.05
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "head lowered toward the strings",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "low",
  "gaps": "Finger pressure, exact gaze, wrist twist, contact force, calibrated dynamics, loud tremolo and string-by-string crossings unresolved.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "restarting the bow on every pitch",
      "lifting the shoulder on every reversal",
      "locking wrist and elbow into one rigid line",
      "sliding the chin with the bow"
    ]
  },
  "id": "u444",
  "animator_note": "The right hand is already up during the rest. At 7.46 the player uses a tiny piece of bow. The hand reverses around 7.77 and again near 8.04. The elbow stays near playing height into the silence. Leave a ready pose in the gaps. At this scale the landmark noise is a substantial fraction of the movement."
}
```

## Cello · exposed sustained line

At 5.886 the bow is already down. The hand travels mostly sideways while the elbow opens out from the body. It slows to a turn near 7.21 and returns in less time than the preceding outward stroke. Leave the cello braced and let the upper body lean slightly into the reach. A projected forearm looks short from this view, so use these spans as proportions within the shot.

[URMP · 01_Jupiter_vn_vc](https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Vid_01_Jupiter_vn_vc.mp4) · 0:05.000–0:13.000 · 29.97 fps · part 2 from left, striped shirt, duo · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Notes_2_vc_01_Jupiter.txt)

Avoid moving the instrument with the bow hand, making the left hand pump on every stroke, jumping between bow ends, turning every reversal into a lift.

```json
{
  "player": "cello",
  "technique": "exposed sustained line",
  "sources": [
    {
      "video": "URMP · 01_Jupiter_vn_vc",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Vid_01_Jupiter_vn_vc.mp4",
      "from": "0:05.000",
      "to": "0:13.000",
      "fps": 29.97,
      "view": "part 2 from left, striped shirt, duo",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/01_Jupiter_vn_vc/Notes_2_vc_01_Jupiter.txt",
      "forearm_px": 83.7,
      "kept_frames": 240
    }
  ],
  "events": [
    {
      "what": "bow-hand reversal",
      "at_s": 7.207,
      "anchor_s": 7.256,
      "anchor": "URMP note 2",
      "ms": -49,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 8.108,
      "anchor_s": 8.176,
      "anchor": "URMP note 3",
      "ms": -68,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 9.743,
      "anchor_s": 9.8,
      "anchor": "URMP note 4",
      "ms": -57,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 10.577,
      "anchor_s": 10.6,
      "anchor": "URMP note 5",
      "ms": -23,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 12.212,
      "anchor_s": 12.249,
      "anchor": "URMP note 6",
      "ms": -37,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "four successive projected strokes",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        1.43,
        1.31,
        1.46,
        1.91
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        1.49,
        0.22
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.73,
        0.4
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 111,
      "min_deg": 95,
      "max_deg": 137,
      "p10_deg": 103,
      "p90_deg": 121,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 33,
      "min_deg": 1,
      "max_deg": 54,
      "p10_deg": 12,
      "p90_deg": 50,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "neck",
      "observation": "Head tilts slightly toward the neck at the outward reach.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.26,
        0.17
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "forward, intermittently down",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "medium",
  "gaps": "Finger pressure, exact gaze, wrist twist, contact force, calibrated dynamics, loud tremolo and string-by-string crossings unresolved. Recorded in a duo.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "moving the instrument with the bow hand",
      "making the left hand pump on every stroke",
      "jumping between bow ends",
      "turning every reversal into a lift"
    ]
  },
  "id": "u012",
  "animator_note": "At 5.886 the bow is already down. The hand travels mostly sideways while the elbow opens out from the body. It slows to a turn near 7.21 and returns in less time than the preceding outward stroke. Leave the cello braced and let the upper body lean slightly into the reach. A projected forearm looks short from this view, so use these spans as proportions within the shot."
}
```

## Cello · short section strokes

The hand works closer to the middle of its range than in the duo. From 2.97 to 5.64 it reverses five times, while the torso remains quiet. The return is part of the next note. Avoid a reset to the neutral pose between attacks.

[URMP · 24_Pirates_vn_vn_va_vc](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4) · 0:01.000–0:06.000 · 29.97 fps · part 4 from left, same cellist, quartet · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_4_vc_24_Pirates.txt)

Avoid moving the instrument with the bow hand, making the left hand pump on every stroke, jumping between bow ends, turning every reversal into a lift.

```json
{
  "player": "cello",
  "technique": "short section strokes",
  "sources": [
    {
      "video": "URMP · 24_Pirates_vn_vn_va_vc",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Vid_24_Pirates_vn_vn_va_vc.mp4",
      "from": "0:01.000",
      "to": "0:06.000",
      "fps": 29.97,
      "view": "part 4 from left, same cellist, quartet",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/24_Pirates_vn_vn_va_vc/Notes_4_vc_24_Pirates.txt",
      "forearm_px": 92.8,
      "kept_frames": 150
    }
  ],
  "events": [
    {
      "what": "bow-hand reversal",
      "at_s": 2.97,
      "anchor_s": 3.012,
      "anchor": "URMP note 5",
      "ms": -42,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 3.27,
      "anchor_s": 3.318,
      "anchor": "URMP note 6",
      "ms": -48,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 3.904,
      "anchor_s": 3.994,
      "anchor": "URMP note 7",
      "ms": -90,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 4.238,
      "anchor_s": 4.307,
      "anchor": "URMP note 8",
      "ms": -69,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 4.805,
      "anchor_s": 4.894,
      "anchor": "URMP note 9",
      "ms": -89,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 5.138,
      "anchor_s": 5.219,
      "anchor": "URMP note 10",
      "ms": -81,
      "spread_ms": null,
      "basis": "measured"
    },
    {
      "what": "bow-hand reversal",
      "at_s": 5.639,
      "anchor_s": 5.793,
      "anchor": "URMP note 11",
      "ms": -154,
      "spread_ms": null,
      "basis": "measured"
    }
  ],
  "amplitude": [
    {
      "what": "six successive strokes",
      "forearms": null,
      "basis": "measured",
      "values_F": [
        0.47,
        0.95,
        0.73,
        0.61,
        0.8,
        0.54
      ]
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        1.0,
        0.22
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.5,
        0.27
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 97,
      "min_deg": 85,
      "max_deg": 117,
      "p10_deg": 88,
      "p90_deg": 106,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 24,
      "min_deg": 4,
      "max_deg": 43,
      "p10_deg": 9,
      "p90_deg": 38,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "instrument",
      "observation": "Body of cello stays supported between knees.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.16,
        0.13
      ],
      "basis": "measured"
    }
  ],
  "gaze": [],
  "variation": null,
  "confidence": "medium",
  "gaps": "Finger pressure, exact gaze, wrist twist, contact force, calibrated dynamics, loud tremolo and string-by-string crossings unresolved. Same performer as u012. Independent recordings composited.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "moving the instrument with the bow hand",
      "making the left hand pump on every stroke",
      "jumping between bow ends",
      "turning every reversal into a lift"
    ]
  },
  "id": "u244",
  "animator_note": "The hand works closer to the middle of its range than in the duo. From 2.97 to 5.64 it reverses five times, while the torso remains quiet. The return is part of the next note. Avoid a reset to the neutral pose between attacks."
}
```

## Bowed double bass · entry and long stroke

The bow rests against the string before the entry. The first stroke is short. The hand stays near its endpoint before returning down and left over the longer note. The elbow opens as the wrist travels away. Keep the bass planted. Only the visible arm can be evaluated.

[URMP · 38_Jerusalem_vn_vn_va_vc_db](https://huggingface.co/datasets/Eredis02/URMP/blob/main/38_Jerusalem_vn_vn_va_vc_db/Vid_38_Jerusalem_vn_vn_va_vc_db.mp4) · 0:05.200–0:08.900 · 29.97 fps · part 5 from left, brown shirt, head cropped · [part onsets](https://huggingface.co/datasets/Eredis02/URMP/blob/main/38_Jerusalem_vn_vn_va_vc_db/Notes_5_db_38_Jerusalem.txt)

Avoid moving the instrument with the bow hand, making the left hand pump on every stroke, jumping between bow ends, turning every reversal into a lift.

```json
{
  "player": "bowed double bass",
  "technique": "entry and long stroke",
  "sources": [
    {
      "video": "URMP · 38_Jerusalem_vn_vn_va_vc_db",
      "url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/38_Jerusalem_vn_vn_va_vc_db/Vid_38_Jerusalem_vn_vn_va_vc_db.mp4",
      "from": "0:05.200",
      "to": "0:08.900",
      "fps": 29.97,
      "view": "part 5 from left, brown shirt, head cropped",
      "onsets_url": "https://huggingface.co/datasets/Eredis02/URMP/blob/main/38_Jerusalem_vn_vn_va_vc_db/Notes_5_db_38_Jerusalem.txt"
    }
  ],
  "events": [
    {
      "what": "first visible travel",
      "at_s": 5.44,
      "anchor_s": 5.428,
      "anchor": "URMP note 1",
      "ms": 12,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "leaves plateau",
      "at_s": 6.01,
      "anchor_s": 5.985,
      "anchor": "URMP note 2",
      "ms": 25,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "turn",
      "at_s": 7.37,
      "anchor_s": 7.448,
      "anchor": "URMP note 3",
      "ms": -78,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "5.41–5.81 hand patch",
      "forearms": 0.19,
      "basis": "estimated",
      "px": 29
    },
    {
      "what": "5.94–7.34 return",
      "forearms": 0.46,
      "basis": "estimated",
      "px": 69
    }
  ],
  "angles": [],
  "joint_share": null,
  "body": [
    {
      "part": "instrument",
      "observation": "Neck leans across torso. Forearm approximately 150 px in this view.",
      "basis": "estimated"
    }
  ],
  "gaze": [],
  "variation": null,
  "confidence": "low",
  "gaps": "One player. Head cropped, hand nears lower mask, no reliable full pose or left-hand detail.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "moving the instrument with the bow hand",
      "making the left hand pump on every stroke",
      "jumping between bow ends",
      "turning every reversal into a lift"
    ]
  },
  "id": "u385",
  "animator_note": "The bow rests against the string before the entry. The first stroke is short. The hand stays near its endpoint before returning down and left over the longer note. The elbow opens as the wrist travels away. Keep the bass planted. Only the visible arm can be evaluated."
}
```

## Cello · duet, expressive bowing

Notice how much movement can happen above a stable endpin. The head turns away and back while the bow continues. From about 58.4 to 59.5 the hand draws inward across the picture, opens back out and settles into a broader stroke. The left fingers visibly spread and return to the neck. This second player uses a much freer torso than the URMP cellist.

[20091104 Alisa Weilerstein and Sujari Britt - Boccherini's Sonata for Two Cellos in C Major, 1st movement Allegro moderato.theora.ogv](https://commons.wikimedia.org/wiki/File:20091104_Alisa_Weilerstein_and_Sujari_Britt_-_Boccherini%27s_Sonata_for_Two_Cellos_in_C_Major,_1st_movement_Allegro_moderato.theora.ogv) · 0:54.000–1:03.000 · 30.0 fps · cellist at screen right in purple

Avoid moving the instrument with the bow hand, making the left hand pump on every stroke, jumping between bow ends, turning every reversal into a lift.

```json
{
  "player": "cello",
  "technique": "duet, expressive bowing",
  "sources": [
    {
      "video": "20091104 Alisa Weilerstein and Sujari Britt - Boccherini's Sonata for Two Cellos in C Major, 1st movement Allegro moderato.theora.ogv",
      "url": "https://commons.wikimedia.org/wiki/File:20091104_Alisa_Weilerstein_and_Sujari_Britt_-_Boccherini%27s_Sonata_for_Two_Cellos_in_C_Major,_1st_movement_Allegro_moderato.theora.ogv",
      "from": "0:54.000",
      "to": "1:03.000",
      "fps": 30.0,
      "view": "cellist at screen right in purple",
      "forearm_px": 164.2,
      "kept_frames": 261
    }
  ],
  "events": [],
  "amplitude": [
    {
      "what": "projected horizontal wrist travel 58.43–59.50",
      "forearms": 0.84,
      "basis": "measured",
      "px": 137
    },
    {
      "what": "R wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.68,
        0.52
      ]
    },
    {
      "what": "R elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.65,
        0.43
      ]
    }
  ],
  "angles": [
    {
      "joint": "R elbow included",
      "typical_deg": 138,
      "min_deg": 111,
      "max_deg": 171,
      "p10_deg": 126,
      "p90_deg": 156,
      "basis": "measured"
    },
    {
      "joint": "R upper arm from image vertical",
      "typical_deg": 45,
      "min_deg": 24,
      "max_deg": 71,
      "p10_deg": 31,
      "p90_deg": 56,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "head",
      "observation": "Looks across the duo around 54–55, turns back toward the instrument by 55.5.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.71,
        0.18
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "face oriented across ensemble for roughly one second",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "medium",
  "gaps": "Duet. Cannot attribute individual attacks reliably. Oblique perspective, bow partially masked by player in foreground.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "moving the instrument with the bow hand",
      "making the left hand pump on every stroke",
      "jumping between bow ends",
      "turning every reversal into a lift"
    ]
  },
  "id": "bx",
  "animator_note": "Notice how much movement can happen above a stable endpin. The head turns away and back while the bow continues. From about 58.4 to 59.5 the hand draws inward across the picture, opens back out and settles into a broader stroke. The left fingers visibly spread and return to the neck. This second player uses a much freer torso than the URMP cellist.",
  "wrist_x_turns_s": {
    "basis": "measured",
    "times": [
      54.27,
      55.27,
      55.93,
      56.63,
      57.13,
      59.53,
      61.57
    ]
  }
}
```

## Drum kit · single snare strokes

The hand starts low. It rises for longer than it falls, the stick turns steeply upward, and after impact the tip lifts while the fist is already close to resting height. The other hand scarcely leaves its spot. Compare the smaller lift at 1.28 with the larger ones at 5.32 and 7.40. These are isolated demonstrations. They take more preparation than a continuous rock pattern permits.

[ENST Drums · drummer 1, angle 1, 001_hits_snare-drum_sticks_x6](https://zenodo.org/records/7432188) · 0:00.200–0:12.000 · 25.0 fps · front, anatomical left stick

Avoid lifting both hands for one note, freezing the stick at the drumhead, swinging the entire torso with each kick, leaving a struck cymbal motionless.

```json
{
  "player": "drum kit",
  "technique": "single snare strokes",
  "sources": [
    {
      "video": "ENST Drums · drummer 1, angle 1, 001_hits_snare-drum_sticks_x6",
      "url": "https://zenodo.org/records/7432188",
      "from": "0:00.200",
      "to": "0:12.000",
      "fps": 25.0,
      "view": "front, anatomical left stick",
      "forearm_px": 80.4,
      "kept_frames": 279
    }
  ],
  "events": [
    {
      "what": "first visible lift",
      "at_s": 5.04,
      "anchor_s": 5.52,
      "anchor": "visual impact proxy, silent",
      "ms": -480,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "wrist apex",
      "at_s": 5.32,
      "anchor_s": 5.52,
      "anchor": "visual impact proxy, silent",
      "ms": -200,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "first low frame",
      "at_s": 5.52,
      "anchor_s": 5.52,
      "anchor": "visual impact proxy, silent",
      "ms": 0,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "back in resting height band",
      "at_s": 5.56,
      "anchor_s": 5.52,
      "anchor": "visual impact proxy, silent",
      "ms": 40,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "earlier apex",
      "at_s": 1.28,
      "anchor_s": 1.52,
      "anchor": "visual impact proxy, silent",
      "ms": -240,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "later apex",
      "at_s": 7.4,
      "anchor_s": 7.64,
      "anchor": "visual impact proxy, silent",
      "ms": -240,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "5.00–5.32 left wrist rise",
      "forearms": 0.97,
      "basis": "measured",
      "px": 78
    },
    {
      "what": "L wrist 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.18,
        0.9
      ]
    },
    {
      "what": "L elbow 10–90% window span",
      "forearms": null,
      "basis": "measured",
      "span_xy_F": [
        0.14,
        0.18
      ]
    }
  ],
  "angles": [
    {
      "joint": "L elbow included",
      "typical_deg": 92,
      "min_deg": 14,
      "max_deg": 99,
      "p10_deg": 34,
      "p90_deg": 96,
      "basis": "measured"
    },
    {
      "joint": "L upper arm from image vertical",
      "typical_deg": 22,
      "min_deg": 10,
      "max_deg": 28,
      "p10_deg": 16,
      "p90_deg": 24,
      "basis": "measured"
    }
  ],
  "joint_share": null,
  "body": [
    {
      "part": "right hand",
      "observation": "Remains near head during the left-hand lift.",
      "basis": "estimated"
    },
    {
      "part": "nose",
      "span_xy_F": [
        0.16,
        0.33
      ],
      "basis": "measured"
    }
  ],
  "gaze": [
    {
      "at": "face down toward kit",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "medium",
  "gaps": "No audio, no velocity calibration. Head hidden by cymbal in part. Beat phase and pedals unresolved.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "lifting both hands for one note",
      "freezing the stick at the drumhead",
      "swinging the entire torso with each kick",
      "leaving a struck cymbal motionless"
    ]
  },
  "id": "d1",
  "animator_note": "The hand starts low. It rises for longer than it falls, the stick turns steeply upward, and after impact the tip lifts while the fist is already close to resting height. The other hand scarcely leaves its spot. Compare the smaller lift at 1.28 with the larger ones at 5.32 and 7.40. These are isolated demonstrations. They take more preparation than a continuous rock pattern permits."
}
```

## Drum kit · fast rock and cymbal reach

The striking hand crosses the body before the crash. Between 8.40 and 8.48 the tip sweeps from high across the face to the far cymbal. By 8.56 that cymbal has tilted and the hand is already coming back. The head turns toward the other side while the cymbal still rocks. Give the plate its own decaying motion around the stand, independent of the hand.

[ENST Drums · drummer 3, angle 1, 066_phrase_rock_complex_fast_sticks](https://zenodo.org/records/7432188) · 0:07.300–0:09.600 · 25.0 fps · front, sticks

Avoid lifting both hands for one note, freezing the stick at the drumhead, swinging the entire torso with each kick, leaving a struck cymbal motionless.

```json
{
  "player": "drum kit",
  "technique": "fast rock and cymbal reach",
  "sources": [
    {
      "video": "ENST Drums · drummer 3, angle 1, 066_phrase_rock_complex_fast_sticks",
      "url": "https://zenodo.org/records/7432188",
      "from": "0:07.300",
      "to": "0:09.600",
      "fps": 25.0,
      "view": "front, sticks"
    }
  ],
  "events": [
    {
      "what": "stick diagonally across face",
      "at_s": 8.4,
      "anchor_s": 8.48,
      "anchor": "visual impact proxy, silent",
      "ms": -80,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "first rim encounter",
      "at_s": 8.48,
      "anchor_s": 8.48,
      "anchor": "visual impact proxy, silent",
      "ms": 0,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "plate tilts and stick rises",
      "at_s": 8.56,
      "anchor_s": 8.48,
      "anchor": "visual impact proxy, silent",
      "ms": 80,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "stick back across face",
      "at_s": 8.64,
      "anchor_s": 8.48,
      "anchor": "visual impact proxy, silent",
      "ms": 160,
      "spread_ms": null,
      "basis": "estimated"
    }
  ],
  "amplitude": [
    {
      "what": "8.40–8.48 hand displacement in 720 × 576 raster",
      "forearms": null,
      "basis": "estimated",
      "px": 55
    }
  ],
  "angles": [],
  "joint_share": null,
  "body": [
    {
      "part": "head",
      "observation": "Turns toward screen left by 8.60. Shoulders follow less.",
      "basis": "estimated"
    }
  ],
  "gaze": [
    {
      "at": "face toward screen left by 8.60",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "low",
  "gaps": "Silent. Tip blurred. No direct look at feet, choke, half-time, double kick or isolated tom fill.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "lifting both hands for one note",
      "freezing the stick at the drumhead",
      "swinging the entire torso with each kick",
      "leaving a struck cymbal motionless"
    ]
  },
  "id": "d3",
  "animator_note": "The striking hand crosses the body before the crash. Between 8.40 and 8.48 the tip sweeps from high across the face to the far cymbal. By 8.56 that cymbal has tilted and the hand is already coming back. The head turns toward the other side while the cymbal still rocks. Give the plate its own decaying motion around the stand, independent of the hand."
}
```

## Drum kit · repeating live backbeat

Watch the pale stick rise above the tom rim. Its steepest visible angle arrives about a tenth of a second before the loud backbeat. The stick disappears below the rim, then comes back into view. The other arm keeps a smaller repeated motion. This is a much shorter lift than the isolated snare examples.

[Boot Hill - Bone Pickin' - Live at Bluesmoose café.webm](https://commons.wikimedia.org/wiki/File:Boot_Hill_-_Bone_Pickin%27_-_Live_at_Bluesmoose_caf%C3%A9.webm) · 1:02.480–1:05.860 · 25.0 fps · behind singer, screen right

Avoid lifting both hands for one note, freezing the stick at the drumhead, swinging the entire torso with each kick, leaving a struck cymbal motionless.

```json
{
  "player": "drum kit",
  "technique": "repeating live backbeat",
  "sources": [
    {
      "video": "Boot Hill - Bone Pickin' - Live at Bluesmoose café.webm",
      "url": "https://commons.wikimedia.org/wiki/File:Boot_Hill_-_Bone_Pickin%27_-_Live_at_Bluesmoose_caf%C3%A9.webm",
      "from": "1:02.480",
      "to": "1:05.860",
      "fps": 25.0,
      "view": "behind singer, screen right"
    }
  ],
  "events": [
    {
      "what": "steep stick before backbeat",
      "at_s": 62.6,
      "anchor_s": 62.688,
      "anchor": "mixed backbeat transient",
      "ms": -88,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "steep stick before backbeat",
      "at_s": 63.56,
      "anchor_s": 63.668,
      "anchor": "mixed backbeat transient",
      "ms": -108,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "steep stick before backbeat",
      "at_s": 64.56,
      "anchor_s": 64.652,
      "anchor": "mixed backbeat transient",
      "ms": -92,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "steep stick before backbeat",
      "at_s": 65.52,
      "anchor_s": 65.642,
      "anchor": "mixed backbeat transient",
      "ms": -122,
      "spread_ms": null,
      "basis": "estimated"
    },
    {
      "what": "median of four steep-stick frames",
      "ms": -100,
      "spread_ms": 14,
      "n": 4,
      "basis": "estimated",
      "anchor": "mixed backbeat transient"
    }
  ],
  "amplitude": [],
  "angles": [],
  "joint_share": null,
  "body": [
    {
      "part": "torso",
      "observation": "Head stays over kit while the forearms cycle.",
      "basis": "estimated"
    }
  ],
  "gaze": [
    {
      "at": "forward across kit",
      "basis": "estimated"
    }
  ],
  "variation": null,
  "confidence": "low",
  "gaps": "Concert mix and camera sync uncertain. Head contact hidden. The visible peak is a stick angle, not the apex of the hand.",
  "avoid": {
    "basis": "general knowledge",
    "items": [
      "lifting both hands for one note",
      "freezing the stick at the drumhead",
      "swinging the entire torso with each kick",
      "leaving a struck cymbal motionless"
    ]
  },
  "id": "a25",
  "animator_note": "Watch the pale stick rise above the tom rim. Its steepest visible angle arrives about a tenth of a second before the loud backbeat. The stick disappears below the rim, then comes back into view. The other arm keeps a smaller repeated motion. This is a much shorter lift than the isolated snare examples."
}
```
