/* pf_orch.h - orchestral colours for precalc rendering: chimes, glockenspiel, sleigh bells, timpani, bass drum, cymbal swell, pipe organ, choir.
 * Portable C, no allocation, no tables of recorded data. Each call ADDS one note to a stereo buffer. */
#ifndef PF_ORCH_H
#define PF_ORCH_H
enum { PF_CHIME, PF_GLOCK, PF_SLEIGH, PF_TIMPANI, PF_BASSDRUM, PF_SWELL, PF_ORGAN, PF_CHOIR_AH, PF_CHOIR_OO, PF_ORCH_KINDS };
/* midi: sounding pitch (chimes: the strike note). vel 0..1. hold: seconds until release (organ, choir), or to the peak (swell).
 * at: start in samples; n: buffer length. seed: any number; a different one is a different player or stroke. */
void pf_orch_note(int kind, double midi, double vel, double hold, unsigned seed, float *L, float *R, long at, long n, double sr);
/* Singers on one syllable. cons: 0 none, or one of "lnmgdrjhs" (j as in yes); it comes before the beat, the vowel on it.
 * vowel, then: one of "aeiou"; the mouth moves from the first to the second: evolve 0 late in the note, 1 all through it, 2 there and back. from: the pitch they come from, 0 = none.
 * loose: 0 a trained choir .. 1 as before .. 2 a crowd. part: who sings; the same people keep their places and voices. pan, width: -1..1, 0..1 */
typedef struct { double midi, vel, hold, from, pan, width, loose; int cons, vowel, then, evolve, voices; unsigned part, seed; } pf_sung;
void pf_orch_sing(const pf_sung *q, float *L, float *R, long at, long n, double sr);
#endif
