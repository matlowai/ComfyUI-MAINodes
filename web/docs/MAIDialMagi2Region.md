# MAGI-2 Dial Region Prompt (alpha)

A second prompt that only part of the video reads. Your main prompt keeps the rest. Put it between **MAGI-2 Load Model** and **MAGI-2 Sampler**.

- **cond**: the second prompt, from another MAGI-2 Text Encode. Write it as the same scene and change only what should look different.
- **follow_words**: words from your *main* prompt, e.g. `face, cheek`. The second prompt stays on them as they move; the model's own attention finds them.
- **on_sound**: switches the second prompt on when the clip's own sound hits (a punch, a clash). Ask for one clear sound in the main prompt; music
  or a noisy scene can confuse it.
- **fade**: how slowly it fades after a hit, in seconds.
- **mask** *(optional)*: a picture or a clip of masks. With follow_words or on_sound, both must agree.
- **amount**: how much of the main prompt the area gives up. **audio**: keep = the sound reads your main prompt.

At least one of mask, follow_words or on_sound is needed. follow_words and on_sound run the first 3 steps once to find out, then start again from
the same noise; the console says what they found. Example: `examples/dials/dials_magi2_punch_follow.json`.
