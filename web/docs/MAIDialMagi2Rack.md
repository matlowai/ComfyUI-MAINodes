# MAGI-2 Dial Rack (alpha)

The Dial Rack for MAGI-2. Put it between **MAGI-2 Load Model** and **MAGI-2 Sampler**; wire a dial from **MAGI-2 Make Dial** into `dial_0`, or pick a saved
MAGI-2 dial in a row. Rows work as in the [Dial Rack](MAIDialRack.md).

- **clip** (the small curve on a row): strength over the clip's time. **fast** costs almost nothing extra; **blend** is H3's way, about twice the render
  time, and stays closer to the clip without the dial. To hit a moment, render once with the row off, find it, then put the pulse there.
- **mask** *(optional)*: only this area reads the dials. For something specific on a small area, MAGI-2 Dial Region Prompt works better.
- Start at +2 for looks and +4 to +5 for a short pulse. Much more can change the action.

The sampler needs `speed_mode` Exact, one prompt and `batch_size` 1. Examples: `dials_magi2_ink_pulse.json`, `dials_magi2_masked_dial.json`.
