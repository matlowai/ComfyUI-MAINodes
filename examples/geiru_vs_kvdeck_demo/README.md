# Geiru vs KVDeck Multi-Room Cutaway & Return Demo

> **Huge thanks to Roy (`geiru_context_suite >= 1.1.49`)** — Roy's Geiru Context Suite (`H3ClownKeyframe` `keystone front` / `capstone front` + built-in `front_late_lock` & `back_late_lock`) was a huge inspiration for taking our LLM **KVDeck** memory primitives and exploring how they apply in MiniMax H3! These two side-by-side workflows let you—and Roy—reproduce our exact **Room A → Cutaway Room B → Return to Room A** test set, poke every dial, and compare or combine both approaches directly in ComfyUI.

> [!IMPORTANT]
> **Geiru / Clown Version Requirement:** Both workflows use `H3ClownKeyframe` with the `geiru_context_suite >= 1.1.49` 6-widget layout (`enabled`, `placement`, `source_clip`, `latent_folder`, `front_late_lock`, `back_late_lock`). **Update Geiru / Clown (`geiru_context_suite >= 1.1.49`) if you hit missing-node or widget mismatch errors!**

---

## The 3-Shot Test Set (Room A → Cutaway Room B → Return to Room A)

Both workflows run the exact same 3-shot narrative so results are apples-to-apples:

1. **Shot 1 — Room A (`107f` = `17×6 + 5`):** Wide 35mm film shot inside a vaulted stone alchemy sanctum with oak shelves, amber glass bottles, candles, and a carved stone pedestal. An apprentice in a burgundy coat lifts a golden chalice from the pedestal and steps toward the oak doorway.
   - `107f` places the **keystone** (first single-frame latent) at **`f=0`** and the **capstone** (last single-frame latent, start of the final 5-frame block) at **`f=102`**.
2. **Shot 2 — Cutaway Room B (`73f` = `17×4 + 5`):** Independent cutaway outside in a moonlit rainy stone courtyard as the apprentice pauses under a wrought-iron lantern.
3. **Shot 3 — Return to Room A (`73f` = `17×4 + 5`):** The camera returns inside the vaulted stone alchemy sanctum. The apprentice steps back through the oak doorway toward the now-empty carved stone pedestal.

---

## Workflows Included

| Workflow | Web UI JSON | API JSON | What It Demonstrates |
| :--- | :--- | :--- | :--- |
| **01 — Geiru Only (Cutaway Return)** | [`01_geiru_only_cutaway_return.json`](01_geiru_only_cutaway_return.json) | [`01_geiru_only_cutaway_return_api.json`](01_geiru_only_cutaway_return_api.json) | Pure **Geiru `1.1.49`** `H3ClownKeyframe` return (`placement="capstone front"` @ `f=102`, `front_late_lock=0`, `back_late_lock=4`). Switch `placement` to `"keystone front"` to compare `f=0` vs `f=102` directly! |
| **02 — KVDeck SceneBank + RoomBrick + AutoShear + SurgicalRetake** | [`02_kvdeck_scene_bank_room_brick_autoshear.json`](02_kvdeck_scene_bank_room_brick_autoshear.json) | [`02_kvdeck_scene_bank_room_brick_autoshear_api.json`](02_kvdeck_scene_bank_room_brick_autoshear_api.json) | Full **KVDeck + Geiru `1.1.49`** stack: `MAINodes_H3TextBrickCompile` → `MAINodes_H3SceneBankStore` + `MAINodes_H3XAttnSalienceTap` + `MAINodes_H3RetconShear` + `H3ClownKeyframe` (`capstone front`) + `MAINodes_H3DynamicRoomBrick` (`AutoShear` + `prokv_e8p`) + `MAINodes_H3SurgicalRetake`. |

---

## Comparing the Approaches & Dials to Poke

### 1. Geiru `keystone front` (`f=0`) vs `capstone front` (`f=102`)
- **`keystone front` (`f=0`):** Locks Shot 1's opening frame (`f=0`, cleanest un-drifted frame before any mid-clip motion) into Shot 3's latent 0. Great when Room A's state hasn't changed, though if a prop was moved during Shot 1 (like the lifted chalice), `f=0` still shows the chalice on the pedestal.
- **`capstone front` (`f=102`):** Locks Shot 1's last single-frame latent (`f=102` on a `107f` clip), capturing the room *after* the Shot 1 action while still starting from a clean 1-frame slot.
- **`front_late_lock` / `back_late_lock`:** Inside a continuous same-scene `Geiru Context` chain (`held_0 = True`), raising `front_late_lock` (`0 → 2..4`) lets the carried context frame lead early steps before the keystone locks in. On a hard room cutaway with no carried `Geiru Context` (`held_0 = False`), `H3ClownKeyframe` automatically keeps step-0 lock.

### 2. KVDeck `H3SceneBankStore` + `H3DynamicRoomBrick` (`AutoShear` + `ProKV-E8P`) + `H3SurgicalRetake`
- **`MAINodes_H3SceneBankStore`:** Stores the compiled T1 room text brick (`room_a_sanctum`) in RAM-cached scene memory across arbitrary cutaways.
- **`MAINodes_H3XAttnSalienceTap` + `MAINodes_H3RetconShear`:** Captures zero-SAM subject/prop salience during Shot 1 and excises retconned props (`golden chalice`) so the return anchor reflects the post-pickup room state.
- **`MAINodes_H3DynamicRoomBrick` (`AutoShear` + `prokv_e8p`):** Pins the Room A architecture via compressed `PRO-KV E8P` room-KV attention (`ka_blocks="16,20,24,28,32,36,40,44"`) while `AutoShear` (`autoshear_alpha=0.99`, `autoshear_tau=0.42`) keeps the moving subject free.
- **`MAINodes_H3SurgicalRetake`:** Optional zero-SAM variable-stiffness re-take pass on the tail of Shot 3 if you want to tweak subject action without re-rolling the room.

---

## Feedback & Experiments Welcome!

Load either `.json` directly in ComfyUI Web UI (or submit the `_api.json` to `/prompt`), swap seeds, toggle `keystone front` vs `capstone front`, and tune `autoshear_alpha`, `balance`, or `front_late_lock`. If you spot a better default or wiring trick—especially from Roy and the Geiru community—open an issue or PR!
