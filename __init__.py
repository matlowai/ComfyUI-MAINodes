"""ComfyUI-MAINodes — MatlowAI's MiniMax-H3 node collection.

Two families in one pack:
- Contact-Sheet diffusion (five coordinated views from one reference) —
  V3-API nodes, unchanged from ComfyUI-H3-ContactSheet.
- Motion Lab (v2v time-smear de-roping pipeline: jerk oracle, time smear,
  inject schedule, exact recovery, oracle heatmap) — V1 nodes, defaults
  set to measured-best values.

Registration note: ComfyUI's loader treats NODE_CLASS_MAPPINGS and
comfy_entrypoint as either-or (nodes.py: `elif hasattr(module,
"comfy_entrypoint")`), and its V3 path registers node classes into the
same mappings dict keyed by schema.node_id — so we merge the V3 classes
in here ourselves instead of exporting an entrypoint.

The original ComfyUI-H3-ContactSheet repo remains for existing installs;
this is the consolidated home going forward.
"""
import logging
import sys

from .contact_sheet import H3ContactSheet, H3ContactSheetDecode
from .motion import TIMESMEAR_CLASS_MAPPINGS, TIMESMEAR_DISPLAY_MAPPINGS

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = dict(TIMESMEAR_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS = dict(TIMESMEAR_DISPLAY_MAPPINGS)

# Rolling-window drivers (alpha, 2026-08-12). Three implementations of the
# same idea, deliberately shipped side by side while they are compared on
# real renders: the requeue pair lives in motion.py, the other two in their
# own modules. They share the seam policy and the window planner's rules but
# not its code. Expect at most one of them to survive.
#
# timeline (alpha, 2026-08-14) is loaded the same guarded way: it is the
# plan-document surface, and a broken plan schema must not cost anyone the
# de-roping nodes. vram_lab (alpha, 2026-08-18) is the exact low-VRAM block
# executor; same rule. dials (2026-10-30) is the Dial Rack, ported from ComfyUI-Dials;
# render (2026-11-02) is the Simple front door's Render Preset and De-rope Sigmas; relayvsr (2026-11-03) is the
# RelayVSR upscaler, which runs LightX2V in its own Python.
# h3_refs (2026-11-03) bundles Reference to Video's growing reference sockets into one input for blueprints.
# snap_bridge (2026-11-03) relays agent tool calls to the open Snap view (web/snap/tools.js); snap_faces (2026-11-04)
# measures face and hair for Snap's identity notes on edits; snap_voice (2026-11-06) a take's voice against its Cast
# voice reference; snap_vault_server (2026-11-06) keeps private takes encrypted where privacy is on; snap_critiques
# (2026-11-06) keeps the critic's docket; snap_iris (2026-11-06) keeps the Cast's eye colour after a stage 2 redraw;
# snap_astrid (2026-11-07) runs Astrid's CLI for Snap and keeps the receipt of where each Cut went.
#
# Snap is also a pack of its own, comfyui-snap (2026-11-22). Where ComfyUI loads that pack and it runs Snap, the Snap
# built in here stands down: its ten modules are not imported, so one Snap registers the /mainodes/snap routes, the
# node types and the Library's writer, and comfyui-snap answers this pack's Snap page addresses with its own modules.
# That pack decides it once, before any pack is imported (its prestartup_script.py), and leaves the answer as the module
# comfyui_snap_handover; anything else than runs = True there means the built-in Snap runs, as before.
_snap = ("snap_bridge", "snap_vault_server", "snap_world", "snap_critiques", "snap_instructions", "snap_faces", "snap_voice", "snap_book", "snap_astrid", "snap_iris")
if getattr(sys.modules.get("comfyui_snap_handover"), "runs", None) is True:
    logging.info("[MAINodes] Snap is provided by comfyui-snap: the built-in Snap stands down")  # logging: a print is lost where the log is a file
    _snap = ()
for _mod in ("window_loop", "window_expand", "timeline.nodes",
             "concept_lab.nodes", "vram_lab", "derope_any", "video_out", "video_compare", "signed_outputs",
             "h3_capabilities", "h3_extend", "h3_repair", "h3_drift", "h3_color_carry", "dials.nodes", "render", "relayvsr.nodes", "relayvsr.routes", "h3_refs",
             "h3_measure", "h3_mask_conv", "h3_core_compat",
             "h3_guide_anchor", "h3_cond_strength", "h3_fast_antispaghetti", "h3_accel", "flow",
             "kvdeck_text_bricks", "brick_dials_nodes", "h3_self_guided_audio_face_guider", "h3_diff_branch_alpha", "h3_lockstep_variation_batch", "nodes_e8_e2m1_loader", "nodes_h3_crystal_lora",
             "nodes_h3_world_memory_bridge", "h3_stage2_clock", "h3_true_clock_speed", *_snap):
    try:
        _m = __import__(f"{__name__}.{_mod}", fromlist=["*"])
    except Exception as _e:                       # an alpha module must never
        print(f"[MAINodes] {_mod} not loaded: "   # take the whole pack down
              f"{type(_e).__name__}: {_e}")
        continue
    NODE_CLASS_MAPPINGS.update(getattr(_m, "NODE_CLASS_MAPPINGS", {}))
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_m, "NODE_DISPLAY_NAME_MAPPINGS", {}))

for _cls in (H3ContactSheet, H3ContactSheetDecode):
    _schema = _cls.GET_SCHEMA()
    NODE_CLASS_MAPPINGS[_schema.node_id] = _cls
    if _schema.display_name is not None:
        NODE_DISPLAY_NAME_MAPPINGS[_schema.node_id] = _schema.display_name
