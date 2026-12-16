#!/usr/bin/env python3
"""Dial info v2: unknown (null) strengths, round trip keeps the vector, bad input rejected (CPU)."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

from aiohttp import web

HERE = Path(__file__).resolve().parent
COMFY = os.environ.get("COMFYUI_ROOT") or str(HERE.parents[2])
sys.path.insert(0, COMFY)
import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True  # before model_management picks a device
import folder_paths  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
import server  # noqa: E402
server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())  # nodes.py registers its routes at import

pkg_dir = HERE.parent / "dials"
spec = importlib.util.spec_from_file_location("mai_dials", pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)])
sys.modules["mai_dials"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["mai_dials"])
core = importlib.import_module("mai_dials.core")
presets = importlib.import_module("mai_dials.presets")
nodes = importlib.import_module("mai_dials.nodes")

V1 = {"description": "Lizard to squirrel. Measured on Pika H3 Flex, 1 seed.", "negative": "lizard", "positive": "squirrel",
      "useful": 3.0, "overcook": 5.0}  # the short-lived unversioned record; no saved dial carries one
INFO = {"version": 2, "description": V1["description"], "negative": "lizard", "positive": "squirrel", "pipeline": "", "notes": "",
        "neg": {"useful": 3.0, "overcook": 5.0}, "pos": {"useful": 3.0, "overcook": 5.0}, "evidence": "one-seed"}


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted {args}")


def main():
    with tempfile.TemporaryDirectory(prefix="I1_info_") as scratch:
        root = Path(scratch)
        folder_paths.add_model_folder_path("loras", str(root), is_default=True)
        (root / "dials").mkdir()

        old = root / "dials" / "old.safetensors"
        save_file({"diffusion_model.token_refiner.dials_shift": torch.randn(8)}, str(old), metadata={"dial_info": json.dumps(INFO)})
        info = core.dial_info("dials/old.safetensors")
        assert info == INFO, info
        rejects(core.check_dial_info, V1)
        rejects(core.check_dial_info, {})

        # no info and v2 nulls: unknown stays unknown
        plain = root / "dials" / "plain.safetensors"
        save_file({"diffusion_model.token_refiner.dials_shift": torch.ones(8)}, str(plain))
        unknown = {"useful": None, "overcook": None}
        assert core.dial_info("dials/plain.safetensors") == {"version": 2, "description": "", "negative": "", "positive": "",
                                                            "pipeline": "", "notes": "", "neg": unknown, "pos": unknown, "evidence": None}
        half = core.check_dial_info({"version": 2, "neg": {"useful": 2}, "pos": {"useful": None, "overcook": 0.5}})
        assert half["neg"] == {"useful": 2.0, "overcook": None} and half["pos"] == {"useful": None, "overcook": 0.5}

        # round trip: new info reads back exactly, the vector bytes and the preset hash are unchanged
        before = presets.dial_sha256("dials/old.safetensors")
        with safe_open(str(old), "pt") as f:
            vec = f.get_tensor("diffusion_model.token_refiner.dials_shift")
        edited = dict(info, pos=unknown, evidence="multi-scene", pipeline="Pika H3 Flex 6-step", notes="squirrel side never lands")
        assert core.save_dial_info("dials/old.safetensors", edited) == edited
        assert core.dial_info("dials/old.safetensors") == edited
        assert presets.dial_sha256("dials/old.safetensors") == before
        with safe_open(str(old), "pt") as f:
            assert torch.equal(f.get_tensor("diffusion_model.token_refiner.dials_shift"), vec)
            assert json.loads(f.metadata()["dial_info"])["pos"] == unknown

        v2 = {"version": 2}
        for bad in ([], {"version": 3}, {"version": "2"}, dict(v2, pos={"useful": 0}), dict(v2, neg={"overcook": 21}),
                    dict(v2, pos={"useful": True}), dict(v2, neg={"useful": float("nan")}), dict(v2, neg={"useful": "1"}),
                    dict(v2, pos={"useful": 3, "overcook": 2}), dict(v2, neg=[1, 2]), dict(v2, pos=None),
                    dict(v2, evidence="two-seed"), dict(v2, evidence=""), dict(v2, pipeline="x" * 61), dict(v2, notes="x" * 501),
                    dict(v2, negative=5), dict(INFO, description="x" * 2001)):
            rejects(core.check_dial_info, bad)
        rejects(core.save_dial_info, "dials/old.safetensors", dict(v2, evidence="two-seed"))
        assert core.dial_info("dials/old.safetensors") == edited, "a rejected write must leave the file alone"

        # info is written into dial files only: not into a LoRA, nor a dial-shaped file outside dials/
        lora = {"diffusion_model.a.lora_up.weight": torch.ones(2, 2), "diffusion_model.a.lora_down.weight": torch.ones(2, 2)}
        save_file(lora, str(root / "style.safetensors"))
        save_file(lora, str(root / "dials" / "two_keys.safetensors"))
        save_file({"diffusion_model.token_refiner.dials_shift": torch.ones(8)}, str(root / "loose.safetensors"))
        for name in ("style.safetensors", "dials/two_keys.safetensors", "loose.safetensors"):
            before = (root / name).read_bytes()
            rejects(core.save_dial_info, name, edited)
            assert (root / name).read_bytes() == before, f"{name} was rewritten"

        # dial_file exposes creation recipe metadata (prompt pairs, weights, holds, picture/video, edit composition, word dials)
        recipe_meta = {
            "name": "test_recipe", "model_family": "Ideogram 4.6", "inject": "post_refiner",
            "n_pairs": "2", "pair_agreement_cos": "0.885", "debias_removed": "0.007", "hold_removed": "0.120",
            "pairs": json.dumps([["warm cafe", "sinister cafe"], ["bright room", "dark room"]]),
            "pair_weights": json.dumps([1.0, 2.0]),
            "hold_groups": json.dumps({"": [["still", "moving"]], "voice": [["quiet", "loud"]]}),
        }
        save_file({"diffusion_model.llm_cond_proj.dials_shift": torch.ones(8)}, str(root / "dials" / "ig_recipe.safetensors"), metadata=recipe_meta)
        df = core.dial_file("dials/ig_recipe.safetensors")
        rec = df["recipe"]
        assert rec["family"] == "Ideogram 4.6" and rec["mode"] == "post" and rec["target"] == "llm_cond_proj"
        assert rec["source"] == "prompt_pairs" and rec["n_pairs"] == 2 and rec["agreement"] == "0.885"
        assert rec["pairs_text"] == "warm cafe ||| sinister cafe\nbright room ||| dark room :: 2\n! still ||| moving\n![voice] quiet ||| loud", rec
        parsed_pairs, parsed_weights, parsed_holds = core.parse_pairs(rec["pairs_text"], "")
        assert parsed_pairs == [("warm cafe", "sinister cafe"), ("bright room", "dark room")]
        assert parsed_weights == [1.0, 2.0] and parsed_holds == {"": [("still", "moving")], "voice": [("quiet", "loud")]}

        pic_meta = {"source": "pictures", "prompt": "A video of <Picture 1>.", "pairs": "[[0, 0]]", "n_pairs": "1",
                    "n_pictures_a": "3", "n_pictures_b": "3", "paired_by_index": "true"}
        save_file({"diffusion_model.token_refiner.dials_shift": torch.ones(8)}, str(root / "dials" / "pic_recipe.safetensors"), metadata=pic_meta)
        pic_rec = core.dial_file("dials/pic_recipe.safetensors")["recipe"]
        assert pic_rec["source"] == "pictures" and pic_rec["pairs_text"] == "" and pic_rec["n_a"] == 3 and pic_rec["prompt"] == "A video of <Picture 1>."

        edit_meta = {"composition": json.dumps({"kind": "edit", "parent": {"name": "evil"}, "edits": [{"kind": "axis", "axis": "motion", "delta": -0.5}]})}
        save_file({"diffusion_model.token_refiner.dials_shift": torch.ones(8)}, str(root / "dials" / "edit_recipe.safetensors"), metadata=edit_meta)
        edit_rec = core.dial_file("dials/edit_recipe.safetensors")["recipe"]
        assert edit_rec["source"] == "edit" and edit_rec["composition"]["parent"]["name"] == "evil"

        plain_rec = core.dial_file("dials/plain.safetensors")["recipe"]
        assert plain_rec["source"] == "unknown" and plain_rec["pairs_text"] == "" and json.dumps(df, allow_nan=False)

    # Make Dial nodes: the v1 info inputs keep their positions and the v2 ones follow them; inputs added later come after
    # (widget values load by position)
    info_ids = ["description", "negative_label", "positive_label", "useful", "overcook",
                "negative_useful", "negative_overcook", "evidence", "pipeline"]
    later = {"MAIDialMake": ["folder"], "MAIDialMakeFromPictures": ["framing", "group_a", "group_b", "folder_a", "folder_b"]}
    for node_id in ("MAIDialMake", "MAIDialMakeFromPictures", "MAIDialMakeFromVideos", "MAIDialCombine"):
        ids = [i.id for i in nodes.NODE_CLASS_MAPPINGS[node_id].GET_SCHEMA().inputs]
        assert ids[len(ids) - len(info_ids) - len(later.get(node_id, [])):] == info_ids + later.get(node_id, []), (node_id, ids)
    same = nodes.info_from(useful=2, overcook=3)
    assert same["neg"] == same["pos"] == {"useful": 2.0, "overcook": 3.0} and same["evidence"] == "creator"
    side = {"useful": 1.0, "overcook": 1.5}
    assert nodes.info_from() == core.check_dial_info({"version": 2, "neg": side, "pos": side, "evidence": "creator"}), "a workflow saved before v2 saves what v1 did"
    split = nodes.info_from(useful=1, overcook=2, negative_useful=3, negative_overcook=5, evidence="unknown", pipeline="Pika H3 Flex 6-step")
    assert split["neg"] == {"useful": 3.0, "overcook": 5.0} and split["pos"] == {"useful": 1.0, "overcook": 2.0}
    assert split["evidence"] is None and split["pipeline"] == "Pika H3 Flex 6-step"
    rejects(nodes.info_from, "", "", "", 1.0, 1.5, 3.0)  # negative useful above the inherited overcook
    lizard = nodes.info_from(useful=0, overcook=0, negative_useful=4, negative_overcook=6)
    assert lizard["pos"] == {"useful": None, "overcook": None} and lizard["neg"] == {"useful": 4.0, "overcook": 6.0}, lizard
    print("dial info: all checks passed (unversioned info refused, unknown sides, round trip keeps the vector, bad input rejected, node inputs)")


if __name__ == "__main__":
    main()
