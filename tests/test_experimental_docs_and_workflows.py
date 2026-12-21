# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-GPU real-contract CPU tests for experimental docs, links, and Web UI + API workflows (< 2 s)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Set

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import brick_dials_audio_reactive
import brick_dials_nodes
import h3_diff_branch_alpha
import h3_true_clock_speed
import kvdeck_text_bricks
import nodes_e8_e2m1_loader
import nodes_h3_crystal_lora
import nodes_h3_world_memory_bridge

NODE_CLASS_MAPPINGS: Dict[str, Any] = {}
for _mod in (
    nodes_e8_e2m1_loader,
    nodes_h3_crystal_lora,
    brick_dials_nodes,
    brick_dials_audio_reactive,
    h3_diff_branch_alpha,
    h3_true_clock_speed,
    nodes_h3_world_memory_bridge,
    kvdeck_text_bricks,
):
    NODE_CLASS_MAPPINGS.update(getattr(_mod, "NODE_CLASS_MAPPINGS", {}))

EXPERIMENTAL_DOCS: List[Path] = [
    REPO_ROOT / "docs" / "H3_E8_E2M1_LOADER.md",
    REPO_ROOT / "docs" / "H3_BRICK_DIALS.md",
    REPO_ROOT / "docs" / "H3_DIFF_BRANCH_CACHE.md",
    REPO_ROOT / "docs" / "H3_SPEED_MULTIPLIER.md",
    REPO_ROOT / "docs" / "KVDECK_TEXT_BRICKS.md",
]

LINK_CHECK_DOCS: List[Path] = [
    REPO_ROOT / "ALPHA.md",
    REPO_ROOT / "README.md",
    REPO_ROOT / "examples" / "README.md",
    REPO_ROOT / "examples" / "geiru_vs_kvdeck_demo" / "README.md",
    *EXPERIMENTAL_DOCS,
]

GEIRU_DEMO_STEMS: List[str] = [
    "01_geiru_only_cutaway_return",
    "02_kvdeck_scene_bank_room_brick_autoshear",
]

WORKFLOW_STEMS: List[str] = [
    "h3_e8_e2m1_alpha_loader",
    "h3_brick_dials_audio_reactive_mask",
    "h3_diff_branch_same_seed_cache",
    "h3_world_memory_prokv_retake",
    "h3_speed_multiplier_slow_normal_fast",
]

CONNECTION_TYPES: Set[str] = {
    "MODEL", "CONDITIONING", "LATENT", "IMAGE", "VAE", "CLIP", "CONTROL_NET",
    "NOISE", "GUIDER", "SAMPLER", "SIGMAS", "MASK", "UPSCALE_MODEL",
    "CLIP_VISION", "CLIP_VISION_OUTPUT", "STYLE_MODEL", "GLIGEN",
    "AUDIO", "VIDEO", "MESH", "WEBCAM", "POINT_CLOUD",
    "COMFY_MATCHTYPE_V3",
    "H3_LORA_STACK", "H3_ATTENTION_COUPLERS", "KVDECK_TEXT_BRICK",
    "KVDECK_SCENE_BANK", "H3_SALIENCE_HANDLE", "H3_ROOM_KV_BANK",
    "H3_DIFF_BRANCH_CACHE", "H3_DIT_TOKENS", "PLATO_READ_EMB",
    "CONDITIONING_5120", "TENSOR",
}

FORBIDDEN_SUBSTRINGS: List[str] = [
    "/mnt/" + "weights",
    "/home/" + "dylan",
    "H3Clown" + "LateLock",
]

PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _check_hygiene(path: Path, text: str) -> None:
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in text, f"Forbidden string {bad!r} found in {path}"
    m = PRIVATE_IP_RE.search(text)
    assert m is None, f"Private IP {m.group(0)!r} found in {path}"


@pytest.mark.parametrize("doc_path", EXPERIMENTAL_DOCS, ids=lambda p: p.name)
def test_experimental_docs_exist_and_carry_disclaimer(doc_path: Path) -> None:
    assert doc_path.is_file(), f"Missing doc: {doc_path}"
    text = doc_path.read_text(encoding="utf-8")
    _check_hygiene(doc_path, text)
    head = "\n".join(text.splitlines()[:15]).lower()
    assert "experimental" in head, f"Missing experimental banner in {doc_path.name}"
    assert "not fully tested" in head, f"Missing 'not fully tested' disclaimer in {doc_path.name}"
    assert "examples/experimental/" in text, f"Missing experimental workflow link in {doc_path.name}"


@pytest.mark.parametrize("md_path", LINK_CHECK_DOCS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_markdown_relative_links_resolve(md_path: Path) -> None:
    assert md_path.is_file(), f"Missing markdown file: {md_path}"
    text = md_path.read_text(encoding="utf-8")
    _check_hygiene(md_path, text)
    for raw_target in MD_LINK_RE.findall(text):
        target = raw_target.strip().split()[0]
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        rel_path = target.split("#", 1)[0]
        if not rel_path:
            continue
        resolved = (md_path.parent / rel_path).resolve()
        assert resolved.exists(), f"Broken relative link {raw_target!r} in {md_path.relative_to(REPO_ROOT)}"


def test_alpha_index_lists_all_five_experimental_suites() -> None:
    alpha_text = (REPO_ROOT / "ALPHA.md").read_text(encoding="utf-8")
    for doc in EXPERIMENTAL_DOCS:
        rel = str(doc.relative_to(REPO_ROOT))
        assert rel in alpha_text, f"ALPHA.md does not link {rel}"
    for stem in WORKFLOW_STEMS:
        assert f"examples/experimental/{stem}.json" in alpha_text
        assert f"examples/experimental/{stem}_api.json" in alpha_text
    assert "not fully tested" in alpha_text.lower()


@pytest.mark.parametrize("stem", WORKFLOW_STEMS)
def test_experimental_workflow_pair_contract(stem: str) -> None:
    exp_dir = REPO_ROOT / "examples" / "experimental"
    gui_path = exp_dir / f"{stem}.json"
    api_path = exp_dir / f"{stem}_api.json"
    assert gui_path.is_file(), f"Missing Web UI workflow: {gui_path}"
    assert api_path.is_file(), f"Missing API workflow: {api_path}"

    gui_text = gui_path.read_text(encoding="utf-8")
    api_text = api_path.read_text(encoding="utf-8")
    _check_hygiene(gui_path, gui_text)
    _check_hygiene(api_path, api_text)

    gui = json.loads(gui_text)
    api = json.loads(api_text)
    assert isinstance(gui.get("nodes"), list) and len(gui["nodes"]) > 0
    assert isinstance(gui.get("links"), list) and len(gui["links"]) > 0
    assert isinstance(api, dict) and len(api) > 0

    # Verify API workflow: zero dangling links & all MAINodes_* registered
    valid_api_ids = set(api.keys())
    found_mainodes = 0
    for nid, node in api.items():
        ct = node["class_type"]
        if ct.startswith("MAINodes_"):
            found_mainodes += 1
            assert ct in NODE_CLASS_MAPPINGS, f"{api_path.name}: unregistered class {ct}"
        for inp_name, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                assert val[0] in valid_api_ids, f"{api_path.name}: dangling link {nid}.{inp_name} -> {val[0]}"
    assert found_mainodes >= 1, f"{api_path.name}: expected at least one MAINodes_* node"

    # Verify Web UI workflow: zero dangling links & exact MAINodes_* widget counts
    gui_nodes_by_id = {n["id"]: n for n in gui["nodes"]}
    for lid, src_id, src_slot, dst_id, dst_slot, _ltype in gui["links"]:
        assert src_id in gui_nodes_by_id, f"{gui_path.name}: dangling src {src_id} in link {lid}"
        assert dst_id in gui_nodes_by_id, f"{gui_path.name}: dangling dst {dst_id} in link {lid}"
        assert 0 <= src_slot < len(gui_nodes_by_id[src_id]["outputs"]), f"{gui_path.name}: bad src_slot {src_slot}"
        assert 0 <= dst_slot < len(gui_nodes_by_id[dst_id]["inputs"]), f"{gui_path.name}: bad dst_slot {dst_slot}"

    for n in gui["nodes"]:
        ct = n["type"]
        if ct.startswith("MAINodes_"):
            assert ct in NODE_CLASS_MAPPINGS, f"{gui_path.name}: unregistered class {ct}"
            it = NODE_CLASS_MAPPINGS[ct].INPUT_TYPES()
            expected_widgets = []
            for sec in ("required", "optional"):
                for k, spec in (it.get(sec) or {}).items():
                    cfg = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if cfg.get("forceInput"):
                        continue
                    if not (isinstance(spec[0], str) and spec[0] in CONNECTION_TYPES):
                        expected_widgets.append(k)
            assert len(n.get("widgets_values", [])) == len(expected_widgets), (
                f"{gui_path.name}: {ct} widget count {len(n.get('widgets_values', []))} != {len(expected_widgets)} ({expected_widgets})"
            )


@pytest.mark.parametrize("stem", GEIRU_DEMO_STEMS)
def test_geiru_vs_kvdeck_demo_workflow_pair_contract(stem: str) -> None:
    demo_dir = REPO_ROOT / "examples" / "geiru_vs_kvdeck_demo"
    gui_path = demo_dir / f"{stem}.json"
    api_path = demo_dir / f"{stem}_api.json"
    assert gui_path.is_file(), f"Missing Web UI workflow: {gui_path}"
    assert api_path.is_file(), f"Missing API workflow: {api_path}"

    gui_text = gui_path.read_text(encoding="utf-8")
    api_text = api_path.read_text(encoding="utf-8")
    _check_hygiene(gui_path, gui_text)
    _check_hygiene(api_path, api_text)

    gui = json.loads(gui_text)
    api = json.loads(api_text)
    assert isinstance(gui.get("nodes"), list) and len(gui["nodes"]) > 0
    assert isinstance(gui.get("links"), list) and len(gui["links"]) > 0
    assert isinstance(api, dict) and len(api) > 0

    # 1. API workflow: zero dangling links, valid MAINodes_* classes, Geiru 1.1.49 H3ClownKeyframe inputs
    valid_api_ids = set(api.keys())
    found_clown_api = 0
    for nid, node in api.items():
        ct = node["class_type"]
        if ct.startswith("MAINodes_"):
            assert ct in NODE_CLASS_MAPPINGS, f"{api_path.name}: unregistered class {ct}"
        if ct == "H3ClownKeyframe":
            found_clown_api += 1
            inps = node["inputs"]
            for req_k in ("enabled", "placement", "source_clip", "latent_folder", "front_late_lock", "back_late_lock"):
                assert req_k in inps, f"{api_path.name}: H3ClownKeyframe missing geiru >= 1.1.49 key {req_k!r}"
        for inp_name, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                assert val[0] in valid_api_ids, f"{api_path.name}: dangling link {nid}.{inp_name} -> {val[0]}"
    assert found_clown_api >= 1, f"{api_path.name}: expected H3ClownKeyframe node"

    # 2. Web UI workflow: zero dangling links, 0 UI node overlaps, exact widget counts
    gui_nodes = gui["nodes"]
    gui_nodes_by_id = {n["id"]: n for n in gui_nodes}
    for lid, src_id, src_slot, dst_id, dst_slot, _ltype in gui["links"]:
        assert src_id in gui_nodes_by_id, f"{gui_path.name}: dangling src {src_id} in link {lid}"
        assert dst_id in gui_nodes_by_id, f"{gui_path.name}: dangling dst {dst_id} in link {lid}"
        assert 0 <= src_slot < len(gui_nodes_by_id[src_id]["outputs"]), f"{gui_path.name}: bad src_slot {src_slot}"
        assert 0 <= dst_slot < len(gui_nodes_by_id[dst_id]["inputs"]), f"{gui_path.name}: bad dst_slot {dst_slot}"

    for i in range(len(gui_nodes)):
        a = gui_nodes[i]
        ax1, ay1 = a["pos"]
        ax2, ay2 = ax1 + a["size"][0], ay1 + a["size"][1]
        for j in range(i + 1, len(gui_nodes)):
            b = gui_nodes[j]
            bx1, by1 = b["pos"]
            bx2, by2 = bx1 + b["size"][0], by1 + b["size"][1]
            assert not (ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1), (
                f"{gui_path.name}: UI overlap between node {a['id']} ({a.get('title')}) and {b['id']} ({b.get('title')})"
            )

    found_clown_gui = 0
    found_note = 0
    for n in gui_nodes:
        ct = n["type"]
        if ct == "Note":
            found_note += 1
        elif ct == "H3ClownKeyframe":
            found_clown_gui += 1
            assert len(n.get("widgets_values", [])) == 6, (
                f"{gui_path.name}: H3ClownKeyframe must have 6 widgets for geiru >= 1.1.49"
            )
        elif ct.startswith("MAINodes_"):
            assert ct in NODE_CLASS_MAPPINGS, f"{gui_path.name}: unregistered class {ct}"
            it = NODE_CLASS_MAPPINGS[ct].INPUT_TYPES()
            expected_widgets = []
            for sec in ("required", "optional"):
                for k, spec in (it.get(sec) or {}).items():
                    cfg = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if cfg.get("forceInput"):
                        continue
                    if not (isinstance(spec[0], str) and spec[0] in CONNECTION_TYPES):
                        expected_widgets.append(k)
            assert len(n.get("widgets_values", [])) == len(expected_widgets), (
                f"{gui_path.name}: {ct} widget count {len(n.get('widgets_values', []))} != {len(expected_widgets)} ({expected_widgets})"
            )
    assert found_clown_gui >= 1 and found_note >= 1
