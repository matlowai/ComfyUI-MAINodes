#!/usr/bin/env python3
"""The model family registry (dials/families.py) and everything that must agree with it.

  python tests/test_dial_families.py [--table]      (--table prints the support matrix for dials/README.md)

  1. every family says yes or why not for every feature, and has what a "yes" needs (blocks, a reader, a probe bank);
  2. Turbo Unclamp, the probe banks, the rack UI's block counts and the README table name the same families;
  3. `require` names the families that do support a feature.
Exit code 0 = pass.
"""
import importlib
import os
import re
import sys

from test_dial_rack import HERE, core

families = importlib.import_module("mai_dials.families")
analysis = importlib.import_module("mai_dials.analysis")
turbo = importlib.import_module("mai_dials.turbo_unclamp")


def read(*path):
    with open(os.path.join(HERE, "..", *path), encoding="utf-8") as f:
        return f.read()


def main():
    for name, f in families.FAMILIES.items():
        assert f.name == name == f.text.family
        assert set(f.support) == set(families.FEATURES), f"{name}: say yes or why not for {set(families.FEATURES) ^ set(f.support)}"
        assert all(v is True or (isinstance(v, str) and v) for v in f.support.values()), f"{name}: a missing feature needs a reason"
        yes = {k for k, v in f.support.items() if v is True}
        assert "blocks" not in yes or (f.blocks and f.n_blocks), f"{name}: block strengths need blocks and n_blocks"
        for kind in {"pictures", "videos"} & yes:
            assert kind in f.reader.kinds and {"content", "look", "bare"} == set(f.reader.framings), f"{name}: {kind} need a reader with the three framings"
    assert set(turbo.TURBO_UNCLAMP_FAMILIES) == set(families.supporting("turbo"))
    assert set(analysis.BANKS) == set(families.supporting("probes"))
    assert core.TEXT_PATHS["Ideogram4Transformer2DModel"].post == "llm_cond_proj" and len(core.TEXT_PATHS) == 6

    line = re.search(r"const FAMILY_BLOCKS = \{(.*?)\};", read("web", "dial_rack.js")).group(1)
    assert {k: int(v) for k, v in re.findall(r'"([^"]+)": (\d+)', line)} == {f.name: f.n_blocks for f in families.FAMILIES.values() if f.n_blocks}
    assert families.support_table() in read("dials", "README.md"), "dials/README.md: paste the table from tests/test_dial_families.py --table"
    try:
        families.require(families.FAMILIES["Krea 2"], "mask", "disconnect the mask")
    except ValueError as exc:
        assert "works on Ideogram 4.6, MAGI-2; this model is Krea 2" in str(exc) and str(exc).endswith("disconnect the mask")
    else:
        raise AssertionError("an unsupported feature passed")
    print("test_dial_families: PASS")


if __name__ == "__main__":
    if "--table" in sys.argv:
        print(families.support_table())
    else:
        main()
