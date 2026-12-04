#!/usr/bin/env python3
"""Check ComfyUI API workflows against a running ComfyUI's node definitions, without queuing anything.

usage: check_api_workflow.py [--url http://127.0.0.1:8188] file_api.json [more ...]
Reports: node types that are not installed, missing required inputs, input names a node does not have, links to
an output index that does not exist or has the wrong type, and combo values that are not options (model file
names are skipped: they differ per install). Exit status 1 if any workflow has a problem.
"""
import json
import sys
import urllib.request


def check(g, info):
    probs = []
    for k, v in g.items():
        ct = v["class_type"]
        if ct not in info:
            probs.append(f"{k} {ct}: node not installed")
            continue
        req = info[ct]["input"].get("required", {})
        opt = info[ct]["input"].get("optional", {})
        for name in req:
            if name not in v["inputs"]:
                probs.append(f"{k} {ct}: missing required input '{name}'")
        for name, val in v["inputs"].items():
            spec = req.get(name) or opt.get(name)
            if spec is None:
                probs.append(f"{k} {ct}: has no input '{name}'")
                continue
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0] in g:
                src = g[val[0]]["class_type"]
                if src not in info:
                    continue
                outs = info[src]["output"]
                if val[1] >= len(outs):
                    probs.append(f"{k} {ct}.{name}: links to {src} output {val[1]}, which has {len(outs)} outputs")
                elif isinstance(spec[0], str) and "*" not in (spec[0], outs[val[1]]) and outs[val[1]] != spec[0] \
                        and spec[0] not in ("COMBO",) and not (spec[0] == "FLOAT" and outs[val[1]] == "INT"):
                    names = info[src].get("output_name", outs)
                    probs.append(f"{k} {ct}.{name}: wants {spec[0]}, linked to {src}.{names[val[1]]} ({outs[val[1]]})")
            else:
                choices = spec[0] if isinstance(spec[0], list) else (
                    spec[1].get("options") if len(spec) > 1 and isinstance(spec[1], dict) and spec[0] == "COMBO" else None)
                if choices and isinstance(val, str) and val not in choices \
                        and not val.endswith((".safetensors", ".mp4", ".png", ".jpg")):
                    probs.append(f"{k} {ct}.{name}: '{val}' is not an option")
    return probs


if __name__ == "__main__":
    args = sys.argv[1:]
    url = "http://127.0.0.1:8188"
    if args and args[0] == "--url":
        url, args = args[1], args[2:]
    info = json.load(urllib.request.urlopen(url + "/object_info"))
    bad = 0
    for p in args:
        probs = check(json.load(open(p)), info)
        print(f"{p}: {'ok' if not probs else str(len(probs)) + ' problems'}")
        for x in probs:
            print("   ", x)
        bad += bool(probs)
    sys.exit(1 if bad else 0)
