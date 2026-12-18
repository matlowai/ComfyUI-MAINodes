"""Pytest configuration for ComfyUI-MAINodes.

ComfyUI custom-node packs place a relative-import `__init__.py` in the repo root,
which pytest wraps as a `Package` collector and tries to import as a standalone
top-level `__init__` module during `Package.setup()`. Disabling `Package.setup`
strictly for the pack root lets `pytest tests/...` run cleanly from any checkout
without altering ComfyUI's runtime loader.
"""
from pathlib import Path
import pytest


def pytest_collection_modifyitems(items):
    root = Path(__file__).resolve().parent
    seen = set()
    for item in items:
        cur = item.parent
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if isinstance(cur, pytest.Package) and cur.path.resolve() == root:
                cur.setup = lambda: None
            cur = cur.parent
