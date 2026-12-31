"""Offline evidence binding controls. All credentials and media are synthetic."""
from copy import copy
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import importlib.util
from itertools import repeat
import json
from pathlib import Path
import sys
import weakref

import c2pa
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_credentials as mc
import mai_provenance as saves


class Media:
    pass


@pytest.fixture
def record(tmp_path, monkeypatch):
    assert saves.model_credentials is mc
    folder = tmp_path / "publisher"
    signer_dir = tmp_path / "operator"
    saves.issue(folder, "QA publisher")
    saves.issue(signer_dir, "QA operator")
    monkeypatch.setenv("MAI_C2PA_CERT", str(signer_dir / "chain.pem"))
    monkeypatch.setenv("MAI_C2PA_KEY", str(signer_dir / "signing.key"))
    info = c2pa.C2paSignerInfo("es256", (folder / "chain.pem").read_bytes(),
                               (folder / "signing.key").read_bytes(), None)
    data = {"title": "Fixture", "claim_generator_info": [{"name": "Local QA"}],
            "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [
                {"action": "c2pa.created", "digitalSourceType":
                 "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicMedia"}]}}]}
    with c2pa.Signer.from_info(info) as signer, c2pa.Builder(data) as builder:
        builder.set_no_embed()
        credential = builder.sign(signer, mc.MIME, BytesIO(b"fixture"), BytesIO())
    return mc.verify_model(BytesIO(b"fixture"), credential,
                           credential_sha256=sha256(credential).hexdigest(), role="base")


def saved(media, *, omitted=False):
    stream = BytesIO()
    Image.new("RGB", (8, 8)).save(stream, "PNG")
    options = saves.media_options(media, {"provider": "QA", "system_version": "QA v1"})
    signed, status = saves.sign_buffer(stream, ".png", **options)
    assert status["signed"]
    assert status.get("ingredients_omitted", False) is omitted
    with c2pa.Reader("image/png", signed) as reader:
        assert reader.get_validation_state() in ("Valid", "Trusted")
        manifest = reader.get_active_manifest()
        data = next(a["data"] for a in manifest["assertions"] if a["label"] == saves._LABEL)
        if omitted:
            assert not manifest.get("ingredients") and "reported_inputs" not in data
        return data.get("reported_inputs", [])


def test_invalid_records_still_allow_signed_media(record):
    ref = json.loads(record.reference)
    bad = (
        replace(record, role="INVALID"),
        replace(record, role="adapter"),
        replace(record, reference="bad json"),
        replace(record, reference=json.dumps(dict(ref, title="unexpected"))),
        replace(record, reference=json.dumps(dict(ref, active_manifest="other"))),
        replace(record, digest="0" * 64),
        replace(record, credential=b"fake", digest=sha256(b"fake").hexdigest()),
        mc.Ingredient(record.credential, record.reference, record.role, record.digest),
        None, {"role": "base"},
    )
    for invalid in bad:
        with pytest.raises(ValueError):
            mc.prepare((record, invalid))
        media = Media()
        with pytest.raises(ValueError):
            mc.attach(media, [invalid])
        with pytest.raises(ValueError):
            mc.records_for(media)
        assert not saved(media, omitted=True)


def test_empty_broken_and_excessive_sets(record):
    assert mc.records_for(Media()) == ()
    for payload in (None, [], repeat(record)):
        with pytest.raises(ValueError):
            mc.attach(Media(), payload)
    for binding in (None, 1, (None, (record,)), (weakref.ref(record), None)):
        m = Media()
        setattr(m, mc._ATTRIBUTE, binding)
        with pytest.raises(ValueError):
            mc.records_for(m)
        assert not saved(m, omitted=True)


def test_shared_alias_conflict_does_not_relabel(record):
    media = mc.attach(Media(), [record])
    alias = media
    assert mc.attach(alias, (record,)) is media
    assert len(saved(media)) == 1
    with pytest.raises(ValueError):
        mc.attach(alias, [record, record])
    for branch in (alias, media):
        with pytest.raises(ValueError):
            mc.records_for(branch)
        assert not saved(branch, omitted=True)


def test_fresh_copy_does_not_inherit_original_or_mutate_it(record):
    original = mc.attach(Media(), (record,) * mc.MAX_COMPONENTS)
    derivative = copy(original)
    assert mc.records_for(derivative) == ()
    assert not saved(derivative)
    assert mc.attach(derivative, [record]) is derivative
    assert len(saved(derivative)) == 1
    assert len(saved(original)) == mc.MAX_COMPONENTS
    assert len(mc.prepare(mc.records_for(original))[0]) == 1


def test_mutation_and_views(record):
    torch = pytest.importorskip("torch")
    media = torch.zeros(2, 8, 8, 3, device="cpu")
    assert mc.attach(media, [record]) is media
    assert len(saved(media)) == 1
    for unrelated in (media.clone(), copy(media), media[:]):
        assert mc.records_for(unrelated) == ()
    media[0].add_(1)
    with pytest.raises(ValueError):
        mc.records_for(media)
    assert not saved(media, omitted=True)
    with torch.inference_mode():
        inference = mc.attach(torch.zeros(1, device="cpu"), [record])
        assert not saved(inference, omitted=True)


def test_mixed_imports_require_one_saver_identity(record):
    spec = importlib.util.spec_from_file_location("_qa_distinct_mc", mc.__file__)
    other = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = other
    try:
        spec.loader.exec_module(other)
        foreign = other.verify_model(BytesIO(b"fixture"), record.credential,
                                     credential_sha256=record.digest, role="base")
        media = Media()
        with pytest.raises(ValueError):
            mc.attach(media, (foreign,))
        assert not saved(media, omitted=True)
        assert not saved(other.attach(Media(), [foreign]), omitted=True)
    finally:
        del sys.modules[spec.name]
