"""Synthetic detached C2PA inputs. No model downloads, real keys or GPU required."""
from copy import copy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import c2pa
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mai_provenance as saves
import model_credentials as mc


class Media:
    pass


@pytest.fixture
def release(tmp_path, monkeypatch):
    folder = tmp_path / "publisher"
    saves.issue(folder, "Fixture publisher")
    # An installation name is never evidence for the system provider.
    owner = tmp_path / "operator"
    saves.issue(owner, "MATLOWAI")
    monkeypatch.setenv("MAI_C2PA_CERT", str(owner / "chain.pem"))
    monkeypatch.setenv("MAI_C2PA_KEY", str(owner / "signing.key"))

    def make(title, role):
        asset = BytesIO(title.encode())
        manifest = {"title": title, "claim_generator_info": [{"name": "Test publisher"}],
                    "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [
                        {"action": "c2pa.created", "digitalSourceType":
                         "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicMedia"}]}}]}
        info = c2pa.C2paSignerInfo("es256", (folder / "chain.pem").read_bytes(),
                                   (folder / "signing.key").read_bytes(), None)
        with c2pa.Signer.from_info(info) as signer, c2pa.Builder(manifest) as builder:
            builder.set_no_embed()
            credential = builder.sign(signer, mc.MIME, asset, BytesIO())
        asset.seek(1)
        result = mc.verify_model(asset, credential, credential_sha256=sha256(credential).hexdigest(), role=role)
        assert asset.tell() == 1
        return result
    return make


def render(media, **options):
    buf = BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    signed, status = saves.sign_buffer(buf, ".png", **saves.media_options(media, options))
    assert status["signed"]
    with c2pa.Reader("image/png", signed) as reader:
        assert reader.get_validation_state() in ("Valid", "Trusted")
        active = reader.get_active_manifest()
        fields = next(a["data"] for a in active["assertions"] if a["label"] == saves._LABEL)
        return fields, json.loads(reader.json()), status


def test_multiple_models_and_branch_isolation(release):
    base = release("Base v2", "base")
    adapter = release("Adapter", "adapter")
    other = release("Second", "adapter")
    video = mc.attach(Media(), (base, adapter, other, adapter))
    fields, report, status = render(video)
    assert len(report["manifests"]) == 4
    assert [r["role"] for r in fields["reported_inputs"]] == ["base", "adapter", "adapter", "adapter"]
    assert fields["provider"] == fields["provider_source"] == "unknown"
    assert "ingredients_omitted" not in status
    assert not mc.records_for(copy(video))
    fields, report, _ = render(Media(), provider="Studio", system_version="Release v2")
    assert "reported_inputs" not in fields and len(report["manifests"]) == 1
    assert fields["provider"] == "Studio" and fields["provider_source"] == "declared"


def test_unapproved_or_wrong_asset(release):
    item = release("Original", "base")
    for data, pin in [(b"Original", "0" * 64), (b"Modified", item.digest)]:
        with pytest.raises(ValueError):
            mc.verify_model(BytesIO(data), item.credential, credential_sha256=pin, role="base")


def test_optional_ingredient_failure(release):
    media = mc.attach(Media(), [release("Base", "base")])
    with patch.object(c2pa.Builder, "add_resource", side_effect=ValueError):
        fields, report, status = render(media)
    assert status["ingredients_omitted"]
    assert len(report["manifests"]) == 1 and "reported_inputs" not in fields
    with patch.object(mc, "records_for", side_effect=ValueError):
        assert render(media)[2]["ingredients_omitted"]
