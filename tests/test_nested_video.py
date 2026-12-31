"""CPU-only tests for the in-memory VIDEO binding. No Comfy install or model files."""
from copy import copy
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import weakref

import c2pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_credentials as mc
import mai_provenance as saves


class ComponentsVideo:
    def __init__(self, components):
        self.data = components

    def get_components(self):
        # Comfy returns a new component descriptor with references to the same tensors.
        return copy(self.data)


@pytest.fixture
def video(monkeypatch):
    torch = pytest.importorskip("torch")
    path = "comfy_api.latest._input_impl.video_types"
    module = ModuleType(path)
    module.VideoFromComponents = ComponentsVideo
    monkeypatch.setitem(sys.modules, path, module)
    return ComponentsVideo(SimpleNamespace(
        images=torch.zeros((2, 8, 8, 3), device="cpu"),
        alpha=torch.zeros((2, 8, 8), device="cpu"),
        audio={"waveform": torch.zeros((1, 2, 16), device="cpu"), "sample_rate": 48000},
        frame_rate=Fraction(24),
    ))


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    publisher = tmp_path_factory.mktemp("video-publisher")
    saves.issue(publisher, "Synthetic publisher")
    signer_info = c2pa.C2paSignerInfo("es256", (publisher / "chain.pem").read_bytes(),
                                      (publisher / "signing.key").read_bytes(), None)
    definition = {"title": "QA model", "claim_generator_info": [{"name": "QA"}],
                  "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [
                      {"action": "c2pa.created", "digitalSourceType":
                       "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicMedia"}]}}]}
    with c2pa.Signer.from_info(signer_info) as signer, c2pa.Builder(definition) as builder:
        builder.set_no_embed()
        data = builder.sign(signer, mc.MIME, BytesIO(b"synthetic"), BytesIO())
    return mc.verify_model(BytesIO(b"synthetic"), data,
                           credential_sha256=sha256(data).hexdigest(), role="base")


def omitted(video):
    with pytest.raises(ValueError):
        mc.records_for(video)
    assert saves.video_options(video, {})["_records"] is None


@pytest.mark.parametrize("part", ["images", "alpha", "waveform"])
@pytest.mark.parametrize("operation", ["view_edit", "replace"])
def test_component_changes(video, record, part, operation):
    assert mc.attach(video, (record,)) is video
    assert saves.video_options(video, {})["_records"] == (record,)
    assert mc.records_for(copy(video)) == ()
    c = video.data
    tensor = c.audio[part] if part == "waveform" else getattr(c, part)
    if operation == "view_edit":
        tensor[0].add_(1)
    else:
        new = tensor.clone()
        assert new._version == tensor._version
        if part == "waveform":
            c.audio[part] = new
        else:
            setattr(c, part, new)
    omitted(video)


@pytest.mark.parametrize("field", ["frame_rate", "sample_rate", "alpha", "audio"])
def test_component_metadata_or_removal(video, record, field):
    mc.attach(video, [record])
    if field == "sample_rate":
        video.data.audio["sample_rate"] = 44100
    else:
        setattr(video.data, field, Fraction(30) if field == "frame_rate" else None)
    omitted(video)


def test_untrackable_and_missing_channels(video, record):
    torch = pytest.importorskip("torch")
    video.data.alpha = video.data.audio = None
    mc.attach(video, [record])
    assert mc.records_for(video) == (record,)
    with torch.inference_mode():
        opaque = torch.zeros((2, 8, 8), device="cpu")
    video.data.alpha = opaque
    omitted(video)
    omitted(mc.attach(ComponentsVideo(video.data), [record]))


def test_no_strong_tensor_reference(video, record):
    import gc
    old = weakref.ref(video.data.images)
    mc.attach(video, [record])
    video.data.images = video.data.images.clone()
    gc.collect()
    assert old() is None
    omitted(video)


def test_no_unknown_wrapper_decode(video, record):
    class Decoder:
        def get_components(self):
            pytest.fail("must not decode video or access files")

    class Derived(ComponentsVideo):
        get_components = Decoder.get_components

    for wrapper in (Decoder(), Derived(video.data)):
        assert mc.records_for(wrapper) == ()
        mc.attach(wrapper, [record])
        omitted(wrapper)
