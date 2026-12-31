"""Offline model ingredients. Independent of ComfyUI, its registry and media signer.

Trusted application code supplies reviewed public credential pins and the exact
binary streams it loads. Never accept pins, paths or records from workflow JSON.
"""
from dataclasses import dataclass, field
from itertools import islice
from threading import RLock
from hashlib import sha256
import json
import weakref
import sys
from fractions import Fraction

MIME = "application/octet-stream"
MAX_BYTES = 256 * 1024
MAX_COMPONENTS = 16
_ATTRIBUTE = "_model_credentials_v1"
_ROLES = ("base", "adapter", "derivative")
_MISSING = object()
_UNTRACKED = object()
_LOCK = RLock()


@dataclass(frozen=True)
class Ingredient:
    """Opaque result of a load-time check. No asset bytes, path or signing key."""
    credential: bytes
    reference: str
    role: str
    digest: str
    # No extra credential bytes. Reject a constructed or dataclasses.replace'd
    # record that did not pass this module's load-time check.
    _verified: tuple | None = field(default=None, init=False, repr=False, compare=False)


def verify_model(stream, credential, *, credential_sha256, role):
    """Validate a detached manifest against a seekable stream, restoring position.

    The pin identifies an entire reviewed public sidecar, not its adjacent file
    name, embedded publisher string or certificate display name.
    """
    import c2pa
    if type(role) is not str or role not in _ROLES:
        raise ValueError("unsupported component role")
    if type(credential) is not bytes or not 0 < len(credential) <= MAX_BYTES:
        raise ValueError("invalid credential size")
    digest = sha256(credential).hexdigest()
    if type(credential_sha256) is not str or digest != credential_sha256:
        raise ValueError("unapproved credential")
    pos = stream.tell()
    try:
        stream.seek(0)
        settings = {"verify": {"verify_after_reading": True, "verify_trust": False,
                               "remote_manifest_fetch": False, "ocsp_fetch": False}}
        with c2pa.Context.from_dict(settings) as ctx:
            with c2pa.Reader(MIME, stream, credential, context=ctx) as reader:
                if reader.get_validation_state() not in ("Valid", "Trusted"):
                    raise ValueError("model credential validation failed")
                report = json.loads(reader.json())
                manifest = reader.get_active_manifest()
                results = report["validation_results"]
                successes = results["activeManifest"]["success"]
                if not any(x["code"] == "assertion.dataHash.match" for x in successes):
                    raise ValueError("missing model data binding")
                ref = {"title": manifest["title"], "instance_id": manifest["instance_id"],
                       "format": MIME, "relationship": "inputTo",
                       "data_types": [{"type": "c2pa.types.generator"}],
                       "active_manifest": report["active_manifest"],
                       "validation_results": results,
                       "manifest_data": {"format": "application/c2pa", "identifier": digest}}
                record = Ingredient(credential, json.dumps(ref), role, digest)
                object.__setattr__(record, "_verified", (role, digest, record.reference))
                return record
    finally:
        stream.seek(pos)


def _validate(records):
    if type(records) is not tuple or not 0 < len(records) <= MAX_COMPONENTS:
        raise ValueError("invalid ingredient set")
    for item in records:
        if (type(item) is not Ingredient or type(item.role) is not str or item.role not in _ROLES
                or type(item.digest) is not str or type(item.reference) is not str
                or type(item.credential) is not bytes or not 0 < len(item.credential) <= MAX_BYTES
                or item._verified != (item.role, item.digest, item.reference)
                or sha256(item.credential).hexdigest() != item.digest):
            raise ValueError("invalid or unverified model record")


@dataclass(frozen=True, eq=False)
class _Binding:
    owner: weakref.ReferenceType
    records: tuple
    version: object


@dataclass(frozen=True, eq=False)
class _TensorStamp:
    owner: weakref.ReferenceType
    version: int

    def __eq__(self, other):
        # weakref equality can dispatch to tensor equality and read device data.
        # Compare the referents by identity, including when the old tensor died.
        value = self.owner()
        return (type(other) is _TensorStamp and value is not None
                and value is other.owner() and self.version == other.version)


def _component(tensor):
    version = getattr(tensor, "_version", None)
    if type(version) is not int:
        raise ValueError("untracked video component")
    return _TensorStamp(weakref.ref(tensor), version)


def _version(media):
    """Take an O(1) snapshot without importing ComfyUI or accessing media bytes."""
    module = sys.modules.get("comfy_api.latest._input_impl.video_types")
    wrapper = vars(module).get("VideoFromComponents") if module is not None else None
    if type(media) is wrapper:
        try:
            # This exact implementation returns a lightweight dataclass pointing
            # at existing tensors. Other VIDEO implementations may decode files.
            c = wrapper.get_components(media)
            if type(c.frame_rate) not in (Fraction, int):
                return _UNTRACKED
            alpha = None if c.alpha is None else _component(c.alpha)
            audio = None
            if c.audio is not None:
                if type(c.audio) is not dict or type(c.audio.get("sample_rate")) is not int:
                    return _UNTRACKED
                audio = (_component(c.audio["waveform"]), c.audio["sample_rate"])
            return (_component(c.images), alpha, audio, c.frame_rate)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return _UNTRACKED
    if any("get_components" in vars(cls) for cls in type(media).__mro__):
        # File-backed, composite or unknown VIDEO. Never call the accessor.
        return _UNTRACKED
    try:
        version = getattr(media, "_version", _MISSING)
    except RuntimeError:  # inference tensors do not expose a mutation counter
        return _UNTRACKED
    if version is _MISSING or type(version) is int:
        return version
    return _UNTRACKED


def attach(media, ingredients):
    """Bind once to the original object. The producer must keep its contents immutable.

    Call the saver's own module. A conflicting attachment invalidates both
    branches. A caller catching ValueError can still save with an omission warning.
    """
    with _LOCK:
        try:
            owner = weakref.ref(media)
        except TypeError as exc:
            raise ValueError("media does not support weak references") from exc
        try:
            records = tuple(islice(ingredients, MAX_COMPONENTS + 1))
            _validate(records)
            existing = records_for(media)
            if existing:
                if records != existing:
                    raise ValueError("conflicting model records on shared media")
                return media
            setattr(media, _ATTRIBUTE, _Binding(owner, records, _version(media)))
        except (AttributeError, TypeError, ValueError) as exc:
            # Prevent a failed rebind leaving another branch's attribution live.
            try:
                setattr(media, _ATTRIBUTE, None)
            except (AttributeError, TypeError):
                pass
            raise ValueError("cannot bind model records") from exc
    return media


def records_for(media):
    """Copies have no claim. Malformed, stale or untrackable records signal omission."""
    with _LOCK:
        binding = getattr(media, _ATTRIBUTE, _MISSING)
        if binding is _MISSING:
            return ()
        if type(binding) is not _Binding or type(binding.owner) is not weakref.ReferenceType:
            raise ValueError("invalid model binding")
        if binding.owner() is not media:
            return ()
        if binding.version is _UNTRACKED or _version(media) != binding.version:
            raise ValueError("model binding no longer reliable")
        _validate(binding.records)
        return binding.records


def prepare(records):
    """Build input references without access to the original models or any keys."""
    _validate(records)
    refs, uses, resources = {}, [], {}
    for record in records:
        ref = json.loads(record.reference)
        label = ref["active_manifest"]
        if (not isinstance(label, str) or not label
                or ref.get("relationship") != "inputTo" or ref.get("format") != MIME
                or ref.get("manifest_data") != {"format": "application/c2pa", "identifier": record.digest}):
            raise ValueError("inconsistent model reference")
        if label in refs and refs[label]["manifest_data"] != ref["manifest_data"]:
            raise ValueError("conflicting model credentials")
        refs[label] = ref
        resources[record.digest] = record.credential
        uses.append({"role": record.role, "manifest": label})
    return list(refs.values()), resources, uses
