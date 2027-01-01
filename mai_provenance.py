"""Local, offline Content Credentials. Never send media or prompts to a service."""
import datetime as dt
import errno
import stat
from contextlib import contextmanager
import functools
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import uuid

if __package__:
    from . import model_credentials
else:
    import model_credentials

_LOCK = threading.Lock()
_FORMATS = {".mp4": "video/mp4", ".mov": "video/quicktime", ".png": "image/png",
            ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".jpg": "image/jpeg", ".webp": "image/webp"}
_LABEL = "ai.matlowai.provenance"
_LOG = logging.getLogger(__name__)


def _exclusive(path, data):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def issue(directory, name="Local media signer"):
    """Issue once. Discard the root's private key. Never regenerate a partial pair."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization as ser
    from cryptography.hazmat.primitives.asymmetric import ec

    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or (os.name != "nt" and
            (directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077)):
        raise PermissionError("private signing directory required")
    keyfile, chain = directory / "signing.key", directory / "chain.pem"
    if any(os.path.lexists(x) for x in (keyfile, chain, directory / "public.crt")):
        raise FileExistsError("existing credential")
    now = dt.datetime.now(dt.timezone.utc)
    root = ec.generate_private_key(ec.SECP256R1())
    key = ec.generate_private_key(ec.SECP256R1())

    def certificate(cn, subject_key, ca):
        identity = x509.Name([x509.NameAttribute(x509.NameOID.ORGANIZATION_NAME, cn),
                              x509.NameAttribute(x509.NameOID.COMMON_NAME, cn)])
        builder = (x509.CertificateBuilder().subject_name(identity)
                   .issuer_name(identity if ca else issuer.subject)
                   .public_key(subject_key.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now - dt.timedelta(minutes=5))
                   .not_valid_after(now + dt.timedelta(days=3650 if ca else 1825))
                   .add_extension(x509.BasicConstraints(ca, 0 if ca else None), True)
                   .add_extension(x509.KeyUsage(not ca, False, False, False, False, ca, ca, False, False), True)
                   .add_extension(x509.SubjectKeyIdentifier.from_public_key(subject_key.public_key()), False)
                   .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(root.public_key()), False))
        if not ca:
            builder = builder.add_extension(x509.ExtendedKeyUsage([
                x509.ObjectIdentifier("1.3.6.1.4.1.62558.2.1"),
                x509.ExtendedKeyUsageOID.EMAIL_PROTECTION]), False)
        return builder.sign(root, hashes.SHA256())

    issuer = certificate(name + " local root", root, True)
    leaf = certificate(name, key, False)
    pem = leaf.public_bytes(ser.Encoding.PEM)
    _exclusive(keyfile, key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
    _exclusive(chain, pem + issuer.public_bytes(ser.Encoding.PEM))
    _exclusive(directory / "public.crt", pem)
    return leaf.fingerprint(hashes.SHA256()).hex().upper()


def credentials():
    cert, key = os.getenv("MAI_C2PA_CERT"), os.getenv("MAI_C2PA_KEY")
    if cert or key:
        if not (cert and key):
            raise ValueError("set both credential paths")
        return Path(cert).read_bytes(), Path(key).read_bytes()
    import hashlib
    install = hashlib.sha256(os.fsencode(Path(__file__).resolve().parent)).hexdigest()[:20]
    directory = Path.home() / ".config" / "mai-signing" / install
    # Keep automatic credentials outside the node tree and all ComfyUI exports.
    import sys
    roots = [Path(__file__).resolve().parent]
    folders = sys.modules.get("folder_paths")
    if folders and hasattr(folders, "get_output_directory"):
        roots.append(Path(folders.get_output_directory()).resolve())
    if any(directory.resolve().is_relative_to(root) for root in roots):
        raise PermissionError("unsafe default signing directory")
    with _LOCK:
        if not directory.exists():
            # A completed directory wins even when multiple server processes
            # sign for the first time. Never replace a partial credential set.
            directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".issue-") as tmp:
                issue(tmp)
                try:
                    os.rename(tmp, directory)
                except OSError:
                    if not directory.exists():
                        raise
        cert, key = directory / "chain.pem", directory / "signing.key"
        for path in (directory, cert, key):
            if path.is_symlink() or (os.name != "nt" and
                    (path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077)):
                raise PermissionError("insecure credential")
        return cert.read_bytes(), key.read_bytes()


def _name(value):
    if isinstance(value, str) and re.fullmatch(r"[\w .()+,\-]{1,250}", value) and value.strip():
        return value.strip()
    return "unknown"


_BASE_FIELDS = {"UNETLoader": "unet_name", "CheckpointLoaderSimple": "ckpt_name",
                "CheckpointLoader|pysssss": "ckpt_name", "MOSSImageUNETLoader": "unet_name",
                "MAINodes_H3E8E2M1Loader": "unet_name", "MAINodes_H3AlphaV03Loader": "unet_name",
                "MAIRenderPreset": "model"}
_POWER = "Power Lora Loader (rgthree)"
_STACK = "Lora Loader Stack (rgthree)"
_DUAL = {"LoraLoader", "LoraLoaderBypass", "LoraLoader|pysssss", _POWER, _STACK}
_MODEL = {"LoraLoaderModelOnly", "LoraLoaderBypassModelOnly", "H3LoraStack"}
_COMPARE = {"MAIVideoCompare", "MAISeedHunter"}


def _edge(value):
    return (isinstance(value, list) and len(value) == 2 and type(value[0]) in (int, str)
            and type(value[1]) is int and value[1] >= 0)


def _branch(inputs, graph):
    choice, names = inputs.get("branch"), inputs.get("branch_names")
    if _edge(choice):
        node = graph.get(str(choice[0]), {})
        source = (node.get("class_type"), choice[1])
        field = {("CustomCombo", 0): "choice", ("MAIRenderPreset", 4): "conditioning"}.get(source)
        choice = node.get("inputs", {}).get(field) if field else None
    if isinstance(names, dict):
        names = names.get("__value__")
    if isinstance(choice, str) and isinstance(names, list) and names.count(choice) == 1:
        return inputs.get("autogrow.branch" + str(names.index(choice)))
    return None


def upstream(prompt, node_id, socket=None):
    """Scope labels and sidecars to one output. Never retain unselected edges."""
    start = str(node_id)
    if not isinstance(prompt, dict) or start not in prompt or len(prompt) > 10000:
        return {}
    result = {}
    stack = [start]
    while stack:
        key = stack.pop()
        if key in result:
            continue
        node = prompt.get(key)
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            return {}
        inputs = node["inputs"]
        kind = node.get("class_type", "")
        if not isinstance(kind, str):
            return {}
        if key == start and socket:
            inputs = {socket: inputs.get(socket)}
        elif kind in ("ComfySwitchNode", "SwitchNode"):
            select = inputs.get("switch")
            if type(select) is not bool:
                return {}
            selected = "on_true" if select else "on_false"
            if not _edge(inputs.get(selected)):
                return {}
            inputs = {"switch": select, selected: inputs[selected]}
        elif kind == "BranchNode":
            try:
                selected = _branch(inputs, prompt)
            except (TypeError, AttributeError):
                return {}
            if not _edge(selected):
                return {}
            # Retain a literal selector so a second scoped walk gives the same result.
            inputs = {"branch": "chosen", "branch_names": ["chosen"], "autogrow.branch0": selected}
        elif "switch" in kind.lower() or (kind in _COMPARE and key != start):
            return {}
        result[key] = node if inputs is node["inputs"] else {**node, "inputs": inputs}
        for value in inputs.values():
            if _edge(value):
                stack.append(str(value[0]))
    return result


def _label(raw):
    label = _name(raw.replace(chr(92), "/").rsplit("/", 1)[-1]) if isinstance(raw, str) else "unknown"
    if label in ("unknown", ".", "..") or re.search(r"hf_[a-zA-Z0-9]{20,}|PRIVATE KEY", label):
        raise ValueError("unresolved model label")
    return label


def _enabled(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("conditional strength")
    return value != 0


def _slots(kind, x, port):
    """Yield ordered occurrences for the specific MODEL or CLIP output consumed."""
    if x.get("enabled", True) is False or x.get("bypass", False) is True:
        return
    if x.get("enabled", True) is not True or x.get("bypass", False) is not False:
        raise ValueError("conditional adapter")
    if kind == _POWER:
        if not _edge(x.get("model")):
            raise ValueError("missing Power model")
        for field, row in x.items():
            if not field.lower().startswith("lora_"):
                continue
            if not isinstance(row, dict) or type(row.get("on")) is not bool:
                raise ValueError("conditional Power slot")
            if row["on"]:
                strength = row.get("strengthTwo") if port else None
                yield field, row.get("lora"), row.get("strength") if strength is None else strength
    elif kind in (_STACK, "H3LoraStack"):
        for i in range(1, 5):
            slot = f"{i:02}" if kind == _STACK else str(i)
            name = x.get("lora_" + slot)
            if name not in (None, "", "None"):
                yield slot, name, x.get("strength_" + slot)
    elif kind == "MAIRenderPreset":
        if x.get("lora") not in (None, "", "none"):
            yield "preset", x["lora"], x.get("lora_strength")
    else:
        yield "slot", x.get("lora_name"), x.get("strength_clip" if port else "strength_model")


def system_name(prompt, node_id, supplied=""):
    """Conservative configuration label. No file reads or runtime identity claims."""
    if supplied:
        return _name(supplied)
    bases, labels, visited, active = {}, {}, {}, set()

    def visit(key, port):
        state = (key, port)
        if state in visited:
            return visited[state]
        if key in active or len(active) >= 128 or len(visited) >= 20000:
            raise ValueError("ambiguous graph")
        active.add(key)
        node = graph[key]
        kind, x = node["class_type"], node["inputs"]
        paths = {}

        def follow(edge):
            if not _edge(edge):
                raise ValueError("invalid edge")
            for target, path in visit(str(edge[0]), edge[1]).items():
                if paths.setdefault(target, path) != path:
                    raise ValueError("different contributing branches")

        if kind in _BASE_FIELDS:
            if port == 0 or (port == 1 and kind.startswith("Checkpoint")):
                bases[key] = _label(x.get(_BASE_FIELDS[kind]))
                paths[port] = ()
        elif kind in _DUAL or kind in _MODEL:
            if port in ((0, 1) if kind in _DUAL else (0,)):
                follow(x.get("clip" if port else "model"))
                paths.setdefault(port, ())
        elif "lora" in kind.lower() or "unetloader" in kind.lower() or "checkpointloader" in kind.lower():
            raise ValueError("unsupported loader")
        else:
            if kind in _COMPARE and sum(_edge(v) for v in x.values()) != 1:
                raise ValueError("ambiguous output")
            for value in x.values():
                if _edge(value):
                    follow(value)

        if port in paths and (kind in _DUAL or kind in _MODEL or kind == "MAIRenderPreset"):
            for slot, raw, strength in _slots(kind, x, port):
                # Retain a common ordering for model-only and CLIP-only rows
                # in a dual loader. Only active targets supply a label.
                occurrence = (key, slot)
                if _enabled(strength):
                    labels[occurrence] = _label(raw)
                paths[port] += (occurrence,)
        active.remove(key)
        visited[state] = paths
        return paths

    try:
        graph = upstream(prompt, node_id)
        paths = visit(str(node_id), 0)
        if len(bases) != 1 or 0 not in paths:
            return "unknown"
        # A single display label cannot express incompatible stage/target orders.
        # Share one occurrence across fan-out while retaining repeated applications.
        order = max(paths.values(), key=len)
        for path in paths.values():
            slots = set(path)
            if tuple(item for item in order if item in slots) != path:
                return "unknown"
        return " + ".join([*bases.values(), *(labels[item] for item in order if item in labels)])
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError):
        return "unknown"


_PART_FIELDS = {**{kind: ("base", field) for kind, field in _BASE_FIELDS.items()},
                "UnetLoaderGGUF": ("base", "unet_name"),
                "CLIPLoader": ("text_encoder", "clip_name"), "VAELoader": ("vae", "vae_name")}
_NONE = (None, "", "None", "none", "(native_base)")
_MODEL_FILE = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth")


@functools.lru_cache(1)
def _registry():
    try:
        with open(Path(__file__).with_name("model_registry.json"), encoding="utf-8") as f:
            return json.load(f)["files"]
    except (OSError, ValueError, KeyError):
        _LOG.warning("MAI disclosure: model_registry.json is missing. Parts are listed without where they were published.")
        return {}


def _node_parts(kind, x):
    """Yield (role, file, strength) for one node. Strength 0 means the part is not used."""
    if kind in _PART_FIELDS:
        role, field = _PART_FIELDS[kind]
        yield role, x.get(field), 1
    if kind == "MAGI2LoadModel" and isinstance(x.get("model"), str):
        yield "base", "MAGI-2 " + x["model"], 1  # the pack's own name for a build, not a file name
    if kind in _DUAL or kind in _MODEL or kind == "MAIRenderPreset":
        for port in (0, 1) if kind in _DUAL else (0,):
            for _, raw, strength in _slots(kind, x, port):
                yield "adapter", raw, strength
    elif kind == "MAINodes_H3CrystalLoRAStack":
        yield "adapter", x.get("lora_name"), x.get("strength") if x.get("enabled", True) else 0
    elif kind == "MAIDialTurboUnclamp":
        yield "adapter", x.get("lora_name"), x.get("strength")
        yield "adapter", x.get("graft_lora_name"), x.get("graft_strength", 0)
    elif kind == "MAIDialBasinRack":
        yield "dial", x.get("basin_file"), x.get("strength")
    elif kind == "MAIDialRack":
        rows = [row for row in json.loads(x.get("rack") or "[]") if row.get("on")]
        for row in [row for row in rows if row.get("solo")] or rows:
            yield "dial", row.get("dial"), row.get("strength", 0)


def part_chain(prompt, node_id, public_only=False):
    """(parts, complete): the model files this output's graph names, and where each was published if the registry knows.

    A set of parts, not an order, so passes with different LoRAs are fine. Read from the graph only: it says what was
    configured, not what ran. public_only withholds file names the public registry does not already list.
    """
    graph = upstream(prompt, node_id)
    parts, complete = {}, bool(graph)
    for node in graph.values():
        kind, x = node["class_type"], node["inputs"]
        try:
            found = list(_node_parts(kind, x))
            for role, raw, strength in found:
                if raw in _NONE or not _enabled(strength):
                    continue
                label = _label(raw)
                repo = _registry().get(label)
                if public_only and not repo:
                    label = "withheld"
                parts[role, label] = {"role": role, "file": label, **({"published_at": repo, "matched_by": "file name"} if repo else {})}
        except (ValueError, TypeError, AttributeError):
            complete = False
            continue
        known = kind in _PART_FIELDS or found or kind in ("MAINodes_H3ApplyLoRAStack", "MAIDialRack")
        if not known and ("lora" in kind.lower() or "unetloader" in kind.lower() or "checkpointloader" in kind.lower()
                          or any(isinstance(v, str) and v.lower().endswith(_MODEL_FILE) for v in x.values())):
            complete = False
    order = ("base", "adapter", "dial", "text_encoder", "vae")
    chain = sorted(parts.values(), key=lambda part: order.index(part["role"]))
    return chain[:32], complete and len(chain) <= 32


def _chain_name(chain, complete):
    """A system label for graphs whose passes use different LoRAs, which system_name leaves unknown."""
    base = [part["file"] for part in chain if part["role"] == "base"]
    if not complete or len(base) != 1:
        return "unknown"
    return _name(" + ".join(base + [part["file"] for part in chain if part["role"] == "adapter"]))


def video_options(video, options):
    """Carry actual executed RelayVSR output through VIDEO pass-through nodes."""
    options = media_options(video, options)
    if options.get("ai_action") == PASS_THROUGH:
        return options
    actual = getattr(video, "_mai_relay_system", None)
    if actual:
        if not options.get("system_version"):
            options["system_version"] = actual
        if options.get("ai_action", "auto") == "auto":
            options["ai_action"] = "altered"
    return options


def public_notes(notes):
    if not isinstance(notes, str) or re.search(r"(?:[/\\]|PRIVATE KEY|hf_[A-Za-z0-9]{20,})", notes):
        return "[omitted]"
    return notes


WORKFLOW_HELP = ("Embed the ComfyUI prompt, workflow and extra tags in the saved file. "
                 "Off leaves C2PA signing and separate sidecars unchanged. "
                 "Global and Snap privacy settings take precedence.")


def workflow_option():
    return ("BOOLEAN", {"default": True, "tooltip": WORKFLOW_HELP})


class _NoWorkflowTags(dict):
    """Suppress inherited ComfyUI tags during core VIDEO remux and transcode.

    Core copies each source key unless the caller overrides it, then serializes
    the caller's items. Shadow all source keys without emitting replacement
    tags. Extra workflow data can have arbitrary names.
    """
    def __contains__(self, key):
        return True


def video_metadata(encoding, embed_workflow):
    if not embed_workflow or not metadata_enabled():
        # encoding is local to this save. Never mutate the prompt or input media.
        encoding["metadata"] = _NoWorkflowTags()


def metadata_enabled():
    try:
        from comfy.cli_args import args
        return not args.disable_metadata
    except ImportError:
        return True


PASS_THROUGH = "non_generative (no new signature or AI disclosure)"
ACTIONS = ("auto", "generated", "altered", PASS_THROUGH)
ACTION_HELP = ("Auto assumes generated unless a RelayVSR export is recognized. It does not detect AI use. "
               "Choose altered for other generative edits. For pass-through or ordinary transcodes, "
               "non_generative skips signing and adds no AI disclosure. Re-encoding may remove existing credentials.")


SIGNING = ("on", "off: I accept responsibility for labelling")
SIGNING_HELP = ("On signs the file with C2PA Content Credentials and marks it as made or altered with AI. Off saves it without that label, "
                "in any format. It is your responsibility to determine whether you need the label, whether the embedded ComfyUI workflow is "
                "enough, or whether nothing is needed in your jurisdiction. Consult your own counsel.")
CANNOT_SIGN = ("webm", "mkv", "opus")


def signing_option():
    """Last input of a save node, so values stored by older workflows keep their places."""
    return (list(SIGNING), {"default": SIGNING[0], "tooltip": SIGNING_HELP})


def signing_problem(file_format, signing, ai_action=None):
    """Why this choice would leave a file unlabelled by accident, or True. For a node's check before anything renders."""
    if signing not in (None, *SIGNING):
        return f"signing must be one of {SIGNING}"
    if file_format in CANNOT_SIGN and signing in (None, SIGNING[0]) and ai_action != PASS_THROUGH:
        good = "FLAC, MP3 or WAV" if file_format == "opus" else "MP4 (it can hold AV1) or MOV"
        return f"{file_format} files cannot be signed yet. Choose {good}, or turn signing off on this node."
    return True


def options():
    return {"provider": ("STRING", {"default": "", "tooltip": "Who provides the AI system this came from: fill it in if you run it for other people. Blank means unknown."}),
            "system_version": ("STRING", {"default": "", "tooltip": "Public model name and version, including adapters"}),
            "ai_action": (list(ACTIONS), {"tooltip": ACTION_HELP})}


def media_options(media, options):
    """Only a cooperating loader or output bridge can supply model evidence."""
    result = dict(options)
    if result.get("ai_action") == PASS_THROUGH:
        return result
    try:
        attached = model_credentials.records_for(media)
        if attached:
            result["_records"] = attached
    except Exception:
        # Keep the render and show a partial disclosure warning.
        result["_records"] = None
    return result


def _sign(src, dst, suffix, *, _records=(), **kwargs):
    if _records != ():
        try:
            parts = model_credentials.prepare(_records)
            return _sign_once(src, dst, suffix, parts=parts, **kwargs)
        except Exception as exc:
            _LOG.warning("Model credentials omitted (%s). Retrying media signature only.",
                         type(exc).__name__)
            src.seek(0)
            dst.seek(0)
            dst.truncate(0)
            status = _sign_once(src, dst, suffix, **kwargs)
            status["ingredients_omitted"] = True
            return status
    return _sign_once(src, dst, suffix, **kwargs)


def _sign_once(src, dst, suffix, provider="", system_version="", ai_action="auto",
          prompt=None, node_id=None, warn_unknown=True, parts=None):
    import c2pa
    mime = _FORMATS[suffix]
    system = system_name(prompt, node_id, system_version)
    chain, complete = part_chain(prompt, node_id, public_only=bool(system_version))
    from_chain = system == "unknown" and not system_version
    if from_chain:
        system = _chain_name(chain, complete)
    if warn_unknown and system == "unknown":
        _LOG.warning("MAI disclosure: generation system/version unknown. Supply system_version.")
    if ai_action == "auto":
        ai_action = "generated"
    if ai_action not in ("generated", "altered"):
        raise ValueError("unknown action")
    created = ai_action == "generated"
    cert, key = credentials()
    fields = {"provider": _name(provider), "system": system, "action": ai_action,
              "time": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
              "id": str(uuid.uuid4())}
    fields["provider_source"] = "declared" if fields["provider"] != "unknown" else "unknown"
    fields["system_source"] = ("unknown" if system == "unknown" else
                               "supplied" if system_version else "workflow_parts" if from_chain else "workflow_labels")
    if chain:
        fields["parts"], fields["parts_complete"] = chain, complete
    if warn_unknown and provider and fields["provider"] == "unknown":
        _LOG.warning("MAI disclosure: supplied provider was not usable. Recorded unknown.")
    source = "trainedAlgorithmicMedia" if created else "compositeWithTrainedAlgorithmicMedia"
    action = {"action": "c2pa.created", "when": fields["time"],
              "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/" + source}
    actions = [action]
    if not created:
        actions.append({"action": "c2pa.edited", "when": fields["time"],
                        "digitalSourceType": action["digitalSourceType"]})
    manifest = {"claim_generator_info": [{"name": "ComfyUI MAINodes"}],
                "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": actions}},
                               {"label": _LABEL, "data": fields}]}
    resources = {}
    if parts:
        manifest["ingredients"], resources, fields["reported_inputs"] = parts
    info = c2pa.C2paSignerInfo("es256", cert, key, None)
    settings = {"verify": {"verify_after_reading": True, "verify_trust": False,
                           "remote_manifest_fetch": False, "ocsp_fetch": False},
                "builder": {"thumbnail": {"enabled": False}}}
    with c2pa.Context.from_dict(settings) as ctx:
        with c2pa.Signer.from_info(info) as signer, c2pa.Builder(manifest, context=ctx) as builder:
            for digest, credential in resources.items():
                builder.add_resource(digest, io.BytesIO(credential))
            builder.sign(signer, mime, src, dst)
        dst.seek(0)
        with c2pa.Reader(mime, dst, context=ctx) as reader:
            active = reader.get_active_manifest()
            if parts:
                expected = {item["active_manifest"] for item in manifest["ingredients"]}
                actual = {item.get("active_manifest") for item in active.get("ingredients", [])
                          if item.get("relationship") == "inputTo"}
                if actual != expected or not expected.issubset(json.loads(reader.json())["manifests"]):
                    raise ValueError("incomplete model ingredients")
            if reader.get_validation_state() not in ("Valid", "Trusted") or not any(
                    a["label"] == _LABEL and a["data"] == fields for a in active["assertions"]):
                raise ValueError("C2PA verification failed")
    dst.seek(0)
    return {"signed": True, "id": fields["id"], "action": ai_action,
            "unknown": [k for k in ("provider", "system") if fields[k] == "unknown"]}


def _failure(exc, suffix):
    reason = "unsupported container" if suffix not in _FORMATS else type(exc).__name__
    hint = " Install MAINodes requirements.txt in ComfyUI’s Python environment and restart." if reason == "ModuleNotFoundError" else ""
    _LOG.warning("MAI signing failed (%s). Output is UNSIGNED. Render retained.%s", reason, hint)
    return {"signed": False, "reason": reason}


def _skipped():
    # The encoded bytes may already carry credentials. Do not classify or rewrite them.
    reason = "Non-generative export selected. No new signature or AI disclosure."
    _LOG.debug(reason)
    return {"signed": False, "skipped": True, "action": "non_generative", "reason": reason}


def _turned_off(kwargs):
    """Take the switch out of the signer's options. A status when signing is off, else None."""
    if kwargs.pop("signing", SIGNING[0]) != SIGNING[1]:
        return None
    return {"signed": False, "skipped": True, "action": "signing_off", "reason": "Signing was turned off for this save. The file has no AI label."}


def sign_buffer(buf, suffix, **kwargs):
    """Vault plaintext stays in memory."""
    try:
        buf.seek(0)
        if off := _turned_off(kwargs):
            return buf, off
        if kwargs.get("ai_action") == PASS_THROUGH:
            return buf, _skipped()
        dst = io.BytesIO()
        return dst, _sign(buf, dst, suffix, **kwargs)
    except Exception as exc:
        buf.seek(0)
        return buf, _failure(exc, suffix)


def _access(src, dest):
    """Preserve group, mode and the effective POSIX ACL before publication."""
    info = os.fstat(src.fileno())
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected regular file")
    if os.name != "nt":
        fd = dest.fileno()
        other = os.fstat(fd)
        if other.st_uid != info.st_uid:
            raise PermissionError("different file owner")
        if other.st_gid != info.st_gid:
            os.fchown(fd, -1, info.st_gid)
        os.fchmod(fd, stat.S_IMODE(info.st_mode) & 0o777)
        if hasattr(os, "listxattr"):
            acl = "system.posix_acl_access"
            if acl in os.listxattr(src.fileno()):
                os.setxattr(fd, acl, os.getxattr(src.fileno(), acl))
            elif acl in os.listxattr(fd):
                os.removexattr(fd, acl)
        if (os.fstat(fd).st_mode ^ info.st_mode) & 0o777:
            raise PermissionError("access mode differs")
    return info


def record_failure(path, result):
    path = Path(path)
    try:
        with path.with_suffix(path.suffix + ".provenance.json").open("x", encoding="utf-8") as f:
            json.dump(result, f)
    except OSError:
        result["sidecar_error"] = True
        _LOG.warning("Cannot record provenance status beside output")


def sign_file(path, *, sidecar=True, **kwargs):
    """Keep the original until the signed sibling passes local validation."""
    path = Path(path)
    off = _turned_off(kwargs)
    if off or kwargs.get("ai_action") == PASS_THROUGH:
        result = off or _skipped()
        if sidecar and not off:
            record_failure(path, result)
        return result
    suffix = path.suffix.lower()
    temp = None
    try:
        with path.open("rb") as src, tempfile.NamedTemporaryFile(
                dir=path.parent, suffix=suffix, delete=False) as dst:
            temp = Path(dst.name)
            initial = os.fstat(src.fileno())
            result = _sign(src, dst, suffix, **kwargs)
            _access(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        current = path.lstat()
        if not os.path.samestat(initial, current) or initial.st_mtime_ns != current.st_mtime_ns:
            raise OSError("render changed during signing")
        os.replace(temp, path)
        temp = None
        return result
    except Exception as exc:
        result = _failure(exc, suffix)
        if sidecar:
            record_failure(path, result)
        return result
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                _LOG.warning("Could not remove incomplete signing file")

def statuses(items):
    """JSON-friendly, path-free status, indexed in the same order as the saved media."""
    return [dict(result, index=i) for i, result in enumerate(items, 1)]


def optional_write(status, writer, *args):
    try:
        writer(*args)
        return True
    except Exception as exc:
        status["sidecar_error"] = True
        _LOG.warning("MAI sidecar failed (%s). The media was saved.", type(exc).__name__)
        return False


def write_json(path, value):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(value, f, indent=1)


def _alternate(target, attempt):
    match = re.fullmatch(r"(.*_)([0-9]{5,})(_.*)", target.stem)
    if match:
        return target.with_name(f"{match[1]}{int(match[2])+attempt:05}{match[3]}{target.suffix}")
    return target.with_name(f"{target.stem}_{attempt:05}{target.suffix}")


def publish(source, target):
    """No-clobber publication. Never delete a completed render on a failed move."""
    source, target = Path(source), Path(target)
    attempt = 0
    while True:
        dest = _alternate(target, attempt) if attempt else target
        if dest.with_suffix(dest.suffix + ".provenance.json").exists():
            attempt += 1
            continue
        try:
            if os.name == "nt":
                os.rename(source, dest)  # Windows rename fails if dest exists
            else:
                os.link(source, dest)
            break
        except FileExistsError:
            attempt += 1
        except OSError as exc:
            # exFAT and some shared filesystems cannot link. Try an atomic
            # no-replace rename on Linux before retaining the completed file.
            if exc.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.ENOSPC):
                import ctypes
                rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
                if rename and rename(-100, os.fsencode(source), -100, os.fsencode(dest), 1) == 0:
                    break
                if rename and ctypes.get_errno() == errno.EEXIST:
                    attempt += 1
                    continue
            raise OSError(f"Could not publish output. Completed file retained at {source}") from exc
    try:
        source.unlink(missing_ok=True)
    except OSError:
        _LOG.warning("MAI media was saved but its staging link remains")
    return dest


@contextmanager
def staging(target):
    """An interrupted export must never expose a partly encoded final filename."""
    target = Path(target)
    folder = Path(tempfile.mkdtemp(prefix=".mai-", dir=target.parent))
    try:
        yield folder / ("render" + target.suffix)
    finally:
        try:
            folder.rmdir()
        except OSError:
            _LOG.warning("Retained staging files in %s", folder)


def finish(source, target, **options):
    result = sign_file(source, sidecar=False, **options)
    final = publish(source, target)
    if not result["signed"] and result.get("action") != "signing_off":  # chosen in the node: no note beside each file
        record_failure(final, result)
    return final, result


def save_video(video, path, signing, **encoding):
    with staging(path) as temp:
        video.save_to(str(temp), **encoding)
        return finish(temp, path, **video_options(video, signing))
