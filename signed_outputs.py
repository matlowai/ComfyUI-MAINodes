"""Preserve Comfy's native VIDEO, IMAGE and AUDIO socket, encoding and UI contracts."""
from io import BytesIO
from pathlib import Path

import json
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
import nodes
from comfy_api.latest import io
from comfy_extras.nodes_video import SaveVideo

from . import mai_provenance as provenance


class _VideoSink:
    """Let Comfy choose encoder settings, including dynamic combo defaults."""

    def __init__(self, video, signing, embed_workflow=True):
        self.embed_workflow = embed_workflow
        self.video, self.signing = video, signing

    def get_dimensions(self):
        return self.video.get_dimensions()

    def save_to(self, path, **encoding):
        provenance.video_metadata(encoding, self.embed_workflow)
        self.path, self.status = provenance.save_video(self.video, path, self.signing, **encoding)


class _SignedPreview:
    def __init__(self, ui, path, status):
        self.ui = ui
        self.values = ui.as_dict()["images"]
        self.values[0]["filename"] = Path(path).name
        self.status = status

    def as_dict(self):
        return {**self.ui.as_dict(), "images": self.values,
                "mai_provenance": provenance.statuses([self.status])}


def video_result(out, video, sink):
    out.args = (video,)
    out.ui = _SignedPreview(out.ui, sink.path, sink.status)
    return out


def _signable(kwargs):
    """Core's Auto picks WebM for AV1, which cannot be signed. MP4 holds the same AV1 video."""
    value = kwargs.get("format")
    nested = isinstance(value, dict)
    codec = (value.get("codec") if nested else None) or kwargs.get("codec") or {}
    if (value["format"] if nested else value) == "auto" and (codec.get("codec") if isinstance(codec, dict) else codec) == "av1":
        kwargs["format"] = {**value, "format": "mp4"} if nested else "mp4"


class MAIVideoOutVideo(SaveVideo):
    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "MAIVideoOutVideo"
        schema.display_name = "MAI Video Out (VIDEO, signed)"
        schema.description = ("Sign the final video locally as MP4 or MOV. Auto uses MP4 for AV1. MKV and WebM cannot be "
                              "signed yet and need signing turned off.")
        schema.hidden.append(io.Hidden.unique_id)
        schema.inputs.extend([
            io.String.Input("provider", default="", optional=True),
            io.String.Input("system_version", default="", optional=True),
            io.Combo.Input("ai_action", options=list(provenance.ACTIONS),
                           optional=True, tooltip=provenance.ACTION_HELP),
            io.Boolean.Input("embed_workflow", optional=True, default=True, tooltip=provenance.WORKFLOW_HELP),
            io.Combo.Input("signing", options=list(provenance.SIGNING), default=provenance.SIGNING[0], optional=True,
                           tooltip=provenance.SIGNING_HELP),
        ])
        return schema

    @classmethod
    def validate_inputs(cls, format=None, signing=None, ai_action=None):
        name = format.get("format") if isinstance(format, dict) else format
        if ai_action not in (None, *provenance.ACTIONS):
            return f"ai_action must be one of {provenance.ACTIONS}"
        return provenance.signing_problem(name, signing, ai_action)

    @classmethod
    def execute(cls, video, provider="", system_version="", ai_action="auto", embed_workflow=True,
                signing=provenance.SIGNING[0], **kwargs):
        if signing == provenance.SIGNING[0]:
            _signable(kwargs)
        sink = _VideoSink(video, dict(provider=provider, system_version=system_version, signing=signing,
                                     ai_action=ai_action, prompt=cls.hidden.prompt,
                                     node_id=cls.hidden.unique_id), embed_workflow)
        return video_result(super().execute(video=sink, **kwargs), video, sink)


def _workflow_texts(embed_workflow, prompt, extra_pnginfo):
    """The same keys and JSON ComfyUI writes, or None when metadata is off."""
    if not embed_workflow or not provenance.metadata_enabled():
        return None
    return {**({} if prompt is None else {"prompt": json.dumps(prompt)}),
            **{key: json.dumps(value) for key, value in (extra_pnginfo or {}).items()}}


def _webp_exif(texts):
    """ComfyUI's own WebP layout, which its canvas reads back: prompt in tag 0x0110, the rest counting down from 0x010F."""
    exif, tag = Image.Exif(), 0x010F
    for key, value in (texts or {}).items():
        if key == "prompt":
            exif[0x0110] = f"{key}:{value}"
        else:
            exif[tag] = f"{key}:{value}"
            tag -= 1
    return exif


class MAIImageOut(nodes.SaveImage):
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema.setdefault("optional", {}).update(provenance.options())
        schema["optional"]["embed_workflow"] = provenance.workflow_option()
        schema["optional"]["format"] = (["png", "webp"], {"default": "png", "tooltip": "Both can hold the signature and the workflow"})
        schema["optional"]["quality"] = ("INT", {"default": 95, "min": 1, "max": 100, "tooltip": "WebP only. 100 is lossless"})
        schema["optional"]["signing"] = provenance.signing_option()
        schema.setdefault("hidden", {})["unique_id"] = "UNIQUE_ID"
        return schema

    def save_images(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None,
                    unique_id=None, embed_workflow=True, format="png", quality=95, **options):
        # Match core SaveImage's pixel rounding, metadata and counter semantics.
        # Encode each frame once in staging so observers never see an unsigned file.
        full, prefix, counter, sub, _ = folder_paths.get_save_image_path(
            filename_prefix + self.prefix_append, self.output_dir, images[0].shape[1], images[0].shape[0])
        texts = _workflow_texts(embed_workflow, prompt, extra_pnginfo)
        if format == "webp":
            encoding = dict(format="WEBP", quality=quality, lossless=quality == 100, method=4, exif=_webp_exif(texts))
        else:
            meta = PngInfo() if texts is not None else None
            for key, value in (texts or {}).items():
                meta.add_text(key, value)
            encoding = dict(format="PNG", pnginfo=meta, compress_level=self.compress_level)
        options = provenance.media_options(images, options)
        results, statuses = [], []
        for i, image in enumerate(images):
            picture = Image.fromarray(np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8))
            filename = f"{prefix.replace('%batch_num%', str(i))}_{counter:05}_.{format}"
            path = Path(full) / filename
            with provenance.staging(path) as temp:
                picture.save(temp, **encoding)
                final, status = provenance.finish(
                    temp, path, prompt=prompt, node_id=unique_id, warn_unknown=(i == 0), **options)
            results.append({"filename": final.name, "subfolder": sub, "type": self.type})
            statuses.append(status)
            counter += 1
        return {"ui": {"images": results, "mai_provenance": provenance.statuses(statuses)},
                "result": (images,)}


class MAIAudioOut:
    DESCRIPTION = "Save sound and sign the file locally as AI-generated. Opus cannot be signed yet and needs signing turned off."
    FORMATS = {"flac": "flac", "mp3": "libmp3lame", "wav": "pcm_s16le", "opus": "libopus"}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "filename_prefix": ("STRING", {"default": "audio/ComfyUI"}),
            "format": (list(cls.FORMATS), {"default": "flac", "tooltip": "FLAC is lossless. WAV is 16-bit and cannot hold the workflow."}),
        }, "optional": {
            "bitrate": (["320k", "192k", "128k"], {"default": "320k", "tooltip": "MP3 and Opus only"}),
            **provenance.options(),
            "embed_workflow": provenance.workflow_option(),
            "signing": provenance.signing_option(),
        }, "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "audio"

    @classmethod
    def VALIDATE_INPUTS(cls, format=None, signing=None, ai_action=None):
        if format is not None and format not in cls.FORMATS:
            return f"format must be one of {list(cls.FORMATS)}"
        if ai_action not in (None, *provenance.ACTIONS):
            return f"ai_action must be one of {provenance.ACTIONS}"
        return provenance.signing_problem(format, signing, ai_action)

    @classmethod
    def encode(cls, wave, rate, format, bitrate, texts):
        """One clip [channels, samples] to file bytes. FLAC is written as ComfyUI's Save Audio writes it."""
        import av
        if format == "opus" and rate not in (8000, 12000, 16000, 24000, 48000):
            import torchaudio
            wave, rate = torchaudio.functional.resample(wave, rate, 48000), 48000
        out, layout = BytesIO(), "mono" if wave.shape[0] == 1 else "stereo"
        with av.open(out, mode="w", format=format) as box:
            if format != "wav":
                for key, value in (texts or {}).items():
                    box.metadata[key] = value
            stream = box.add_stream(cls.FORMATS[format], rate=rate, layout=layout)
            if format in ("mp3", "opus"):
                stream.bit_rate = int(bitrate[:-1]) * 1000
            frame = av.AudioFrame.from_ndarray(wave.movedim(0, 1).reshape(1, -1).float().numpy(), format="flt", layout=layout)
            frame.sample_rate, frame.pts = rate, 0
            box.mux(stream.encode(frame))
            box.mux(stream.encode(None))
        return out.getvalue()

    def save(self, audio, filename_prefix="audio/ComfyUI", format="flac", bitrate="320k", prompt=None, extra_pnginfo=None,
             unique_id=None, embed_workflow=True, **options):
        if audio is None:
            raise ValueError("MAI Audio Out: there is no audio (the source video may have no sound).")
        full, prefix, counter, sub, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        texts = _workflow_texts(embed_workflow, prompt, extra_pnginfo)
        results, statuses = [], []
        for i, wave in enumerate(audio["waveform"].cpu()):
            path = Path(full) / f"{prefix.replace('%batch_num%', str(i))}_{counter:05}_.{format}"
            with provenance.staging(path) as temp:
                temp.write_bytes(self.encode(wave, audio["sample_rate"], format, bitrate, texts))
                final, status = provenance.finish(temp, path, prompt=prompt, node_id=unique_id, warn_unknown=(i == 0), **options)
            results.append({"filename": final.name, "subfolder": sub, "type": "output"})
            statuses.append(status)
            counter += 1
        return {"ui": {"audio": results, "mai_provenance": provenance.statuses(statuses)}, "result": (audio,)}


NODE_CLASS_MAPPINGS = {"MAIVideoOutVideo": MAIVideoOutVideo, "MAIImageOut": MAIImageOut, "MAIAudioOut": MAIAudioOut}
NODE_DISPLAY_NAME_MAPPINGS = {"MAIVideoOutVideo": "MAI Video Out (VIDEO, signed)",
                              "MAIImageOut": "MAI Image Out (signed)",
                              "MAIAudioOut": "MAI Audio Out (signed)"}
