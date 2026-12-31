"""Preserve Comfy's native VIDEO and IMAGE socket, encoding and UI contracts."""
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


class MAIVideoOutVideo(SaveVideo):
    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "MAIVideoOutVideo"
        schema.display_name = "MAI Video Out (VIDEO, signed)"
        schema.description = ("Sign the final video locally. MKV and WebM, including Auto with AV1, "
                              "are kept unsigned. Use MP4 or MOV to sign.")
        schema.hidden.append(io.Hidden.unique_id)
        schema.inputs.extend([
            io.String.Input("provider", default="", optional=True),
            io.String.Input("system_version", default="", optional=True),
            io.Combo.Input("ai_action", options=list(provenance.ACTIONS),
                           optional=True, tooltip=provenance.ACTION_HELP),
            io.Boolean.Input("embed_workflow", optional=True, default=True, tooltip=provenance.WORKFLOW_HELP),
        ])
        return schema

    @classmethod
    def execute(cls, video, provider="", system_version="", ai_action="auto", embed_workflow=True, **kwargs):
        sink = _VideoSink(video, dict(provider=provider, system_version=system_version,
                                     ai_action=ai_action, prompt=cls.hidden.prompt,
                                     node_id=cls.hidden.unique_id), embed_workflow)
        return video_result(super().execute(video=sink, **kwargs), video, sink)


class MAIImageOut(nodes.SaveImage):
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema.setdefault("optional", {}).update(provenance.options())
        schema["optional"]["embed_workflow"] = provenance.workflow_option()
        schema.setdefault("hidden", {})["unique_id"] = "UNIQUE_ID"
        return schema

    def save_images(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None,
                    unique_id=None, embed_workflow=True, **options):
        # Match core SaveImage's pixel rounding, metadata and counter semantics.
        # Encode each frame once in staging so observers never see an unsigned PNG.
        full, prefix, counter, sub, _ = folder_paths.get_save_image_path(
            filename_prefix + self.prefix_append, self.output_dir, images[0].shape[1], images[0].shape[0])
        meta = None
        if embed_workflow and provenance.metadata_enabled():
            meta = PngInfo()
            if prompt is not None:
                meta.add_text("prompt", json.dumps(prompt))
            for key, value in (extra_pnginfo or {}).items():
                meta.add_text(key, json.dumps(value))
        options = provenance.media_options(images, options)
        results, statuses = [], []
        for i, image in enumerate(images):
            png = Image.fromarray(np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8))
            filename = f"{prefix.replace('%batch_num%', str(i))}_{counter:05}_.png"
            path = Path(full) / filename
            with provenance.staging(path) as temp:
                png.save(temp, "PNG", pnginfo=meta, compress_level=self.compress_level)
                final, status = provenance.finish(
                    temp, path, prompt=prompt, node_id=unique_id, warn_unknown=(i == 0), **options)
            results.append({"filename": final.name, "subfolder": sub, "type": self.type})
            statuses.append(status)
            counter += 1
        return {"ui": {"images": results, "mai_provenance": provenance.statuses(statuses)},
                "result": (images,)}


NODE_CLASS_MAPPINGS = {"MAIVideoOutVideo": MAIVideoOutVideo, "MAIImageOut": MAIImageOut}
NODE_DISPLAY_NAME_MAPPINGS = {"MAIVideoOutVideo": "MAI Video Out (VIDEO, signed)",
                              "MAIImageOut": "MAI Image Out (signed)"}
