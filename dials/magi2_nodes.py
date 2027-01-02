"""Dials nodes for MAGI-2 (V3): the same rack and makers as nodes.py, on the MAGI-2-ComfyUI pack's sockets. The runtime is
magi2.py. Combine Dials works on MAGI-2 dials as it is. The nodes load without the pack and say what is missing when run."""
import json

from comfy_api.latest import io, ui

from . import core, families, follow, magi2, nodes, regions, timecurve, words

# One socket for both packs that run MAGI-2: MAGI-2-ComfyUI (MAGI2_MODEL) and ComfyUI-MAGI2-Mamad (MAGI2_HOME_MODEL). A model leaves as
# the kind it came in, and magi2.attach picks the runtime by looking at it.
Model = io.Custom("MAGI2_MODEL,MAGI2_HOME_MODEL")
Cond = io.Custom("MAGI2_COND,CONDITIONING,MAGI2_TEXT")
FAMILY = families.FAMILIES["MAGI-2"]
ENCODER_TIP = "auto finds the Qwen3.5-27B file in models/text_encoders; or its file name."


def prompt_of(text):
    """The words of an encoded prompt, if its node passed them on."""
    try:
        return None if text is None else text["prompt"]
    except (KeyError, TypeError, IndexError):
        return None


def features_of(text):
    """[tokens, 5120] of an encoded prompt: a dict (MAGI-2-ComfyUI), ComfyUI's CONDITIONING, or a tensor."""
    if isinstance(text, dict):
        found = text["text"]
    elif isinstance(text, (list, tuple)):
        found = text[0][0]
    else:
        found = text
    found = found[0] if found.ndim == 3 else found
    if found.shape[-1] != magi2.DIM:
        raise ValueError(f"the second prompt was not encoded for MAGI-2: its features are {found.shape[-1]} wide, not {magi2.DIM}")
    return found


class Magi2DialRack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAIDialMagi2Rack",
            display_name="MAGI-2 Dial Rack (alpha)",
            category="MAINodes/Dials",
            description="The Dial Rack for MAGI-2: strengths, holds, step envelopes, block strengths, clip-time curves and a self-attention mask. "
                        "Put it between Load Model and Sampler.",
            inputs=[
                Model.Input("model"),
                io.String.Input("rack", default="[]", tooltip="Rack rows as JSON; edited through the rack UI."),
                io.Autogrow.Input("dials", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=nodes.Dial.Input("dial", tooltip="A dial from a MAGI-2 Make Dial node or Combine Dials; set its strength in the rack."),
                    prefix="dial_", min=0, max=8)),
                io.Audio.Input("curve_audio", optional=True, tooltip="Music for audio-driven clip-time curves."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Self-attention mask: only this part of the video reads the rack's dials. One picture, or a clip of masks (e.g. SAM "
                                      "tracking) that is fitted to the video's length. Chain racks for several regions."),
                io.Combo.Input("mask_audio", options=["keep", "follow"], default="keep", optional=True,
                               tooltip="With a mask: keep = the sound reads your prompt as written; follow = the sound reads the dials too."),
            ],
            outputs=[Model.Output()],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, rack="[]", **kwargs):
        return nodes.DialRack.fingerprint_inputs(rack)

    @classmethod
    def execute(cls, model, rack, dials=None, curve_audio=None, mask=None, mask_audio="keep") -> io.NodeOutput:
        rows = json.loads(rack or "[]")
        if not isinstance(rows, list):
            raise ValueError("rack must be a JSON list of rows")
        active = [r for r in rows if r.get("on", True) and (r.get("hold") or float(r.get("strength", 0)) != 0)]
        if any(r.get("solo") for r in active):
            active = [r for r in active if r.get("solo")]
        loaded = [(r, *nodes.row_dial(r, dials), float(r.get("strength", 0))) for r in active]
        for _, _, dial, _ in loaded:
            core.check_family(dial, FAMILY.text)
        holds = [(label, dial, s) for r, label, dial, s in loaded if r.get("hold")]
        timed = [x for x in loaded if x[0].get("time") and not x[0].get("hold")]
        plain = [x for x in loaded if not x[0].get("time") and not x[0].get("hold")]
        if not timed and not plain:
            return io.NodeOutput(model, ui=ui.PreviewText(core.rack_report([])))
        if holds and (timed or any(r.get("envelope") is not None or r.get("blocks") is not None for r, *_ in plain)):
            raise ValueError("hold rows go with constant rows only; turn off the holds, or the envelopes, block strengths and time curves")
        if any(r.get("envelope") is not None or r.get("blocks") is not None for r, *_ in timed):
            raise ValueError("a time-curve row cannot also take a step envelope or block strengths")
        if mask is not None and any(r.get("blocks") is not None for r, *_ in plain):
            raise ValueError("a masked rack takes no block strengths; put those rows in a rack without a mask")

        applied = [x[1:] for x in plain]
        report = core.rack_report([x[1:] for x in plain + timed])
        added, out, blends = [], [], []
        specs = [r.get("envelope") for r, *_ in plain]
        if holds and applied:
            combined, text = core.rack_hold_shift(applied, holds)
            report += "\n" + text
            applied, specs = [("dials after holds", combined, 1.0)], [None]
        if applied and mask is None:
            out = magi2.row_specs(applied, specs, [r.get("blocks") for r, *_ in plain] if not holds else [None])
            profiles = [(label, r["blocks"]) for r, label, *_ in plain if r.get("blocks") is not None]
            if profiles:
                report += f"\nblock strengths over {FAMILY.n_blocks} model blocks:" + "".join(f"\n  {label}: {nodes.blocks.runs(w)}" for label, w in profiles)
        elif applied:
            region = regions.rack_region(applied, [], specs, mask)
            region.options["audio"] = mask_audio == "follow"
            added.append(region)
            report += f"\nself-attention mask: {float(mask.float().mean()):.0%} of the video reads these dials; sound: {mask_audio}"
        if timed:
            # H3 defaults to 2 steps because each costs a model call; here the default method costs none, so all steps
            checked = [timecurve.check_spec({"steps": 10 ** 6, **r["time"]}) for r, *_ in timed]
            features = None
            if any(s["type"] == "audio" for s in checked):
                if curve_audio is None:
                    raise ValueError("an audio-driven time curve needs the music: connect it to the rack's curve_audio input")
                features = timecurve.audio_features(curve_audio)
            methods = [r["time"].get("method", "attention") for r, *_ in timed]
            if any(m not in ("attention", "blend") for m in methods):
                raise ValueError("time curve method must be 'attention' (no extra model calls) or 'blend' (H3's way, one more model call per step)")
            if mask is not None and "blend" in methods:
                raise ValueError("a time curve with method 'blend' takes no mask; use method 'attention' or remove the mask")
            for (_, label, dial, s), spec, method in zip(timed, checked, methods):
                if method == "attention":
                    added += magi2.time_regions(label, dial["vec"], s, spec, features, mask)
            blends = magi2.time_blends([(dial["vec"], s, spec) for (_, _, dial, s), spec, m in zip(timed, checked, methods) if m == "blend"], features)
            report += "\ntime curves:" + "".join(
                f"\n  {label}: {spec['type']} curve, {'all' if spec['steps'] >= 10 ** 6 else 'first ' + str(spec['steps'])} steps, audio {spec['audio']}, "
                + ("two predictions blended (one more model call per step)" if m == "blend" else "through self-attention (no extra model calls)")
                for (_, label, *_), spec, m in zip(timed, checked, methods))
        return io.NodeOutput(magi2.attach(model, out, added, blends), ui=ui.PreviewText(report))


class Magi2DialRegion(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAIDialMagi2Region",
            display_name="MAGI-2 Dial Region Prompt (alpha)",
            category="MAINodes/Dials",
            description="A second prompt that only part of the video reads, mixed in through self-attention. Your main prompt keeps the rest. "
                        "For a dial in part of the video, connect a mask to the MAGI-2 Dial Rack instead.",
            inputs=[
                Model.Input("model"),
                Cond.Input("cond", tooltip="The region's own prompt, from the text node of your MAGI-2 pack. Write it as a whole scene that fits the main prompt."),
                io.Mask.Input("mask", optional=True, tooltip="Where the second prompt is read: one picture, or a clip of masks. Grey mixes the two. "
                                                             "Optional when follow_words or on_sound is used; with them, both must agree."),
                io.Float.Input("amount", default=1.0, min=0.0, max=1.0, step=0.05, tooltip="How much of the main prompt the region gives up."),
                io.Combo.Input("audio", options=["keep", "follow"], default="keep", tooltip="keep = the sound reads the main prompt; follow = the second one."),
                io.Int.Input("first_block", default=0, min=0, max=39, advanced=True, tooltip="First model block that reads the second prompt."),
                io.Int.Input("last_block", default=39, min=0, max=39, advanced=True, tooltip="Last model block that reads it."),
                io.String.Input("follow_words", default="", optional=True,
                                tooltip="Words from your main prompt, e.g. face, cheek. The second prompt stays on them as they move. The model's own "
                                        f"attention finds them: {follow.SCOUT_STEPS} extra steps, then sampling starts again."),
                io.Boolean.Input("on_sound", default=False, optional=True,
                                 tooltip="The second prompt switches on when the clip's own sound hits (a punch, a clash) and fades after it."),
                io.Float.Input("fade", default=.55, min=.05, max=5., step=.05, optional=True, tooltip="on_sound: how slowly it fades, in seconds."),
                Cond.Input("main_text", optional=True, tooltip="Only for follow_words with the MAGI-2 Home nodes: your main prompt, from MAGI-2 Home Text Encode."),
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model, cond, mask=None, amount=1.0, audio="keep", first_block=0, last_block=39, follow_words="", on_sound=False, fade=.55, main_text=None) -> io.NodeOutput:
        if amount == 0:
            return io.NodeOutput(model, ui=ui.PreviewText("region prompt off (amount 0): model unchanged"))
        found = words.parse(follow_words)
        if mask is None and not found and not on_sound:
            raise ValueError("say where or when the second prompt is read: connect a mask, type follow_words, or turn on on_sound")
        options = {"audio": audio == "follow", **({"follow": {"words": found, "sound": bool(on_sound), "fade": float(fade), "prompt": prompt_of(main_text)}} if found or on_sound else {})}
        region = regions.Region("region prompt", prompt=features_of(cond), mask=mask, amount=amount, first=first_block, last=last_block, options=options)
        if "follow" in options:
            return io.NodeOutput(magi2.attach(model, added=[region]), ui=ui.PreviewText(
                f"region prompt: {len(region.prompt)} tokens" + (f", follows {', '.join(found)}" if found else "") + (f", on when the sound hits, fades over {fade:g} s" if on_sound else "")
                + f"; the sampler runs {follow.SCOUT_STEPS} steps to find out, then starts again (what it found is in the console)"))
        return io.NodeOutput(magi2.attach(model, added=[region]), ui=ui.PreviewText(
            f"region prompt: {len(region.prompt)} tokens, read by {float(mask.float().mean()) * amount:.0%} of the video, blocks {first_block}-{last_block}; sound: {audio}"))


def saved(dial, report, name, info, texts, folder=None):
    if name:
        report += f"\nsaved {core.save_dial(dial, name, info, folder)}"
        core.saved(name, [*texts, info["description"], info["negative"], info["positive"]])
    return io.NodeOutput(dial, ui=ui.PreviewText(report))


class Magi2MakeDial(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        roots = core.loras_roots()
        shared = {i.id: i for i in nodes.MakeDial.define_schema().inputs}
        return io.Schema(
            node_id="MAIDialMagi2Make",
            display_name="MAGI-2 Make Dial (alpha)",
            category="MAINodes/Dials",
            description="Make Dial for MAGI-2: prompt pairs (A ||| B per line) into a steering dial. Runs the text encoder only; the video model is not loaded.",
            inputs=[
                Model.Input("model", tooltip="Which checkpoint to read the prompt projection from (one small matrix)."),
                shared["pairs"], shared["subjects"], shared["name"], shared["debias"], shared["nuisance_dims"],
                *nodes.info_inputs(),
                io.Combo.Input("folder", options=list(roots), default=next(iter(roots)), optional=True, advanced=True, tooltip=shared["folder"].tooltip),
                io.String.Input("text_encoder", default="auto", optional=True, advanced=True, tooltip=ENCODER_TIP),
                io.Clip.Input("clip", optional=True, tooltip="Optional: Qwen3.5-27B from Load CLIP instead of the pack's own loader."),
            ],
            outputs=[nodes.Dial.Output(display_name="dial")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, model, pairs, subjects, name, debias=True, nuisance_dims=3, folder=None, text_encoder="auto", clip=None, **info) -> io.NodeOutput:
        info, roots = nodes.info_from(**info), core.loras_roots()
        if folder is not None and folder not in roots:
            raise ValueError(f"folder {folder!r} is not one of this server's loras folders: {', '.join(roots)}")
        if name:
            core.check_dial_name(name)
        core.parse_pairs(pairs, subjects)  # a typing mistake shows before the encoder loads
        with magi2.encoder(text_encoder, clip, model) as encode:
            dial, report = magi2.make_dial(encode, magi2.Space(magi2.text_weight(model)), pairs, subjects, name or "unsaved", debias, nuisance_dims)
        return saved(dial, report, name, info, [pairs, subjects], roots.get(folder))


class Magi2MakeDialFromPictures(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        shared = [i for i in nodes.MakeDialFromPictures.define_schema().inputs if i.id not in ("clip", "model", "prompt")]
        return io.Schema(
            node_id="MAIDialMagi2MakeFromPictures",
            display_name="MAGI-2 Make Dial from Pictures (alpha)",
            category="MAINodes/Dials",
            description="Turn the difference between two groups of pictures into a MAGI-2 dial: negative strength moves toward group A, positive "
                        "toward group B. Match the pictures so only one thing changes.",
            inputs=[
                Model.Input("model"), *shared,
                io.String.Input("prompt", display_name="picture prompt", default="A video in the style and content of figure_1.", optional=True, advanced=True,
                                tooltip="Your own sentence each picture is read through, used when framing is 'picture prompt'; figure_1 stands for the picture."),
                io.String.Input("text_encoder", default="auto", optional=True, advanced=True, tooltip=ENCODER_TIP),
            ],
            outputs=[nodes.Dial.Output(display_name="dial")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, model, pictures_a=None, pictures_b=None, prompt="", name="", debias=True, nuisance_dims=3, framing="content", group_a=None,
                group_b=None, folder_a="none", folder_b="none", text_encoder="auto", **info) -> io.NodeOutput:
        info = nodes.info_from(**info)
        if name:
            core.check_dial_name(name)
        a, b = nodes.picture_sides(pictures_a, pictures_b, group_a, group_b, folder_a, folder_b)
        prompts = nodes.framed(FAMILY, framing, prompt)
        save = magi2.saver("image", model)
        items = [[{"image_path": save(p[i:i + 1])} for p in side for i in range(len(p))] for side in (a, b)]
        with magi2.encoder(text_encoder, model=model) as encode:
            dial, report = magi2.make_reference_dial(encode, magi2.Space(magi2.text_weight(model)), *items, prompts, name or "unsaved", "pictures", debias, nuisance_dims)
        return saved(dial, report, name, info, prompts)


class Magi2MakeDialFromVideos(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        shared = [i for i in nodes.MakeDialFromVideos.define_schema().inputs if i.id not in ("clip", "model", "prompt")]
        return io.Schema(
            node_id="MAIDialMagi2MakeFromVideos",
            display_name="MAGI-2 Make Dial from Videos (alpha)",
            category="MAINodes/Dials",
            description="Make a MAGI-2 dial from matched clips: negative strength moves toward A, positive toward B. Use clips of the same length; the "
                        "encoder reads the first 30 s at 2 fps, without sound.",
            inputs=[
                Model.Input("model"), *shared,
                io.String.Input("prompt", display_name="clip prompt", default="A video in the style and content of video_1.", optional=True, advanced=True,
                                tooltip="Text every clip is read with; video_1 stands for the clip."),
                io.String.Input("text_encoder", default="auto", optional=True, advanced=True, tooltip=ENCODER_TIP),
            ],
            outputs=[nodes.Dial.Output(display_name="dial")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, model, videos_a, videos_b, name, debias=True, nuisance_dims=3, prompt="A video in the style and content of video_1.",
                text_encoder="auto", **info) -> io.NodeOutput:
        info = nodes.info_from(**info)
        if name:
            core.check_dial_name(name)
        save = magi2.saver("video", model)
        items = [[{"video_path": save(videos[k])} for k in sorted(videos, key=lambda x: int(x.rsplit("_", 1)[1]))] for videos in (videos_a, videos_b)]
        with magi2.encoder(text_encoder, model=model) as encode:
            dial, report = magi2.make_reference_dial(encode, magi2.Space(magi2.text_weight(model)), *items, [prompt], name or "unsaved", "videos", debias, nuisance_dims)
        return saved(dial, report, name, info, [prompt])


NODES = (Magi2DialRack, Magi2DialRegion, Magi2MakeDial, Magi2MakeDialFromPictures, Magi2MakeDialFromVideos)
