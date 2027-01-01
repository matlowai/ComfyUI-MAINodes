"""CPU-only integration tests. Run with python tests/test_signed_saves.py."""
from concurrent.futures import ThreadPoolExecutor
import errno
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import c2pa
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "mai_provenance.py").is_file():
    sys.path.insert(0, str(ROOT))

import mai_provenance as provenance
from relayvsr import nodes as relay


def _node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


class SignedSaves(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        env = patch.dict(os.environ, HOME=str(self.home), USERPROFILE=str(self.home),
                         MAI_C2PA_KEY="", MAI_C2PA_CERT="", CUDA_VISIBLE_DEVICES="")
        env.start()
        self.addCleanup(env.stop)

    def claims(self, path):
        with c2pa.Reader(path) as reader:
            self.assertIn(reader.get_validation_state(), ("Valid", "Trusted"))
            result = reader.get_active_manifest()
            self.assertNotIn(str(self.home), reader.json())
        return {a["label"]: a["data"] for a in result["assertions"]}

    @unittest.skipUnless(os.name == "posix", "POSIX modes")
    def test_preserves_mode_and_group(self):
        for mode in (0o664, 0o600):
            with self.subTest(mode=oct(mode)):
                target = self.home / f"{mode}.png"
                with provenance.staging(target) as temp:
                    Image.new("RGB", (16, 16)).save(temp)
                    temp.chmod(mode)
                    before = temp.stat()
                    final, status = provenance.finish(temp, target)
                self.assertTrue(status["signed"])
                after = final.stat()
                self.assertEqual(stat.S_IMODE(after.st_mode), mode)
                self.assertEqual((before.st_uid, before.st_gid), (after.st_uid, after.st_gid))
                self.claims(final)

    @unittest.skipUnless(shutil.which("setfacl") and hasattr(os, "getxattr"), "POSIX access ACL")
    def test_extended_acl(self):
        target = self.home / "acl.png"
        with provenance.staging(target) as temp:
            Image.new("RGB", (16, 16)).save(temp)
            # Only the current GID may be mapped in a user namespace.
            group = os.getgid()
            set_acl = subprocess.run(["setfacl", "-m", f"g:{group}:r--", str(temp)],
                                     capture_output=True, text=True)
            if set_acl.returncode and "not supported" in set_acl.stderr.lower():
                self.skipTest("ACL not supported here: " + set_acl.stderr)
            self.assertEqual(set_acl.returncode, 0, set_acl.stderr)
            acl = os.getxattr(temp, "system.posix_acl_access")
            final, status = provenance.finish(temp, target)
        self.assertTrue(status["signed"])
        self.assertEqual(os.getxattr(final, "system.posix_acl_access"), acl)
        self.claims(final)

    def test_concurrent_publish(self):
        target = self.home / "clip_00001_.png"
        target.write_bytes(b"older render")
        stale = self.home / "clip_00002_.png.provenance.json"
        stale.write_text('{"signed": false}')
        barrier = threading.Barrier(4, timeout=20)

        def writer(i):
            with provenance.staging(target) as temp:
                Image.new("RGB", (16, 16), (20+i, 30, 40)).save(temp)
                barrier.wait()
                return provenance.finish(temp, target, provider="Example", system_version=f"model {i}")

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(writer, range(4)))
        self.assertEqual(target.read_bytes(), b"older render")
        self.assertFalse((self.home / "clip_00002_.png").exists())
        self.assertEqual(len({p for p, _ in results}), 4)
        self.assertEqual(len({s["id"] for _, s in results}), 4)
        for i, (path, status) in enumerate(results):
            claim = self.claims(path)["ai.matlowai.provenance"]
            self.assertEqual(claim["id"], status["id"])
            self.assertEqual(claim["system"], f"model {i}")
            with Image.open(path) as im:
                self.assertEqual(im.getpixel((0, 0)), (20+i, 30, 40))
        self.assertFalse(list(self.home.glob(".mai-*")))

    def test_first_run_across_processes(self):
        child = ("import sys,hashlib;sys.path.insert(0,sys.argv[1]);"
                 "import mai_provenance as p;"
                 "sys.stdin.read(1);print(hashlib.sha256(p.credentials()[0]).hexdigest())")
        workers = [subprocess.Popen([sys.executable, "-c", child, str(Path(provenance.__file__).parent)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                   for _ in range(4)]
        for w in workers:
            w.stdin.write(b"x")
            w.stdin.flush()
        results = [w.communicate(timeout=30) for w in workers]
        for w, (out, err) in zip(workers, results):
            self.assertEqual(w.returncode, 0, err.decode())
            self.assertEqual(len(out.strip()), 64)
        self.assertEqual(len({out for out, _ in results}), 1)
        cert, key = provenance.credentials()
        self.assertTrue(cert and key)
        install, = (self.home / ".config/mai-signing").iterdir()
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE((install / "signing.key").stat().st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            provenance.issue(install)

    def test_failed_issuance_is_retryable(self):
        with patch.object(provenance, "_exclusive", side_effect=OSError(errno.ENOSPC, "full")):
            with self.assertRaises(OSError):
                provenance.credentials()
        self.assertFalse(list((self.home / ".config/mai-signing").iterdir()))
        self.assertEqual(provenance.credentials(), provenance.credentials())

    def test_partial_credentials_are_not_replaced(self):
        first = provenance.credentials()
        folder, = (self.home / ".config/mai-signing").iterdir()
        (folder / "chain.pem").rename(folder / "interrupted.pem")
        with self.assertRaises(OSError):
            provenance.credentials()
        self.assertEqual(first[1], (folder / "signing.key").read_bytes())
        self.assertFalse((folder / "chain.pem").exists())

    @unittest.skipUnless(os.name == "posix", "POSIX hard-link publication")
    def test_failed_publication_retains_completed_render(self):
        target = self.home / "final.png"
        with self.assertLogs(level="WARNING"):
            with provenance.staging(target) as temp:
                temp.write_bytes(b"completed")
                with patch.object(os, "link", side_effect=OSError(errno.EACCES, "denied")):
                    with self.assertRaises(OSError):
                        provenance.publish(temp, target)
        self.assertEqual(temp.read_bytes(), b"completed")
        self.assertFalse(target.exists())

    def test_sign_and_sidecar_failure(self):
        target = self.home / "intact.png"
        with provenance.staging(target) as temp:
            Image.new("RGB", (16, 16)).save(temp)
            original = temp.read_bytes()
            real_open = Path.open

            def deny(path, *args, **kwargs):
                if path.name.endswith(".provenance.json"):
                    raise PermissionError(errno.EACCES, "denied")
                return real_open(path, *args, **kwargs)

            with patch.object(Path, "open", deny), patch.object(provenance, "_sign",
                      side_effect=OSError(errno.ENOSPC, "full")), self.assertLogs(level="WARNING") as log:
                final, status = provenance.finish(temp, target)
        self.assertEqual(final.read_bytes(), original)
        self.assertFalse(status["signed"])
        self.assertTrue(status["sidecar_error"])
        self.assertIn("UNSIGNED", " ".join(log.output))
        self.assertNotIn(str(self.home), json.dumps(status))
        self.assertFalse(list(self.home.glob(".mai-*")))

    def test_ambiguous_and_selected_branches(self):
        graph = {
            "out": _node("MAIVideoOut", images=["switch", 0]),
            "switch": _node("ComfySwitchNode", switch=True, on_true=["adapter", 0], on_false=["other", 0]),
            "adapter": _node("LoraLoaderModelOnly", model=["base", 0], strength_model=1,
                             lora_name=r"hidden\adapter-v1.safetensors"),
            "base": _node("UNETLoader", unet_name="private/Base-v2.safetensors"),
            "other": _node("CheckpointLoaderSimple", ckpt_name="Other-v3.safetensors"),
        }
        self.assertEqual(provenance.system_name(graph, "out"), "Base-v2.safetensors + adapter-v1.safetensors")
        self.assertNotIn("other", provenance.upstream(graph, "out"))
        graph["adapter"]["inputs"]["strength_model"] = 0
        self.assertEqual(provenance.system_name(graph, "out"), "Base-v2.safetensors")
        graph["switch"]["inputs"]["switch"] = False
        self.assertEqual(provenance.system_name(graph, "out"), "Other-v3.safetensors")
        graph["switch"]["inputs"]["switch"] = ["selector", 0]
        self.assertEqual(provenance.system_name(graph, "out"), "unknown")
        graph["out"] = _node("MAIVideoCompare", video_1=["base", 0], video_2=["other", 0])
        self.assertEqual(provenance.system_name(graph, "out"), "unknown")
        branch = provenance.upstream(graph, "out", "video_2")
        self.assertEqual(provenance.system_name(branch, "out"), "Other-v3.safetensors")

    def test_relay_label_uses_worker_report(self):
        variant = next(iter(relay.VARIANTS))
        reported = {"installed": {"weights": {"mode": "int8_convrot"}}}
        self.assertEqual(relay.system_label(variant, reported), "RelayVSR " + variant + " + Wan int8_convrot")
        for malformed in (None, {}, {"installed": None}, {"installed": {"weights": {"mode": "unexpected"}}}):
            self.assertEqual(relay.system_label(variant, malformed), "RelayVSR " + variant)
        class Video:
            pass
        with patch.object(relay, "_video_from_file", return_value=Video()):
            video = relay._relay_output("fixture", {"variant": variant}, {"block_loop": reported})
        self.assertEqual(provenance.video_options(video, {})["system_version"], relay.system_label(variant, reported))

    def assert_skipped(self, path, status, original):
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(status["signed"])
        self.assertTrue(status["skipped"])
        self.assertEqual(status["action"], "non_generative")
        self.assertEqual(status, json.loads(Path(str(path) + ".provenance.json").read_text()))
        self.assertNotIn("sensitive", json.dumps(status))

    def test_non_generative_crop_and_vault_buffer(self):
        from io import BytesIO
        modes, help_text = provenance.options()["ai_action"]
        self.assertEqual(modes, ["auto", "generated", "altered", provenance.PASS_THROUGH])
        self.assertIn("pass-through", help_text["tooltip"])
        path = self.home / "crop.png"
        Image.new("RGB", (32, 32)).crop((8, 8, 24, 24)).save(path)
        original = path.read_bytes()
        opts = dict(ai_action=provenance.PASS_THROUGH, _records=("sensitive",),
                    provider="sensitive", system_version="sensitive", prompt={"text": "sensitive"})
        with patch.object(provenance, "_sign") as sign:
            status = provenance.sign_file(path, **opts)
            self.assert_skipped(path, status, original)
            buf = BytesIO(original)
            buf.seek(3)
            result, result_status = provenance.sign_buffer(buf, ".png", **opts)
            self.assertIs(result, buf)
            self.assertEqual(result.read(), original)
            self.assertEqual(result_status, status)
            sign.assert_not_called()
        self.assertFalse((self.home / ".config/mai-signing").exists())

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg needed for MP4 fixture")
    def test_non_generative_pass_through(self):
        original = self.home / "original.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x96:r=12",
                        "-frames:v", "12", "-c:v", "libx264", str(original)], check=True)

        class Video:
            def save_to(self, path, **encoding):
                shutil.copyfile(original, path)

        video = Video()
        opts = {"ai_action": provenance.PASS_THROUGH}
        for signed in (False, True):
            if signed:
                self.assertTrue(provenance.sign_file(original)["signed"])
                self.assertEqual(self.claims(original)["ai.matlowai.provenance"]["action"], "generated")
            with patch.object(provenance.model_credentials, "records_for") as records:
                final, status = provenance.save_video(video, self.home / f"copy-{signed}.mp4", opts)
                records.assert_not_called()
            self.assert_skipped(final, status, original.read_bytes())
        video._mai_relay_system = "sensitive"
        self.assertEqual(provenance.video_options(video, opts), opts)

    def test_embed_workflow_is_optional_and_honors_global_disable(self):
        kind, options = provenance.workflow_option()
        self.assertEqual(kind, "BOOLEAN")
        self.assertIs(options["default"], True)
        tags = {"prompt": "private", "workflow": "private", "extension_tag": "private"}
        for requested, disabled in [(True, False), (False, False), (False, True), (True, True)]:
            encoding = {"metadata": tags, "codec": "h264"}
            with patch.object(provenance, "metadata_enabled", return_value=not disabled):
                provenance.video_metadata(encoding, requested)
            self.assertEqual(encoding["codec"], "h264")
            if requested and not disabled:
                self.assertIs(encoding["metadata"], tags)
            else:
                self.assertEqual(list(encoding["metadata"].items()), [])
                for key in tags:
                    self.assertIn(key, encoding["metadata"])
        self.assertEqual(len(tags), 3)

    def test_core_metadata_copy_does_not_inherit_tags(self):
        from types import SimpleNamespace
        try:
            from comfy_api.latest._input_impl.video_types import write_output_metadata
        except ImportError:
            self.skipTest("ComfyUI container metadata helper unavailable")
        src = SimpleNamespace(metadata={"prompt": "private", "workflow": "private", "custom": "private"})
        dst = SimpleNamespace(metadata={})
        enc = {"metadata": {"prompt": "current"}}
        provenance.video_metadata(enc, False)
        write_output_metadata(src, dst, enc["metadata"])
        self.assertEqual(dst.metadata, {})

    def test_intentional_defaults_are_quiet(self):
        path = self.home / "quiet.png"
        Image.new("RGB", (16, 16)).save(path)
        with self.assertNoLogs(provenance._LOG, level="WARNING"):
            status = provenance.sign_file(path, system_version="Example v1", provider="")
            self.assertTrue(status["signed"])
            self.assertEqual(status["unknown"], ["provider"])
            self.assertTrue(provenance.sign_file(path, ai_action=provenance.PASS_THROUGH)["skipped"])

    def test_signed_file_carries_the_chain(self):
        path = self.home / "chain.png"
        Image.new("RGB", (16, 16)).save(path)
        lora = lambda name: {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["b", 0], "lora_name": name, "strength_model": 1}}
        prompt = {"b": {"class_type": "UNETLoader", "inputs": {"unet_name": "Base.safetensors"}}, "1": lora("A.safetensors"),
                  "2": lora("pika_h3_flex_fl2va_v1_bf16.safetensors"), "out": {"class_type": "Save", "inputs": {"a": ["1", 0], "b": ["2", 0]}}}
        self.assertEqual(provenance.sign_file(path, prompt=prompt, node_id="out")["unknown"], ["provider"])
        claim = self.claims(path)["ai.matlowai.provenance"]
        self.assertEqual((claim["provider"], claim["system_source"], claim["parts_complete"]), ("unknown", "workflow_parts", True))
        self.assertIn({"role": "adapter", "file": "pika_h3_flex_fl2va_v1_bf16.safetensors", "published_at": "Comfy-Org/MiniMax-H3",
                       "matched_by": "file name"}, claim["parts"])

    def test_signing_switch(self):
        on, off = provenance.SIGNING
        for kind in provenance.CANNOT_SIGN:
            self.assertIn("cannot be signed", provenance.signing_problem(kind, on))
            self.assertIn("cannot be signed", provenance.signing_problem(kind, None))
            self.assertIs(provenance.signing_problem(kind, off), True)
            self.assertIs(provenance.signing_problem(kind, on, provenance.PASS_THROUGH), True)
        for kind in ("mp4", "mov", "auto", "png", "webp", "flac", "mp3", "wav", None):
            self.assertIs(provenance.signing_problem(kind, on), True)
        self.assertIn("must be one of", provenance.signing_problem("mp4", "false"))
        path = self.home / "off.png"
        Image.new("RGB", (16, 16)).save(path)
        before = path.read_bytes()
        with self.assertNoLogs(provenance._LOG, level="WARNING"):
            status = provenance.sign_file(path, signing=off)
        self.assertEqual((status["signed"], status["skipped"], path.read_bytes()), (False, True, before))
        self.assertFalse(list(self.home.glob("off*.provenance.json")))
        buf, status = provenance.sign_buffer(io.BytesIO(before), ".png", signing=off)
        self.assertEqual((status["action"], buf.read()), ("signing_off", before))
        self.assertTrue(provenance.sign_file(path, signing=on, system_version="Example v1")["signed"])

    def test_unknown_label_and_private_notes(self):
        path = self.home / "unknown.png"
        Image.new("RGB", (16, 16)).save(path)
        with self.assertLogs(level="WARNING") as warnings:
            status = provenance.sign_file(path, system_version="/private/data", provider="")
        self.assertCountEqual(status["unknown"], ["system", "provider"])
        claim = self.claims(path)["ai.matlowai.provenance"]
        self.assertEqual((claim["provider"], claim["system"]), ("unknown", "unknown"))
        self.assertIn("unknown", " ".join(warnings.output))
        self.assertEqual(provenance.public_notes(r"C:\private\test"), "[omitted]")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg needed for MP4 fixture")
    def test_relay_final_export(self):
        # Run the actual RelayVSR output adapter. Only the renderer and Comfy file wrapper are simulated.
        original = self.home / "upscaled.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x96:r=12",
                        "-frames:v", "12", "-c:v", "libx264", str(original)], check=True)

        class Video:
            def save_to(self, path, **encoding):
                shutil.copyfile(original, path)

        variant = next(iter(relay.VARIANTS))
        with patch.object(relay, "_video_from_file", return_value=Video()):
            video = relay._relay_output(original, {"variant": variant})
        target = self.home / "final.mp4"
        final, status = provenance.save_video(video, target, {"ai_action": "auto", "provider": "Example"})
        self.assertTrue(status["signed"])
        assertions = self.claims(final)
        record = assertions["ai.matlowai.provenance"]
        self.assertEqual(record["system"], "RelayVSR " + variant)
        self.assertEqual(record["action"], "altered")
        actions = assertions["c2pa.actions.v2"]["actions"]
        self.assertEqual(actions[-1]["action"], "c2pa.edited")
        self.assertTrue(actions[-1]["digitalSourceType"].endswith("/compositeWithTrainedAlgorithmicMedia"))
        self.assertEqual(provenance.video_options(video, {"ai_action": "generated"})["ai_action"], "generated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
