"""Run directly with the ComfyUI interpreter. No GPU or weights needed."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mai_provenance as provenance


def test_credentials(tmp_path):
    from cryptography import x509
    with patch.object(Path, "home", return_value=tmp_path):
        first = provenance.credentials()
        assert first == provenance.credentials()
        leaf = x509.load_pem_x509_certificate(first[0])
        assert leaf.subject != leaf.issuer
        assert "MATLOWAI" not in leaf.subject.rfc4514_string()
        folder = next((tmp_path / ".config" / "mai-signing").iterdir())
        try:
            provenance.issue(folder)
        except FileExistsError:
            pass
        else:
            raise AssertionError("credential overwrite")
        assert first == provenance.credentials()


def test_media(tmp_path):
    import c2pa
    path = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x96:r=12",
                    "-f", "lavfi", "-i", "anullsrc", "-t", "1", "-c:v", "libx264",
                    "-c:a", "aac", str(path)], check=True)
    original = path.read_bytes()
    with patch.object(Path, "home", return_value=tmp_path):
        seen = set()
        for action in ("generated", "altered"):
            path.write_bytes(original)
            result = provenance.sign_file(path, system_version="Test v1", ai_action=action)
            assert result["signed"] and result["id"] not in seen
            seen.add(result["id"])
            with c2pa.Reader(path) as reader:
                assert reader.get_validation_state() in ("Valid", "Trusted")
                assertions = reader.get_active_manifest()["assertions"]
                claim = next(x["data"] for x in assertions if x["label"] == "ai.matlowai.provenance")
                assert claim["system"] == "Test v1" and claim["action"] == action
                assert claim["id"] == result["id"] and claim["time"].endswith("Z")
                assert claim["provider"] == "unknown"
                assert str(tmp_path) not in reader.json()
            signed, status = provenance.sign_buffer(io.BytesIO(original), ".mp4")
            assert status["signed"] and signed.getvalue() != original
        for failure in (patch.dict(sys.modules, {"c2pa": None}),
                        patch.object(provenance.os, "replace", side_effect=OSError),
                        patch.object(provenance, "credentials", side_effect=FileNotFoundError)):
            path = tmp_path / ("failure-" + str(id(failure)) + ".mp4")
            path.write_bytes(original)
            with failure:
                assert not provenance.sign_file(path)["signed"]
            assert path.read_bytes() == original
            assert not json.loads(path.with_suffix(".mp4.provenance.json").read_text())["signed"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder, patch.dict(provenance.os.environ, {"MAI_C2PA_KEY": "", "MAI_C2PA_CERT": ""}):
        test_credentials(Path(folder))
        test_media(Path(folder))
    print("PASS")
