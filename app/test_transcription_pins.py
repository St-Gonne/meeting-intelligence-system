"""Check the public runtime manifests without importing ML packages."""
from pathlib import Path
import re
import unittest


APP = Path(__file__).resolve().parent


def read_pins(path):
    pins = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        package, separator, version = line.partition("==")
        name = re.sub(r"[-_.]+", "-", package.strip().lower())
        if not separator or not version.strip() or name in pins:
            raise ValueError(f"Expected a unique exact pin in {path.name}: {line}")
        pins[name] = version.strip()
    return pins


class TranscriptionPins(unittest.TestCase):
    def test_qwen_direct_pins_match_install_snapshot(self):
        direct = read_pins(APP / "requirements-transcription-qwen.txt")
        snapshot = read_pins(APP / "config/requirements-qwen-snapshot.txt")
        self.assertIn("transformers", direct)
        for package, version in direct.items():
            with self.subTest(package=package):
                self.assertEqual(snapshot.get(package), version)

    def test_transformers_security_floor(self):
        for path in (APP / "requirements-transcription-qwen.txt",
                     APP / "config/requirements-qwen-snapshot.txt",
                     APP / "config/requirements-whispermlx-snapshot.txt"):
            with self.subTest(manifest=path.name):
                # GHSA-p9cj-vqc4-6qf6. These snapshots use final numeric releases.
                version = read_pins(path)["transformers"]
                self.assertRegex(version, r"^\d+\.\d+\.\d+$")
                self.assertGreaterEqual(tuple(map(int, version.split("."))), (5, 25, 0))
