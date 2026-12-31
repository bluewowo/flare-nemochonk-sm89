"""CPU-only packaging tests. No server, network or GPU required."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_snapshot import validate

HERE = Path(__file__).resolve().parent


class Deployment(unittest.TestCase):
    def test_help_without_a_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "state"
            for name in ("nemo.sh", "prepare.sh", "scripts/deploy.sh", "scripts/setup_env.sh",
                         "scripts/build_runtime.sh", "scripts/prepare_runtime.sh"):
                result = subprocess.run(
                    [HERE / name, "--help"], cwd=folder, env=dict(os.environ, NEMO_STATE=str(state)),
                    capture_output=True, text=True, timeout=5, check=True,
                )
                self.assertIn(Path(name).name, result.stdout)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_deployment_inputs(self):
        for name in ("recipes", "inference", "flashinfer", "runtime-0711"):
            patch = HERE / "patches" / f"{name}.patch"
            self.assertTrue(patch.is_file() and not patch.is_symlink() and patch.stat().st_size)
            subprocess.run(["git", "apply", "--stat", patch], check=True, stdout=subprocess.DEVNULL)


class Profile(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.env = dict(
            os.environ,
            NEMO_STATE=str(self.root),
            PATH=f"{self.root}:" + os.environ["PATH"],
        )
        self.cmd("init")
        for program in ("ignition", "flare"):
            path = self.root / program
            path.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            path.chmod(0o700)
        self.snapshot = (
            self.root
            / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
        )
        self.snapshot.mkdir(parents=True)
        (self.snapshot / "consolidated.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "part.safetensors"}})
        )
        for name in ("params.json", "tekken.json"):
            (self.snapshot / name).write_text("{}")
        self.part = self.snapshot / "part.safetensors"
        header = json.dumps(
            {"a": {"data_offsets": [0, 1], "shape": [1], "dtype": "U8"}}
        ).encode()
        self.part.write_bytes(len(header).to_bytes(8, "little") + header + b"x")

    def cmd(self, *args):
        return subprocess.run(
            [HERE / "nemo.sh", *args],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

    def test_export_and_reserve(self):
        args = self.cmd("export")
        self.assertIn("nemochonk-nano", args)
        self.assertNotIn("--publisher-key", args)
        self.assertEqual(args[args.index("--prefill-chunk-size") + 1], "8192")
        (self.root / "development-publisher.json").write_text("[]")
        self.assertIn("--publisher-key", self.cmd("export"))
        for profile, reserve in [("reserved", True), ("dedicated", False)]:
            args = self.cmd("run", self.part, profile)
            self.assertEqual("--memory-limit=-1110M" in args, reserve)
            self.assertIn("127.0.0.1", args)
            self.assertIn("8085", args)

    def test_attach_checks_metadata_and_preserves_an_existing_snapshot(self):
        local = self.root / "snapshot"
        self.snapshot.rename(local)
        (local / "params.json").unlink()
        with self.assertRaises(subprocess.CalledProcessError):
            self.cmd("attach", local)
        self.assertFalse(self.snapshot.is_symlink())
        for name in ("params.json", "tekken.json"):
            (local / name).write_text("{}")
        self.cmd("attach", local)
        self.cmd("check")
        self.assertEqual(self.snapshot.resolve(), local)
        with self.assertRaises(subprocess.CalledProcessError):
            self.cmd("attach", local)
        self.assertEqual(self.snapshot.resolve(), local)

    def test_metadata_required_for_check_and_export(self):
        (self.snapshot / "tekken.json").write_bytes(b"")
        for action in ("check", "export"):
            with self.assertRaises(subprocess.CalledProcessError) as error:
                self.cmd(action)
            self.assertIn("tekken.json", error.exception.stderr)

    def test_refuse_overwrite_and_truncation(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.cmd("init")
        self.part.write_bytes(self.part.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            validate(self.snapshot)
        with self.assertRaises(subprocess.CalledProcessError):
            self.cmd("export")


if __name__ == "__main__":
    unittest.main()
