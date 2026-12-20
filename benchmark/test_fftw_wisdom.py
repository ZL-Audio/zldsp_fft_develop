"""Exercise the CLI and bundled FFTW across independent benchmark processes."""

import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

import run


class WisdomTests(unittest.TestCase):
    def test_pace_cpu_directories(self):
        # Different jobs share a cache root and may be pinned to a CPU
        # other than the first one in /proc/cpuinfo.
        info = ("processor : 0\nmodel name : Intel(R) Xeon(R) 6972P\n\n"
                "processor : 12\nmodel name : AMD EPYC 9534 64-Core Processor\n\n"
                "processor : 13\nmodel name : AMD EPYC 9534 64-Core Processor\n")
        options = ["rfft", "5", "25", "--avx2", "--fftw-wisdom-dir", "shared"]
        plan = run.parse_args(["fftw-measure", *options, "--artifacts-dir", "job-1"])
        measure = run.parse_args(["throughput", *options, "--libraries", "fftw3", "--artifacts-dir", "job-2"])

        def directory(args, cpu):
            with patch.object(os, "sched_getaffinity", create=True, return_value={cpu}):
                return run.fftw_wisdom_dir(args)

        with patch.object(sys, "platform", "linux"), patch("builtins.open", mock_open(read_data=info)), \
                patch.object(platform, "system", return_value="Linux"), \
                patch.object(platform, "machine", return_value="x86_64"):
            intel = directory(plan, 0)
            amd = directory(plan, 12)
            self.assertIn("6972P", intel.parent.name)
            self.assertIn("9534", amd.parent.name)
            self.assertEqual(amd.name, "rfft-float-avx2")
            self.assertNotEqual(intel, amd)
            self.assertEqual(amd, directory(measure, 13))
            with patch.object(platform, "node", return_value="pace-node"):
                self.assertIn("pace-node", directory(measure, 99).parent.name)

    def test_plan_reuse_and_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "wisdom cache"
            results = root / "results.json"

            def invoke(operation, *options, success=True, order="5"):
                command = [sys.executable, str(Path(__file__).with_name("run.py")), operation,
                           "rfft", order, order, "--artifacts-dir", str(root), "--fftw-wisdom-dir", str(cache),
                           *options]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0 if success else 1, result.stdout + result.stderr)
                return result

            timing = ("--libraries", "fftw3", "--skip-build", "--min-time", "0.001",
                      "--repeats", "2", "--json", str(results))
            strict = (*timing, "--fftw-wisdom", "only")
            build = invoke("throughput", "--libraries", "fftw3", "--build-only")
            if platform.machine().lower() in ("arm64", "aarch64"):
                if sys.platform == "darwin":
                    self.assertIn("FFTW_MEASURE timer: mach_absolute_time", build.stderr)
                elif sys.platform.startswith("linux"):
                    self.assertRegex(build.stderr, "FFTW_MEASURE timer: (CNTVCT_EL0|portable slow timer)")
            self.assertFalse(cache.exists())
            missing = invoke("throughput", *strict, success=False)
            self.assertIn("Missing or incompatible FFTW wisdom", missing.stderr)
            self.assertFalse(cache.exists())

            invoke("fftw-measure", "--skip-build")
            path, = cache.rglob("*.wisdom")
            self.assertEqual(path.parts[-2:], ("rfft-float-default", "5.wisdom"))
            self.assertIn("fftwf_wisdom", path.read_text())
            original = path.stat().st_mtime_ns
            invoke("fftw-measure", "--skip-build")
            invoke("throughput", *strict)
            self.assertEqual(path.stat().st_mtime_ns, original)
            rows = json.loads(results.read_text())["results"]
            self.assertEqual({(row["direction"], row["samples"]) for row in rows},
                             {("forward", 2), ("backward", 2)})

            path.write_text("incomplete")
            invoke("throughput", *strict, success=False)
            invoke("throughput", *timing, "--fftw-wisdom", "off")
            self.assertEqual(path.read_text(), "incomplete")
            invoke("throughput", *timing, "--fftw-wisdom", "auto")
            invoke("throughput", *strict)
            self.assertEqual(list(path.parent.iterdir()), [path])

            # Successful import alone does not prove that this size is covered.
            invoke("fftw-measure", "--skip-build", order="4")
            path.write_bytes(path.with_name("4.wisdom").read_bytes())
            invoke("throughput", *strict, success=False)
            invoke("fftw-measure", "--skip-build")
            invoke("throughput", *strict)


if __name__ == "__main__":
    unittest.main()
