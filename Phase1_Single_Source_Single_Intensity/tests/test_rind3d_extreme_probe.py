"""Regression checks for the isolated all-dark/all-lit experiment."""
import json
from unittest.mock import patch
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np
try:
    import zstandard
except ImportError:
    raise unittest.SkipTest("requires the RIND3D loader environment")

PROJECT = Path(__file__).resolve().parents[1]
SERVER = PROJECT.parent / "Phase4_Multi_Source_3D"
sys.path.insert(0, str(PROJECT / "tools/rind3d_delivery"))
from extreme_probe import configure_paths, inspect_window, main, supervise
configure_paths(SERVER)
from rind3d_100k.storage import SceneFile, scene_path


class ExtremeProbeTest(unittest.TestCase):
    def test_timeout_reaps_worker(self):
        proc = mp.get_context("spawn").Process(target=time.sleep, args=(60,))
        self.assertEqual(supervise(proc, 1, 1, "timeout fixture"), "timeout")
        self.assertFalse(proc.is_alive())
        self.assertNotEqual(proc.exitcode, 0)

    def test_real_pilot_exposure(self):
        root = SERVER / "data/rind3d_v3_benchmark_256"
        if not scene_path(root, 1).exists():
            self.skipTest("256 pilot not installed")
        for slot, target, expected in [(1, 2, "all_dark"), (2, 0, "all_lit")]:
            scene = SceneFile(scene_path(root, slot))
            info = inspect_window(scene, 0)
            self.assertEqual(info["types"][target], expected)
            free = ~scene.crop(0, -1)
            self.assertEqual(info["free"], free.sum())
            lit = np.stack([scene.crop(0, j) & free for j in range(scene.k)])
            self.assertEqual(info["lit_by_source"], lit.sum(axis=(1, 2, 3)).tolist())
            self.assertEqual(info["any_source_lit_voxels"], lit.any(axis=0).sum())

    def test_real_constant_channels_never_start_worker(self):
        root = SERVER / "data/rind3d_v3_benchmark_256"
        if not scene_path(root, 1).exists():
            self.skipTest("256 pilot not installed")
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["probe", "--server", str(SERVER), "--root", str(root), "--output", tmp,
                    "--case", "1:0:2", "--case", "2:0:0", "--s6-eps", "0.0499", "--compare"]
            with patch.object(sys, "argv", argv), patch("extreme_probe.supervise") as launch:
                self.assertEqual(main(), 0)
                launch.assert_not_called()
            report = json.loads(next(Path(tmp).glob("*/report.json")).read_text())
            self.assertEqual(report["planned"], [])
            self.assertEqual([r["status"] for r in report["trials"]],
                             ["skipped_no_response", "skipped_no_direct_interface"])


if __name__ == "__main__":
    unittest.main()
