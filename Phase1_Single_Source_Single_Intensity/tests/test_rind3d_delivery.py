"""V3 window selection, strength superposition, and native-label reuse."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
try:
    import zstandard as zstd
except ImportError:
    raise unittest.SkipTest("requires zstandard")

PROJECT = Path(__file__).resolve().parents[1]
SERVER = PROJECT.parent / "Phase4_Multi_Source_3D"
sys.path.insert(0, str(PROJECT / "tools/rind3d_delivery"))
import generate
generate.configure_paths(SERVER)
from rind3d_100k.storage import labels_path, scene_path, task_key
from v3_windows import WindowScene


def json_vector(obj):
    return np.frombuffer(json.dumps(obj).encode(), np.uint8)


def save_scene(root):
    slot = 2
    raw, labels = scene_path(root, slot), labels_path(root, slot)
    for p in (raw.parent, labels.parent, root / "manifest"):
        p.mkdir(parents=True, exist_ok=True)
    rows = np.zeros(12, dtype=[(n, "i4") for n in ("x", "y", "z", "L", "mask")])
    rows["L"], rows["mask"] = 2, 2
    frames, index, metas, status = bytearray(), [], [], {}
    for w in range(12):
        for j, byte in ((-1, 1), (0, 255), (1, 0x55), (2, 1)):
            data = zstd.ZstdCompressor().compress(bytes([byte]))
            index.append((w, j, len(frames), len(data)))
            frames.extend(data)
            if j >= 0:
                key = task_key(slot, w, j)
                status[key] = "certified" if j == 1 else "not_computed"
                if j == 1:
                    metas.append(dict(key=key, status="certified", certificate={"fixture":True},
                                      engine_version="fastlabel-v3.4", tv_bound=0.0))
    np.savez(raw, meta=json_vector(dict(slot=slot, k=3, scene_id="fixture")), windows=rows,
             sources_hex=[[float(v).hex()]*3 for v in (.1, .2, .3)], obs_index=index, obs=np.frombuffer(frames,np.uint8),
             P=[], K=[], geometry=np.empty(0,np.uint8))
    np.savez_compressed(labels, metas=json_vector(metas), status=json_vector(status), offsets=np.arange(13),
                        cell=np.full(12,5), lo=np.full(12,.1), hi=np.full(12,.1))
    for file, manifest, extra in [(raw,root/"manifest/physical.jsonl",
                                   dict(status="accepted",k=3,windows=[[2,2,1]]*12)),
                                  (labels,root/"labels/consolidated.jsonl",{})]:
        manifest.write_text(json.dumps(dict(slot=slot,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**extra)) + '\n')
    return labels


class DeliveryTest(unittest.TestCase):
    def test_only_edge_labeled_and_every_visible_source_contributes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            labels = save_scene(root)
            scene = WindowScene(root, 2)
            x = scene.window(0)
            np.testing.assert_equal(x["source_ids"], [0,1])
            np.testing.assert_equal(x["label_source_ids"], [1])
            self.assertEqual(list(x["source_fields"]), [1])
            np.testing.assert_equal(x["source_fields"][1], ([5], [1.0]))
            a,b = x["strengths"]
            self.assertTrue(0 < a < 1 and 0 < b < 1)
            np.testing.assert_equal(np.unique(x["response"][~x["solid"]]), [a,a+b])
            self.assertEqual(x["response"][x["solid"]].item(), 0)
            np.testing.assert_equal(WindowScene(root,2).window(11)["strengths"], [a,b])
            report, missing = generate.audit(root,range(2,3))
            self.assertEqual(missing, [])
            self.assertEqual(report["certified_labels"], 12)
            labels.unlink()
            self.assertEqual(generate.audit(root,range(2,3))[1], [2])

    def test_real_pilot_complete_without_starting_gpu(self):
        root = SERVER/"data/rind3d_v3_benchmark_256"
        if not (root/"GENERATION_COMPLETE.json").exists():
            self.skipTest("256 pilot not installed")
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp)
            (staging/"RIND3D_Dataset100K").symlink_to(SERVER/"RIND3D_Dataset100K")
            argv = ["generate","pilot","--root",str(root),"--server",str(staging),"--count","256"]
            with patch.object(sys,"argv",argv), patch.object(generate,"generate_range") as run:
                self.assertEqual(generate.main(), 0)
                run.assert_not_called()
        x = WindowScene(root,2).window(0)
        np.testing.assert_equal(x["source_ids"],[0,2])
        self.assertEqual(list(x["source_fields"]),[2])

    def test_only_missing_ranges_sent_to_native(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = SERVER / "RIND3D_Dataset100K/contract/RIND3D_100K_CONTRACT_v3.json"
            (root/"CONTRACT.json").write_bytes(cfg.read_bytes())
            (root/"RIND3D_Dataset100K").symlink_to(cfg.parents[1])
            argv=["generate","full","--server",folder,"--root",folder,"--count","8"]
            with patch.object(sys,"argv",argv),patch.object(generate,"audit",side_effect=[({},[2,3,6]),({},[])]),patch.object(generate,"generate_range") as run:
                self.assertEqual(generate.main(),0)
            self.assertEqual([c.args[2:4] for c in run.call_args_list],[(2,4),(6,7)])
            with patch.object(subprocess,"Popen") as launch:
                launch.return_value.__enter__.return_value.wait.return_value=0
                generate.generate_range(root,root,2,4,"0,1",0)
                command=launch.call_args.args[0]
                self.assertIn("2:4",command)
                self.assertNotIn("--no-labels",command)
                self.assertEqual(command[1],str(root/"RIND3D_Dataset100K/scripts/run_node.py"))
