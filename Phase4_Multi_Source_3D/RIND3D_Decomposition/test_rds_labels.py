import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import build_rds_labels as labels


class RDSLabelTests(unittest.TestCase):
    def test_strengths_are_fixed_per_scene_and_distinct(self):
        a = labels.source_strengths(3, 17, 4, .05)
        np.testing.assert_array_equal(a, labels.source_strengths(3, 17, 4, .05))
        self.assertFalse(np.array_equal(a, labels.source_strengths(3, 18, 4, .05)))
        self.assertFalse(np.array_equal(a, labels.source_strengths(4, 17, 4, .05)))
        many = labels.source_strengths(1, 1, 10000, .05)
        self.assertEqual(len(np.unique(many)), 10000)
        self.assertTrue(((many > .05) & (many <= 1)).all())

    def test_solid_voxels_carry_no_response_and_constant_windows_are_skipped(self):
        solid = np.zeros((4, 4, 4), bool)
        solid[0] = True
        responses = np.ones((2, 4, 4, 4), bool)
        self.assertEqual(labels.window_response(responses, solid, [.3, .4])[solid].max(), 0)
        result = labels.label_window(responses, solid, [.3, .4], tolerance=1e-9, max_layers=8)
        self.assertEqual(result["reason"], "constant_response")

    def test_labels_round_trip_and_audit(self):
        solid = np.zeros((4, 4, 4), bool)
        responses = np.zeros((2, 4, 4, 4), bool)
        responses[0, :, :2] = responses[1, :, :, 1:3] = True
        result = labels.label_window(responses, solid, [.3, .55], tolerance=1e-9, max_layers=8)
        self.assertTrue(result["matches_effective_layers"])
        self.assertEqual(result["effective_count"], 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.npz"
            np.savez(path, masks_5=np.packbits(result["masks"].reshape(2, -1), axis=1), intensities_5=result["intensities"])
            masks, strengths = labels.load_masks(path, 5, 4)
        np.testing.assert_array_equal(masks, result["masks"])
        np.testing.assert_allclose(np.sort(strengths), [.3, .55])

    def test_summary(self):
        rows = [dict(L=64, status="complete", reason=None, effective_count=2, matches_effective_layers=True,
                     reconstruction_max_error=0.), dict(L=64, status="skip", reason="constant_response")]
        summary = labels.summarize(rows)
        self.assertEqual(summary["status"], {"complete": 1, "constant_response": 1})
        self.assertEqual(summary["audit"]["L64_layers2"], {"windows": 1, "layers_equal_effective_layers": 1.})
        json.dumps(labels.summarize([]))


if __name__ == "__main__":
    unittest.main()
