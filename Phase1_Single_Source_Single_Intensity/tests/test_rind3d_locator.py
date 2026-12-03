"""Regression checks for the v3 source pairing, volume baseline and distributed batching."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

PHASE1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE1 / "tools/rind3d_locator"))
from locator_data import Dataset, SCENE, collate, features
from metrics import uniform_probability, cells_xyz
from train import Batches, Locator, sparse_scores, step
from student import full_logmass

ROOT = PHASE1.parent / "Phase4_Multi_Source_3D/data/rind3d_v3_benchmark_256"


def packed_row(side, seed):
    rng = np.random.default_rng(seed)
    solid = rng.random((side, side, side)) < .15
    lit = rng.random(solid.shape) < .34
    packed = np.stack([np.packbits(solid), np.packbits(lit)])
    return dict(bits=packed, origin=[33, 101, 619], side=side, cells=np.array([0,1]),
                q=np.array([.4,.6]), valid=True, source=None, key=(0,0,0)), solid, lit


class LocatorTests(unittest.TestCase):
    def test_zyx_to_xyz_and_free_edges_match_reference(self):
        from featlib import pooled
        one, sol, lit = packed_row(64, 42)
        two, sol2, lit2 = packed_row(128, 43)
        three, sol3, lit3 = packed_row(256, 44)
        batch = collate([two,three,one,two])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        observed = features(batch, device).cpu().numpy()
        for result, s, l in zip(observed, (sol2,sol3,sol,sol2), (lit2,lit3,lit,lit2)):
            reference, *_ = pooled(s, l, 32)
            np.testing.assert_array_equal(result, reference)

    def test_uniform_support_and_sparse_loss_agree_with_dense(self):
        one, _, _ = packed_row(64, 2)
        batch = collate([one])
        zero = Locator().eval()
        with torch.no_grad():
            ce, emb = step(zero, batch, torch.device("cpu"), False)
            values = sparse_scores(ce, batch)[0]
            self.assertAlmostEqual(float(values[0]), float(values[1]), places=5)
            p = full_logmass(zero, emb, batch["origin"], batch["side"]).exp().ravel()
            u = uniform_probability(cells_xyz(torch.arange(len(p))), batch["origin"][0],batch["side"][0])
            torch.testing.assert_close(p.double(),u,rtol=3e-6,atol=1e-13)
            self.assertAlmostEqual(float(p.double().sum()), 1., places=5)

    def test_ddp_tail_is_counted_once_even_when_some_ranks_are_empty(self):
        table = np.zeros(3, dtype=SCENE)
        table["masks"][:,0] = [3,1,1]
        ds = Dataset(Path("."),table,"train")
        for train in (True, False):
            shards = [list(Batches(ds,2,rank,3,train,17)) for rank in range(3)]
            self.assertEqual(sorted(i for batches in shards for row in batches for i in row if i>=0), list(range(4)))
            if train:
                self.assertEqual(len({len(l) for l in shards}), 1)
        ds.keys = ds.keys[:1]
        self.assertEqual(list(Batches(ds,2,2,3,True,17)), [[-1]])
        self.assertEqual(list(Batches(ds,2,2,3,False,17)), [])

    @unittest.skipUnless((ROOT/"CONTRACT.json").exists(), "real 256-scene pilot not installed")
    def test_real_three_source_window_joins_only_the_edge_forming_channel(self):
        from rind3d_100k.storage import labels_path, scene_path, sha256_file
        slot=2
        with np.load(scene_path(ROOT,slot)) as sc:
            meta=json.loads(sc["meta"].tobytes())
            w=sc["windows"][0]
        table=np.zeros(1,dtype=SCENE)
        table["slot"]=slot
        table["id"]=meta["scene_id"].encode()
        table["physical"]=sha256_file(scene_path(ROOT,slot)).encode()
        table["labels"]=sha256_file(labels_path(ROOT,slot)).encode()
        table["sides"][0,0]=w["L"]
        table["masks"][0,0]=w["mask"]
        ds=Dataset(ROOT,table,"train")
        self.assertEqual(ds.keys.tolist(), [[0,0,2]])
        example=ds[0]
        self.assertIsNone(example["source"])
        self.assertEqual(example["key"],(2,0,2))
        self.assertEqual(len(example["q"]),103)
        self.assertAlmostEqual(example["q"].sum(),1.0)


if __name__ == "__main__":
    unittest.main()
