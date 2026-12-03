"""Paired experiment invariants checked against the native v3 reader."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

PHASE1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE1 / 'tools/rind3d_locator'))
from locator_data import SCENE
from window_data import Windows, acquire, fuse_targets, mixed_input
from fields import fused
from v3_windows import WindowScene
from rind3d_100k.storage import labels_path, scene_path, sha256_file
from ablation_model import LayerDecoder, WindowLocator

ROOT = PHASE1.parent / 'Phase4_Multi_Source_3D/data/rind3d_v3_benchmark_256'


class AblationTests(unittest.TestCase):
    def test_direct_sparse_validation_matches_dense_at_nonuniform_weights(self):
        torch.manual_seed(109)
        model = WindowLocator('direct').eval()
        with torch.no_grad():
            model.locator.coarse_head[-1].weight.normal_(0,.1)
            model.locator.fine_head.weight.normal_(0,.1)
            x = torch.rand(2,4,32,32,32)*255
            origin = torch.tensor([[120,201,512],[234,80,371]])
            side = torch.tensor([64,128])
            rows = [[(np.array([0,1,2]),np.array([.12,.73,.15]))],
                    [(np.array([21,183920]),np.array([.56,.44]))]]
            _, ce = model(x,origin,side,[],rows)
            for i,[(c,q)] in enumerate(rows):
                lp,_ = model.predict(x[i:i+1],origin[i:i+1],side[i:i+1])
                expected = -(lp[c].double()*torch.from_numpy(q)).sum()
                torch.testing.assert_close(ce[i].double(),expected,rtol=2e-6,atol=1e-6)

    def test_max_fusion_and_single_layer_identity(self):
        p = (np.array([1,7]),np.array([.2,.8]))
        q = (np.array([3,7]),np.array([.6,.4]))
        c,v = fuse_targets([q,p])
        np.testing.assert_array_equal(c,[1,3,7])
        np.testing.assert_allclose(v,np.array([.2,.6,.8])/1.6)
        np.testing.assert_array_equal(fuse_targets([p])[1],p[1])

    def test_assignment_supervision_invariant_to_teacher_order(self):
        torch.manual_seed(3)
        m=LayerDecoder()
        inputs=torch.rand(1,4,8,8,8)*255
        output=m(inputs)
        targets=[torch.rand_like(inputs[0])*255 for _ in range(3)]
        torch.testing.assert_close(m.supervision(*output,[targets]),m.supervision(*output,[targets[::-1]]))

    @unittest.skipUnless((ROOT/'CONTRACT.json').exists(),'pilot not installed')
    def test_acquired_response_and_fields_match_delivery_including_constant_sources(self):
        multiple=False
        checked_constant=False
        for slot in (1,2):
            reference=WindowScene(ROOT,slot)
            sc=reference.scene
            tab=np.zeros(1,dtype=SCENE)
            tab['id']=sc.meta['scene_id'].encode()
            tab['slot'],tab['split'],tab['k']=slot,2,sc.k
            tab['physical']=sha256_file(scene_path(ROOT,slot)).encode()
            tab['labels']=sha256_file(labels_path(ROOT,slot)).encode()
            tab['sides'][0]=sc.W['L']
            tab['masks'][0]=sc.W['mask']
            ds=Windows(ROOT,tab,'test')
            # Check one actual multiple-target window and the known constant-source case.
            candidates=[i for i,w in enumerate(sc.W) if w['L']==64 and int(w['mask']).bit_count()>1]
            for w in (candidates[:1] if slot==1 else [0]):
                row=ds[w]
                example=reference.window(w)
                y,solid,layers=acquire(row,torch.device('cpu'),with_layer_targets=True)
                np.testing.assert_allclose(y.numpy(),example['response'],atol=1e-15,rtol=0)
                np.testing.assert_array_equal(solid.numpy(),example['solid'])
                np.testing.assert_array_equal(row['labeled'],example['label_source_ids'])
                targets=fused(list(example['source_fields'].values()))
                np.testing.assert_array_equal(row['target'][0],targets[0])
                np.testing.assert_allclose(row['target'][1],targets[1],rtol=1e-12)
                self.assertEqual(len(layers),len(row['labeled']))
                self.assertEqual(tuple(mixed_input(y,solid).shape),(4,32,32,32))
                multiple |= len(layers)>1
                if slot==2:
                    self.assertEqual(row['labeled'],[2])
                    self.assertGreater(float(y[~solid].min()),0.)
                    checked_constant=True
        self.assertTrue(multiple and checked_constant)


if __name__=='__main__':
    unittest.main()
