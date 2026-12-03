from itertools import permutations
from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/rind3d_locator/decomposition'))
from graph_data import observation_features, collate, RunGraph, peel_window, observed, TOL
from model import Decomposer, inputs, loss, metric_totals, verify
from matching import match
from train_decomposition import summarize


def example():
    code = np.broadcast_to(np.array([0,1,0,2,3,2],np.uint8),(6,6,6)).copy()
    code[0,0,:] = 16
    lut = np.zeros(17)
    lut[1:4] = [.5,.8,1.3]
    levels,values = observed(code,lut)
    res = peel_window(levels,values)
    item = observation_features(res.graph)
    item['bits'] = sum(m.astype(np.uint32)<<j for j,m in enumerate(res.masks))
    item['a'] = np.array(res.intensities)
    return res,item,levels


class DecompositionTests(unittest.TestCase):
    def test_validation_scores_roundtrip_in_safe_resume_checkpoint(self):
        totals = np.zeros((3,8),np.float64)
        totals[1] = [2,1,2,1,1.5,1,0,1]
        val = summarize(totals)
        score = .5*(val['count_accuracy']+val['layer_accuracy_iou90'])
        checkpoint = BytesIO()
        torch.save(dict(best_score=score),checkpoint)
        checkpoint.seek(0)
        self.assertEqual(torch.load(checkpoint,weights_only=True)['best_score'],.5)

    def test_compressed_labels_and_voxel_weighting(self):
        res,item,levels = example()
        self.assertEqual(int(item['volume'].sum()),210)
        self.assertEqual(len(res.masks),2)
        batch = collate([item])
        target = batch['target']
        torch.testing.assert_close((target.double()*batch['amp'][:,:,None]).sum(1),batch['y'])
        for i,m in enumerate(res.masks):
            self.assertEqual(int((target[0,i]*batch['volume'][0]).sum()),int(res.graph.expand(m).sum()))
            self.assertFalse(res.graph.expand(m)[levels==4].any())
        measured = item.copy()
        del measured['bits'],measured['a']
        for u,v in zip(inputs(batch),inputs(collate([measured]))):
            torch.testing.assert_close(u,v)

    def test_assignment_and_permutation_invariance(self):
        for n in range(1,7):
            cost=torch.rand(3,n,n)
            count=torch.full((3,),n)
            a=match(cost,count,count)
            for i in range(3):
                ref=min(sum(float(cost[i,j,k]) for j,k in enumerate(p)) for p in permutations(range(n)))
                self.assertAlmostEqual(float(cost[i,torch.arange(n),a[i]].sum()),ref,places=5)
        _,item,_=example()
        batch=collate([item])
        torch.manual_seed(2)
        model=Decomposer(4,24)
        counts,logits,_=model(*inputs(batch))
        original=loss(counts,logits,batch)
        permuted=dict(batch,amp=batch['amp'].flip(1),target=batch['target'].flip(1))
        torch.testing.assert_close(original,loss(counts,logits,permuted))
        original.sum().backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(p.grad.isfinite().all())

    def test_conservation_and_missing_layers(self):
        _,item,_=example()
        batch=collate([item])
        t=batch['target']
        c=torch.tensor([2])
        a,ok=verify(t,c,batch['y'],batch['volume'])
        self.assertTrue(ok.item())
        residual=batch['y']-(a[:,:,None]*t).sum(1)
        self.assertGreaterEqual(float(residual.min()),0)
        self.assertLessEqual(float(residual.max()),TOL)
        torch.testing.assert_close(a,batch['amp'])
        self.assertFalse(verify(t[:,:1],torch.tensor([1]),batch['y'],batch['volume'])[1].item())
        duplicate=t[:,:1].expand(-1,2,-1)
        self.assertFalse(verify(duplicate,c,t[:,0].double()*.5,batch['volume'])[1].item())
        stats=metric_totals(torch.tensor([[4.,0.,0.]]),t[:,:1],batch)
        self.assertEqual(stats[2,:4].tolist(),[1,0,2,1])
        stats=metric_totals(torch.tensor([[0.,4.,0.]]),t.flip(1),batch)
        self.assertEqual(stats[2,:6].tolist(),[1,1,2,2,2,1])

    def test_blind_inference_handles_constants_and_returns_native_masks(self):
        model=Decomposer(2,24).eval()
        y = np.zeros((4,4,4),np.float64)
        solid = np.zeros_like(y,bool)
        self.assertEqual(model.decompose_window(y,solid)['status'],'skip')
        # Force a single layer over the positive (non-obstacle) region.
        with torch.no_grad():
            for p in model.parameters(): p.zero_()
            model.bias.bias.fill_(2.)
        y[1:]=.6
        solid[1,0]=True
        y[solid]=0
        out=model.decompose_window(y,solid)
        self.assertEqual(out['status'],'complete')
        np.testing.assert_array_equal(out['masks'][0],y>0)
        np.testing.assert_allclose(out['intensities'],[.6],rtol=0,atol=TOL)


if __name__=='__main__':
    unittest.main()
