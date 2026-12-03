"""Check observation accounting, native coordinates, RDS equivalence and field fusion."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools/rind3d_locator/budget'),str(ROOT/'tools/rind3d_locator')]
import locator_data
from rind3d_100k.storage import SceneFile,scene_path
from scene import ZONE,setup_box,diagnostic_rows,observed_features,layer_features
from peeling import decompose, peel_window
from scene import observed
from audit_rds import evaluate_peel, summary as summarize_rds
from rds import rds_decomposition
from active import Frontier,Tracks,prior,Policy,policy_batches,edge_fraction,batch_fields,field,student_fields,episode
from active import DEFAULT_BUDGETS,voxel_budget,action_features
from render_worker import render_bound
from window_data import binary_input,mixed_input,boundary
from experiment import pin_archive_locator, locator_checkpoint, comparison, scales
from student import Student

PILOT=locator_data.SERVER/'data/rind3d_v3_benchmark_256'


class BudgetTests(unittest.TestCase):
    def test_multibudget_world_voxels_and_policy_inputs(self):
        source_prior=prior(torch.device('cpu'))
        policy=Policy(budget_conditioned=True)
        caps=[voxel_budget(p) for p in DEFAULT_BUDGETS]
        self.assertEqual(caps,[53673984,107347968,544**3])
        for pct,cap in zip(DEFAULT_BUDGETS,caps):
            self.assertLessEqual(cap*100,pct*1024**3)
            cover=Frontier(cap,256)
            cover.add((0,0,0),64,0.)
            _,_,features=action_features(cover,source_prior,budget_conditioned=True)
            self.assertEqual(features.shape[1],16)
            torch.testing.assert_close(features[:,-1],torch.full_like(features[:,-1],cap/1024**3))
            dist,_=policy(features)
            self.assertAlmostEqual(float(dist.probs.detach().sum()),1.,places=5)
            while cover.used<cap:
                coords,side,_,_=cover.candidates()
                cover.add(coords[0],side,0.)
            self.assertEqual(int(cover.seen.sum())*32**3,cap)

    def test_lower_budget_comparison_without_static_controls(self):
        rows=[dict(k=1,scores={arm:{'mass128':v} for arm,v in
              [('uniform',.01),('C',.15),('initial',.03),('random',.1)]})]
        differences=comparison(rows,17)['paired_differences']
        self.assertNotIn('C minus B',differences)
        self.assertAlmostEqual(differences['C minus random']['mass128']['mean'],.05)

    def test_only_verified_student_layers_with_a_free_interface_enter_locator(self):
        v=np.array([0.,.6])
        levels=np.zeros((32,)*3,np.uint8)
        levels[:,16:]=1
        class Decomposition:
            def decompose_graph(self,graph):
                return dict(status='complete',masks=[np.ones(len(graph.value),bool),graph.value>0])
        with patch('active.batch_fields',return_value=torch.tensor([[.2,.8]])) as locator:
            probs,status=student_fields(None,Decomposition(),levels,v,(0,0,0),torch.device('cpu'))
            self.assertEqual(status,'complete')
            self.assertEqual(locator.call_args.args[1].shape,(1,4,32,32,32))
            torch.testing.assert_close(probs[0],torch.tensor([.2,.8]))
        unresolved=SimpleNamespace(decompose_graph=lambda g:dict(status='unresolved',reason='failed_constraint'))
        with patch('active.batch_fields',side_effect=AssertionError('invalid evidence used')):
            self.assertEqual(student_fields(None,unresolved,levels,v,(0,0,0),'cpu'),([], 'failed_constraint'))
            self.assertEqual(student_fields(None,None,levels,v[:1],(0,0,0),'cpu'),([], 'constant_response'))

    def test_blind_student_rollout_charges_uninformative_tiles(self):
        class Sensor:
            lut=np.arange(17,dtype=float)
            def read(self,origin,side):return np.zeros((side,)*3,np.uint8)
            @property
            def xyz(self):raise AssertionError('policy read hidden source coordinates')
        protocol=dict(initial=32,side=64,max_tile=32,seed=17,beta=.5)
        row=dict(slot=10)
        with patch('active.rds_fields',side_effect=AssertionError('unexpected RDS fallback')):
            p,path,_=episode(Sensor(),None,Policy(),row,protocol,torch.device('cpu'),decomposer=object())
        self.assertEqual(len(path),8)
        self.assertEqual(len({tuple(s['origin']) for s in path}),8)
        self.assertEqual(path[-1]['used'],64**3)
        self.assertTrue(all(s['decomposition_status']=='constant_response' for s in path))
        torch.testing.assert_close(p,prior(torch.device('cpu')))

    def test_fixed_protocol_and_paired_report(self):
        self.assertEqual(scales(dict(side=544,finetune_sides=[544])),[544])
        self.assertEqual(scales(dict(side=544,max_tile=256)),[544,256,128,64,32])
        records=[dict(k=k,scores={'A':{'mass128':a},'B':{'mass128':b},'uniform':{'mass128':.01}})
                 for k,a,b in [(1,.1,.3),(3,.4,.5)]]
        report=comparison(records,17)
        self.assertEqual(set(report['scene_means']),{'A','B','uniform'})
        self.assertEqual(set(report['paired_differences']),{'A minus uniform','B minus uniform','B minus A'})
        self.assertAlmostEqual(report['paired_differences']['B minus A']['mass128']['mean'],.15)
        self.assertEqual(report['by_K']['3']['n'],1)

    def test_padded_policy_matches_every_unpadded_term_and_gradient(self):
        torch.manual_seed(91)
        model=Policy()
        steps=[]
        for n in (9,1,3,6):
            x=torch.randn(n,15)
            steps.append(dict(features=x,action=n-1,logp=torch.tensor(-.8),ret=torch.randn(())))
        adv=torch.randn(len(steps))
        expected={}
        def terms(d,v,a,lp,ret,adv):
            logp=d.log_prob(a)
            ratio=(logp-lp).exp()
            obj=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)+.5*(v-ret).square()-.01*d.entropy()
            return torch.stack((logp,v,d.entropy(),obj),-1)
        for i,s in enumerate(steps):
            d,v=model(s['features'])
            values=terms(d,v,torch.tensor(s['action']),s['logp'],s['ret'],adv[i])
            expected[s['action']]=values.detach()
            (values[-1]/len(steps)).backward()
        original=[p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        for x,legal,a,lp,ret,advantages in policy_batches(steps,adv,max_actions=18):
            d,v=model(x,legal)
            values=terms(d,v,a,lp,ret,advantages)
            torch.testing.assert_close(values,torch.stack([expected[int(k)] for k in a]))
            (values[:,-1].sum()/len(steps)).backward()
        for p,g in zip(model.parameters(),original):
            torch.testing.assert_close(p.grad,g)

    def test_online_batched_fields_and_boundary_fraction(self):
        torch.manual_seed(121)
        model=Student().eval()
        device=torch.device('cpu')
        with torch.no_grad():
            model.fine_head.weight.normal_(std=.09)
            model.coarse_head[-1].weight.normal_(std=.09)
            x=torch.rand(2,4,32,32,32)*255
            pos=(61,86,182)
            got=batch_fields(model,x,pos,64,device)
            for i in range(2):
                torch.testing.assert_close(got[i],field(model,x[i],pos,64,device),rtol=5e-6,atol=1e-11)
        rng=np.random.default_rng(19)
        levels=rng.integers(0,5,size=(64,)*3,dtype=np.uint8)
        values=np.array([0,.1,.10000000001,.9])
        reference=observed_features(levels,values,device)[3].mean()/255
        self.assertAlmostEqual(edge_fraction(levels,values,device),float(reference),places=6)

    def test_archive_locator_pins_original_weights_and_checks_scene_split(self):
        table = np.zeros(1, dtype=locator_data.SCENE)
        table['id'] = b'one-scene'
        with TemporaryDirectory() as root:
            source, out = Path(root) / 'teacher-trained', Path(root) / 'budget'
            source.mkdir()
            out.mkdir()
            np.savez(source / 'snapshot.npz', scenes=table)
            signature = hashlib.sha256(table.tobytes()).hexdigest()
            state = dict(recipe=dict(snapshot=signature), model=Student().state_dict(), epoch=1)
            torch.save(state, source / 'best.pt')
            args = SimpleNamespace(output=out, archive_locator=source)
            other_split = table.copy()
            other_split['split'] = 2
            with self.assertRaisesRegex(ValueError, 'scene or split'):
                pin_archive_locator(args, other_split, None)
            record = pin_archive_locator(args, table, None)
            protocol = dict(single_locator=record)
            self.assertEqual(locator_checkpoint(out, 'single', protocol).read_bytes(), (source/'best.pt').read_bytes())
            self.assertEqual(locator_checkpoint(out, 'direct', protocol), out/'fine/direct/best.pt')
            self.assertEqual(locator_checkpoint(out, 'single', {}), out/'fine/single/best.pt')
            args.archive_locator = None
            self.assertEqual(pin_archive_locator(args, table, protocol), record)

    def test_exact_full_budget_and_face_connectivity(self):
        rng=np.random.default_rng(27)
        for slot in (0,19,71):
            start,fixed=setup_box(slot,17,544,64)
            self.assertTrue(np.all(np.array(start)>=fixed) and np.all(np.array(start)+64<=np.array(fixed)+544))
            f=Frontier(544**3,256);f.add(start,64,0.)
            while f.used<f.budget:
                boxes,s,_,_=f.candidates()
                origin=boxes[rng.integers(len(boxes))]
                o=origin//32;e=o+s//32
                self.assertFalse(f.seen[tuple(slice(x,y) for x,y in zip(o,e))].any())
                self.assertTrue(any(f.seen[tuple(slice(x,y) if i!=axis else slice(b,b+1)
                                  for i,(x,y) in enumerate(zip(o,e)))].any()
                               for axis in range(3) for b in (o[axis]-1,e[axis]) if 0<=b<ZONE//32))
                f.add(origin,s,0.)
            self.assertEqual(f.used,160989184)
            self.assertEqual(f.seen.sum()*32**3,f.used)

    def test_masks_vs_canonical(self):
        rng=np.random.default_rng(38)
        for _ in range(6):
            levels=np.repeat(rng.integers(0,5,(3,3,3),dtype=np.uint8),2,axis=2)
            levels=levels.repeat(2,axis=0).repeat(2,axis=1)
            values=np.array([0,.2,.55,.75])
            sol=levels==4
            original=rds_decomposition(np.r_[values,0.][levels],sol)
            graph,masks,status=decompose(levels,values)
            if original['status']=='complete':
                expected=[m for m in original['masks'] if boundary(torch.from_numpy(m),torch.from_numpy(sol)).any()]
                self.assertEqual(len(expected),len(masks))
                for a,b in zip(expected,masks):np.testing.assert_array_equal(a,graph.expand(b))
            else:self.assertNotEqual(status,'complete')

    def test_rds_rise_seeds_and_oracle_scoring(self):
        def run(bits, amps, max_layers=32):
            n = len(bits)
            code = np.broadcast_to(np.array(bits,np.uint8), (n,n,n)).copy()
            lut = np.array([sum(a for j,a in enumerate(amps) if bits & (1<<j)) for bits in range(16)] + [0.])
            levels, values = observed(code, lut)
            result = peel_window(levels, values, max_layers=max_layers)
            return result, evaluate_peel(result, code, amps)

        # The .5 contribution reappears inside a brighter disconnected component.
        result, exact = run([0,1,0,2,3,2], [.5,.8])
        np.testing.assert_array_equal(result.graph.expand(result.masks[0])[0,0], [0,1,0,0,1,0])
        np.testing.assert_allclose(result.intensities, [.5,.8])
        self.assertEqual(exact['boundary_scores'], [1.,1.])
        self.assertEqual(exact['verdict'], 'correct')
        # Identical scalar response from two different source identities within the same atom.
        _, swapped = run([0,1,2], [.5,.5])
        self.assertEqual((swapped['verdict'],swapped['effective_count']), ('indistinguishable',2))
        _, ambiguous = run([0,1,2], [.4,.7])
        self.assertEqual(ambiguous['verdict'], 'indistinguishable')
        # Two coincident physical supports are one effective layer; strength is summed.
        _, merged = run([0,3,3], [.3,.8])
        self.assertEqual((merged['verdict'], merged['effective_count']), ('correct',1))
        # Uniform illumination is retained for decomposition and excluded from localisation.
        _, neutral = run([1,3,1], [.25,.75])
        self.assertEqual((neutral['verdict'],neutral['layer_count'],neutral['locator_layers']), ('correct',2,1))
        _, constant = run([1,16,1], [.5])
        _, solid = run([16,16,16], [.5])
        _, capacity = run([0,1,3,2], [.3,.5], max_layers=1)
        self.assertEqual(capacity['audit_reason'], 'layer_capacity_exceeded')
        stats = summarize_rds((3,r) for r in (exact,swapped,ambiguous,merged,neutral,constant,solid,capacity))
        self.assertEqual(stats['all']['counts'], dict(correct=3,indistinguishable=2,failure=1))
        self.assertEqual((stats['all']['judged'],stats['all']['skipped']), (6,2))

    def test_unobserved_source_strengths_do_not_enter_response_alphabet(self):
        c=np.array([0,1,2,16],np.uint8).reshape(1,1,4)
        lut=np.arange(17,dtype=np.float64)
        lut[1:3]=.7
        a,v=observed(c,lut)
        lut[3:16]=70
        b,w=observed(c,lut)
        np.testing.assert_array_equal(v,[0.,.7])
        np.testing.assert_array_equal(v,w)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a.ravel(),[0,1,1,2])

    def test_packed_batch_orientation_and_mixed_tiles(self):
        def pattern(x,y,z):
            return ((x+2*y+z)%11>5),((x+y+3*z)%17==0)
        class Bound:
            def packed_batch(self,origins,side,resolution):
                z,y,x=np.indices((64,)*3)
                return [tuple(np.packbits(a.flatten(),bitorder='little').tobytes() for a in pattern(x+i,y+j,z+k))
                        for i,j,k in origins]
        origin=np.array([64,92,128]);c=render_bound([Bound()],origin,96)
        z,y,x=np.indices(c.shape)
        a,b=pattern(x+origin[0],y+origin[1],z+origin[2])
        np.testing.assert_array_equal(c,a.astype(np.uint8)|(b.astype(np.uint8)<<4))

    @unittest.skipUnless((PILOT/'CONTRACT.json').is_file(),'native pilot absent')
    def test_real_archive_render_and_pooled_features(self):
        scene=SceneFile(scene_path(PILOT,1))
        w=int(np.argmin(scene.W['L']));s=int(scene.W[w]['L'])
        c=diagnostic_rows(scene.P,scene.K,scene.sources(),scene.origin(w),s)
        solid=scene.crop(w,-1)
        np.testing.assert_array_equal(c==16,solid)
        for j in range(scene.k):
            mask=scene.crop(w,j)
            np.testing.assert_array_equal((c&(1<<j))!=0,mask)
        device=torch.device('cpu')
        sol=torch.from_numpy(solid)
        x=layer_features(mask,solid,device)
        torch.testing.assert_close(x,binary_input(torch.from_numpy(mask),sol))
        responses=np.arange(16,dtype=np.float64)/8
        x=observed_features(c,responses,device)
        y=torch.from_numpy(np.r_[responses,0.][c])
        torch.testing.assert_close(x,mixed_input(y,sol))

    def test_consensus_and_independent_source_fusion(self):
        tr=Tracks(torch.full((4,),.25),.6)
        tr.update([torch.tensor([.7,.3,0.,0.]),torch.tensor([0.,0.,.3,.7])])
        tr.update([torch.tensor([.9,.1,0.,0.])])
        p=tr.summary()
        expected=torch.tensor([.9,.1,.3,.7])/2.
        torch.testing.assert_close(p,expected)
        self.assertAlmostEqual(float(prior(torch.device('cpu')).double().sum()),1.,places=6)
