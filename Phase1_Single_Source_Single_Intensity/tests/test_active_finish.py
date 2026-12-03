"""Durable evaluation and conservative cross-window update invariants."""
import copy
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

from rind_phase1.active_rl.evaluation_queue import EvaluationQueue
from rind_phase1.active_rl.contribution_tracks import ContributionTracks

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_multisource_active as multi


def assignment(cost):
    # Independent exhaustive oracle, used only for tiny test assignments.
    result=[]
    for matrix in cost:
        p=min(itertools.permutations(range(len(matrix))),key=lambda p:sum(float(matrix[i,j]) for i,j in enumerate(p)))
        result.append(p)
    return torch.tensor(result,device=cost.device)


class QueueTests(unittest.TestCase):
    def test_four_concurrent_workers_commit_each_job_once(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'jobs.sqlite';q=EvaluationQueue(path)
            q.populate([('test',s,512,'ppo') for s in range(40)]);q.close()
            start=threading.Barrier(4)
            def worker(i):
                q=EvaluationQueue(path);start.wait();done=[]
                while True:
                    jobs=q.claim(str(i),3)
                    if not jobs:break
                    q.finish_many(str(i),[(j[0],{'scene':j[2]}) for j in jobs]);done.extend(j[0] for j in jobs)
                q.close();return done
            with ThreadPoolExecutor(4) as pool:ids=list(itertools.chain.from_iterable(pool.map(worker,range(4))))
            self.assertEqual(len(ids),40);self.assertEqual(len(set(ids)),40)
            q=EvaluationQueue(path);self.assertEqual(q.counts(),{'done':40});q.close()

    def test_exclusive_claim_resume_and_atomic_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'jobs.sqlite'
            q=EvaluationQueue(path,{'weights':'fixed'});other=EvaluationQueue(path,{'weights':'fixed'})
            jobs=[('test',2,512,'ppo'),('test',1,512,'ppo')]
            q.populate(jobs+jobs);self.assertEqual(q.counts(),{'pending':2})
            one=q.claim('one',1);two=other.claim('two',1)
            self.assertNotEqual(one[0][0],two[0][0])
            with self.assertRaises(RuntimeError):q.finish(two[0][0],'one',{})
            # A bad result rolls back the entire batch, including a good result.
            other.release('two');two=q.claim('one',1)
            with self.assertRaises(ValueError):q.finish_many('one',[(one[0][0],{'scene':2}),(two[0][0],{'bad':float('nan')})])
            self.assertEqual(q.counts(),{'running':2})
            q.finish_many('one',[(one[0][0],{'scene':2}),(two[0][0],{'scene':1})])
            self.assertEqual(list(other.rows('test')),[{'scene':1},{'scene':2}])
            q.close();other.close()
            resumed=EvaluationQueue(path,{'weights':'fixed'});resumed.populate(jobs)
            self.assertEqual(resumed.counts(),{'done':2});resumed.close()
            with self.assertRaises(ValueError):EvaluationQueue(path,{'weights':'changed'})

    def test_stale_owner_cannot_commit_after_reassignment(self):
        with tempfile.TemporaryDirectory() as directory:
            q=EvaluationQueue(Path(directory)/'jobs.sqlite')
            q.populate([('test',1,512,'ppo')]);job=q.claim('old',1)[0]
            q.db.execute('UPDATE jobs SET heartbeat=?',(time.time()-1000,))
            self.assertEqual(q.claim('new',1)[0][0],job[0])
            with self.assertRaises(RuntimeError):q.finish(job[0],'old',{})
            q.heartbeat('new');self.assertEqual(q.claim('third',1),[])
            q.finish(job[0],'new',{'ok':True});q.close()


class AssociationTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_minimum_uses_raw_fields_and_is_order_independent(self):
        fields=[torch.tensor([v],dtype=torch.float64) for v in ([.8,.15,.05],[.6,.3,.1],[.55,.4,.05])]
        expected=torch.stack(fields).amin(0)[0];expected/=expected.sum()
        for order in itertools.permutations(fields):
            tracker=ContributionTracks(assignment)
            for field in order:tracker.update(field)
            torch.testing.assert_close(tracker.probabilities()[0],expected,rtol=0,atol=0)

    def test_distinct_contributions_are_not_minimized_together(self):
        fields=torch.tensor([[1.,0.,0.],[0.,0.,1.]],dtype=torch.float64)
        tracker=ContributionTracks(assignment);tracker.update(fields)
        tracker.update(fields.flip(0))
        self.assertEqual(len(tracker.raw),2)
        torch.testing.assert_close(tracker.combined(3,'cpu'),torch.tensor([.5,0.,.5],dtype=torch.float64))
        self.assertEqual(len(tracker.ambiguous),0)

    def test_ambiguous_identity_does_not_veto_existing_tracks(self):
        fields=torch.tensor([[.8,.2,0.],[0.,.2,.8]],dtype=torch.float64)
        tracker=ContributionTracks(assignment);tracker.update(fields)
        before=tracker.probabilities().clone()
        events=tracker.update(torch.tensor([[.4,.2,.4]],dtype=torch.float64))
        torch.testing.assert_close(tracker.probabilities(),before,rtol=0,atol=0)
        self.assertEqual(events[0]['event'],'ambiguous_no_veto');self.assertEqual(len(tracker.ambiguous),1)
        self.assertAlmostEqual(float(tracker.combined(3,'cpu').sum()),1.)

    def test_capacity_is_unresolved_and_invalid_fields_rejected(self):
        tracker=ContributionTracks(assignment,maximum=1)
        events=tracker.update(torch.eye(2,dtype=torch.float64))
        self.assertEqual(events[1]['event'],'capacity_unresolved')
        with self.assertRaises(ValueError):tracker.update(torch.tensor([[.8,.8]],dtype=torch.float64))
        with self.assertRaises(ValueError):tracker.update(torch.tensor([[float('nan'),0.]],dtype=torch.float64))

    def test_constant_layer_is_unknown_and_never_clips_a_peak(self):
        tracker=ContributionTracks(assignment)
        tracker.update(torch.full((1,4),.25,dtype=torch.float64),informative=[False])
        self.assertIsNone(tracker.probabilities())
        q=torch.tensor([[.95,.03,.01,.01]],dtype=torch.float64)
        tracker.update(q)
        torch.testing.assert_close(tracker.probabilities(),q,rtol=0,atol=0)
        self.assertEqual(tracker.events[0]['event'],'constant_layer_location_unknown')


class MacroViewTests(unittest.TestCase):
    def test_complete_chain_writes_normalized_tracks_and_parseable_viewer(self):
        meta=self._complete_chain(None)
        self.assertIn('Bhattacharyya',meta['association']['rule'])
        self.assertIsNone(meta['fusion_conflicts'])

    def test_complete_chain_with_consistency_association(self):
        meta=self._complete_chain(.5)
        self.assertEqual(meta['association']['threshold'],.5)
        self.assertEqual(meta['fusion_conflicts'],[False,False])
        self.assertEqual([e['event'] for e in meta['history'][0]['association_events']],['birth','birth'])

    def _complete_chain(self,beta):
        """Synthetic interface test, never a reported model experiment."""
        class Sensor:
            manifest={'global_size':128}
            def get_region(self,scene,x,y,size):
                yy,xx=np.mgrid[y:y+size,x:x+size]
                return {'response':.3*(xx<32)+.5*(yy<32)}
            def get_source_params(self,scene):return np.array([[8.,8.,.3],[120.,120.,.5]])
        def decompose(path,response,obstacle,window,**kw):
            self.assertFalse(obstacle.any());self.assertNotIn('teacher_masks',kw)
            x,y,size=window;yy,xx=np.mgrid[y:y+size,x:x+size]
            masks=np.stack([xx<32,yy<32]);enabled=masks.any((1,2));masks=masks[enabled]
            strengths=np.array([.3,.5])[enabled]
            return {'metadata':{'status':'accepted'},'arrays':{'masks':masks,'strengths':strengths,'residual':np.zeros_like(response)}}
        def predict(model,masks,obstacle,window,xy,**kw):
            self.assertTrue(np.isin(masks,(0,1)).all())
            return {'probability':np.eye(4,dtype=np.float64)[[0,3]][:len(masks)]}
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(scene=0,view=0,seed=1,output=Path(directory),decomposer=Path('unit'),max_tracks=8,
                chunk=64,association_overlap=.5,association_margin=.05,consistency_threshold=beta,max_steps=4,patch_size=64,policy_sha='unit',experiment_contract={'unit_test':True})
            xy=torch.tensor([[8.,8.],[120.,8.],[8.,120.],[120.,120.]],dtype=torch.float64)
            with patch.object(multi,'infer_decomposition',side_effect=decompose),patch.object(multi,'predict_layers',side_effect=predict):
                meta=multi.run_episode(args,Sensor(),None,{'environment':'connected_view'},{'sha256':'unit'},None,{},xy,assignment,'compact',8192,[0,0,64])
            self.assertEqual(meta['history'][-1]['spent'],8192)
            self.assertEqual(meta['history'][-1]['track_count'],2)
            # The stub puts its mass inside the window's own box, which the
            # methodology fusion treats as no evidence, so only the earlier rule locates it.
            if beta is None:self.assertTrue(meta['history'][-1]['exact_count_and_all_within32'])
            result=Path(directory)/'compact_budget8192'
            with np.load(result/'trajectory.npz') as arrays:
                np.testing.assert_allclose(arrays['probability'].sum(1),1.)
                np.testing.assert_allclose(arrays['track_probability'][:,:2].sum(2),1.)
            page=(result/'index.html').read_text()
            self.assertIn('学生分层',page);self.assertIn('matched_map_distances',page)
            # Completed episodes resume without re-querying any model.
            with patch.object(multi,'infer_decomposition',side_effect=AssertionError('recomputed')):
                again=multi.run_episode(args,Sensor(),None,{}, {'sha256':'unit'},None,{},xy,assignment,'compact',8192,[0,0,64])
                self.assertEqual(again['history'],meta['history'])
            import re,shutil,subprocess
            if shutil.which('node'):
                js=re.findall(r'<script>(.*?)</script>',page,re.S)[0]
                subprocess.run(['node','--check','-'],input=js,text=True,check=True,capture_output=True)
                payload=json.loads(re.findall(r'<script id="data" type="application/json">(.*?)</script>',page,re.S)[0])
                # Exercise the browser's actual asynchronous lossless decoder.
                decoder="""const fs=require('fs');const d=JSON.parse(fs.readFileSync(0,'utf8'));(async()=>{let b=Buffer.from(d.fields,'base64');let raw=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();let p=new Float32Array(raw);if(p.length!==d.history.length*d.grid*d.grid)throw Error('wrong length');for(let j=0;j<d.history.length;j++){let s=0;for(let i=0;i<d.grid*d.grid;i++)s+=p[j*d.grid*d.grid+i];if(Math.abs(s-1)>1e-6)throw Error('wrong normalization')}})().catch(e=>{console.error(e);process.exitCode=1});"""
                subprocess.run(['node','-e',decoder],input=json.dumps(payload),text=True,check=True,capture_output=True)
        return meta

    def test_budget_connected_edit_and_no_refund(self):
        n=16;frames=[dict(window=[64,64,64])];active={0};measured=multi.union(frames,active,n);spent=4096
        actions=multi.proposals(frames,active,measured,64,8192,spent)
        add=next(a for a in actions if a['kind']=='add' and a['window']==[128,64,64])
        self.assertEqual(add['cost'],4096)
        frames.append(dict(window=add['window']));active.add(1);measured|=multi.tiles(add['window'],n);spent+=add['cost']
        self.assertTrue(multi.connected(multi.union(frames,active,n)))
        self.assertFalse(any(a['kind']=='add' and a['cost']>0 for a in multi.proposals(frames,active,measured,64,8192,spent)))
        active.remove(1)
        reactivate=next(a for a in multi.proposals(frames,active,measured,64,8192,spent) if a['kind']=='add' and a['frame']==1)
        self.assertEqual(reactivate['cost'],0);self.assertEqual(int(measured.sum())*256,8192)
        frames.append(dict(window=[192,64,64]));active={0,1,2};measured|=multi.tiles(frames[-1]['window'],n)
        actions=multi.proposals(frames,active,measured,64,12288,12288)
        self.assertNotIn(1,[a['frame'] for a in actions if a['kind']=='remove'])
        with self.assertRaises(ValueError):multi.tiles([1,0,64],n)

    def test_evaluation_only_geometry_and_truth_are_not_policy_inputs(self):
        class SpyPolicy:
            def __call__(self,image,scalar,actions,legal):
                self.inputs=(image,scalar,actions,legal)
                return torch.distributions.Categorical(logits=torch.zeros_like(legal,dtype=torch.float32)),None
        policy=SpyPolicy();response=torch.zeros(256,256);response[64:128,64:128]=.7
        measured=np.zeros((16,16),bool);measured[4:8,4:8]=True
        multi.policy_state(policy,{'environment':'connected_view'},response,measured,measured,
            torch.ones(256,dtype=torch.float64)/256,torch.ones(16,16),[64,64,64],8192,4096,0,20)
        self.assertEqual(policy.inputs[0].shape,(1,8,16,16));self.assertEqual(policy.inputs[1].shape,(1,8))
        self.assertTrue(torch.isfinite(policy.inputs[0]).all())
        # Only privileged metric function takes true source coordinates.
        metric=multi.track_metrics(torch.eye(2,dtype=torch.float64),torch.tensor([[0.,0.],[100.,0.]],dtype=torch.float64),
            np.array([[100.,0.],[0.,0.]]),assignment,256)
        self.assertEqual(metric['recall32'],1.);self.assertTrue(metric['exact_count_and_all_within32'])

    def test_durable_evaluation_matches_original_scene_jobs(self):
        from test_connected_view import fixture
        from rind_phase1.active_rl.frontier import make_policy
        from rind_phase1.active_rl.experiment import evaluate_frontier_rows
        loc,c=fixture();c['bootstrap_repetitions']=2;policy=make_policy(c).eval()
        protocol=dict(scene_splits={'test':[1,2]},initial_windows={str(s):[0,0,16] for s in (1,2)},geometry_groups={str(s):s for s in (1,2)})
        reference=evaluate_frontier_rows(policy,protocol,c,loc,0,1,split='test')
        jobs=[(s,b,'ppo') for s in (1,2) for b in c['evaluation_budgets']]
        actual=evaluate_frontier_rows(policy,protocol,c,loc,0,1,split='test',jobs_override=jobs)
        for a,b in zip(reference,actual):
            for k in ('scene_id','budget','policy','spent','map_distance','mass32','steps'):
                self.assertEqual(a[k],b[k])
        with self.assertRaises(ValueError):evaluate_frontier_rows(policy,protocol,c,loc,0,1,split='test',jobs_override=[(99,512,'ppo')])


class LauncherTests(unittest.TestCase):
    def test_inherited_gpu_mask_is_respected(self):
        from rind_phase1.active_rl.evaluate_offline import select_devices
        rows={str(i):dict(uuid=f'GPU-{i}',free_mib=90000) for i in range(8)}
        selected=[]
        def select(**kw):selected.append(kw);return kw['ids'].split(',')
        fake=SimpleNamespace(select_gpus=select,read_gpus=lambda:rows)
        with patch.dict(sys.modules,{'gpu_runtime':fake}),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-2,GPU-5'}):
            self.assertEqual(select_devices('auto',24),['2','5'])
            self.assertEqual(select_devices('1',24),['2'])
            with self.assertRaises(ValueError):select_devices('0,2',24)

    def test_tmux_keeps_arguments_interpreter_and_scheduler_visibility(self):
        import subprocess,shlex
        with tempfile.TemporaryDirectory() as directory:
            tmp=Path(directory);shim=tmp/'tmux'
            shim.write_text('#!/bin/bash\nif [[ "$1" == has-session ]]; then exit 1; fi\nexit 0\n');shim.chmod(0o755)
            frontend=tmp/'run.sh'
            text=(ROOT/'run_active_chain_tmux.sh').read_text()
            text=text.replace('PHASE1="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"','PHASE1='+shlex.quote(str(ROOT)))
            text=text.replace('export RIND_TMUX_OUTPUT_ROOT="$PHASE1/outputs/active_chain_v1"','export RIND_TMUX_OUTPUT_ROOT='+shlex.quote(str(tmp/'result')))
            frontend.write_text(text)
            env={**os.environ,'PATH':str(tmp)+os.pathsep+os.environ['PATH'],'RIND_PYTHON':sys.executable,'CUDA_VISIBLE_DEVICES':'0,4'}
            subprocess.run(['bash',str(frontend),'start','all','--gpus','auto','--eval-batch-size','8'],env=env,check=True,capture_output=True)
            run=Path((tmp/'result/tmux_runs/latest_run.txt').read_text().strip())
            arguments=shlex.split((run/'command.txt').read_text())
            self.assertIn('CUDA_VISIBLE_DEVICES=0,4',arguments);self.assertIn('RIND_TMUX_TASK=all',arguments)
            self.assertEqual(arguments[-4:],['--gpus','auto','--eval-batch-size','8'])


if __name__=='__main__':unittest.main()
