import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from rind_phase1.active_rl.core import Window
from rind_phase1.active_rl.connected_view import ConnectedViewEnv,RetainedBelief,articulation_points
from rind_phase1.active_rl.frontier import make_env,make_policy,policy_names
from rind_phase1.active_rl.locator import FusionConflictError,policy_inputs
from rind_phase1.active_rl.experiment import (
    acquire,new_context,metric_rows,score_contexts,episode_return,ppo_update,
    episode,evaluate_frontier_rows,summarize,save_trace,train,load_config,
)


def fixture():
    axis=(torch.arange(8)+.5)*16;yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    loc=SimpleNamespace(grid=8,world=128,tile=16,spacing=16,device=torch.device('cpu'),
        xy=torch.stack((xx,yy),-1).reshape(-1,2),prior=torch.full((64,),-np.log(64)),
        dataset=SimpleNamespace(_base=SimpleNamespace(drivers=np.full((15,1,2),40.,dtype=np.float32))),
        queries=0,hits=0,uniform=0)
    def query(requests):
        loc.queries+=len(requests)
        return {(scene,tile):(torch.sin(torch.arange(64).float()+tile+scene).log_softmax(0),
                torch.full((1,1),.5),True) for scene,tile in requests}
    loc.query=query
    c=json.loads((Path(__file__).resolve().parents[1]/'configs/active_rl_connected_view_full.json').read_text())
    c.update(hidden=32,spacing=16,budget=1024,train_budgets=[512,1024],evaluation_budgets=[512,1024],
        max_steps=8,num_envs=2,rollout_steps=4,updates=1,ppo_epochs=1,minibatch_size=4,
        eval_every=2,evaluation_envs=4,validation_probe_scenes=2,evaluation_curve_stride=2,
        bootstrap_repetitions=10,plot_scenes=0,plot_budgets=[1024],plot_policies=['ppo'])
    return loc,c


class ScriptedPolicy:
    def __init__(self,actions):self.actions=iter(actions)
    def __call__(self,image,scalar,actions,legal):
        action=next(self.actions);logits=torch.full(legal.shape,-100.)
        if not legal[0,action]:raise AssertionError('script selected an illegal action')
        logits[:,action]=100.
        return torch.distributions.Categorical(logits=logits),torch.zeros(len(image))


class ConnectedViewTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(23)

    def test_bridge_protection_budget_and_free_reactivation(self):
        e=ConnectedViewEnv(64,16,Window(0,0,16),768,20);n=e.coverage.size
        self.assertEqual(e.step(2),[1]);self.assertEqual(e.step(3),[2])
        self.assertEqual(e.spent,768);self.assertFalse(e.done)
        self.assertFalse(e.legal()[1][1+n+1])  # middle of a three-tile chain
        with self.assertRaises(ValueError):e.step(1+n+1)
        self.assertEqual(e.step(1+n+2),[]);self.assertEqual(e.spent,768)
        self.assertEqual(e.retained_ids,{0,1});self.assertTrue(e.is_connected())
        self.assertEqual(e.step(3),[]);self.assertEqual(e.spent,768)
        self.assertEqual(len(e.observed_ids),3);self.assertEqual(e.retained_ids,{0,1,2})
        # The initial tile is removable when it is no longer a bridge.
        e.step(1+n);self.assertEqual(e.retained_ids,{1,2})
        e.step(0);self.assertTrue(e.done)

    def test_iterative_articulation_matches_independent_connectivity_checks(self):
        e=ConnectedViewEnv(128,16,Window(0,0,16),8192,200);rng=np.random.default_rng(41)
        def connected(vertices):
            if not vertices:return False
            seen={next(iter(vertices))};queue=list(seen)
            while queue:
                for v in e.neighbours(queue.pop()):
                    if v in vertices and v not in seen:seen.add(v);queue.append(v)
            return seen==vertices
        for _ in range(120):
            expected={v for v in e.retained_ids if len(e.retained_ids)>1 and not connected(e.retained_ids-{v})}
            self.assertEqual(articulation_points(e.retained_ids,e.neighbours),expected)
            legal=e.legal()[1];choices=np.flatnonzero(legal)[1:]
            if not len(choices):break
            e.step(int(rng.choice(choices)))
            self.assertTrue(connected(e.retained_ids));self.assertTrue(e.retained_ids<=e.observed_ids)
            self.assertEqual(e.spent,len(e.observed_ids)*256);self.assertLessEqual(e.spent,e.budget)
        # A long chain also exceeds Python's usual recursive DFS depth.
        chain=set(range(1500))
        cuts=articulation_points(chain,lambda v:[w for w in (v-1,v+1) if w in chain])
        self.assertEqual(cuts,set(range(1,1499)))
        with self.assertRaises(ValueError):articulation_points({0,63},e.neighbours)

    def test_singleton_never_deleted_and_cycles_allow_non_bridge_removal(self):
        e=ConnectedViewEnv(64,16,Window(0,0,16),2048,30);n=e.coverage.size
        self.assertFalse(e.legal()[1][1+n])
        for tile in (1,2,6,10,9,8,4):e.step(1+tile)
        self.assertEqual(articulation_points(e.retained_ids,e.neighbours),set())
        self.assertTrue(all(e.legal()[1][1+n+t] for t in e.retained_ids))

    def test_minimum_reversal_matches_oracle_after_many_deletions(self):
        loc,_=fixture();b=RetainedBelief(loc,8192);rng=np.random.default_rng(43)
        answers={}
        for tile in range(30):
            lp=torch.as_tensor(rng.normal(size=64),dtype=torch.float32).log_softmax(0)
            answers[(0,tile)]=(lp,torch.full((1,1),.5),tile%7!=0)
        b.update(0,list(range(30)),answers)
        for _ in range(100):
            wanted=set(rng.choice(30,int(rng.integers(1,31)),replace=False).tolist())
            actual=b.sync_retained(wanted)
            fields=[answers[(0,t)][0] for t in wanted if answers[(0,t)][2]]
            expected=torch.stack(fields).amin(0).softmax(0) if fields else loc.prior.exp()
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        b.sync_retained({0});torch.testing.assert_close(b.probability,loc.prior.exp())
        with self.assertRaises(ValueError):b.sync_retained(set())
        with self.assertRaises(ValueError):b.sync_retained({50})

    def test_conflicting_hard_zeros_rollback_and_can_be_removed(self):
        loc,_=fixture();b=RetainedBelief(loc,1024)
        a=torch.zeros(64);a[0]=1;d=torch.zeros(64);d[1]=1
        answers={(0,0):(a.log(),torch.zeros(1,1),True),(0,1):(d.log(),torch.ones(1,1),True)}
        b.update(0,[0,1],answers);b.sync_retained({0})
        with self.assertRaises(FusionConflictError):b.sync_retained({0,1})
        self.assertEqual(b.retained,{0});torch.testing.assert_close(b.probability,a)
        b.sync_retained({1});torch.testing.assert_close(b.probability,d)

    def test_deletion_and_reactivation_do_not_repeat_source_queries(self):
        loc,c=fixture();x=new_context(0,[32,32,16],1024,c,loc)
        acquire([x],[x.env.initial_tiles],loc);first=x.belief.probability.clone()
        acquire([x],[x.env.step(20)],loc)  # tile 19 next to seed tile 18
        count=loc.queries
        acquire([x],[x.env.step(1+64+19)],loc)
        torch.testing.assert_close(x.belief.probability,first,rtol=0,atol=0)
        acquire([x],[x.env.step(20)],loc)
        self.assertEqual(loc.queries,count);self.assertEqual(x.env.spent,512)
        self.assertEqual(x.belief.seen,{18,19});self.assertEqual(x.belief.retained,{18,19})

    def test_public_features_and_two_action_heads_have_no_truth_access(self):
        class Context:
            @property
            def scene(self):raise AssertionError('source identity leak')
            @property
            def truth(self):raise AssertionError('truth leak')
        loc,c=fixture();x=Context();x.env=make_env(c,128,Window(32,32,16),1024)
        x.belief=RetainedBelief(loc,1024)
        inputs=policy_inputs([x],loc);model=make_policy(c)
        self.assertEqual(inputs[0].shape,(1,8,8,8));self.assertEqual(inputs[1].shape,(1,8))
        distribution,value=model(*inputs);self.assertEqual(distribution.probs.shape,(1,129))
        self.assertTrue((distribution.probs[~inputs[-1]]==0).all())
        with torch.no_grad():action=distribution.sample();lp=distribution.log_prob(action)
        buffer=dict(zip(('image','scalar','actions','legal'),inputs))
        buffer.update(action=action,logp=lp.detach(),value=value.detach(),advantage=torch.ones(1),returns=value.detach()+.5)
        result=ppo_update(model,buffer,torch.optim.Adam(model.parameters(),lr=.001),c,1)
        self.assertTrue(all(np.isfinite(v) for v in result.values()))

    def test_precision_reward_matches_metrics_and_edit_cycles_do_not_earn(self):
        loc,c=fixture();x=new_context(0,[32,32,16],1024,c,loc);acquire([x],[x.env.initial_tiles],loc)
        source=loc.dataset._base.drivers[0,0];nearest=((loc.xy-torch.tensor(source))**2).sum(-1).argmin()
        correct=torch.full((64,),.01/63);correct[nearest]=.99
        wrong=correct.roll(30)
        x.belief.probability=correct;q=float(score_contexts([x],loc,c)[0])
        self.assertAlmostEqual(q,metric_rows([x],loc,c)[0]['score'],places=6)
        x.belief.probability=wrong;self.assertLess(float(score_contexts([x],loc,c)[0]),q)
        self.assertAlmostEqual(episode_return(q,q,2,c),-2*c['edit_step_cost'])

    def test_parallel_and_serial_evaluations_share_cost_and_retained_semantics(self):
        loc,c=fixture();model=make_policy(c).eval()
        protocol=dict(scene_splits={'test':[0,1]},initial_windows={'0':[32,32,16],'1':[64,64,16]},
            geometry_groups={'0':'a','1':'b'},source_epoch=1,source_sha256='fixture',inference_fusion='retained minimum')
        rows=evaluate_frontier_rows(model,protocol,c,loc,0,1,split='test',baselines=True,initial=model)
        self.assertEqual(len(rows),24)
        for row in rows:
            seed=int(np.random.SeedSequence([c['seed'],row['scene_id'],row['budget'],19]).generate_state(1)[0])
            serial=episode(model,row['policy'],row['scene_id'],row['budget'],protocol,c,loc,seed)
            for key in ('score','map_distance','return_value','retained_pixels'):
                self.assertAlmostEqual(serial[key],row[key],delta=2e-5)
            self.assertTrue(row['final_connected']);self.assertLessEqual(row['spent'],row['budget'])
            self.assertEqual(len(row['acquired_tiles']),len(set(row['acquired_tiles'])))
        with tempfile.TemporaryDirectory() as directory:
            result=summarize(rows,c,Path(directory),protocol,{'update':1})
            self.assertEqual(set(result['groups']['1024']['policies']),set(policy_names(c)))
            self.assertIn('MAP_distance',result['reward'])

    def test_trace_contains_reversible_masks_and_an_offline_viewer(self):
        loc,c=fixture();loc.pixels=lambda scene,tiles:torch.zeros(len(tiles),16,16)
        policy=ScriptedPolicy([20,1+64+19,20,0])
        protocol=dict(initial_windows={'0':[32,32,16]},geometry_groups={'0':'a'})
        row=episode(policy,'ppo',0,1024,protocol,c,loc,123,trace=True)
        self.assertEqual(row['retained_tiles'],[18,19]);self.assertEqual(row['spent'],512)
        with tempfile.TemporaryDirectory() as directory:
            save_trace(row,protocol,c,loc,Path(directory))
            arrays=np.load(next((Path(directory)/'figures').glob('*.npz')))
            self.assertEqual(arrays['retained_mask'].sum((1,2)).tolist(),[1,2,1,2,2])
            torch.testing.assert_close(torch.tensor(arrays['probability'][0]),torch.tensor(arrays['probability'][2]),rtol=0,atol=0)
            self.assertIn('"editable":true',next((Path(directory)/'figures').glob('*.html')).read_text())

    def test_full_scene_coverage_and_resume_work_with_editing(self):
        loc,c=fixture();model=make_policy(c)
        protocol=dict(scene_splits={'train':list(range(12)),'validation':[12,13],'test':[14]},
            initial_windows={str(s):[32,32,16] for s in range(15)},
            geometry_groups={str(s):str(s) for s in range(15)},snapshot_sha256='fixture')
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);(output/'protocol.json').write_text(json.dumps(protocol))
            train(model,protocol,c,loc,output,0,1)
            saved=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
            self.assertTrue(saved['history'][-1]['training_scene_coverage']['coverage_complete'])
            (output/'last.pt').unlink();train(model,protocol,c,loc,output,0,1)
            for key,value in model.state_dict().items():torch.testing.assert_close(value,saved['policy'][key],rtol=0,atol=0)

    def test_deployment_removal_and_reactivation_require_no_sensor_read(self):
        from rind_phase1.active_rl.deploy import UnknownFieldAgent
        from rind_phase1.active_rl.prepare import sha
        from rind_phase1.model import SourceEnergyField
        _,c=fixture();mc=dict(hidden=16,fourier_frequencies=2,coordinate_scale=128.,
            use_obstacle=False,pixel_coordinates=True,normalization_support='world')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'phase1.pt';model=SourceEnergyField(**mc)
            torch.save(dict(interface_version='phase1-v1',model_config=mc,model=model.state_dict(),epoch=0),source)
            policy=root/'policy.pt';torch.save(dict(config=c,policy=make_policy(c).state_dict(),locator_snapshot_sha256=sha(source)),policy)
            agent=UnknownFieldAgent(policy,source,[32,32,16],1024)
            self.assertIsNone(agent.locator.dataset)
            patch=np.zeros((16,16),dtype=np.float32);patch[:,:8]=1
            request=agent.request();first=agent.observe({t:patch for t in request['tiles']})
            agent.policy=ScriptedPolicy([20,1+64+19,20,0])
            request=agent.request();second=agent.observe({t:patch.T for t in request['tiles']})
            self.assertEqual(agent.locator.queries,2)
            request=agent.request();self.assertEqual(request['tiles'],{});self.assertEqual(request['new_pixels'],0)
            with self.assertRaises(ValueError):agent.observe({19:patch})
            torch.testing.assert_close(agent.observe({}),first,rtol=0,atol=0)
            request=agent.request();self.assertEqual(request['tiles'],{});self.assertEqual(request['new_pixels'],0)
            torch.testing.assert_close(agent.observe({}),second,rtol=0,atol=0)
            self.assertEqual(agent.env.spent,512);self.assertEqual(agent.locator.queries,2)
            self.assertIsNone(agent.request())

    def test_full_config_has_five_budgets_and_finer_candidate_grid(self):
        p=Path(__file__).resolve().parents[1]/'configs/active_rl_connected_view_full.json'
        args=SimpleNamespace(config=str(p),set=[],phase1_run=None,data_root=None,scene_counts=None,
            updates=None,num_envs=None,rollout_steps=None)
        c=load_config(args)
        self.assertEqual(c['evaluation_budgets'],[4096,16384,65536,131072,262144])
        self.assertEqual(c['scene_counts'],dict(train='all',validation='all',test='all'))
        self.assertEqual(c['spacing'],8)
        for budget in c['evaluation_budgets']:
            e=make_env(c,1024,Window(0,0,16),budget)
            self.assertEqual(e.max_steps,2*budget//256)
        args.set=['fusion_method="product"']
        with self.assertRaises(ValueError):load_config(args)


if __name__=='__main__':unittest.main()
