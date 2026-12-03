import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import mask_only_data as labels
import r4_focus
from count_objective import eligible, selection_key
from mask_validation import validate_mask_cache
from train_decomposition import load_config, make_model, semantic_config, train
from test_sequential import configuration

ROOT = Path(__file__).resolve().parents[3]


def layer_example(count):
    masks = np.zeros((count, 16, 16), dtype=bool)
    for i in range(count):
        y, x = (i//3)*5, (i%3)*5
        masks[i, y:y+2, x:x+2] = True
    strengths = np.arange(1, count+1, dtype=float)/10
    return (masks*strengths[:, None, None]).sum(0), masks, strengths


class Dataset:
    manifest = {'num_scenes': 3, 'global_size': 1024}
    scene_splits = {'train': [0], 'validation': [1], 'test': [2]}
    def geometry_group(self, scene): return f'geo-{scene}'
    def get_source_params(self, scene): return np.array([[800., 700.+scene, .4]])
    def iter_scene_views(self, scene): return iter((v, 16) for v in range(11))
    def get_scene(self, scene):
        from rind_dataset.constants import PARAM_WIDTH
        windows = np.array([[v*16, 0, 16] for v in range(11)])
        windows[6] = windows[5]  # another ID for the same physical configuration/ROI
        return {'local_views': windows, 'obstacle_types': np.empty(0, dtype=np.uint8),
                'obstacle_params': np.empty((0, PARAM_WIDTH))}
    def get_region(self, scene, x, y, side):
        view = x//16
        if view == 9:
            response = np.ones((16, 16))
        else:
            count = {5: 4, 7: 3, 8: 5, 10: 4}.get(view, view+1)
            response = layer_example(count)[0]
        return {'response': response, 'obstacle': np.zeros((16, 16), dtype=bool)}


def fixture(root):
    source, protocol = root/'source', root/'protocol'
    source.mkdir(); protocol.mkdir()
    c = configuration(); c['output_root'] = str(source); c['data_root'] = str(root/'raw')
    c['model']['max_slots'] = 6
    c['training'].update(device='cpu', amp_dtype='none', num_threads=1, gpu_inputs='off',
                         batch_size=2, target_global_batch_size=2, prefetch_batches=0)
    data = Dataset(); entries = {}
    for split, scene in zip(('train', 'validation', 'test'), range(3)):
        entries[split] = []
        for r in range(1, 6):
            response, masks, strengths = layer_example(r)
            path = root/f'{split}-{r}.npz'
            np.savez(path, response=response, masks=masks, intensities=strengths,
                     obstacle=np.zeros((16, 16), dtype=bool), window=[(r-1)*16, 0, 16])
            entries[split].append({'scene_id': scene, 'view_id': r-1, 'size': 16,
                                   'layer_count': r, 'file': str(path)})
    old = labels.build_mask_cache(c, entries, source)
    c['label_preparation']['record_counts'] = old['counts']
    import rind_phase2.regions as regions
    import rind_phase2.region_geometry as geometry
    p = {'selection': {'seed': 20261028, 'tolerance': 1e-12}, 'dataset_manifest': data.manifest,
         'split_sha256': labels._digest(data.scene_splits), 'signature': 'original-test-label-rule',
         'label_code_sha256': hashlib.sha256(Path(labels.__file__).read_bytes()).hexdigest(),
         'tracer_sha256': hashlib.sha256(inspect.getsource(labels.trace_contribution).encode()).hexdigest(),
         'regions_sha256': hashlib.sha256(Path(regions.__file__).read_bytes()).hexdigest(),
         'geometry_sha256': hashlib.sha256(Path(geometry.__file__).read_bytes()).hexdigest()}
    (protocol/'mask_protocol.json').write_text(json.dumps(p))
    model = make_model(c, 1024, torch.device('cpu'), False)
    saved = {'schema': 'phase2-local-mask-decomposition-v1', 'config': c, 'model': model.state_dict(),
             'epoch': 46, 'signature': labels._digest({'config': semantic_config(c),
               'index': {k: v for k, v in old.items() if k != 'statistics'}})}
    folder = source/'models/seed_0'; folder.mkdir(parents=True)
    torch.save(saved, folder/'best.pt'); torch.save({**saved, 'epoch': 58}, folder/'last.pt')
    (folder/'training.json').write_text(json.dumps({'best_epoch': 46, 'trained_through_epoch': 58}))
    return data, source, protocol, old, saved


class R4FocusTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1); torch.manual_seed(321)

    def configuration(self, root, source, protocol, additional='all',training_data='new-only',run_name='r4',prepared_root=None):
        with patch.object(r4_focus, 'PHASE2', root/'phase2'):
            path = r4_focus.configure(str(source), run_name, additional, 1, str(protocol),training_data,prepared_root)
        c = load_config(path)
        c['r4_focus']['chunk_size'] = 1
        c['r4_focus']['window_sizes'] = [16]
        c['r4_focus']['max_views_per_scene'] = 11
        return c

    def test_real_unique_r4_append_compact_bytes_scoped_eval_resume_and_frozen_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); data, source, protocol, old, saved = fixture(root)
            before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
            c = self.configuration(root, source, protocol)
            frozen = make_model(c, 1024, torch.device('cpu'), True)
            for key, value in saved['model'].items():
                torch.testing.assert_close(frozen.state_dict()[key], value, rtol=0, atol=0)
            with self.assertRaises(InterruptedError): r4_focus.prepare(c, data, stop_after_chunks=1)
            out = Path(c['output_root'])
            self.assertFalse((out/'mask_records.json').exists())
            result = r4_focus.prepare(c, data)
            self.assertEqual(result['counts'], {'train': 2, 'validation': 4, 'test': 4})
            self.assertEqual(result['layer_scope']['new_unique_R4'], 2)
            self.assertTrue(all(len(r['intensities']) == 4 for r in result['records']['train']))
            self.assertEqual(result['layer_scope']['old_training_windows_replayed'],0)
            old_ids={(r['scene_id'],r['view_id']) for r in old['records']['train']}
            self.assertTrue(all((r['scene_id'],r['view_id']) not in old_ids for r in result['records']['train']))
            self.assertEqual(result['layer_scope']['splits']['test']['excluded_R5plus'], 1)
            validate_mask_cache(result, out/'mask_cache', 6)
            for split in result['records']:
                records = labels.MaskRecords(result['records'][split], out/'mask_cache', split, 6)
                for i in range(len(records)):
                    r = records[i]
                    np.testing.assert_allclose((r['teacher_mask']*r['teacher_intensity'][:, None, None]).sum(0), r['response'], atol=1e-7)
            self.assertGreaterEqual(result['layer_scope']['selection_statistics'].get('duplicate_configuration_window', 0), 1)
            with patch.object(data, 'get_region', side_effect=AssertionError('no repeated raw reads')):
                self.assertEqual(r4_focus.prepare(c, data), result)
            after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
            self.assertEqual(before, after)
            changed = copy.deepcopy(c); changed['r4_focus']['seed'] += 1
            with self.assertRaisesRegex(ValueError, 'differs'): r4_focus.prepare(changed, data)

    def test_shortage_is_explicit_and_never_repeats_or_trains(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); data, source, protocol, old, saved = fixture(root)
            c = self.configuration(root, source, protocol, 99)
            with self.assertRaisesRegex(ValueError, 'shortage'): r4_focus.prepare(c, data)
            out = Path(c['output_root'])
            report = json.loads((out/'r4_preparation_report.json').read_text())
            self.assertEqual(report['actual_additional_R4'], 2)
            self.assertEqual(report['shortfall'], 97)
            self.assertFalse((out/'mask_records.json').exists())
            self.assertFalse((out/'models').exists())

    def test_count_and_shape_guards_protect_all_first_three_groups(self):
        options = {'metric': 'r4_count_shape_equal', 'max_single_layer_drop': .005,
                   'max_overall_drop': .005, 'group_max_drop': {f'R{i}': .005 for i in range(1, 4)},
                   'shape_group_max_drop': {f'R{i}': .005 for i in range(1, 4)}}
        base = {'loss': .1, 'count_accuracy': .94, 'layer_accuracy': .88,
                'count_by_group': {f'R{i}': {'accuracy': .94} for i in range(1, 5)},
                'primary_by_group': {f'R{i}': {'windows': 10, 'count_accuracy': .94, 'layer_accuracy': .88} for i in range(1, 5)}}
        good = copy.deepcopy(base); good['primary_by_group']['R4']['layer_accuracy'] = .95
        self.assertGreater(selection_key(good, options), selection_key(base, options))
        self.assertTrue(eligible(good, base, options))
        for i in range(1, 4):
            bad = copy.deepcopy(good); bad['count_by_group'][f'R{i}']['accuracy'] -= .006
            self.assertFalse(eligible(bad, base, options))
            bad = copy.deepcopy(good); bad['primary_by_group'][f'R{i}']['layer_accuracy'] -= .006
            self.assertFalse(eligible(bad, base, options))

    def test_four_step_label_cutoff_matches_original_and_never_truncates_five(self):
        geometry=Dataset().get_scene(0)
        for count in (3,4,5):
            y,_,_=layer_example(count)
            args=(y,np.zeros_like(y,dtype=bool),[0,0,16],geometry['obstacle_types'],geometry['obstacle_params'])
            full=labels.local_decomposition(*args,max_layers=32)
            fast=labels.local_decomposition(*args,max_layers=4)
            self.assertEqual(full['status'],'complete')
            if count<=4:
                self.assertEqual(fast['status'],'complete')
                np.testing.assert_array_equal(full['masks'],fast['masks'])
                np.testing.assert_array_equal(full['intensities'],fast['intensities'])
            else:
                self.assertEqual(fast['status'],'incomplete')
                self.assertNotIn('masks',fast)

    def test_warm_start_train_resume_and_paired_scoped_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); data, source, protocol, old, saved = fixture(root)
            c = self.configuration(root, source, protocol)
            index = r4_focus.prepare(c, data); out = Path(c['output_root'])
            c['training'].update(epochs=1, patience=2, evaluate_after_training=False,
                                 evaluation_bootstrap_repetitions=3, defer_constraint_verification=True)
            train(c, out, index); train(c, out, index)
            current = r4_focus.evaluate_with_reference(c, out, index, repetitions=3)
            self.assertEqual(current['windows'], 4)
            self.assertEqual(current['evaluation_scope']['splits']['test']['original_windows'], 5)
            comparison = json.loads((out/'evaluation/seed_0/reference_comparison.json').read_text())
            self.assertEqual(comparison['windows'], 4)
            self.assertEqual(comparison['previous_checkpoint']['epoch'], 46)
            self.assertTrue(comparison['reference_retention']['original_best_last_untouched'])

    def test_reuse_prepared_full_cache_keeps_only_new_r4_and_requires_no_raw(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data,source,protocol,old,saved=fixture(root)
            full=self.configuration(root,source,protocol,training_data='full-replay',run_name='r4_full')
            prepared=r4_focus.prepare(full,data)
            self.assertEqual(prepared['counts']['train'],6)
            c=self.configuration(root,source,protocol,run_name='r4_delta')
            c['r4_focus'].update(prepared_root=full['output_root'],prepared_index_sha256=labels._digest(prepared))
            # Even the original label protocol can be offline for this route.
            (protocol/'mask_protocol.json').unlink()
            with patch.object(data,'get_region',side_effect=AssertionError('no raw reads')):
                delta=r4_focus.prepare(c,data)
            self.assertEqual(delta['counts'],{'train':2,'validation':4,'test':4})
            self.assertEqual(delta['layer_scope']['old_training_windows_replayed'],0)
            self.assertEqual([(r['scene_id'],r['view_id']) for r in delta['records']['train']],
                             [(r['scene_id'],r['view_id']) for r in prepared['records']['train'][-2:]])
            changed=copy.deepcopy(c);changed['output_root']=str(root/'wrong')
            changed['r4_focus']['prepared_index_sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'changed'):r4_focus.prepare(changed,data)

    def test_training_mode_cannot_change_under_an_existing_run_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data,source,protocol,old,saved=fixture(root)
            self.configuration(root,source,protocol,training_data='full-replay')
            with self.assertRaisesRegex(ValueError,'differs'):
                self.configuration(root,source,protocol,training_data='new-only')

    def test_tmux_frontend_keeps_named_output_and_full_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root/'output'; config = root/'r4.json'
            config.write_text(json.dumps({'output_root': str(output), 'name': 'masks_implicit_v6_r4_incremental',
                                          'r4_focus': {'additional_r4_windows': 'all','training_data':'new-only'}}))
            fake = root/'tmux'
            fake.write_text('#!/usr/bin/env bash\nif [[ "$1" == has-session ]];then exit 1;fi\nexit 0\n'); fake.chmod(0o755)
            frontend = root/'run_r4_masks_tmux.sh'
            script = (ROOT/'run_r4_masks_tmux.sh').read_text()
            script = script.replace('ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"', 'ROOT='+shlex.quote(str(ROOT)))
            script = script.replace('export RIND_MASKS_CONFIG="$ROOT/Phase2_Multi_Source/outputs/launch_configs/$run_name.json"',
                                    'export RIND_MASKS_CONFIG='+shlex.quote(str(config)))
            frontend.write_text(script)
            env = {**os.environ, 'PATH': str(root)+os.pathsep+os.environ['PATH'], 'RIND_PYTHON': sys.executable}
            p = subprocess.run(['bash', str(frontend), 'start', 'all', '--gpus', 'auto', '--auto-batch'],
                               env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout+p.stderr)
            run = Path((output/'tmux_runs/latest_run.txt').read_text().strip())
            command = (run/'command.txt').read_text()
            self.assertIn('RIND_TMUX_TASK=all', command)
            self.assertIn('rind_masks_implicit_v6_r4_incremental', command)
            self.assertIn('--gpus auto --auto-batch', command)
            config.write_text(json.dumps({'output_root':str(output),'name':'old-experiment'}))
            p=subprocess.run(['bash',str(frontend),'start','all'],env=env,capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('another experiment',p.stderr)


if __name__ == '__main__': unittest.main()
