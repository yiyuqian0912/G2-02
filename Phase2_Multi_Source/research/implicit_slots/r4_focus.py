"""R=4 data extension and scoped fine-tuning; existing BFS labels stay unchanged.

New records come only from unused real training views, not oversampling or
teacher candidate rendering. R>4 remains valid outside this experiment's scope.
"""
import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

import mask_only_data as labels
from mask_validation import validate_mask_cache
from search_cache import digest, immutable_json, write_json

PHASE2 = Path(__file__).resolve().parents[2]
FIELDS = (('response', 'f32', 'response_offset', 4),
          ('obstacle', 'u8', 'obstacle_offset', 1), ('masks', 'u8', 'mask_offset', 1))


def scope_summary(index):
    return {'definition': 'existing BFS effective layers R=1..4; not physical source count K',
            'minimum_effective_layers': 1, 'maximum_effective_layers': 4,
            'teacher_labels_changed': False, 'excluded_are_out_of_scope_not_invalid': True,
            'splits': {s: {'original_windows': len(rows),
                           'retained_windows': sum(len(r['intensities']) <= 4 for r in rows),
                           'retained_fraction': sum(len(r['intensities']) <= 4 for r in rows)/len(rows),
                           'excluded_R5plus': sum(len(r['intensities']) > 4 for r in rows),
                           'original_by_R': dict(Counter(str(len(r['intensities'])) for r in rows))}
                       for s, rows in index['records'].items()}}


def configure(source_root='outputs/masks_implicit_v6_best16',
              run_name='masks_implicit_v6_r4_incremental', additional='all', workers=16,
              label_protocol_root='outputs/masks_only_100k', training_data='new-only', prepared_root=None):
    import re
    from train_decomposition import resolve, load_config, semantic_config
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', run_name) or run_name in ('.', '..'):
        raise ValueError('invalid run name')
    if additional != 'all':
        additional = int(additional)
        if additional < 1:
            raise ValueError('additional R4 windows must be positive or all')
    if workers < 1:
        raise ValueError('workers must be positive')
    if training_data not in ('new-only', 'full-replay'):
        raise ValueError('training_data must be new-only or full-replay')
    source = resolve(source_root).resolve()
    output = PHASE2 / 'outputs' / run_name
    if output.resolve() == source:
        raise ValueError('source and destination must differ')
    old = json.loads((source / 'mask_records.json').read_text())
    validate_mask_cache(old, source / 'mask_cache', old['max_slots'])
    marker = json.loads((source / 'models/seed_0/training.json').read_text())
    if not all(type(marker.get(k)) is int for k in ('best_epoch', 'trained_through_epoch')):
        raise ValueError('source training must finish before R4 fine-tuning')
    destination = PHASE2 / 'outputs/launch_configs' / (run_name + '.json')
    if destination.exists():
        existing = load_config(destination)
        if not existing.get('r4_focus') or existing.get('name') != run_name:
            raise ValueError('existing run name belongs to another experiment')
        options = existing['r4_focus']
        if (resolve(existing['cache_source_root']).resolve() != source or
                options['source_index_sha256'] != digest(old) or options['additional_r4_windows'] != additional or
                options.get('training_data','full-replay') != training_data or
                resolve(options['label_protocol_root']).resolve() != resolve(label_protocol_root).resolve()):
            raise ValueError('existing R4 protocol differs; choose a new run name')
        if prepared_root is not None and resolve(options.get('prepared_root','')).resolve()!=resolve(prepared_root).resolve():
            raise ValueError('existing R4 run uses another prepared cache')
        print('Resume existing R4 config: ' + str(destination), file=sys.stderr)
        return destination
    from evaluation_snapshot import create_snapshot
    meta = create_snapshot(source / 'models/seed_0/best.pt', output / 'warm_start')
    if meta['epoch'] != marker['best_epoch']:
        raise ValueError('source best differs from completed training marker')
    import torch
    saved = torch.load(meta['snapshot_path'], map_location='cpu', weights_only=True)
    signed = {k: v for k, v in old.items() if k != 'statistics'}
    if saved['signature'] != digest({'config': semantic_config(saved['config']), 'index': signed}):
        raise ValueError('source best does not match source cache')
    c = copy.deepcopy(saved['config'])
    if c['model']['decomposition_architecture'] != 'sequential_count_shape_v6':
        raise ValueError('R4 fine-tuning requires an existing v6 checkpoint')
    for name in ('training_expansion', 'evaluation_expansion'):
        c.pop(name, None)
    c.update(name=run_name, output_root=str(output), cache_source_root=str(source))
    scoped = scope_summary(old)
    retained = {s: v['retained_windows'] for s, v in scoped['splits'].items()}
    if not any(len(r['intensities']) == 4 for r in old['records']['validation']):
        raise ValueError('development set has no R4 windows')
    base_train = retained['train'] if training_data == 'full-replay' else 0
    c['label_preparation']['record_counts'] = {**retained, 'train': 'all' if additional == 'all' else base_train + additional}
    c['r4_focus'] = {'source_index_sha256': digest(old), 'additional_r4_windows': additional,
                     'training_data': training_data,
                     'label_protocol_root': str(resolve(label_protocol_root).resolve()),
                     'seed': 20261110, 'workers': workers, 'chunk_size': 256,
                     'window_sizes': [16, 32, 64, 128], 'max_views_per_scene': 256,
                     'max_added_per_configuration': 8, 'max_added_per_geometry': 32}
    # A previous full-replay preparation can supply the very same new windows.
    # Only exact source/selection matches are automatically reused.
    candidate = resolve(prepared_root).resolve() if prepared_root is not None else PHASE2/'outputs/masks_implicit_v6_r4_focus'
    if prepared_root is not None or (candidate/'mask_records.json').is_file():
        try:
            prepared, _ = prepared_rows(candidate, old, c['r4_focus'])
        except (ValueError, FileNotFoundError) as error:
            if prepared_root is not None:
                raise
            print(f'Previous R4 cache not reused: {error}', file=sys.stderr)
        else:
            c['r4_focus'].update(prepared_root=str(candidate.resolve()), prepared_index_sha256=digest(prepared))
    c['training'].update(initial_decomposition_checkpoint=meta['snapshot_path'],
                         epochs=10 if training_data=='new-only' else 30,
                         patience=3 if training_data=='new-only' else 8,
                         learning_rate=2e-6 if training_data=='new-only' else 5e-6, new_module_lr_multiplier=1.,
                         seeds=[0],
                         evaluate_initial_checkpoint=True, compare_previous_checkpoint=True,
                         evaluate_after_training=True, evaluate_validation_metrics=True,
                         evaluate_test_after_training=False)
    c['training'].pop('sampling', None)
    c['training']['model_selection'] = {
        'metric': 'r4_count_shape_equal', 'max_single_layer_drop': .005, 'max_overall_drop': .005,
        'quality_max_drop': {'layer_accuracy': .005},
        'group_max_drop': {'R1': .005, 'R2': .005, 'R3': .005},
        'shape_group_max_drop': {'R1': .005, 'R2': .005, 'R3': .005}}
    # The two tasks remain equally weighted. Only R4 receives extra within-task weight.
    for key in ('count_class_weights', 'shape_class_weights'):
        c['loss'][key] = [2. if r == 4 else 1. for r in range(c['model']['max_slots'] + 1)]
    c['source_training_protocol'] = {'source_root': str(source), 'counts': old['counts'],
                                     'corpus_sha256': old['corpus_sha256'], 'warm_start': meta,
                                     'all_records_preserved': False, 'layer_scope': scoped,
                                     'new_candidate_rendering': False,
                                     'training_data': training_data,
                                     'old_training_windows_replayed': base_train,
                                     'raw_data_required_for_new_windows': 'prepared_root' not in c['r4_focus']}
    immutable_json(destination, c)
    print(f'R4 focus: source best epoch={meta["epoch"]}; train={training_data}, old train replay={base_train}; '
          f'validation/test={retained["validation"]}/{retained["test"]}; new R4={additional}', file=sys.stderr)
    return destination


def prepared_rows(root, old, options):
    """Verify an existing R4 cache, returning only its previously NEW records."""
    root=Path(root)
    index=json.loads((root/'mask_records.json').read_text())
    protocol=json.loads((root/'r4_protocol.json').read_text())
    validate_mask_cache(index,root/'mask_cache',old['max_slots'])
    selection=protocol['options']
    for key in ('source_index_sha256','additional_r4_windows','label_protocol_root','seed',
                'window_sizes','max_views_per_scene','max_added_per_configuration','max_added_per_geometry'):
        if selection.get(key)!=options.get(key):
            raise ValueError('prepared R4 selection/source differs: '+key)
    if selection['source_index_sha256']!=digest(old):
        raise ValueError('prepared R4 uses another original source')
    if index.get('layer_scope',{}).get('signature')!=protocol['signature']:
        raise ValueError('prepared R4 cache/protocol signature differs')
    count=index['layer_scope'].get('new_unique_R4')
    if type(count) is not int or count<1 or count>len(index['records']['train']):
        raise ValueError('prepared R4 has no valid new records')
    target=options['additional_r4_windows']
    if target!='all' and count!=target:
        raise ValueError('prepared R4 count does not match requested quota')
    delta=index['records']['train'][-count:]
    old_ids={(r['scene_id'],r['view_id']) for rows in old['records'].values() for r in rows}
    if any(len(r['intensities'])!=4 or (r['scene_id'],r['view_id']) in old_ids for r in delta):
        raise ValueError('prepared new records are not unused R4 windows')
    fingerprints=[r['configuration_window_fingerprint'] for r in delta]
    if len(set(fingerprints))!=len(delta):
        raise ValueError('prepared R4 repeats physical windows')
    return index,delta


def _write_compact(source, output, old, chunks, signature, scope, stats, *, training_data='full-replay', prepared=None):
    """One sequential packed-cache copy; labels are neither truncated nor merged."""
    cache = output / 'mask_cache'
    records = {s: [] for s in old['records']}
    sha = hashlib.sha256(signature.encode())
    with tempfile.TemporaryDirectory(prefix='.r4-build-', dir=output) as temporary:
        temporary = Path(temporary)
        for split in ('train', 'validation', 'test'):
            ins = {k: (source / 'mask_cache' / f'{split}_{k}.{ext}').open('rb', buffering=8*1024*1024)
                   for k, ext, _, _ in FIELDS}
            outs = {k: (temporary / f'{split}_{k}.{ext}').open('wb', buffering=8*1024*1024)
                    for k, ext, _, _ in FIELDS}
            offsets = Counter()
            try:
                source_rows=[] if split=='train' and training_data=='new-only' else old['records'][split]
                for row in source_rows:
                    if len(row['intensities']) > 4:
                        continue
                    item = copy.deepcopy(row)
                    lengths = {'response': row['size']**2, 'obstacle': (row['size']**2 + 7)//8}
                    lengths['masks'] = lengths['obstacle'] * len(row['intensities'])
                    for k, _, field, size in FIELDS:
                        ins[k].seek(row[field]*size)
                        data = ins[k].read(lengths[k]*size)
                        if len(data) != lengths[k]*size:
                            raise ValueError('source cache changed/truncated during compact copy')
                        outs[k].write(data); sha.update(data)
                        item[field] = offsets[k]; offsets[k] += lengths[k]
                    records[split].append(item)
                if split == 'train':
                    if prepared is not None:
                        prepared_root,delta=prepared
                        readers={k:(prepared_root/'mask_cache'/f'train_{k}.{ext}').open('rb',buffering=8*1024*1024)
                                 for k,ext,_,_ in FIELDS}
                        try:
                            for row in delta:
                                item=copy.deepcopy(row)
                                pixels=row['size']**2;packed=(pixels+7)//8
                                sizes={'response':pixels,'obstacle':packed,'masks':4*packed}
                                for k,_,field,size in FIELDS:
                                    readers[k].seek(row[field]*size);data=readers[k].read(sizes[k]*size)
                                    if len(data)!=sizes[k]*size:raise ValueError('prepared R4 cache truncated')
                                    outs[k].write(data);sha.update(data)
                                    item[field]=offsets[k];offsets[k]+=sizes[k]
                                records[split].append(item)
                        finally:
                            for stream in readers.values():stream.close()
                    for path in chunks:
                        with np.load(path, allow_pickle=False) as z:
                            meta = json.loads(str(z['metadata']))
                            payload = {k: z[k] for k, *_ in FIELDS}
                            for row in meta['records']:
                                item = copy.deepcopy(row)
                                for k, _, field, _ in FIELDS:
                                    item[field] += offsets[k]
                                records[split].append(item)
                            for k, *_ in FIELDS:
                                data = payload[k].tobytes()
                                outs[k].write(data); sha.update(data); offsets[k] += payload[k].size
            finally:
                for stream in (*ins.values(), *outs.values()):
                    stream.close()
        index = {**copy.deepcopy(old), 'records': records, 'counts': {s: len(r) for s, r in records.items()},
                 'corpus_sha256': sha.hexdigest(), 'statistics': {},
                 'layer_scope': {**scope, 'signature': signature, 'new_unique_R4': stats['accepted'],
                                  'training_data':training_data,
                                  'old_training_windows_replayed':0 if training_data=='new-only' else scope['splits']['train']['retained_windows'],
                                  'actual_training_windows':len(records['train']),
                                  'selection_statistics': dict(stats)}}
        for k in ('cache_view', 'training_expansion', 'evaluation_extension', 'source_expansion_metadata'):
            index.pop(k, None)
        index['dataset_distributions'] = {s: {'windows': len(r), 'effective_layers':
            dict(Counter(str(len(x['intensities'])) for x in r))} for s, r in records.items()}
        validate_mask_cache(index, temporary, index['max_slots'])
        cache.mkdir(exist_ok=True)
        if cache.is_symlink():
            raise ValueError('R4 output cache must be owned, not a source symlink')
        for path in temporary.iterdir():
            path.replace(cache / path.name)
    write_json(output / 'mask_records.json', index)
    return index


def prepare(config, dataset=None, *, stop_after_chunks=None):
    from train_decomposition import resolve
    source = resolve(config['cache_source_root']).resolve()
    output = resolve(config['output_root']).resolve()
    if output == source:
        raise ValueError('R4 output must differ from source')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.r4-focus.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('another R4 preparation is running') from e
        return _prepare(config, source, output, dataset, stop_after_chunks)


def _prepare(config, source, output, dataset, stop_after_chunks):
    from train_decomposition import resolve
    from expand_complex_masks import _tasks, _configuration_key, _fingerprint
    from expand_masks import _digest_arrays
    from extend_evaluation import _ordered_results
    old = json.loads((source / 'mask_records.json').read_text())
    validate_mask_cache(old, source / 'mask_cache', config['model']['max_slots'])
    opts = dict(config['r4_focus'])
    training_data=opts.get('training_data','full-replay')
    if training_data not in ('new-only','full-replay'):raise ValueError('invalid training_data mode')
    if opts['source_index_sha256'] != digest(old):
        raise ValueError('R4 source index changed')
    if opts['additional_r4_windows'] != 'all' and (type(opts['additional_r4_windows']) is not int or opts['additional_r4_windows'] < 1):
        raise ValueError('additional R4 count must be positive or all')
    for k in ('workers', 'chunk_size', 'max_views_per_scene', 'max_added_per_configuration', 'max_added_per_geometry'):
        if type(opts[k]) is not int or opts[k] < 1:
            raise ValueError('invalid R4 option: ' + k)
    if (type(opts['seed']) is not int or opts['seed']<0 or not opts['window_sizes'] or
            any(type(s) is not int or s<1 for s in opts['window_sizes'])):
        raise ValueError('invalid R4 seed/window sizes')
    if config['model']['max_slots']<4:
        raise ValueError('R4 training needs at least four slots')
    signature = digest({k: v for k, v in opts.items() if k not in ('workers', 'chunk_size')})
    scope = scope_summary(old)
    immutable_json(output / 'r4_protocol.json', {'signature': signature, 'options':
        {k: v for k, v in opts.items() if k not in ('workers', 'chunk_size')}, 'scope': scope})
    final = output / 'mask_records.json'
    if final.exists():
        index = json.loads(final.read_text())
        if index.get('layer_scope', {}).get('signature') != signature:
            raise ValueError('completed R4 cache uses another protocol')
        validate_mask_cache(index, output / 'mask_cache', config['model']['max_slots'])
        print('R4 cache ready; no raw reads: ' + str(index['counts']), flush=True)
        return index
    if opts.get('prepared_root'):
        prepared_root=resolve(opts['prepared_root']).resolve()
        prepared,delta=prepared_rows(prepared_root,old,opts)
        if digest(prepared)!=opts['prepared_index_sha256']:
            raise ValueError('prepared R4 index changed since configuration')
        stats=Counter(accepted=len(delta),reused_prepared_windows=len(delta))
        index=_write_compact(source,output,old,[],signature,scope,stats,
                             training_data=training_data,prepared=(prepared_root,delta))
        write_json(output/'r4_preparation_report.json',{'signature':signature,'actual_additional_R4':len(delta),
                   'requested_additional_R4':opts['additional_r4_windows'],'training_data':training_data,
                   'old_training_windows_replayed':index['layer_scope']['old_training_windows_replayed'],
                   'raw_data_required':False,'reused_prepared_root':str(prepared_root),'candidate_renders':0,
                   'replacement_used':False,'scope':scope})
        print(f'R4 prepared-cache reuse | train={index["counts"]["train"]:,}; old train replay='
              f'{index["layer_scope"]["old_training_windows_replayed"]}; raw reads=0',flush=True)
        return index
    protocol = json.loads((resolve(opts['label_protocol_root']) / 'mask_protocol.json').read_text())
    import rind_phase2.regions as regions
    import rind_phase2.region_geometry as geometry
    expected = {'label_code_sha256': hashlib.sha256(Path(labels.__file__).read_bytes()).hexdigest(),
                'tracer_sha256': hashlib.sha256(inspect.getsource(labels.trace_contribution).encode()).hexdigest(),
                'regions_sha256': hashlib.sha256(Path(regions.__file__).read_bytes()).hexdigest(),
                'geometry_sha256': hashlib.sha256(Path(geometry.__file__).read_bytes()).hexdigest()}
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError('BFS label implementation differs from original protocol; refusing mixed labels')
    if dataset is None:
        from dataset_update import open_dataset
        dataset = open_dataset(resolve(config['data_root']))
    if dataset.manifest != protocol['dataset_manifest']:
        raise ValueError('raw dataset differs from original label protocol')
    splits = labels._splits(dataset, {'label_preparation': protocol['selection']})
    if digest(splits) != protocol['split_sha256']:
        raise ValueError('original scene split changed')
    membership = {int(s): name for name, ids in splits.items() for s in ids}
    if len(membership) != sum(map(len, splits.values())):
        raise ValueError('raw splits overlap')
    if any(membership.get(r['scene_id']) != s for s, rows in old['records'].items() for r in rows):
        raise ValueError('source crosses frozen scene splits')
    heldout = {dataset.geometry_group(int(s)) for name in ('validation', 'test') for s in splits[name]}
    memo, fingerprints = {}, set()
    ids = {(r['scene_id'], r['view_id']) for r in old['records']['train']}
    for row in old['records']['train']:
        geo, key = _configuration_key(dataset, row['scene_id'], memo)
        if geo in heldout:
            raise ValueError('source training geometry occurs in held-out pool')
        fingerprints.add(_fingerprint(key, row['window']))
    directory = output / 'r4_chunks'; directory.mkdir(exist_ok=True)
    chunks = sorted(directory.glob('chunk-*.npz'))
    stats, per_config, per_geo = Counter(), Counter(), Counter()
    cursor = 0
    for number, path in enumerate(chunks):
        if path.name != f'chunk-{number:06d}.npz':
            raise ValueError('R4 chunk sequence gap')
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata'])); payload = {k: z[k] for k, *_ in FIELDS}
            if meta['signature'] != signature or meta['arrays_sha256'] != _digest_arrays(payload.values()):
                raise ValueError('R4 chunk corrupted or protocol changed')
        if meta['cursor'] < cursor:
            raise ValueError('R4 cursor regressed')
        for row in meta['records']:
            identity = (row['scene_id'], row['view_id']); fp = row['configuration_window_fingerprint']
            if len(row['intensities']) != 4 or identity in ids or fp in fingerprints:
                raise ValueError('duplicate or non-R4 append row')
            ids.add(identity); fingerprints.add(fp)
            per_config[row['configuration_key']] += 1; per_geo[row['geometry_group']] += 1
        cursor, stats = meta['cursor'], Counter(meta['statistics'])
    if stats['accepted'] != sum(per_config.values()):
        raise ValueError('R4 accepted counter mismatch')
    target = opts['additional_r4_windows']
    enough = lambda: target != 'all' and stats['accepted'] >= target
    pending, arrays = [], {k: [] for k, *_ in FIELDS}
    lengths = Counter(); written = 0; committed = stats['checked']
    def flush():
        nonlocal pending, arrays, lengths, written, committed
        payload = {k: np.concatenate(v) if v else np.empty(0, dtype='<f4' if k == 'response' else 'u1') for k, v in arrays.items()}
        meta = {'signature': signature, 'cursor': cursor, 'records': pending,
                'statistics': dict(stats), 'arrays_sha256': _digest_arrays(payload.values())}
        path = directory / f'chunk-{len(chunks):06d}.npz'
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream, metadata=np.asarray(json.dumps(meta)), **payload)
        path.with_suffix('.tmp').replace(path); chunks.append(path)
        pending = []; arrays = {k: [] for k in arrays}; lengths = Counter()
        written += 1; committed = stats['checked']
        print(f'R4 prepare | new unique={stats["accepted"]:,}/{target} checked={stats["checked"]:,} | skips={dict(stats)}', flush=True)
        if stop_after_chunks is not None and written >= stop_after_chunks:
            raise InterruptedError('committed R4 chunk')
    print('R4 label geometry preflight: ' + str(regions.check_geometry_backend()), flush=True)
    # The first four BFS decisions do not depend on the loop capacity. A
    # residual remaining after step four is rejected, never truncated or used.
    work = {**opts, 'max_slots': 4, 'tolerance': protocol['selection'].get('tolerance', 1e-12)}
    results = _ordered_results(_tasks(dataset, splits['train'],
        {(r['scene_id'], r['view_id']) for r in old['records']['train']}, opts, cursor),
        dataset, resolve(config['data_root']), work, opts['workers'])
    try:
        if not enough():
            for serial, result in results:
                cursor = serial + 1; stats['checked'] += 1
                if result['status'] != 'complete':
                    stats[result.get('reason', 'incomplete')] += 1
                elif len(result['row']['intensities']) != 4:
                    stats['not_R4'] += 1
                else:
                    row = result['row']; geo, key = _configuration_key(dataset, row['scene_id'], memo)
                    fp = _fingerprint(key, row['window'])
                    if geo in heldout:
                        raise ValueError('new R4 training geometry overlaps held-out split')
                    if fp in fingerprints:
                        stats['duplicate_configuration_window'] += 1
                    elif per_config[key] >= opts['max_added_per_configuration'] or per_geo[geo] >= opts['max_added_per_geometry']:
                        stats['diversity_cap'] += 1
                    else:
                        row.update(configuration_key=key, geometry_group=geo, configuration_window_fingerprint=fp)
                        for k, _, field, _ in FIELDS:
                            row[field] = lengths[k]
                        for k, data in result['arrays'].items():
                            arrays[k].append(data); lengths[k] += data.size
                        pending.append(row); fingerprints.add(fp); ids.add((row['scene_id'], row['view_id']))
                        per_config[key] += 1; per_geo[geo] += 1; stats['accepted'] += 1
                if len(pending) >= opts['chunk_size'] or stats['checked'] - committed >= 500 or enough():
                    flush()
                if enough():
                    break
    finally:
        results.close()
    if pending or stats['checked'] != committed:
        flush()
    report = {'signature': signature, 'requested_additional_R4': target, 'actual_additional_R4': stats['accepted'],
              'training_data':training_data,
              'old_training_windows_replayed':0 if training_data=='new-only' else scope['splits']['train']['retained_windows'],
              'shortfall': max(0, target-stats['accepted']) if target != 'all' else None,
              'candidate_renders': 0, 'replacement_used': False, 'statistics': dict(stats), 'scope': scope}
    write_json(output / 'r4_preparation_report.json', report)
    if not stats['accepted'] or (target != 'all' and not enough()):
        raise ValueError(f'R4 data shortage: found {stats["accepted"]}, requested {target}; report saved; no repeated windows or training fallback')
    index = _write_compact(source, output, old, chunks, signature, scope, stats,training_data=training_data)
    print('R4 preparation complete: ' + str(index['counts']), flush=True)
    return index


def evaluate_with_reference(config, output, index, seed=0, repetitions=1000, *, split='test', checkpoint_kind='best'):
    from evaluate_sequential import _evaluate_one
    from model_comparison import compare_reports, read_rows
    rank = int(__import__('os').environ.get('RANK', 0))
    current = _evaluate_one(config, output, index, seed, repetitions, split=split, checkpoint_kind=checkpoint_kind)
    if checkpoint_kind != 'best':
        return current
    source = config['source_training_protocol']
    retention = {'status': 'ready', 'source_root': source['source_root'], 'seed': seed,
                 'best': source['warm_start'], 'source_index_sha256': config['r4_focus']['source_index_sha256'],
                 'corpus_sha256': index['corpus_sha256'], 'original_best_last_untouched': True,
                 'comparison_scope': index['layer_scope'], 'reference_is_frozen_before_finetuning': True}
    previous = _evaluate_one(config, output, index, seed, repetitions, split=split, reference=retention)
    if rank == 0:
        destination = output / 'evaluation' / f'seed_{seed}'
        stem = 'reference_comparison' if split == 'test' else 'validation_reference_comparison'
        compare_reports(current, previous, read_rows(current['rows_file']), read_rows(previous['rows_file']),
                        retention, destination, stem, repetitions, seed)
    return current


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', default='outputs/masks_implicit_v6_best16')
    parser.add_argument('--run-name', default='masks_implicit_v6_r4_incremental')
    parser.add_argument('--additional-r4', default='all')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--label-protocol-root', default='outputs/masks_only_100k')
    parser.add_argument('--training-data',choices=('new-only','full-replay'),default='new-only')
    parser.add_argument('--prepared-root')
    args = parser.parse_args()
    print(configure(args.source_root, args.run_name, args.additional_r4, args.workers,
                    args.label_protocol_root,args.training_data,args.prepared_root))
