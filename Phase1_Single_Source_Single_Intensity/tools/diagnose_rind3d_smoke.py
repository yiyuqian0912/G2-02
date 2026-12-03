#!/usr/bin/env python3
"""Compare smoke failures numerically without changing reference fixtures or generating scenes."""
import argparse
import base64
import contextlib
import ctypes
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import shlex
import subprocess
import sys
import time
import traceback

import numpy as np


def digest(record):
    h=hashlib.sha256()
    for key in ['cell','lo','hi','kind']:h.update(np.ascontiguousarray(record[key]).tobytes())
    return h.hexdigest()[:16]


def compare(reference, other):
    fields={}
    for key in ['cell','lo','hi','kind']:
        a=np.asarray(reference[key]);b=np.asarray(other[key])
        row=dict(shape_equal=a.shape==b.shape,dtype_equal=a.dtype==b.dtype,equal=np.array_equal(a,b),
                 bytes_equal=a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes())
        if a.shape==b.shape and a.dtype.kind=='f':
            row['max_abs_delta']=float(np.max(np.abs(a-b),initial=0))
            row['changed']=int(np.count_nonzero(a!=b))
        fields[key]=row
    def sorted_fields(rec):
        order=np.lexsort(tuple(np.asarray(rec[k]) for k in ['hi','lo','kind','cell']))
        return {k:np.asarray(rec[k])[order] for k in ['cell','lo','hi','kind']}
    a,b=sorted_fields(reference),sorted_fields(other)
    same_records=all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes() for k in a)
    cells=np.union1d(reference['cell'],other['cell'])
    def bounds(rec):
        idx=np.searchsorted(cells,rec['cell'])
        return [np.bincount(idx,weights=rec[k],minlength=len(cells)) for k in ['lo','hi']]
    ra,rb=bounds(reference),bounds(other)
    valid=all(np.isfinite(x).all() and (x>=0).all() for x in ra+rb)
    valid=valid and all(np.isfinite(rec[k]).all() and (np.asarray(rec[k])>=0).all()
                        for rec in [reference,other] for k in ['lo','hi'])
    out=dict(fields=fields,records_equal_after_sort=same_records,valid_nonnegative_finite=valid,
             lower_mass_l1_delta=float(np.abs(ra[0]-rb[0]).sum()),upper_mass_l1_delta=float(np.abs(ra[1]-rb[1]).sum()))
    if valid and ra[0].sum()>0 and rb[0].sum()>0:
        out['tv_of_normalized_lower_masses']=float(.5*np.abs(ra[0]/ra[0].sum()-rb[0]/rb[0].sum()).sum())
    return out


def label_probe(root, case_index, output):
    from rind3d_posterior import label_window
    from rind3d_posterior.tpl.geom import Geom
    from rind3d_posterior.tpl.window import Window
    from rind3d_posterior.tpl import run_g1
    cases=json.loads((root/'RIND3D_Posterior/tests/regression_windows.json').read_text());case=cases[case_index]
    cls=np.frombuffer(base64.b64decode(case['cls_b64']),np.uint8).reshape(case['shape'])
    P,K,origin,N=np.asarray(case['P']),np.asarray(case['K']),np.asarray(case['origin']),case['N']
    results={};baseline=None
    variants=[('cpu_reference',dict(engine='cpu')),('g2_host_only',None),
              ('gpu_default',dict(engine='gpu',gpu_min=64,gpu_prefix=8)),
              ('gpu_float64',dict(engine='gpu',gpu_min=64,gpu_prefix=8,gpu_f32=0))]
    for name,kw in variants:
        t=time.monotonic()
        try:
            if kw is None:
                rec=run_g1.run_window(Geom(P,K),Window(cls,origin,N),d1=4,use_gpu=False)
            else:rec=label_window(P,K,cls,origin,N,**kw)
            if baseline is None:baseline=rec
            np.savez_compressed(output/(name+'.npz'),**{k:rec[k] for k in ['cell','lo','hi','kind']})
            row=dict(digest=digest(rec),expected=case['digest'],records=len(rec['cell']),tv_bound=float(rec['tv_bound']),
                     lower_total=float(np.sum(rec['lo'])),upper_total=float(np.sum(rec['hi'])),
                     seconds=time.monotonic()-t,gpu=rec.get('gpu'),stats=rec.get('stats'),comparison=compare(baseline,rec))
            results[name]=row
            print(name+': '+json.dumps({k:row[k] for k in ['digest','expected','records','tv_bound','comparison']}),flush=True)
        except Exception:
            results[name]=dict(error=traceback.format_exc());print(name+': ERROR',flush=True)
    return dict(case=case['name'],variants=results)


def scene_probe(root, work, output=None):
    from rind3d_100k.geometry_v3 import generate_v3
    from rind3d_1k.families import generate
    rows=[]
    for version in ['v2','v3']:
        cfg=json.loads((root/'RIND3D_Dataset100K/contract'/('RIND3D_100K_CONTRACT_'+version+'.json')).read_text())
        for file in sorted((work/('fixtures_'+version)).glob('slot_*.npz')):
            with np.load(file,allow_pickle=False) as z:
                meta=json.loads(z['meta'].tobytes());source_hex=z['sources_hex'];P=z['P']
                geometry_bytes=z['geometry'].tobytes()
                geometry=np.load(io.BytesIO(geometry_bytes),allow_pickle=False)
                # Save just the semantic geometry/source arrays, not rendered responses.
                geometry_digest=hashlib.sha256(b''.join(k.encode()+np.ascontiguousarray(geometry[k]).tobytes() for k in sorted(geometry.files))).hexdigest()
                geometry.close()
                if output is not None:
                    (output/('geometry_'+version+'_'+file.name)).write_bytes(geometry_bytes)
            slot=int(meta['slot']);ref=json.loads((root/'RIND3D_Dataset100K/handoff/fixtures'/('physical_'+version)/(file.stem+'.json')).read_text())
            sources=np.asarray([[float.fromhex(str(v)) for v in s] for s in source_hex],dtype='<f8')
            sid=hashlib.sha256(cfg['contract'].encode()+bytes.fromhex(meta['geometry_id'])+sources.tobytes()).hexdigest()
            family=cfg['families'][slot%len(cfg['families'])]
            if cfg.get('geometry'):
                _,recipe=generate_v3(cfg['seed'],slot,family,int(meta['attempt']),thin_min_vox=cfg['geometry']['thin_min_thickness_vox'])
            else:_,recipe=generate(cfg['seed'],slot,family,int(meta['attempt']))
            row=dict(version=version,slot=slot,scene_id=meta['scene_id'],expected_scene_id=ref['scene_id'],
                     scene_id_matches_reference=meta['scene_id']==ref['scene_id'],stored_id_rehash_matches=sid==meta['scene_id'],
                     geometry_id=meta['geometry_id'],fresh_geometry_id=recipe['geometry_id'],
                     fresh_geometry_matches=recipe['geometry_id']==meta['geometry_id'],
                     semantic_geometry_digest=geometry_digest,rows_digest=hashlib.sha256(P.tobytes()).hexdigest(),sources_hex=source_hex.tolist())
            fresh_sid=hashlib.sha256(cfg['contract'].encode()+bytes.fromhex(recipe['geometry_id'])+sources.tobytes()).hexdigest()
            row.update(fresh_scene_id=fresh_sid,fresh_scene_id_matches_reference=fresh_sid==ref['scene_id'])
            rows.append(row)
    return rows


def cpu_probe(root, case_index):
    from rind3d_posterior import label_window
    case=json.loads((root/'RIND3D_Posterior/tests/regression_windows.json').read_text())[case_index]
    cls=np.frombuffer(base64.b64decode(case['cls_b64']),np.uint8).reshape(case['shape'])
    record=label_window(np.asarray(case['P']),np.asarray(case['K']),cls,np.asarray(case['origin']),case['N'],engine='cpu')
    return dict(digest=digest(record),expected=case['digest'],match=digest(record)==case['digest'],
                records=len(record['cell']),lo_total=float(np.sum(record['lo'])),tv_bound=float(record['tv_bound']))


def round_mode():
    try:return ctypes.CDLL(None).fegetround()
    except (OSError,AttributeError):return None


def profile_worker(root, work, case_index, destination):
    report=dict(environment={k:os.environ.get(k) for k in ['NPY_DISABLE_CPU_FEATURES','OPENBLAS_CORETYPE','NUMBA_CPU_NAME']},
                rounding_before=round_mode())
    report['cpu_before_geometry']=cpu_probe(root,case_index)
    report['scenes']=scene_probe(root,work)
    report['rounding_after']=round_mode()
    report['cpu_after_geometry']=cpu_probe(root,case_index)
    destination.write_text(json.dumps(report,indent=2,default=str)+'\n')


def numerics_profiles(root, work, case_index, gpu, verify_best):
    """Try reversible environment variants; accept only exact reference matches, not tolerances."""
    output=work/('numerics_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+str(os.getpid()));output.mkdir(parents=True)
    native=np._core._multiarray_umath
    dispatch=list(native.__cpu_dispatch__)
    no512=','.join(name for name in dispatch if name=='X86_V4' or name.startswith('AVX512'))
    baseline=','.join(dispatch)
    profiles=[('native',{}),('no_avx512',{'NPY_DISABLE_CPU_FEATURES':no512}),
              ('haswell_blas',{'OPENBLAS_CORETYPE':'Haswell'}),
              ('no_avx512_haswell',{'NPY_DISABLE_CPU_FEATURES':no512,'OPENBLAS_CORETYPE':'Haswell'}),
              ('baseline_blas',{'NPY_DISABLE_CPU_FEATURES':baseline,'OPENBLAS_CORETYPE':'Nehalem'})]
    results=[];best=None
    for name,overrides in profiles:
        command=[sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--work',str(work),'--case',str(case_index),
                 '--profile-worker',str(output/(name+'.json'))]
        try:
            child=subprocess.run(command,env=dict(os.environ,**overrides),capture_output=True,text=True,timeout=300)
            (output/(name+'.log')).write_text(child.stdout+'\n'+child.stderr)
            if child.returncode:raise RuntimeError(child.stderr[-3000:])
            row=json.loads((output/(name+'.json')).read_text())
            scenes=row['scenes'];matches=sum(item['fresh_scene_id_matches_reference'] for item in scenes)
            exact=bool(scenes) and matches==len(scenes) and row['cpu_before_geometry']['match'] and row['cpu_after_geometry']['match']
            result=dict(name=name,overrides=overrides,scene_matches=matches,scenes=len(scenes),
                        cpu_before=row['cpu_before_geometry'],cpu_after=row['cpu_after_geometry'],
                        rounding_before=row['rounding_before'],rounding_after=row['rounding_after'],precheck_exact=exact)
            if exact and best is None:best=result
            print(name+': '+json.dumps(result),flush=True)
        except Exception as exc:
            result=dict(name=name,overrides=overrides,error=str(exc));print(name+': ERROR '+str(exc)[-500:],flush=True)
        results.append(result)
    report=dict(profiles=results,best_precheck=best,scope='Environment-only experiments. No reference or algorithm changes.')
    if best and verify_best:
        target=output/'strict_smoke';logfile=output/'strict_smoke.log'
        command=[sys.executable,str(root/'RIND3D_Dataset100K/scripts/smoke_test.py'),'--work',str(target),'--gpu',str(gpu)]
        print('Exact precheck passed; running the ORIGINAL complete smoke with '+str(best['overrides']),flush=True)
        with logfile.open('w') as stream:
            child=subprocess.Popen(command,env=dict(os.environ,**best['overrides']),stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in child.stdout:print(line,end='',flush=True);stream.write(line);stream.flush()
            code=child.wait()
        report['strict_smoke_exit_code']=code;report['strict_smoke_work']=str(target)
        if (target/'smoke_report.json').exists():report['strict_smoke']=json.loads((target/'smoke_report.json').read_text())
        if code==0:
            print('STRICT SMOKE PASS. Environment for the later canary:',flush=True)
            print('env '+' '.join(k+'='+shlex.quote(v) for k,v in best['overrides'].items())+' bash run_all.sh canary --gpus 0-7',flush=True)
    elif not best:
        print('No environment matched every reference precheck. No production settings changed.',flush=True)
    (output/'numerics_profiles.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copyfile(output/'numerics_profiles.json',work/'numerics_profiles.json')
    archive=shutil.make_archive(str(work/'numerics_profiles'),'gztar',root_dir=str(work),base_dir=output.name)
    print('Saved: '+archive,flush=True)


def fastlabel_probe(root, work, output):
    """Separate process: do not mix CuPy's primary context with rind3d's owned CUDA context."""
    sys.path.insert(0,str(root/'RIND3D_Dataset100K/scripts'))
    from make_fixtures import fastlabel_digest
    from rind3d_posterior.fastlabel import label_window_fast,window_from_100k
    ref=json.loads((root/'RIND3D_Dataset100K/handoff/fixtures/fastlabel_v3/INDEX.json').read_text())
    rows=[];previous=None
    # Same-scene-ID failure (slot 2), changed-ID failure (slot 0), and a passing control (slot 3).
    for slot,w,repeat in [(2,0,False),(0,0,False),(3,0,False),(2,0,True)]:
        item=next(r for r in ref['labels'] if r['slot']==slot and r['window']==w)
        task=window_from_100k(work/'fixtures_v3'/('slot_{:06d}.npz'.format(slot)),w,item['source'])
        lab=label_window_fast(task,**ref['config'])
        name='fastlabel_{}_{}{}'.format(slot,w,'_repeat' if repeat else '')
        np.savez_compressed(output/(name+'.npz'),**{k:lab[k] for k in ['cell','lo','hi','kind']})
        row=dict(slot=slot,window=w,source=item['source'],repeat=repeat,digest=fastlabel_digest(lab),
                 expected_digest=item['digest'],status=lab['status'],expected_status=item['status'],
                 tv_bound=float(lab['tv_bound']),expected_tv_bound=item['tv_bound'],
                 n_cells=lab['meta'].get('n_cells'),expected_n_cells=item.get('n_cells'),
                 certificate=lab['meta'].get('certificate'),expected_certificate=item.get('certificate'),
                 rounds=lab['meta'].get('rounds'),path=lab['meta'].get('path'))
        if repeat and previous is not None:row['repeat_comparison']=compare(previous,lab)
        if slot==2 and not repeat:previous=lab
        rows.append(row)
        print(name+': '+json.dumps({k:row[k] for k in ['digest','expected_digest','status','tv_bound','n_cells']}),flush=True)
    (output/'fastlabels.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(os.environ.get('R3D_REPO','/home/qq/yiyu/RIND3D_Server')))
    parser.add_argument('--work',type=Path,default=Path('/home/qq/yiyu/rind3d_smoke_v3'))
    parser.add_argument('--gpu',default='0');parser.add_argument('--case',type=int,default=0)
    parser.add_argument('--skip-labels',action='store_true')
    parser.add_argument('--fastlabel-worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--profiles',action='store_true',help='CPU-only environment prechecks: original reference hashes and scene IDs')
    parser.add_argument('--verify-best',action='store_true',help='If a precheck matches EXACTLY, run the original full smoke in a fresh folder')
    parser.add_argument('--profile-worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args();root=args.root.resolve();work=args.work.resolve();os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    sys.path[:0]=[str(root/'RIND3D_Posterior/src'),str(root/'RIND3D_Dataset100K'),str(root/'RIND3D_Dataset1K')]
    if args.profile_worker:
        profile_worker(root,work,args.case,args.profile_worker);return
    if args.profiles:
        numerics_profiles(root,work,args.case,args.gpu,args.verify_best);return
    if args.fastlabel_worker:
        fastlabel_probe(root,work,args.fastlabel_worker);return
    output=work/('diagnosis_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+str(os.getpid()));output.mkdir(parents=True)
    report=dict(root=str(root),work=str(work),python=sys.version,machine=platform.machine(),platform=platform.platform(),packages={})
    configuration=io.StringIO()
    with contextlib.redirect_stdout(configuration):
        np.show_config()
        if hasattr(np,'show_runtime'):np.show_runtime()
    report['numpy_runtime']=configuration.getvalue()
    for name in ['numpy','scipy','numba','llvmlite','cupy-cuda12x','python-flint']:
        try:report['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    try:report['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.free','--format=csv,noheader'],text=True,timeout=10)
    except (OSError,subprocess.SubprocessError):pass
    smoke=work/'smoke_report.json'
    if smoke.exists():report['previous_smoke']=json.loads(smoke.read_text())
    try:report['scenes']=scene_probe(root,work,output)
    except Exception:report['scene_error']=traceback.format_exc()
    if not args.skip_labels:
        report['labels']=label_probe(root,args.case,output)
        try:
            child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--work',str(work),
                                  '--gpu',args.gpu,'--fastlabel-worker',str(output)],capture_output=True,text=True,timeout=600)
            (output/'fastlabels.log').write_text(child.stdout+'\n'+child.stderr)
            print(child.stdout,flush=True)
            if child.returncode:report['fastlabel_error']=child.stderr
            else:report['fastlabels']=json.loads((output/'fastlabels.json').read_text())
        except subprocess.TimeoutExpired as exc:report['fastlabel_error']=str(exc)
    (output/'diagnosis.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print('\nSCENE ID CHECKS:',flush=True)
    for row in report.get('scenes',[]):
        print(json.dumps({k:row[k] for k in ['version','slot','scene_id_matches_reference','stored_id_rehash_matches','fresh_geometry_matches']}),flush=True)
    if report.get('scene_error'):print(report['scene_error'],flush=True)
    print('Saved: '+str(output),flush=True)
    (work/'latest_diagnosis.txt').write_text(str(output)+'\n')
    archive=shutil.make_archive(str(work/'smoke_diagnosis'),'gztar',root_dir=str(work),base_dir=output.name)
    print('Diagnostic bundle: '+archive,flush=True)


if __name__=='__main__':main()
