import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TOOLS=Path(__file__).resolve().parents[1]/'tools'
spec=importlib.util.spec_from_file_location('diagnose_smoke',TOOLS/'diagnose_rind3d_smoke.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def record():
    return dict(cell=np.array([3,1,3]),lo=np.array([.2,.5,.3]),hi=np.array([.2,.5,.3]),kind=np.zeros(3,np.int8))


def test_permutation_is_distinguished_from_distribution_change():
    a=record();b={key:values[[2,0,1]] for key,values in a.items()}
    result=module.compare(a,b)
    assert module.digest(a)!=module.digest(b) and result['records_equal_after_sort']
    assert result['tv_of_normalized_lower_masses']==0


def test_mass_change_is_measured_after_cell_aggregation():
    a=record();b={key:values.copy() for key,values in a.items()};b['lo'][0]+=.1;b['hi'][0]+=.1
    result=module.compare(a,b)
    assert not result['records_equal_after_sort']
    assert np.isclose(result['lower_mass_l1_delta'],.1)
    assert np.isclose(result['tv_of_normalized_lower_masses'],.6/1.1-.5)


def test_different_record_count_can_represent_same_cell_mass():
    a=record();b=dict(cell=np.array([1,3]),lo=np.array([.5,.5]),hi=np.array([.5,.5]),kind=np.zeros(2,np.int8))
    result=module.compare(a,b)
    assert result['fields']['cell']['shape_equal'] is False
    assert result['tv_of_normalized_lower_masses']==0 and result['lower_mass_l1_delta']==0


def test_signed_zero_is_a_byte_difference_not_a_mass_difference():
    a=record();a['lo'][0]=0;b={key:values.copy() for key,values in a.items()};b['lo'][0]=-0.
    result=module.compare(a,b)
    assert result['fields']['lo']['equal'] and not result['fields']['lo']['bytes_equal']
    assert not result['records_equal_after_sort'] and result['tv_of_normalized_lower_masses']==0


def test_negative_mass_is_not_reported_as_valid_distribution():
    a=record();b={key:values.copy() for key,values in a.items()};b['lo'][0]=-.1
    result=module.compare(a,b)
    assert not result['valid_nonnegative_finite'] and 'tv_of_normalized_lower_masses' not in result


def test_numeric_profile_requires_all_exact_prechecks_before_strict_smoke(tmp_path,monkeypatch):
    monkeypatch.delenv('NPY_DISABLE_CPU_FEATURES',raising=False);monkeypatch.delenv('OPENBLAS_CORETYPE',raising=False)
    root=tmp_path/'project';root.mkdir();work=tmp_path/'smoke';work.mkdir()
    preserved=root/'r3d_env.sh';preserved.write_text('ORIGINAL ENVIRONMENT\n')
    monkeypatch.setattr(module.np._core._multiarray_umath,'__cpu_dispatch__',['X86_V3','X86_V4','AVX512_ICL'])
    def fake_run(command,env,**kwargs):
        match=env.get('OPENBLAS_CORETYPE')=='Haswell' and bool(env.get('NPY_DISABLE_CPU_FEATURES'))
        destination=Path(command[command.index('--profile-worker')+1])
        destination.write_text(json.dumps(dict(cpu_before_geometry=dict(match=match),cpu_after_geometry=dict(match=match),
                            scenes=[dict(fresh_scene_id_matches_reference=match) for _ in range(8)],rounding_before=0,rounding_after=0)))
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(module.subprocess,'run',fake_run);launched=[]
    class FakeSmoke:
        def __init__(self,command,**kwargs):
            launched.append(command);target=Path(command[command.index('--work')+1]);target.mkdir()
            (target/'smoke_report.json').write_text('{"ok":true}')
            self.stdout=iter(['SMOKE PASS\n'])
        def wait(self):return 0
    monkeypatch.setattr(module.subprocess,'Popen',FakeSmoke)
    module.numerics_profiles(root,work,0,'0',True)
    report=json.loads((work/'numerics_profiles.json').read_text())
    assert report['best_precheck']['name']=='no_avx512_haswell' and len(launched)==1
    assert report['strict_smoke_exit_code']==0 and preserved.read_text()=='ORIGINAL ENVIRONMENT\n'
    assert (work/'numerics_profiles.tar.gz').is_file()


def test_numeric_profiles_do_not_relax_or_launch_smoke_on_mismatch(tmp_path,monkeypatch):
    root=tmp_path/'project';root.mkdir();work=tmp_path/'smoke';work.mkdir()
    def fake_run(command,**kwargs):
        destination=Path(command[command.index('--profile-worker')+1])
        destination.write_text(json.dumps(dict(cpu_before_geometry=dict(match=True),cpu_after_geometry=dict(match=False),
                       scenes=[dict(fresh_scene_id_matches_reference=True) for _ in range(8)],rounding_before=0,rounding_after=0)))
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(module.subprocess,'run',fake_run)
    monkeypatch.setattr(module.subprocess,'Popen',lambda *a,**k:(_ for _ in ()).throw(AssertionError('must not launch')))
    module.numerics_profiles(root,work,0,'0',True)
    report=json.loads((work/'numerics_profiles.json').read_text())
    assert report['best_precheck'] is None and 'strict_smoke_exit_code' not in report
