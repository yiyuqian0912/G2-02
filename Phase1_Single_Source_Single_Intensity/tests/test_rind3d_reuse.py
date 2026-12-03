"""Read-only dependency reuse: file integrity, CUDA checks and environment isolation."""
import base64
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SOURCE=Path(__file__).resolve().parents[1]/'tools/reuse_rind3d_dependencies.py'
spec=importlib.util.spec_from_file_location('reuse_rind3d_tests',SOURCE)
reuse=importlib.util.module_from_spec(spec);spec.loader.exec_module(reuse)


def fake_distribution(tmp_path):
    env=tmp_path/'source-venv'
    subprocess.run([sys.executable,'-m','venv','--copies','--without-pip',str(env)],check=True)
    python=env/'bin/python'
    pure=Path(subprocess.check_output([str(python),'-I','-c','import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip())
    dist=pure/'rind_reuse_fixture-0.1.dist-info';dist.mkdir()
    files={pure/'rind_reuse_fixture.py':b'VALUE=42\n',dist/'METADATA':b'Metadata-Version: 2.1\nName: rind-reuse-fixture\nVersion: 0.1\n',
           dist/'WHEEL':b'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    rows=[]
    for p,data in files.items():
        p.write_bytes(data)
        h=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
        rows.append([str(p.relative_to(pure)),'sha256='+h,str(len(data))])
    with (dist/'RECORD').open('w') as f:
        csv.writer(f).writerows(rows+[[str((dist/'RECORD').relative_to(pure)),'','']])
    plan=dict(source_python=str(python),copy_python_packages=[dict(name='rind-reuse-fixture',version='0.1')])
    return pure,plan


def test_copy_installed_package_read_only(tmp_path):
    pure,plan=fake_distribution(tmp_path)
    original={str(p):p.read_bytes() for p in pure.rglob('*') if p.is_file()}
    destination=tmp_path/'new-site'
    copied=reuse.copy_packages(plan,destination)
    assert copied==[dict(name='rind-reuse-fixture',version='0.1')]
    assert (destination/'rind_reuse_fixture.py').read_bytes()==b'VALUE=42\n'
    assert all(Path(p).read_bytes()==data for p,data in original.items())
    # A matching installed distribution satisfies pip's hash-locked requirement
    # without needing its wheel (pip is bootstrapped from the local interpreter).
    subprocess.run([plan['source_python'],'-m','ensurepip'],check=True,capture_output=True)
    lock=tmp_path/'requirements.txt'
    lock.write_text('rind-reuse-fixture==0.1 --hash=sha256:'+'a'*64+'\n')
    result=subprocess.run([plan['source_python'],'-m','pip','install','--no-index','--no-deps','--require-hashes','-r',str(lock)],capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr)


def test_changed_source_record_rejected_before_copy(tmp_path):
    pure,plan=fake_distribution(tmp_path)
    (pure/'rind_reuse_fixture.py').write_text('CHANGED=True\n')
    destination=tmp_path/'untouched'
    with pytest.raises(RuntimeError,match='differs from RECORD'):
        reuse.copy_packages(plan,destination)
    assert not destination.exists()


def cuda_plan(tmp_path):
    root=tmp_path/'cuda-12.4';(root/'include').mkdir(parents=True);(root/'include/vector_types.h').touch()
    libs=root/'lib64';libs.mkdir()
    keys=['nvjitlink','builtins','nvrtc','cudart','cublaslt','cublas','cufft','curand','cusparse','cusolver']
    paths={key:str(libs/(key+'.so')) for key in keys}
    for path in paths.values():Path(path).touch()
    return dict(cuda_root=str(root),cuda_libraries=paths)


class FakeLibrary:
    def nvrtcVersion(self,major,minor):major._obj.value=12;minor._obj.value=4;return 0
    def cudaRuntimeGetVersion(self,value):value._obj.value=12040;return 0
    def cuDriverGetVersion(self,value):value._obj.value=12040;return 0


def test_cuda_libraries_revalidated(tmp_path,monkeypatch):
    plan=cuda_plan(tmp_path)
    monkeypatch.setattr(reuse.ctypes,'CDLL',lambda *a,**k:FakeLibrary())
    report=reuse.validate_cuda(plan)
    assert report['nvrtc']==[12,4] and report['runtime_api']==12040
    Path(plan['cuda_libraries']['nvrtc']).unlink()
    with pytest.raises(RuntimeError,match='library missing'):reuse.validate_cuda(plan)


def test_cuda_version_mismatch_rejected(tmp_path,monkeypatch):
    class WrongLibrary(FakeLibrary):
        def nvrtcVersion(self,major,minor):major._obj.value=12;minor._obj.value=9;return 0
    monkeypatch.setattr(reuse.ctypes,'CDLL',lambda *a,**k:WrongLibrary())
    with pytest.raises(RuntimeError,match='NVRTC 12.4'):reuse.validate_cuda(cuda_plan(tmp_path))


def test_generated_environment_does_not_import_old_site_packages(tmp_path):
    plan=cuda_plan(tmp_path);reuse.environment(tmp_path,plan)
    text=(tmp_path/'r3d_env.sh').read_text()
    assert '.runtime_reuse/bin' in text and '.toolchain/lib' in text
    assert 'export CUDA_PATH=' in text and 'export RIND_NVRTC_LIBRARY=' in text
    assert 'export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR' in text
    assert 'export OPENBLAS_CORETYPE=Haswell' in text
    assert '${PYTHONPATH' not in text
    assert subprocess.run(['bash','-n'],input=text,text=True).returncode==0
