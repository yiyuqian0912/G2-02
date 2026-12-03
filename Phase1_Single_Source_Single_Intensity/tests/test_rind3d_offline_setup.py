"""Exercise the offline install sequence with fake Linux tools, without network/GPU."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys


SETUP = Path(__file__).resolve().parents[1] / 'scripts/setup_rind3d_offline.sh'


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def test_offline_sequence_and_existing_runtime(tmp_path):
    root=tmp_path/'server with space';root.mkdir()
    shutil.copyfile(SETUP,root/'setup.sh')
    log=root/'calls.txt'
    mock=root/'mock-bin';mock.mkdir()
    executable(mock/'uname','#!/bin/sh\nif [ "$1" = -s ]; then echo Linux; else echo x86_64; fi\n')
    executable(mock/'nvidia-smi','#!/bin/sh\nexit 0\n')
    executable(mock/'sha256sum','#!/bin/sh\nexit 0\n')
    executable(root/'offline/bin/micromamba',f'#!/bin/sh\necho "mamba $*" >> "{log}"\nmkdir -p "{root}/.runtime/conda-meta"\ntouch "{root}/.runtime/conda-meta/history"\n')
    (root/'offline/COMPLETE.json').write_text('{}')
    (root/'offline/bootstrap.sha256').write_text('')
    (root/'offline/requirements.txt').write_text('')
    (root/'offline/conda-explicit.tsv').write_text('python-test.conda\t'+'a'*32+'\n')
    runtime=root/'.runtime';(runtime/'bin').mkdir(parents=True)
    nvrtc=runtime/'lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12'
    nvrtc.parent.mkdir(parents=True);nvrtc.touch()
    # Execute environment-file generation as written; simulate only operations
    # that actually require Linux packages, compiler execution or an NVIDIA driver.
    executable(runtime/'bin/python',f'''#!{sys.executable}
import os,sys
from pathlib import Path
with Path(os.environ['OFFLINE_TEST_LOG']).open('a') as out:out.write('python '+repr(sys.argv[1:])+'\\n')
if sys.argv[1:] == ['-']:
    code=sys.stdin.read()
    if 'platform.libc_ver' not in code:exec(compile(code,'<environment generation>','exec'))
''')
    build=root/'RIND3D_Generator/vendor/canonical_geometry/scripts/build_native.sh'
    executable(build,f'#!/bin/sh\ntest "$RIND_BOOST_PREFIX" = "{root}/.build/offline-geometry-deps/boost-package/usr"\necho "native build" >> "{log}"\n')
    for relative in ['.build/offline-geometry-deps/CGAL-6.2.1/CGALConfig.cmake',
                     '.build/offline-geometry-deps/boost-package/usr/lib/cmake/Boost-1.92.0/BoostConfig.cmake']:
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.touch()
    env=dict(os.environ,PATH=str(mock)+os.pathsep+os.environ['PATH'],OFFLINE_TEST_LOG=str(log))
    for action in ['create','install']:
        result=subprocess.run(['/bin/bash',str(root/'setup.sh')],env=env,text=True,capture_output=True)
        assert result.returncode==0,(result.stdout,result.stderr)
        assert f'{action} --offline' in log.read_text()
    calls=log.read_text()
    assert '--no-index' in calls and '--no-build-isolation' in calls and 'native build' in calls
    assert 'curl' not in calls and 'apt-get' not in calls
    lock=(root/'offline/explicit-local.txt').read_text()
    assert lock.startswith('@EXPLICIT\nfile:///') and 'server%20with%20space' in lock
    generated=(root/'r3d_env.sh').read_text()
    assert '.runtime/bin' in generated and 'LD_LIBRARY_PATH' in generated
    assert subprocess.run(['bash','-n'],input=generated,text=True).returncode==0


def test_offline_setup_has_no_online_fallback(tmp_path):
    mock=tmp_path/'bin';mock.mkdir()
    executable(mock/'uname','#!/bin/sh\nif [ "$1" = -s ]; then echo Linux; else echo x86_64; fi\n')
    # Use a separate directory with the script alone, as an incomplete upload.
    shutil.copyfile(SETUP,tmp_path/'setup.sh')
    result=subprocess.run(['/bin/bash',str(tmp_path/'setup.sh')],
                          env=dict(os.environ,PATH=str(mock)+os.pathsep+os.environ['PATH']),capture_output=True,text=True)
    assert result.returncode==2 and 'nothing will be downloaded' in result.stderr
