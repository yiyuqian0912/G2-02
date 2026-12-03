import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def launch(self,args,overrides=None):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fake=root/'python';record=root/'invocations.jsonl'
            fake.write_text("#!/usr/bin/env python3\nimport json,os,sys\nwith open(os.environ['RIND_TEST_RECORD'],'a') as f:f.write(json.dumps(dict(args=sys.argv[1:],visible=os.environ.get('CUDA_VISIBLE_DEVICES')))+'\\n')\nif any(a.endswith('gpu_runtime.py') for a in sys.argv):print('0,4')\n")
            fake.chmod(0o755)
            env={**os.environ,'RIND_PYTHON':str(fake),'RIND_TEST_RECORD':str(record),
                 'MPLCONFIGDIR':str(root/'mpl'),'NUMBA_CACHE_DIR':str(root/'numba')}
            for key in ('RIND_RL_MIN_FREE_GIB','RIND_RL_MAX_UTILIZATION'):env.pop(key,None)
            env.update(overrides or {})
            subprocess.run(['bash',str(ROOT/'run_single_source_rl.sh'),'train',*args],env=env,check=True,capture_output=True,text=True)
            return [json.loads(line) for line in record.read_text().splitlines()]

    def test_gpu_limits_are_consumed_and_selected_ids_reach_torchrun(self):
        calls=self.launch(['--gpus','auto','--gpu-min-free-gib','16',
                           '--gpu-max-utilization','95','--run-name','unit'])
        self.assertEqual(len(calls),2)
        args=calls[0]['args'];self.assertEqual(args[args.index('--min-free-memory-mib')+1],'16384')
        self.assertEqual(args[args.index('--max-utilization')+1],'95')
        self.assertIn('--nproc-per-node=2',calls[1]['args']);self.assertEqual(calls[1]['visible'],'0,4')
        for name in ('--gpu-min-free-gib','--gpu-max-utilization','--gpus'):self.assertNotIn(name,calls[1]['args'])
        self.assertEqual(calls[1]['args'][-2:],['--run-name','unit'])

    def test_relaxed_defaults_and_environment_cli_precedence(self):
        calls=self.launch(['--gpus','auto']);args=calls[0]['args']
        self.assertEqual(args[args.index('--min-free-memory-mib')+1],'24576')
        self.assertEqual(args[args.index('--max-utilization')+1],'100')
        env=dict(RIND_RL_MIN_FREE_GIB='20',RIND_RL_MAX_UTILIZATION='80')
        args=self.launch([],env)[0]['args']
        self.assertEqual(args[args.index('--min-free-memory-mib')+1],'20480')
        self.assertEqual(args[args.index('--max-utilization')+1],'80')
        args=self.launch(['--gpu-min-free-gib','12','--gpu-max-utilization','100'],env)[0]['args']
        self.assertEqual(args[args.index('--min-free-memory-mib')+1],'12288')
        self.assertEqual(args[args.index('--max-utilization')+1],'100')
        args=self.launch(['--gpu-max-utilization','0'])[0]['args']
        self.assertEqual(args[args.index('--max-utilization')+1],'0')

    def test_actual_selector_accepts_busy_cards_but_preserves_memory_limits(self):
        path=ROOT/'Phase2_Multi_Source/research/implicit_slots/gpu_runtime.py'
        spec=importlib.util.spec_from_file_location('rl_gpu_selection_fixture',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        def row(i,free,util):return dict(id=i,uuid='GPU-'+i,total_mib=96*1024,used_mib=(96-free)*1024,free_mib=free*1024,utilization=util)
        snapshot={'8':row('8',30,98),'9':row('9',18,0),'12':row('12',40,100)}
        with patch.object(module,'read_gpus',return_value=snapshot),redirect_stderr(io.StringIO()):
            self.assertEqual(module.select_gpus(min_free_mib=24*1024,max_utilization=100,samples=3,interval=0),['8','12'])
            self.assertEqual(module.select_gpus(min_free_mib=16*1024,max_utilization=100,samples=1),['8','9','12'])
            with self.assertRaisesRegex(RuntimeError,'No eligible'):
                module.select_gpus(min_free_mib=32*1024,max_utilization=20,samples=1)
        dipped={**snapshot,'8':row('8',23,98)}
        with patch.object(module,'read_gpus',side_effect=[snapshot,dipped,snapshot]),redirect_stderr(io.StringIO()):
            self.assertEqual(module.select_gpus(min_free_mib=24*1024,max_utilization=100,samples=3,interval=0),['12'])

    def test_invalid_or_missing_launcher_arguments_fail_before_execution(self):
        for args in (['--gpu-min-free-gib','0'],['--gpu-min-free-gib','NaN'],
                     ['--gpu-min-free-gib'],['--gpus'],['--device'],['--gpu-max-utilization'],
                     ['--gpu-max-utilization','101'],['--gpu-max-utilization','-1'],
                     ['--gpu-max-utilization','NaN']):
            result=subprocess.run(['bash',str(ROOT/'run_single_source_rl.sh'),'train',*args],capture_output=True,text=True)
            self.assertEqual(result.returncode,2,(args,result.stdout,result.stderr))


if __name__=='__main__':unittest.main()
