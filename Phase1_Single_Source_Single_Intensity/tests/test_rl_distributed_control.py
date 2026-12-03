import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rind_phase1.active_rl import distributed_control as control


def _worker(rank,world,port,directory):
    os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),
        GLOO_SOCKET_IFNAME='lo0' if sys.platform=='darwin' else 'lo',RIND_RL_CONTROL_TIMEOUT_MINUTES='1')
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=world,timeout=timedelta(seconds=45))
    group=control.initialize_control_group()
    assert group is not dist.group.WORLD
    real_gather=dist.all_gather;real_send=dist.send;real_recv=dist.recv
    def checked_gather(output,tensor,*args,**kwargs):
        assert tensor.device.type=='cpu' and kwargs['group'] is group
        return real_gather(output,tensor,*args,**kwargs)
    def checked_send(tensor,*args,**kwargs):
        assert tensor.device.type=='cpu' and kwargs['group'] is group and tensor.numel()<=31
        return real_send(tensor,*args,**kwargs)
    def checked_recv(tensor,*args,**kwargs):
        assert tensor.device.type=='cpu' and kwargs['group'] is group and tensor.numel()<=31
        return real_recv(tensor,*args,**kwargs)
    try:
        with patch.object(control,'CHUNK_BYTES',31),patch.object(control,'ROW_BATCH',2),\
                patch.object(dist,'all_gather',side_effect=checked_gather),\
                patch.object(dist,'send',side_effect=checked_send),patch.object(dist,'recv',side_effect=checked_recv),\
                patch.object(dist,'gather_object',side_effect=AssertionError('object collective forbidden')),\
                patch.object(dist,'all_gather_object',side_effect=AssertionError('object collective forbidden')),\
                patch.object(dist,'broadcast_object_list',side_effect=AssertionError('object collective forbidden')):
            for index in range(3):
                payload=dict(rank=rank,index=index,data='a'*(rank*60+90))
                result=control.gather_metadata(payload,rank,world,f'round-{index}')
                if rank==0:assert result==[dict(rank=r,index=index,data='a'*(r*60+90)) for r in range(world)]
                else:assert result is None
                value=control.broadcast_metadata({'message':'hello'*40} if rank==0 else None,rank,world,f'broadcast-{index}')
                assert value=={'message':'hello'*40}
            rows=[(rank,j) for j in range(rank)]  # rank zero has no rows
            result=control.gather_rows(rows,rank,world,'uneven-evaluation')
            assert result==([(r,j) for r in range(world) for j in range(r)] if rank==0 else [])
            # All ranks must reject a corrupt 1EB length before any payload IO.
            def corrupt(output,tensor,*args,**kwargs):
                checked_gather(output,tensor,*args,**kwargs);output[1][3]=1<<60
            with patch.object(dist,'all_gather',side_effect=corrupt),\
                    patch.object(control,'_receive',side_effect=AssertionError('allocated invalid length')),\
                    patch.object(control,'_send',side_effect=AssertionError('sent invalid length')):
                try:control.gather_metadata(1,rank,world,'bad-size')
                except RuntimeError as error:assert 'invalid payload length' in str(error)
                else:raise AssertionError('bad size was accepted')
            control.control_barrier('after-size-rejection')
            try:control.gather_metadata(1,rank,world,'left' if rank==0 else 'right')
            except RuntimeError as error:assert 'phase mismatch' in str(error)
            else:raise AssertionError('mismatched phases were accepted')
            control.control_barrier('after-phase-rejection')
            try:control.gather_metadata((lambda:0) if rank==1 else None,rank,world,'unpicklable')
            except RuntimeError as error:assert 'ranks [1]' in str(error)
            else:raise AssertionError('serialization failure was hidden')
            control.control_barrier('after-serialization-rejection')
            control.communication_probe(torch.device('cpu'),rank,world)
        control.close_control_group()
        # Model/data process group still works after the control plane closes.
        value=torch.tensor(rank+1);dist.all_reduce(value)
        assert int(value)==world*(world+1)//2
        Path(directory,f'rank-{rank}.json').write_text(json.dumps(dict(passed=True,rank=rank)))
    finally:
        control.close_control_group()
        dist.destroy_process_group()


class ControlTests(unittest.TestCase):
    def test_headers_reject_impossible_sizes_and_phase_mismatch(self):
        digest=int.from_bytes(hashlib.sha256(b'test').digest()[:8],'little')&((1<<63)-1)
        row=[1,0,digest,4,0,123]
        control.validate_headers([row],1,0,'test')
        for size in (-1,1<<60):
            with self.assertRaisesRegex(RuntimeError,'invalid payload length'):
                control.validate_headers([[1,0,digest,size,0,123]],1,0,'test')
        with self.assertRaisesRegex(RuntimeError,'phase mismatch'):
            control.validate_headers([[2,0,digest,4,0,123]],1,0,'test')
        with self.assertRaisesRegex(RuntimeError,r'ranks \[0\]'):
            control.validate_headers([[1,0,digest,4,1,123]],1,0,'test')

    def test_single_rank_and_oversized_payloads(self):
        value={'a':[1,2]}
        self.assertEqual(control.gather_metadata(value,0,1,'single'),[value])
        self.assertEqual(control.broadcast_metadata(value,0,1,'single'),value)
        with patch.object(control,'MAX_PAYLOAD_BYTES',1):
            data,error=control._encode(value)
        self.assertEqual(data,b'');self.assertIsInstance(error,ValueError)

    @unittest.skipUnless(os.environ.get('RIND_TEST_DISTRIBUTED')=='1','set RIND_TEST_DISTRIBUTED=1 for local multi-process TCP test')
    def test_four_ranks_chunking_empty_rows_and_failure_guards(self):
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_worker,args=(4,port,directory),nprocs=4,join=True)
            self.assertEqual(len(list(Path(directory).glob('rank-*.json'))),4)


if __name__=='__main__':unittest.main()
