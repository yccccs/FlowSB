import os
import sys
import unittest
from unittest.mock import patch

from flowsb.config import parse
from flowsb.distributed import check_gpus, configure_platform, launch
from flowsb.launch import command, main


class Launch(unittest.TestCase):
    @patch('platform.node', return_value='gpu07')
    @patch('socket.getfqdn', return_value='gpu07')
    def test_site_policy_and_override(self, fqdn, _):
        for env, expected in [
            ({'SLURM_JOB_ID':'42', 'SLURM_CLUSTER_NAME':'unrelated'}, None),
            ({'SLURM_CLUSTER_NAME':'SEU-HPC'}, '1'),
            ({'SLURMD_NODENAME':'compute01.seu.edu.cn'}, '1'),
            ({'SLURM_SUBMIT_HOST':'fake-seu.edu.cn'}, None),
            ({'SLURM_SUBMIT_HOST':'gpu07.seu.hpc.example.org'}, None),
            ({'FLOWSB_PLATFORM':'seu', 'NCCL_P2P_DISABLE':'0'}, '0'),
            ({'FLOWSB_PLATFORM':'generic', 'SLURM_CLUSTER_NAME':'seu'}, None),
        ]:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                configure_platform()
                self.assertEqual(os.getenv('NCCL_P2P_DISABLE'), expected)
        with patch.dict(os.environ, {'SLURM_JOB_NODELIST':'gpu07'}, clear=True):
            fqdn.return_value = 'gpu07.seu.hpc'
            self.assertEqual(configure_platform(), 'seu')
            self.assertEqual(os.environ['NCCL_P2P_DISABLE'], '1')

    @patch('torch.cuda.device_count', return_value=2)
    def test_slurm_mask_and_limits(self, _):
        with patch.dict(os.environ, {'SLURM_JOB_ID':'42'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'CUDA_VISIBLE_DEVICES'):
                check_gpus(1)
            os.environ['CUDA_VISIBLE_DEVICES'] = '3,5'
            check_gpus(2)
            with self.assertRaisesRegex(RuntimeError, 'found 2'):
                check_gpus(3)
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '3,5')

    def test_static_agent_uses_current_interpreter(self):
        cmd = command('flowsb.pretrain', ['dc', '--epochs','2'], 2, 'generic')
        self.assertEqual(cmd[:4], [sys.executable, '-u', '-m', 'torch.distributed.run'])
        self.assertIn('--rdzv_backend=static', cmd)
        self.assertIn('--master_addr=127.0.0.1', cmd)
        self.assertIn('--nproc_per_node=2', cmd)
        self.assertNotIn('--standalone', cmd)
        self.assertEqual(cmd[-5:], ['--module','flowsb.pretrain','dc','--epochs','2'])
        port, = [int(v.split('=')[1]) for v in cmd if v.startswith('--master_port=')]
        self.assertTrue(0 < port < 65536)

    def test_external_worker_never_spawns_an_agent(self):
        env = dict(RANK='1', WORLD_SIZE='2', LOCAL_RANK='1', CUDA_VISIBLE_DEVICES='3,5')
        with patch.dict(os.environ, env), patch.object(sys, 'argv', ['launch','train','--gpus','2']):
            with patch('flowsb.launch.runpy.run_module') as run, patch('flowsb.launch.command') as agent:
                main()
                agent.assert_not_called()
                run.assert_called_once_with('flowsb.train', run_name='__main__', alter_sys=True)
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '3,5')

    def test_policy_precedes_group_and_cleanup_on_failure(self):
        env = dict(RANK='1', WORLD_SIZE='2', FLOWSB_PLATFORM='seu')
        with patch.dict(os.environ, env, clear=True):
            cfg = parse('train',['--device','cpu','--local-rank=1'])
            self.assertNotIn('local_rank', vars(cfg))
            self.assertEqual(os.environ['LOCAL_RANK'], '1')
            with patch('flowsb.distributed.dist.init_process_group') as init, \
                    patch('flowsb.distributed.dist.destroy_process_group') as destroy, \
                    patch('flowsb.distributed.World.agree'):
                init.side_effect = lambda *a, **kw: self.assertEqual(os.environ['NCCL_P2P_DISABLE'], '1')
                with self.assertRaisesRegex(RuntimeError, 'worker error'):
                    with launch(cfg):
                        raise RuntimeError('worker error')
                init.assert_called_once()
                destroy.assert_called_once()
