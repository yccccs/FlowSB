"""Run one FlowSB task locally or start one static PyTorch worker per visible GPU."""
import argparse
import os
import runpy
import socket
import subprocess
import sys

from .distributed import check_gpus, configure_platform


def command(module, args, count, site):
    # torch.distributed.run owns worker termination, exit codes and the static store.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    print(f'[FlowSB] {site} static rendezvous 127.0.0.1:{port} workers={count} python={sys.executable}',
          flush=True)
    return [sys.executable, '-u', '-m', 'torch.distributed.run', '--nnodes=1', '--node_rank=0',
            f'--nproc_per_node={count}', '--rdzv_backend=static', '--master_addr=127.0.0.1',
            f'--master_port={port}', '--max_restarts=0', '--module', module, *args]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('task', choices=('pretrain', 'train', 'test', 'smoke'))
    parser.add_argument('--gpus', type=int, default=1, help='Processes on this node')
    parser.add_argument('--platform', choices=('auto', 'seu', 'generic'))
    parser.add_argument('--device', choices=('cuda', 'cpu'))
    opt, args = parser.parse_known_args()
    if opt.gpus < 1:
        parser.error('--gpus must be positive')
    if opt.platform:
        os.environ['FLOWSB_PLATFORM'] = opt.platform
    if opt.device:
        args += ['--device', opt.device]
    module = 'tests.test_v3_distributed' if opt.task == 'smoke' else 'flowsb.' + opt.task
    external = 'RANK' in os.environ or 'LOCAL_RANK' in os.environ
    if opt.gpus == 1 or external:
        # torchrun has already set the ranks. Do not start another agent.
        sys.argv[1:] = args
        runpy.run_module(module, run_name='__main__', alter_sys=True)
        return

    site = configure_platform()
    if opt.device != 'cpu':
        check_gpus(opt.gpus)
    for key in ('OMP_NUM_THREADS', 'PYTHONUNBUFFERED', 'PYTHONFAULTHANDLER'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('MKL_NUM_THREADS', os.environ['OMP_NUM_THREADS'])
    os.environ.setdefault('LOGLEVEL', 'WARNING')
    cmd = command(module, args, opt.gpus, site)
    if os.name == 'nt':
        raise SystemExit(subprocess.call(cmd))
    # Keep the job PID and deliver Slurm signals directly to the PyTorch agent.
    os.execv(sys.executable, cmd)


if __name__ == '__main__':
    main()
