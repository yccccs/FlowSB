"""Explicit data parallelism: VJP and backward share one reduction after accumulation."""
import hashlib
import os
import platform
import random
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager, nullcontext
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist


def configure_platform():
    """Choose the transport policy before CUDA/NCCL setup. Slurm alone says nothing about P2P."""
    site = os.getenv('FLOWSB_PLATFORM', 'auto').lower()
    if site == 'auto':
        cluster = os.getenv('SLURM_CLUSTER_NAME', '').lower()
        # The SEU agent reported gpu07.seu.hpc while Slurm listed only gpu07.
        hosts = (socket.getfqdn(), platform.node(), os.getenv('SLURMD_NODENAME', ''),
                 os.getenv('SLURM_SUBMIT_HOST', ''))
        seu = cluster in ('seu', 'seu.hpc', 'seu-hpc', 'seu_hpc') or any(
            host.lower().rstrip('.').endswith(('.seu.hpc', '.seu.edu.cn')) for host in hosts)
        site = 'seu' if seu else 'generic'
    if site == 'seu':
        os.environ.setdefault('NCCL_P2P_DISABLE', '1')
    elif site != 'generic':
        raise ValueError('FLOWSB_PLATFORM must be auto, seu or generic')
    return site


def check_gpus(count):
    if (os.getenv('SLURM_JOB_ID') or os.getenv('SLURM_JOBID')) and not os.getenv('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('Slurm job has no CUDA_VISIBLE_DEVICES. Check the allocation inside the container.')
    visible = torch.cuda.device_count()
    if count > visible:
        raise RuntimeError(f'Need {count} visible GPUs, found {visible}. Check CUDA_VISIBLE_DEVICES.')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state(device):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if device.type == 'cuda' and state[3] is not None:
        torch.cuda.set_rng_state(state[3], device)


def digest(obj):
    h = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            h.update(str((value.shape, value.dtype)).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(value, dict):
            for k in sorted(value):
                visit(k)
                visit(value[k])
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            h.update(repr(value).encode())
    visit(obj)
    return h.hexdigest()


def amp(mode):
    if mode == 'off':
        return nullcontext()
    if mode == 'fp16':
        return torch.cuda.amp.autocast()
    return torch.cuda.amp.autocast(dtype=torch.bfloat16)


class World:
    def __init__(self, device, rank=0, size=1):
        self.device, self.rank, self.size = torch.device(device), rank, size
        self.timings = []

    @contextmanager
    def timed(self, label):
        if self.device.type == 'cuda':
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            stop.record()
            self.timings.append((label, start, stop))
        else:
            start = time.perf_counter()
            yield
            self.timings.append((label, start, time.perf_counter()))

    def flush_times(self):
        result = {}
        if self.device.type == 'cuda' and self.timings:
            self.timings[-1][2].synchronize()
        for label, start, stop in self.timings:
            elapsed = start.elapsed_time(stop)/1000 if self.device.type == 'cuda' else stop-start
            result[label] = result.get(label, 0.) + elapsed
        self.timings.clear()
        return result

    def gather(self, obj):
        if self.size == 1:
            return [obj]
        result = [None] * self.size
        dist.all_gather_object(result, obj)
        return result

    def agree(self, obj):
        if len(set(self.gather(digest(obj)))) != 1:
            raise RuntimeError('Ranks disagree on configuration, data or restored state')

    def barrier(self):
        if self.size > 1:
            dist.barrier()

    def sync(self, module):
        if self.size > 1:
            for value in module.state_dict().values():
                dist.broadcast(value, 0)

    def sum(self, tensor):
        if self.size > 1:
            dist.all_reduce(tensor)
        return tensor

    def draw(self, n):
        value = torch.zeros((), dtype=torch.long, device=self.device)
        if self.rank == 0:
            value.random_(n)
        if self.size > 1:
            dist.broadcast(value, 0)
        return int(value)

    def select(self, candidates, rng):
        # Training guarantees equal local batch and identical formal calls on every rank.
        if self.size == 1:
            return rng.choice(candidates)
        counts = self.gather(len(candidates))
        pick = torch.zeros((), dtype=torch.long, device=self.device)
        if self.rank == 0:
            pick.fill_(rng.randrange(sum(counts)))
        dist.broadcast(pick, 0)
        i = int(pick)
        for owner, count in enumerate(counts):
            if i < count:
                break
            i -= count
        z = candidates[i].contiguous() if owner == self.rank else torch.empty_like(candidates[0])
        dist.broadcast(z, owner)
        return z

    def gradients(self, params, scaler=None, optimizer=None):
        # Establish identical grad presence before unscale, even on a rank with no local VJP.
        if self.size > 1:
            used = self.sum(torch.tensor([p.grad is not None for p in params],
                                         device=self.device, dtype=torch.int32)).tolist()
            for p, count in zip(params, used):
                if count and p.grad is None:
                    p.grad = torch.zeros_like(p)
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return None
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
        if self.size > 1:
            buckets = {}
            for grad in grads:
                buckets.setdefault((grad.device, grad.dtype), []).append(grad)
            for gradients in buckets.values():
                bucket, size = [], 0
                for grad in gradients:
                    bucket.append(grad)
                    size += grad.numel() * grad.element_size()
                    if size >= 25*1024**2:
                        self._average(bucket)
                        bucket, size = [], 0
                if bucket:
                    self._average(bucket)
        # Nonfinite local values propagate through SUM. Check the result too for overflow.
        bad = ~torch.stack([torch.isfinite(g).all() for g in grads]).all()
        return not bool(self.sum(bad.int()))

    def _average(self, bucket):
        flat = torch.cat([g.reshape(-1) for g in bucket])
        self.sum(flat).div_(self.size)
        for g, piece in zip(bucket, flat.split([g.numel() for g in bucket])):
            g.copy_(piece.view_as(g))


@contextmanager
def launch(cfg):
    site = configure_platform()
    rank, size, local = (int(os.getenv(k, v)) for k, v in
                         [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')])
    cuda = cfg.device == 'cuda'
    if cuda:
        if local < 0 or (size > 1 and 'LOCAL_RANK' not in os.environ):
            raise ValueError('Distributed CUDA workers need a valid LOCAL_RANK')
        check_gpus(max(local+1, int(os.getenv('LOCAL_WORLD_SIZE', '1'))))
        if not cfg.fast_kernels:
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(not cfg.fast_kernels)
        torch.cuda.set_device(local)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif cfg.amp_mode != 'off':
        raise ValueError('Use FP32 for CPU/Gloo')
    if cfg.amp_mode == 'bf16' and (torch.cuda.get_device_capability()[0] < 8 or
                                  not getattr(torch.cuda, 'is_bf16_supported', lambda: False)()):
        raise ValueError('BF16 requires supported hardware, runtime and kernel tests')
    world = World(f'cuda:{local}' if cuda else 'cpu', rank, size)
    backend = 'nccl' if cuda else 'gloo'
    if not rank:
        keys = ('SLURM_CLUSTER_NAME', 'SLURM_JOB_ID', 'CUDA_VISIBLE_DEVICES', 'MASTER_ADDR', 'MASTER_PORT',
                'NCCL_P2P_DISABLE', 'NCCL_SHM_DISABLE', 'NCCL_IB_DISABLE', 'NCCL_DEBUG')
        settings = ' '.join(f'{k}={os.getenv(k, "unset")}' for k in keys)
        gpu = torch.cuda.get_device_name() if cuda else 'none'
        nccl = torch.cuda.nccl.version() if cuda and dist.is_nccl_available() else 'n/a'
        print(f'[FlowSB] platform={site} host={platform.node()} python={platform.python_version()} '
              f'torch={torch.__version__} gpu={gpu} nccl={nccl} '
              f'cuda={torch.version.cuda} device={world.device} backend={backend if size > 1 else "single"} '
              f'world_size={size} local_rank={local} threads={torch.get_num_threads()} {settings}', flush=True)
    if size > 1:
        dist.init_process_group(backend, timeout=timedelta(minutes=cfg.timeout_minutes))
    try:
        world.agree(vars(cfg))
        seed_all(cfg.seed + rank)
        yield world
    finally:
        if size > 1:
            dist.destroy_process_group()


class Update:
    """One Adam and one scaler per symmetric group, including both generators."""
    def __init__(self, params, cfg, world):
        self.world = world
        self.optimizer = torch.optim.Adam(params, lr=cfg.lr, betas=(.5, .999))
        self.params = [p for group in self.optimizer.param_groups for p in group['params']]
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp_mode == 'fp16')
        if self.scaler.is_enabled():
            self.scaler.scale(torch.zeros((), device=world.device))
        self.steps = self.skips = 0
        self.measure = hasattr(cfg, 'diagnostics_freq')

    def backward(self, loss):
        self.scaler.scale(loss).backward()

    def step(self):
        with self.world.timed('grad_reduce_check_s') if self.measure else nullcontext():
            finite = self.world.gradients(self.params, self.scaler, self.optimizer)
        if finite:
            self.optimizer.step()
            self.steps += 1
            self.scaler.update()
        elif finite is False:
            self.skips += 1
            if self.scaler.is_enabled():
                self.scaler.update(self.scaler.get_scale() * self.scaler.get_backoff_factor())
                state = self.scaler.state_dict()
                state['_growth_tracker'] = 0
                self.scaler.load_state_dict(state)
        return bool(finite)

    def clear(self):
        self.optimizer.zero_grad(set_to_none=True)

    def state_dict(self):
        return dict(optimizer=self.optimizer.state_dict(), scaler=self.scaler.state_dict(),
                    steps=self.steps, skips=self.skips)

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state['optimizer'])
        self.scaler.load_state_dict(state['scaler'])
        self.steps, self.skips = state['steps'], state['skips']


def environment(world, mode):
    info = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                device=str(world.device), backend=dist.get_backend() if world.size > 1 else 'single',
                amp=mode, tf32=False, rank=world.rank, world_size=world.size, host=platform.node(),
                nccl_p2p_disable=os.getenv('NCCL_P2P_DISABLE'), visible=os.getenv('CUDA_VISIBLE_DEVICES'))
    if world.device.type == 'cuda':
        caps = torch.cuda.get_device_capability()
        arch = torch.cuda.get_arch_list()
        smi = shutil.which('nvidia-smi')
        drivers = subprocess.run([smi, '--query-gpu=driver_version', '--format=csv,noheader'],
                                 text=True, capture_output=True).stdout.splitlines() if smi else []
        info.update(gpu=torch.cuda.get_device_name(), capability=caps, arch_list=arch,
                    exact_sm=('sm_%d%d' % caps) in arch, cudnn=torch.backends.cudnn.version(),
                    nccl=torch.cuda.nccl.version() if dist.is_nccl_available() else None,
                    driver=drivers[0] if drivers else None)
        with amp(mode):
            layer = torch.nn.Conv2d(4, 8, 3).to(world.device)
            result = layer(torch.ones(1, 4, 16, 16, device=world.device))
            result.float().square().mean().backward()
        if not torch.isfinite(layer.weight.grad).all():
            raise FloatingPointError('CUDA convolution kernel check failed')
        info.update(kernel=str(result.dtype))
    return info
