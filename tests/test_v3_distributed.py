"""CPU/Gloo unittest or torchrun -m tests.test_v3_distributed on CUDA/NCCL."""
import os
import json
import socket
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from flowsb.data import Catalog, Streams, loader
from flowsb.distributed import Update, World, digest, environment, launch, seed_all
from flowsb.evaluation import evaluate
from flowsb.model import FlowSB
from flowsb.config import parse
from flowsb.pretrain import run as pretrain
from flowsb.objectives import cycle_vjp
from flowsb.train import snapshot, restore, train
from tests.test_v3_data import fixture
from tests.test_v3_gradients import meta, synthetic, tiny


def oracle(world, cfg):
    f, b = [nn.Linear(1,1,bias=False).to(world.device) for _ in range(2)]
    extra, unused = [nn.Parameter(torch.ones(1,device=world.device)) for _ in range(2)]
    with torch.no_grad():
        f.weight.fill_(2.)
        b.weight.fill_(3.)
    opt = Update([f.weight,b.weight,extra,unused],cfg,world)
    x = torch.tensor([[float(world.rank+1)]],device=world.device)
    v = f(x)
    cycle_vjp(opt.scaler.scale(b(v).sum()), f,b,.25,.75,True)
    opt.backward(v.sum()+b(x).sum()+(extra.sum() if not world.rank else 0))
    assert opt.step()
    mean = (world.size+1)/2
    expected = torch.tensor([1.75*mean,2.5*mean,1/world.size],device=world.device)
    actual = torch.cat([p.grad.flatten() for p in (f.weight,b.weight,extra)])
    error = (expected-actual).abs().max().item()
    assert error < 1e-6 and unused.grad is None and unused not in opt.optimizer.state
    baseline = nn.Parameter(torch.tensor([2.,3.,1.],device=world.device))
    ref = torch.optim.Adam([baseline],lr=cfg.lr,betas=(.5,.999))
    for rank in range(world.size):
        a = rank+1
        # Separate partial derivatives of the same cycle and ordinary local loss.
        ((baseline[0]*baseline[1].detach()*.25*a + baseline[1]*baseline[0].detach()*.75*a
          + a*baseline[:2].sum() + baseline[2]*(rank==0))/world.size).backward()
    ref.step()
    delta = (baseline-torch.cat([p.flatten() for p in (f.weight,b.weight,extra)])).abs().max().item()
    assert delta < 1e-6
    if not world.rank:
        print('VJP + backward gradient max error',error,'Adam max error',delta,flush=True)

    value = nn.Parameter(torch.tensor(.1,device=world.device))
    def local(rank):
        logits = value * torch.tensor([rank+1.,rank+2.],device=world.device)
        c = logits.logsumexp(0)
        return -logits.mean()+c+c.square()
    local(world.rank).backward()
    world.gradients([value])
    expected, = torch.autograd.grad(sum(local(r) for r in range(world.size))/world.size,value)
    assert torch.allclose(value.grad,expected,atol=1e-6)


def exercise(world, cfg, root=None):
    seed_all(77+world.rank)
    oracle(world,cfg)
    if root:
        catalog = Catalog(root)
        pools = catalog.pools()
        samples = next(iter(loader(Streams(pools,cfg,1,True),world)))
        assert len(set(world.gather(samples['A_id'][0]))) == world.size
    m = FlowSB(cfg,world,'fixture',meta())
    data = synthetic(87+world.rank)
    data['A_valid'][0] = world.rank != 0
    assert len(set(world.gather(float(torch.rand(()))))) == world.size

    def check(model):
        world.agree((model.nets.state_dict(),model.queue.history,model.queue.hits,
                     {k:u.state_dict() for k,u in model.updates.items()}))

    for i,k in enumerate([0,3,0],1):
        r = m.optimize(data,i,i,k)
        assert r['updated'] and r['dc_active']==int(i>1)
        check(m)
    assert 'AB/f/queue/online' in r
    if root:
        for limit in (1,3):
            metrics = evaluate({'AtoB':m.nets['G_AB']},cfg,root,'val',world,
                               Path(root)/str(limit),'smoke',[5],2,0,limit)
            assert metrics['AtoB']['5']['slices'] == limit
    # Capture a real rank0 payload, with the RNG of every process.
    if root:
        ck = snapshot(m,'fixture',3,1,3,0.,{})
        from flowsb.storage import load
        if not world.rank:
            from flowsb.storage import save
            save(Path(root)/'check.pt',ck)
        world.barrier()
        ck = load(Path(root)/'check.pt','flowsb')
        expected = m.optimize(data,3,4)
        check(m)
        replay = FlowSB(cfg,world,'fixture',meta())
        restore(replay,ck,'fixture')
        actual = replay.optimize(data,3,4)
        check(replay)
        assert expected['k']==actual['k'] and expected['AB/SB']==actual['AB/SB']
        assert digest((m.nets.state_dict(),m.queue.history))==digest((replay.nets.state_dict(),replay.queue.history))
    before = digest((m.nets['G_AB'].state_dict(),m.nets['G_BA'].state_dict(),m.queue.state_dict()))
    if world.rank == world.size-1:
        next(m.nets['G_AB'].parameters()).register_hook(lambda grad: grad*float('inf'))
    result = m.optimize(data,4,5)
    assert not result['updated'] and m.updates['G'].skips==1
    assert digest((m.nets['G_AB'].state_dict(),m.nets['G_BA'].state_dict(),m.queue.state_dict()))==before
    check(m)
    if not world.rank:
        print('synced G/D/E/DC, optimizer and FIFO, global overflow skip OK',flush=True)


def full_run(world, root):
    args = ['--size','32','--device','cpu','--dataroot',root,'--checkpoints_dir',root,
            '--name','run','--batch_size','2']
    out = Path(root)/'run'
    config = parse('pretrain',[*args,'--width','4','--depth','2','--epochs','1'])
    pretrain(config,world,None)
    if not world.rank:
        (Path(root)/'manifest.csv').rename(Path(root)/'inactive.csv')
    world.barrier()
    cfg = tiny([*args,'--dt_pretrain_checkpoint',str(out/'dt/latest.pt'),
               '--dc_pretrain_checkpoint',str(out/'dc/latest.pt'),'--max_steps','5',
               '--val_freq','3','--save_freq','3'])
    train(cfg,world)
    with (out/'train.jsonl').open() as f:
        records = [json.loads(line) for line in f]
    assert len(records)==5 and records[-1]['G/updates']==5 and records[-1]['dc/updates']==1
    assert records[-1]['dc/A/slice_count'] == 4
    with (out/'validation.jsonl').open() as f:
        last = json.loads(f.readlines()[-1])
    assert last['metrics']['BtoA']['0']['slices']==3 and last['dc_train_probe']


def worker(rank,root,port):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,timeout=timedelta(seconds=120),
                            init_method=f'tcp://127.0.0.1:{port}')
    try:
        world = World('cpu',rank,2)
        exercise(world,tiny(),root)
        full_run(world,root)
    finally:
        dist.destroy_process_group()


class Distributed(unittest.TestCase):
    def test_two_ranks(self):
        with tempfile.TemporaryDirectory(dir='.') as root:
            fixture(root)
            # Match the local launcher and avoid intermittent Windows FileStore errors.
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                port = sock.getsockname()[1]
            mp.spawn(worker,args=(str(Path(root).resolve()),port),nprocs=2,join=True)


if __name__ == '__main__':
    cfg = tiny(['--device','cuda','--amp_mode',os.getenv('FLOWSB_AMP','off'), *sys.argv[1:]])
    with launch(cfg) as world:
        print(environment(world,cfg.amp_mode),flush=True)
        exercise(world,cfg)
