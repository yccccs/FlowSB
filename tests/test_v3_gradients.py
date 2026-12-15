import unittest

import torch
from torch import nn

from flowsb.config import parse
from flowsb.distributed import World
from flowsb.model import FlowSB
from flowsb.objectives import cycle_vjp, path_terms, energy
from flowsb.paths import weights, Call
from flowsb.model import Group


def tiny(extra=()):
    return parse('train', ['--device','cpu','--ngf','4','--ndf','4','--size','32',
               '--enc_resblocks','1','--dec_resblocks','1','--num_timesteps','4',
               '--latent_queue_size','1','--dc_freeze_epochs','1','--progress_margin','5', *extra])


def meta():
    return {s: dict(options=dict(scorer=s,width=4,depth=2)) for s in ('dt','dc')}


def synthetic(seed):
    rng = torch.Generator().manual_seed(seed)
    data = {}
    for d in 'AB':
        for suffix in ('','_aux','_neg'):
            data[d+suffix] = torch.randn(1,1,32,32,generator=rng)
        data[d+'_valid'] = torch.tensor([True])
        data[d+'_kind'] = ['layer']
    return data


def magnitude(values):
    return sum(v.abs().sum().item() for v in values if v is not None)


class Gradients(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.model = FlowSB(tiny(), World('cpu'), 'fixture', meta())
        self.data = synthetic(34)

    def test_cycle_independent(self):
        f, b = nn.Linear(4,3), nn.Linear(3,4)
        value = b(f(torch.randn(2,4))).square().mean()
        params = list(f.parameters())+list(b.parameters())
        expected = torch.autograd.grad(value,params,retain_graph=True)
        for p in params:
            p.grad = torch.ones_like(p)
        cycle_vjp(value, f, b, .71, .13, False)
        for i, (p,v) in enumerate(zip(params,expected)):
            self.assertTrue(torch.allclose(p.grad, 1+v*(.71 if i<2 else .13)))

    def test_two_sided_scaling_and_progress_sign(self):
        class Score(nn.Module):
            def forward(self, x, y=None):
                return (x if y is None else x+y).flatten(1).mean(1)
        c = tiny()
        x = torch.ones(1,1,1,1)
        f, b = (torch.tensor([[[[v]]]], requires_grad=True) for v in (2.,-2.))
        calls = [Call(x,i,None,x*0,None) for i in (0,2)]
        group = Group(1,x,*calls,None,None,None,0)
        for c.bridge_grad_alpha in (0.,.5,1.):
            terms = path_terms(c,group,f,b,Score(),Score(),5.,{})
            gf, gb = torch.autograd.grad(terms['pi'],(f,b),retain_graph=True)
            domain = [.1*.25**(1-c.bridge_grad_alpha),.5*.5**(1-c.bridge_grad_alpha)]
            self.assertAlmostEqual(gf.item(),domain[0])
            self.assertAlmostEqual(gb.item(),-domain[1])
            g = torch.autograd.grad(terms['prog_f']+terms['prog_b'],(f,b),retain_graph=True)
            self.assertAlmostEqual(g[0].item(),-domain[0])
            self.assertAlmostEqual(g[1].item(),domain[1])
            gc = torch.autograd.grad(terms['id'],(f,b))
            slope = -torch.sigmoid(torch.tensor(-.75)).item()
            self.assertAlmostEqual(gc[0].item(),slope*.9*.25**(1-c.bridge_grad_alpha))
            self.assertAlmostEqual(gc[1].item(),slope*.5*.5**(1-c.bridge_grad_alpha))

    def test_routes_internal_and_boundary(self):
        m = self.model
        a, b = [tuple(m.nets['G_'+d].parameters()) for d in ('AB','BA')]
        self.assertFalse(any(key in m.nets for key in ('MIND','edge','F_AB','F_BA')))
        for k in (0, 2, 3):
            group = m.prepare(self.data,k,0)['A']
            terms, cycle, log = m.objective('AB',group,1,False)
            self.assertEqual(log['f/replay_max'],0)
            self.assertEqual(log['b/replay_max'],0)
            for key in ('pi','id'):
                self.assertEqual(key in terms,k!=3)
            self.assertEqual(log['f/wD'],weights(k/4,1,.1)[0])
            self.assertEqual(log['b/wD'],weights(1-group.rev.i/4,1,.1)[0])
            for name, value in dict(terms,cyc=cycle).items():
                if name.startswith('Z'):
                    continue
                grad = torch.autograd.grad(value, a+b, allow_unused=True, retain_graph=True)
                self.assertEqual(magnitude(grad[:len(a)])>0,name in
                                 ('GAN_f','SB','prog_f','anchor_f','pi','id','cyc'),name)
                self.assertEqual(magnitude(grad[len(a):])>0,name in
                                 ('GAN_b','rec','prog_b','anchor_b','pi','id','cyc'),name)
            self.assertEqual(sum(map(len,m.queue.pending.values())),2)
            m.queue.finish(False,1,None)

    def test_critic_and_auxiliary(self):
        m = self.model
        g = m.nets['G_AB']
        groups = m.prepare(self.data,1,.3)
        m.critics(groups,self.data,2,.3,{})
        self.assertTrue(all(p.grad is None for p in g.parameters()))
        calls = []
        handle = g.register_forward_hook(lambda net,args,out:calls.append(out.endpoint))
        terms, _, _ = m.objective('AB',groups['A'],1,False)
        handle.remove()
        self.assertEqual(len(calls),2)
        self.assertTrue(all(magnitude([v])>0 for v in torch.autograd.grad(terms['SB'],calls,retain_graph=True)))
        sum(terms.values()).backward()
        for name in ('E_AB','D_A','D_B','dt','dc'):
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.nets[name].parameters()))

    def test_mirror_accumulation(self):
        m = self.model
        groups = m.prepare(self.data,0,0)
        def gradients(order):
            u = m.updates['G']
            u.clear()
            for d in order:
                m.accumulate(d,groups[d[0]],1,False,{})
            return torch.cat([p.grad.flatten().clone() for p in u.params])
        first, second = gradients(['AB']), gradients(['BA'])
        terms, cycle, stats = m.objective('AB',groups['A'],1,False)
        params = m.updates['G'].params
        ordinary = torch.autograd.grad(sum(terms.values()),params,retain_graph=True)
        cyc = torch.autograd.grad(cycle,params)
        expected = torch.cat([(g+h*(stats['f/wC'] if i<len(params)//2 else stats['cycle_wC'])).flatten()
                              for i,(g,h) in enumerate(zip(ordinary,cyc))])
        self.assertTrue(torch.allclose(first,expected*.5,atol=2e-6))
        for order in (['AB','BA'],['BA','AB']):
            self.assertTrue(torch.allclose(gradients(order),first+second,atol=2e-6))

    def test_sb_coefficients_and_local_logsumexp(self):
        m = self.model
        group = m.prepare(self.data,1,0)['A']
        p, q = group.main, group.aux
        a, c = energy(m.nets['E_AB'],p,q,p.endpoint,q.endpoint)
        k = torch.ones(1,dtype=torch.long)
        first, second = [torch.cat([v.x,v.endpoint],1) for v in (p,q)]
        logits = m.nets['E_AB'](first,k,second)
        self.assertTrue(torch.allclose(c,logits.exp().sum().log()))
        terms, _, _ = m.objective('AB',group,1,False)
        expected = m.cfg.tau * ((p.x-p.endpoint).square().mean()-.75*(a-c))
        self.assertTrue(torch.allclose(terms['SB'],m.cfg.lambda_SB*expected))

    def test_freeze_then_adapt_and_invalid_negative(self):
        m = self.model
        def values(name):
            return torch.cat([p.flatten() for p in m.nets[name].parameters()]).clone()
        dt, dc = values('dt'),values('dc')
        m.optimize(self.data,1,1,k=0)
        self.assertTrue(torch.equal(dc,values('dc')))
        stats = m.optimize(self.data,2,2,k=0)
        self.assertIn('dc/generated',stats)
        self.assertFalse(torch.equal(dc,values('dc')))
        self.assertTrue(torch.equal(dt,values('dt')))
        for d in 'AB':
            self.data[d+'_valid'].fill_(False)
        self.assertEqual(m.optimize(self.data,2,3,k=3)['dc/generated_skipped'],1)

    def test_optional_branches(self):
        m = FlowSB(tiny(['--lambda_SB','0','--lambda_GAN','0','--lambda_anchor','0',
                         '--lambda_id','0','--lambda_prog','0','--lambda_pi','0',
                         '--lambda_NCE','.1','--lambda_edge','.1','--lambda_MIND','.1']),
                   World('cpu'),'fixture')
        self.assertEqual(set(m.updates),{'G'})
        stats = m.optimize(self.data,1,1,k=1)
        for name in ('NCE','edge','MIND'):
            self.assertGreater(stats['AB/'+name],0)
        self.assertNotIn('SB',stats)
        self.assertTrue(m.updates['G'].optimizer.state[next(m.nets['F_AB'].parameters())])

    def test_requires_pretraining(self):
        with self.assertRaises(ValueError):
            FlowSB(tiny(),World('cpu'),'fixture')
