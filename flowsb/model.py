"""One critic-first transaction. Two mirror graphs are constructed and freed sequentially."""
import time
from argparse import Namespace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from models.networks import ConditionalDiscriminator, PatchProjector, initialize
from models.losses_sesim import MINDLoss, NormalizedSobelLoss
from .distributed import Update, amp
from .latent import LatentQueue
from .objectives import (cycle_vjp, domain_loss, energy, gradient_diagnostics, patch_loss,
                         path_terms, source_loss)
from .paths import Call, index, prepare_call, reverse_index
from .pretrain import pretrained, scorer
from .unit import SpatialVAE


class Group(NamedTuple):
    sign: int
    source: torch.Tensor
    main: Call
    rev: Call
    aux: Call
    aux_rev: Call
    cycle_eps: torch.Tensor
    prior_seed: int


def prefixed(prefix, stats):
    return {prefix+'/'+key: v.detach() if torch.is_tensor(v) else v for key, v in stats.items()}


class FlowSB:
    def __init__(self, cfg, world, manifest, metadata=None):
        self.cfg, self.world = cfg, world
        self.nets = nets = nn.ModuleDict()
        self.queue = LatentQueue(cfg) if cfg.lambda_Z else None
        self.pretraining = {} if metadata is None else metadata
        self.margin = cfg.progress_margin
        for name, enabled in [('dt', cfg.lambda_prog or cfg.lambda_pi),
                              ('dc', cfg.lambda_anchor or cfg.lambda_id)]:
            if not enabled:
                continue
            if metadata is None:
                nets[name], self.pretraining[name] = pretrained(
                    getattr(cfg, name+'_pretrain_checkpoint'), name, manifest)
            else:
                nets[name] = scorer(Namespace(**metadata[name]['options']))
            nets[name].eval().requires_grad_(False)
        if cfg.lambda_prog:
            if self.margin is None:
                gap = self.pretraining['dt']['holdout']['gap']
                if gap <= 0 or cfg.progress_eta <= 0:
                    raise ValueError('Need positive held-out DT gap and progress_eta')
                self.margin = cfg.progress_eta * gap / cfg.num_timesteps
            if not self.margin > 0:
                raise ValueError('Progress margin must be positive')
        for direction in ('AB', 'BA'):
            g = nets['G_'+direction] = SpatialVAE(cfg)
            if cfg.lambda_GAN:
                nets['D_'+direction[1]] = initialize(ConditionalDiscriminator(1, cfg.ndf))
            if cfg.lambda_SB:
                nets['E_'+direction] = initialize(ConditionalDiscriminator(4, cfg.ndf))
            if cfg.lambda_NCE:
                nets['F_'+direction] = initialize(PatchProjector(g.feature_channels))
        if cfg.lambda_MIND:
            nets['MIND'] = MINDLoss()
        if cfg.lambda_edge:
            nets['edge'] = NormalizedSobelLoss()
        nets.to(world.device)
        world.sync(nets)
        self.updates = {}
        for key, prefixes in [('G', ('G_', 'F_')), ('D', ('D_',)), ('E', ('E_',)), ('dc', ('dc',))]:
            groups = [dict(params=m.parameters()) for name, m in nets.items() if name.startswith(prefixes)]
            if groups:
                self.updates[key] = Update(groups, cfg, world)
        self.freeze()

    def freeze(self):
        for name, module in self.nets.items():
            if name.startswith(('D_', 'E_')) or name == 'dc':
                module.eval().requires_grad_(False)

    def adapt(self, epoch):
        c = self.cfg
        return 'dc' in self.nets and epoch > c.dc_freeze_epochs

    @torch.no_grad()
    def prepare(self, batch, k, ratio):
        c, groups = self.cfg, {}
        l = reverse_index(k, c.num_timesteps)
        reverse = (c.lambda_GAN or c.lambda_Z or c.lambda_rec or c.lambda_anchor or c.lambda_prog
                   or (k < c.num_timesteps-1 and (c.lambda_pi or c.lambda_id)) or ratio)
        for sign, direction in [(1, 'AB'), (-1, 'BA')]:
            d = direction[0]
            f, b = self.nets['G_'+direction], self.nets['G_'+direction[::-1]]
            source = batch[d].to(self.world.device, non_blocking=True)
            main = prepare_call(f, source, k, c)
            rev = prepare_call(b, main.endpoint.detach(), l, c) if reverse else None
            aux = aux_rev = None
            if c.lambda_SB or ratio:
                other = batch[d+'_aux'].to(self.world.device, non_blocking=True)
                aux = prepare_call(f, other, k, c)
                if ratio and batch[d+'_valid'].any():
                    aux_rev = prepare_call(b, aux.endpoint.detach(), l, c)
            eps = b.noise(source) if c.lambda_cyc else None
            groups[d] = Group(sign, source, main, rev, aux, aux_rev, eps,
                              torch.randint(2**62, ()).item() if c.lambda_Z else 0)
        return groups

    def critics(self, groups, batch, epoch, ratio, logs):
        for name, net in self.nets.items():
            if name.startswith(('D_', 'E_')) or (name == 'dc' and self.adapt(epoch)):
                net.train().requires_grad_(True)
        for key, update in self.updates.items():
            if key == 'G' or (key == 'dc' and not self.adapt(epoch)):
                continue
            update.clear()
            if key == 'dc':
                stats = {}
                with amp(self.cfg.amp_mode):
                    loss = source_loss(self.nets[key], groups, batch, self.cfg, ratio, self.world, stats)
                logs.update(prefixed('dc', dict(stats, loss=loss)))
                update.backward(loss)
            else:
                for direction in ('AB', 'BA'):
                    src, dst = direction
                    group = groups[src]
                    with amp(self.cfg.amp_mode):
                        if key == 'D':
                            loss, stats = domain_loss(self.nets['D_'+dst], groups[dst].source,
                                                      group.main, groups[dst].rev)
                        else:
                            a, c = energy(self.nets['E_'+direction], group.main, group.aux,
                                          group.main.endpoint, group.aux.endpoint)
                            loss, stats = -a+c+c.square(), dict(A=a, C=c, C2=c.square())
                    logs.update(prefixed(key+'/'+direction, dict(stats, loss=loss)))
                    update.backward(loss)
            update.step()
            update.clear()
        self.freeze()

    def objective(self, direction, group, step, diagnostics):
        c, nets, log = self.cfg, self.nets, {}
        f, b = nets['G_'+direction], nets['G_'+direction[::-1]]
        main, rev = group.main, group.rev
        out = main.replay(f)
        back = rev.replay(b) if rev else None
        fake, rec = out.endpoint, back.endpoint if rev else None
        k = main.i
        raw = path_terms(c, group, fake, rec, nets['dt'] if 'dt' in nets else None,
                         nets['dc'] if 'dc' in nets else None, self.margin, log)
        if c.lambda_GAN:
            for side, domain, y, call in [('f', direction[1], fake, main), ('b', direction[0], rec, rev)]:
                score = nets['D_'+domain](y, index(y, call.i)).float()
                raw['GAN_'+side] = (score-1).square().mean()
        if c.lambda_rec:
            raw['rec'] = F.l1_loss(rec, group.source)
        if c.lambda_SB:
            other = group.aux.replay(f)
            a, neg = energy(nets['E_'+direction], main, group.aux, fake, other.endpoint)
            cost = F.mse_loss(main.x, fake)
            raw['SB'] = c.tau * (cost - (1-k/c.num_timesteps)*(a-neg))
            log.update(transport=cost, entropy_proxy=a-neg)
            with torch.no_grad():
                var = torch.cat([out.mu, other.mu]).var(0, unbiased=False).mean()
                log['f/mu_var'] = var
                variance = out.logvar.exp().mean()
                log['f/conditional_fraction'] = variance / (variance+var).clamp_min(1e-30)
        if c.lambda_Z:
            generator = torch.Generator(device=fake.device).manual_seed(group.prior_seed)
            for side, name, value, call in [('f', direction, out, main), ('b', direction[::-1], back, rev)]:
                loss, info = self.queue.observe((name, call.i), value.z, step, diagnostics, generator)
                raw['Z_'+side] = loss
                log.update(prefixed(side+'/queue', info))
                if diagnostics and loss.requires_grad:
                    log[side+'/grad_z'] = torch.autograd.grad(loss, value.z, retain_graph=True)[0].norm()
        if c.lambda_NCE:
            raw['NCE'] = patch_loss(f, nets['F_'+direction], group.source, fake, c)
        for name in ('MIND', 'edge'):
            if name in nets:
                with torch.cuda.amp.autocast(enabled=False):
                    raw[name] = nets[name](fake, group.source)
        terms = {}
        for name, value in raw.items():
            factor = getattr(c, 'lambda_'+name.split('_')[0])
            if name.startswith('GAN_'):
                factor *= log[name[-1]+'/wD']
            if name == 'rec':
                factor *= log['b/wC']
            terms[name] = factor * value
            log[name] = value.detach()
        cycle = None
        if c.lambda_cyc:
            cyc = b(fake, index(fake, 0), group.cycle_eps, return_latent=False).endpoint
            cycle = F.l1_loss(cyc, group.source)
            log.update(cyc=cycle.detach(), cycle_wC=1. if c.no_time_weights else c.delta)
        with torch.no_grad():
            for side, value, call in [('f', out, main), ('b', back, rev)]:
                if call is None:
                    continue
                log[side+'/conditional_var'] = value.logvar.exp().mean()
                log[side+'/replay_max'] = (value.endpoint - call.endpoint).abs().max()
            if diagnostics:
                # Keep the diagnostic draw independent of the optimizer's RNG stream.
                probe = torch.Generator(device=fake.device).manual_seed(c.seed + step)
                extra = f(main.x, index(main.x, k), f.noise(main.x, probe), return_latent=False)
                log['f/repeat_l1'] = (extra.endpoint-fake).abs().mean()
        if diagnostics:
            gradient_diagnostics(terms, fake, rec, log)
        return terms, cycle, log

    def accumulate(self, direction, group, step, diagnostics, logs):
        update = self.updates['G']
        with self.world.timed('g_forward_s'), amp(self.cfg.amp_mode):
            terms, cycle, stats = self.objective(direction, group, step, diagnostics)
        logs.update(prefixed(direction, stats))
        regular = sum(terms.values())
        connected = torch.is_tensor(regular) and regular.requires_grad
        if cycle is not None:
            loss = update.scaler.scale(.5*self.cfg.lambda_cyc*cycle)
            cycle_vjp(loss, self.nets['G_'+direction], self.nets['G_'+direction[::-1]],
                      stats['f/wC'], stats['cycle_wC'], connected)
        if connected:
            update.backward(.5*regular)

    def optimize(self, batch, epoch, step, k=None):
        c = self.cfg
        k = self.world.draw(c.num_timesteps) if k is None else k
        ratio = (c.dc_generated_ratio * min(1., (epoch-c.dc_freeze_epochs)/c.dc_generated_ramp_epochs)
                 if self.adapt(epoch) else 0.)
        logs = dict(k=k, l=reverse_index(k, c.num_timesteps), dc_ratio=ratio,
                    dc_active=int(self.adapt(epoch)), margin=self.margin or 0.)
        diagnostics = c.diagnostics_freq and step % c.diagnostics_freq == 0
        update = self.updates['G']
        update.clear()
        start = time.perf_counter()
        with amp(c.amp_mode):
            groups = self.prepare(batch, k, ratio)
        after_paths = time.perf_counter()
        self.critics(groups, batch, epoch, ratio, logs)
        after_critics = time.perf_counter()
        for direction in ('AB', 'BA'):
            with self.world.timed('g_total_s'):
                self.accumulate(direction, groups[direction[0]], step, diagnostics, logs)
        after_accumulation = time.perf_counter()
        posterior = torch.stack([v for k,v in logs.items() if k.endswith(('conditional_var','replay_max'))])
        if self.world.sum((~torch.isfinite(posterior)).any().int()):
            raise FloatingPointError(f'Nonfinite posterior or replay at step {step}, k={k}')
        success = update.step()
        if self.queue:
            with self.world.timed('queue_sync_s'):
                self.queue.finish(success, step, self.world.select)
        for direction in ('AB', 'BA'):
            norms = [p.grad.norm() for p in self.nets['G_'+direction].parameters() if p.grad is not None]
            logs[direction+'/grad_norm'] = torch.stack(norms).norm() if norms else 0.
        update.clear()
        for key, group in self.updates.items():
            logs.update(prefixed(key, dict(updates=group.steps, skips=group.skips,
                                           scale=group.scaler.get_scale())))
        logs.update(updated=int(success), path_s=after_paths-start, critic_s=after_critics-after_paths,
                    generator_s=after_accumulation-after_critics, sync_step_s=time.perf_counter()-after_accumulation)
        keys = [key for key, val in logs.items() if torch.is_tensor(val)]
        logs.update(zip(keys, torch.stack([logs[key].float() for key in keys]).cpu().tolist()))
        logs.update(self.world.flush_times())
        logs['g_backward_s'] = logs['g_total_s'] - logs['g_forward_s']
        return logs
