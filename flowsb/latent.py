"""A single frozen history per (generator, local index) for the entire global iteration."""
import random
from collections import defaultdict

import torch


def kernel(x, y, scales):
    x, y = x.float().flatten(1), y.float().flatten(1)
    # Gram products avoid a [batch, reference, C*H*W] difference tensor.
    d2 = (x.square().sum(1, keepdim=True) + y.square().sum(1) - 2 * (x @ y.T))
    distance = d2.clamp_min(0) / x.size(1)
    return torch.stack([(-distance / (2*h*h)).exp() for h in scales]).mean(0), distance


def full_mmd(z, prior, scales):
    def off_diag(x):
        gram, _ = kernel(x, x, scales)
        return (gram.sum() - gram.trace()) / (len(x) * (len(x)-1))
    return off_diag(z) + off_diag(prior) - 2 * kernel(z, prior, scales)[0].mean()


def online_mmd(z, history, prior, scales, diagnostics=False):
    """Each current sample gets its own U-statistic with the same historical observations."""
    history, prior = history.detach(), prior.detach()
    hist, dh = kernel(z, history, scales)
    ref, dp = kernel(z, prior, scales)
    loss = 2 * (hist.mean() - ref.mean())
    stats = dict(hist=hist.detach().mean(), prior=ref.detach().mean(),
                 dist_hist=dh.detach().mean(), dist_prior=dp.detach().mean())
    if diagnostics:
        with torch.no_grad():
            stats['U'] = torch.stack([full_mmd(torch.cat([history, item[None]]), prior, scales)
                                      for item in z]).mean()
    return loss, stats


class LatentQueue:
    def __init__(self, cfg):
        self.capacity = cfg.latent_queue_size
        self.scales = cfg.mmd_scales
        self.warmup = cfg.mmd_warmup
        self.selection = random.Random(cfg.seed + 329)
        self.history = {(g, k): [] for g in ('AB', 'BA') for k in range(cfg.num_timesteps)}
        self.hits = dict.fromkeys(self.history, 0)
        self.pending = defaultdict(list)

    def observe(self, key, z, step, diagnostics, generator=None):
        entries = self.history[key]
        self.pending[key].extend(z.detach().unbind())
        stats = dict(occupancy=len(entries), oldest=step-entries[0][0] if entries else 0,
                     bytes=len(entries)*z[0].numel()*4)
        if len(entries) < self.capacity:
            return z.new_zeros(()), stats
        with torch.cuda.amp.autocast(enabled=False):
            history = torch.stack([x for _, x in entries]).to(z.device)
            prior = torch.randn(self.capacity+1, *z.shape[1:], device=z.device, generator=generator)
            loss, values = online_mmd(z.float(), history, prior, self.scales, diagnostics)
        factor = min(1., (self.hits[key]-self.capacity+1) / max(self.warmup, 1))
        stats.update(values, online=loss.detach(), warmup=factor)
        return factor * loss, stats

    def finish(self, success, step, select):
        if success:
            for key, candidates in sorted(self.pending.items()):
                representative = select(candidates, self.selection)
                entries = self.history[key]
                entries.append((step, representative.detach().to('cpu', torch.float32, copy=True)))
                del entries[:-self.capacity]
                self.hits[key] += 1
        self.pending.clear()

    def state_dict(self):
        return dict(history=self.history, hits=self.hits, selection=self.selection.getstate())

    def load_state_dict(self, state):
        self.history, self.hits = state['history'], state['hits']
        self.selection.setstate(state['selection'])
