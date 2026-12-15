"""Every path runs in increasing local time. Only the last local call is replayed with grad."""
import math
from typing import NamedTuple

import torch


def time_grid(n):
    if n < 2:
        raise ValueError('A bidirectional bridge needs at least two intervals')
    return torch.arange(n + 1, dtype=torch.float32) / n


def reverse_index(k, n):
    return n - 2 - k if k < n - 1 else n - 1


def index(x, k):
    return torch.full((x.size(0),), k, dtype=torch.long, device=x.device)


def bridge_step(x, endpoint, i, n, tau, xi=None):
    if not (0 <= i < n and n >= 2 and tau >= 0):
        raise ValueError('Invalid bridge parameters')
    if i == n - 1:
        return endpoint
    b = 1. / (n - i)
    xi = torch.randn_like(x) if xi is None else xi
    return (1 - b) * x.float() + b * endpoint.float() + math.sqrt(tau/n * (1-b)) * xi.float()


def weights(r, gamma, delta):
    p = r ** gamma
    domain = delta + (1 - 2*delta) * p / (p + (1-r)**gamma)
    return domain, 1 - domain


def grad_scale(x, factor):
    return x.detach() + (x - x.detach()) * factor


@torch.no_grad()
def sample_path(g, source, cfg, *, stop=None, shared=None, generator=None, save=False):
    n = cfg.num_timesteps
    x = source.detach()
    states = [x.cpu()] if save else []
    if cfg.share_epsilon and shared is None:
        shared = g.noise(x, generator)
    for i in range(n if stop is None else stop):
        eps = shared if shared is not None else g.noise(x, generator)
        y = g(x, index(x, i), eps, return_latent=False).endpoint
        xi = torch.randn(x.shape, device=x.device, generator=generator) if i < n-1 else None
        x = bridge_step(x, y, i, n, cfg.tau, xi)
        if save:
            states.append(x.cpu())
    return x, states


class Call(NamedTuple):
    x: torch.Tensor
    i: int
    eps: torch.Tensor
    xi: torch.Tensor
    endpoint: torch.Tensor

    def successor(self, cfg, endpoint=None):
        return bridge_step(self.x, self.endpoint if endpoint is None else endpoint,
                           self.i, cfg.num_timesteps, cfg.tau, self.xi)

    def replay(self, g):
        return g(self.x, index(self.x, self.i), self.eps)


@torch.no_grad()
def prepare_call(g, source, i, cfg):
    eps = g.noise(source)
    x, _ = sample_path(g, source, cfg, stop=i, shared=eps if cfg.share_epsilon else None)
    endpoint = g(x, index(x, i), eps, return_latent=False).endpoint
    xi = torch.randn_like(x) if i < cfg.num_timesteps-1 else None
    return Call(x, i, eps, xi, endpoint)
