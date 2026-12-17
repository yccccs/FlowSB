"""Spatial VAE adapted from NVIDIA UNIT networks.py (28d5982934e9abf4dbdaaa72650bdd3a128b5519).
Copyright (C) 2018 NVIDIA Corporation. All rights reserved.
Licensed under CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
Changes: MRI input, timed residuals, learned posterior heads, explicit replay, stochastic inference.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from models.networks import ReflectPad, TimeEmbedding


class Prediction(NamedTuple):
    endpoint: torch.Tensor
    z: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor


class LayerNorm(nn.Module):
    """UNIT uses sample std over CHW and adds epsilon outside sqrt."""
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.rand(channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x):
        x = x.float()
        std, mean = torch.std_mean(x, dim=(1, 2, 3), keepdim=True)
        return (x - mean) / (std + 1e-5) * self.gamma + self.beta


def conv(inputs, outputs, kernel, stride=1):
    return nn.Sequential(ReflectPad((kernel - 1) // 2),
                         nn.Conv2d(inputs, outputs, kernel, stride))


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Sequential(conv(width, width, 3), nn.InstanceNorm2d(width))
        self.second = nn.Sequential(conv(width, width, 3), nn.InstanceNorm2d(width))
        self.bias = nn.Linear(width, width)

    def forward(self, x, time):
        h = self.first(x) + self.bias(time)[:, :, None, None]
        return x + self.second(F.relu(h))


class SpatialVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg.ngf
        self.factor = 2 ** cfg.n_downsample
        self.feature_channels = [c]
        self.encoder = nn.ModuleList([nn.Sequential(conv(1, c, 7), nn.InstanceNorm2d(c), nn.ReLU())])
        for _ in range(cfg.n_downsample):
            self.encoder.append(nn.Sequential(conv(c, 2*c, 4, 2), nn.InstanceNorm2d(2*c), nn.ReLU()))
            c *= 2
            self.feature_channels.append(c)
        self.feature_channels.append(c)
        self.time = TimeEmbedding(cfg.ngf, c)
        self.enc_res = nn.ModuleList(ResBlock(c) for _ in range(cfg.enc_resblocks))
        self.mu = nn.Conv2d(c, c, 1)
        self.logvar = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.logvar.weight)
        nn.init.zeros_(self.logvar.bias)
        self.dec_res = nn.ModuleList(ResBlock(c) for _ in range(cfg.dec_resblocks))
        up = []
        for _ in range(cfg.n_downsample):
            up.extend([nn.Upsample(scale_factor=2, mode='nearest'), conv(c, c//2, 5),
                       LayerNorm(c//2), nn.ReLU()])
            c //= 2
        self.decoder = nn.Sequential(*up, conv(c, 1, 7), nn.Tanh())

    def noise(self, x, generator=None):
        return torch.randn(x.size(0), self.mu.out_channels, x.size(2)//self.factor,
                           x.size(3)//self.factor, device=x.device, generator=generator)

    def forward(self, x, k, eps=None, return_latent=True, encode_only=False):
        if x.size(2) % self.factor or x.size(3) % self.factor:
            raise ValueError('Spatial dimensions must be divisible by 2**n_downsample')
        time = self.time(k)
        features = []
        for layer in self.encoder:
            x = layer(x)
            if encode_only:
                features.append(x)
        for block in self.enc_res:
            x = block(x, time)
        if encode_only:
            return features + [x]
        with torch.cuda.amp.autocast(enabled=False):
            mu, logvar = self.mu(x.float()), self.logvar(x.float())
            if eps is None:
                eps = torch.randn_like(mu)
            z = mu + (0.5 * logvar).exp() * eps
        h = z
        for block in self.dec_res:
            h = block(h, time)
        endpoint = self.decoder(h).float()
        return Prediction(endpoint, z, mu, logvar) if return_latent else Prediction(endpoint, None, None, None)
