"""Real modality and symmetric, same-source logits. Neither model has running statistics."""
import torch
from torch import nn
from torch.nn import functional as F


def stages(width, depth):
    blocks = nn.ModuleList()
    c = 1
    for level in range(depth):
        out = width * 2**level
        blocks.append(nn.Sequential(nn.Conv2d(c, out, 3, 2, 1), nn.GroupNorm(4, out),
                                    nn.LeakyReLU(.2), nn.Conv2d(out, out, 3, 1, 1),
                                    nn.GroupNorm(4, out), nn.LeakyReLU(.2)))
        c = out
    return blocks


class Modality(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.net = nn.Sequential(*stages(width, depth), nn.AdaptiveAvgPool2d(1),
                                 nn.Flatten(), nn.Linear(width * 2**(depth-1), 1))

    def forward(self, x):
        return self.net(x).flatten().float()


class SameSource(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.encoder = stages(width, depth)
        self.compare = nn.Sequential(nn.Conv2d(2*width*(2**depth-1), 2*width, 3, padding=1),
                                     nn.LeakyReLU(.2), nn.Conv2d(2*width, 1, 1))

    def forward(self, x, y):
        h = torch.cat([x, y])
        maps = []
        for layer in self.encoder:
            h = layer(h)
            a, b = h.chunk(2)
            maps.extend([(a-b).abs(), a*b])
        def pool(v):
            if v.shape[-2:] == h.shape[-2:]:
                return v
            if v.size(2) % h.size(2) or v.size(3) % h.size(3):
                return F.adaptive_avg_pool2d(v, h.shape[-2:])
            return F.avg_pool2d(v, (v.size(2)//h.size(2), v.size(3)//h.size(3)))
        fused = torch.cat([pool(v) for v in maps], 1)
        return self.compare(fused).float().mean((1, 2, 3))


def augment(x, strength=1., noise=.04, gamma=None):
    def jitter(amplitude):
        return (2 * torch.rand(len(x), 1, 1, 1, device=x.device) - 1) * amplitude * strength
    if gamma is None:
        gamma = 1 + jitter(.25)
    v = ((x+1)*.5).clamp(0, 1).pow(gamma)
    v = (2*v - 1) * (1+jitter(.18)) + jitter(.12)
    return (v + torch.randn_like(x) * noise * strength).clamp(-1, 1)


def rich_log(x):
    """DT pretraining uses the same per-image augmentation law for both domains."""
    shape = (len(x), 1, 1, 1)
    field = torch.rand(len(x), 1, 3, 3, device=x.device)*.4 - .2
    bias = F.interpolate(field, x.shape[-2:], mode='bicubic', align_corners=False)
    x = ((x+1)*bias.exp()-1).clamp(-1, 1)
    blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    x = torch.where(torch.rand(shape, device=x.device) < .3, blur, x)
    sigma = torch.rand(shape, device=x.device)*.08
    gamma = .625 * (1.6/.625)**torch.rand(shape, device=x.device)
    return augment(x, noise=sigma, gamma=gamma)


def translate(x, offsets):
    """Integer (dx,dy) translation with reflected edges. No interpolated pixels."""
    h, w = x.shape[-2:]
    def indices(n, shift):
        idx = (torch.arange(n,device=x.device)[None] - shift[:,None]).abs()
        return torch.minimum(idx, 2*(n-1)-idx)
    cols, rows = indices(w, offsets[:,0]), indices(h, offsets[:,1])
    idx = rows[:,:,None]*w + cols[:,None,:]
    return x.flatten(2).gather(2, idx.flatten(1)[:,None]).view_as(x)


def jitter_offsets(n, radius, device, rng, probability):
    # Retain a fraction exactly aligned. Otherwise draw on the nonzero integer square.
    side = 2*radius+1
    ids = torch.randint(side**2-1, (n,), device=device, generator=rng)
    ids += (ids >= side**2//2).long()
    xy = torch.stack([ids % side, torch.div(ids, side, rounding_mode='trunc')], 1) - radius
    return xy * (torch.rand((n,1), device=device, generator=rng) >= 1-probability)


def pair_logits(dc, x, negative, transform=augment, *, r2=False):
    # The same anchor participates once in each class. Identical augmentation laws on both sides.
    anchor = transform(x.detach())
    pos, neg = transform(x.detach()), transform(negative.detach())
    if r2:
        # Share geometry across labels. The anchor stays fixed.
        offsets = jitter_offsets(len(x), 2, x.device, rng=None, probability=2/3)
        pos, neg = translate(pos, offsets), translate(neg, offsets)
    return dc(torch.cat([anchor, anchor]), torch.cat([pos, neg])).chunk(2)


def source_bce(pos, neg):
    """Eq. 22 sums the two class expectations. DT (Eq. 19) averages them."""
    return F.softplus(-pos.float()) + F.softplus(neg.float())
