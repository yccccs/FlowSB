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


def augment(x, strength=1., noise=.04):
    def jitter(amplitude):
        return (2 * torch.rand(len(x), 1, 1, 1, device=x.device) - 1) * amplitude * strength
    v = ((x+1)*.5).clamp(0, 1).pow(1 + jitter(.25))
    v = (2*v - 1) * (1+jitter(.18)) + jitter(.12)
    return (v + torch.randn_like(x) * noise * strength).clamp(-1, 1)


def pair_logits(dc, x, negative, transform=augment):
    # The same anchor participates once in each class. Identical augmentation laws on both sides.
    anchor = transform(x.detach())
    return dc(torch.cat([anchor, anchor]), torch.cat([transform(x.detach()),
                                                     transform(negative.detach())])).chunk(2)


def source_bce(pos, neg):
    """Eq. 22 sums the two class expectations. DT (Eq. 19) averages them."""
    return F.softplus(-pos.float()) + F.softplus(neg.float())
