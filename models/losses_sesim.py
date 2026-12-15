"""Medical structure descriptors retained from the UNSB baseline."""
import torch
from torch import nn
from torch.nn import functional as F


def replicate(x, n):
    if not (x.is_cuda and torch.are_deterministic_algorithms_enabled()):
        return F.pad(x, (n, n, n, n), mode='replicate')
    x = torch.cat((x[..., :1].expand(-1,-1,-1,n), x, x[..., -1:].expand(-1,-1,-1,n)), -1)
    return torch.cat((x[..., :1, :].expand(-1,-1,n,-1), x, x[..., -1:, :].expand(-1,-1,n,-1)), -2)


class NormalizedSobelLoss(nn.Module):
    """L1 edge loss with a detached reference and per-image normalization scale."""

    def __init__(self, eps=1e-6):
        super(NormalizedSobelLoss, self).__init__()
        self.eps = eps
        kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        self.register_buffer('kernels', torch.stack((kernel, kernel.t())).unsqueeze(1))

    def normalized_edges(self, image):
        channels = image.size(1)
        kernels = self.kernels.to(image)
        edges = F.conv2d(replicate(image, 1),
                         kernels.repeat(channels, 1, 1, 1), groups=channels).abs()
        scale = edges.mean(dim=(1, 2, 3), keepdim=True).detach()
        return edges / (scale + self.eps)

    def forward(self, fake, real):
        return F.l1_loss(self.normalized_edges(fake), self.normalized_edges(real.detach()))


class MINDLoss(nn.Module):
    """2D adaptation of MIR's public MIND-SSC, with L2 descriptor loss.

    Reference: https://junyuchen.me/MIR/_modules/MIR/image_similarity/MIND_SSC.html
    Uses four perpendicular neighbour pairs, radius=2 and dilation=2.
    Descriptor channels combine neighbours and input channels; bounds are per image with
    an epsilon floor for constant images. No external MIR dependency is needed.
    """

    def __init__(self, eps=1e-6):
        super(MINDLoss, self).__init__()
        self.eps = eps

    def descriptor(self, image):
        height, width = image.shape[-2:]
        padded = replicate(image, 2)
        neighbours = [padded[:, :, 2 + dy:2 + dy + height, 2 + dx:2 + dx + width]
                      for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2))]
        distances = []
        for first, second in ((0, 2), (0, 3), (1, 2), (1, 3)):
            squared_diff = (neighbours[first] - neighbours[second]).square()
            distances.append(F.avg_pool2d(
                replicate(squared_diff, 2), 5, stride=1))
        distances = torch.cat(distances, dim=1)
        distances = distances - distances.min(dim=1, keepdim=True)[0]
        variance = distances.mean(dim=1, keepdim=True)
        scale = variance.mean(dim=(2, 3), keepdim=True).detach()
        lower = (scale * 0.001).clamp_min(self.eps)
        upper = (scale * 1000).clamp_min(self.eps)
        variance = torch.minimum(torch.maximum(variance, lower), upper)
        return torch.exp(-distances / variance)

    def forward(self, fake, real):
        return F.mse_loss(self.descriptor(fake), self.descriptor(real.detach()))
