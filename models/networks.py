"""UNSB conditional ResNet/PatchGAN components, specialized for FlowSB.

Retains the two antialiased down/up stages and latent-conditioned residual blocks.
Each residual layer now consumes the preceding layer's output, including time.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def initialize(module):
    for layer in module.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_normal_(layer.weight, gain=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    for layer in module.modules():
        if isinstance(layer, ConditionalResidual):
            with torch.no_grad():
                layer.style.bias[:layer.channels].fill_(1)
        if isinstance(layer, NoiseHead):
            nn.init.zeros_(layer.up[-1].weight)
            nn.init.zeros_(layer.up[-1].bias)
    return module


class ReflectPad(nn.Module):
    """Slice copies give a deterministic CUDA backward on older torch builds."""
    def __init__(self, padding):
        super().__init__()
        self.p = padding

    def forward(self, x):
        p = self.p
        if not (x.is_cuda and torch.are_deterministic_algorithms_enabled()):
            return F.pad(x, (p, p, p, p), mode='reflect')
        x = torch.cat((x[..., 1:p+1].flip(-1), x, x[..., -p-1:-1].flip(-1)), dim=-1)
        return torch.cat((x[..., 1:p+1, :].flip(-2), x, x[..., -p-1:-1, :].flip(-2)), dim=-2)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        kernel = torch.tensor([1., 2., 1.])
        kernel = kernel[:, None] * kernel[None, :] / 16
        self.register_buffer('kernel', kernel[None, None].repeat(channels, 1, 1, 1))
        self.pad = ReflectPad(1)

    def forward(self, x):
        return F.conv2d(self.pad(x),
                        self.kernel, stride=2, groups=x.size(1))


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        kernel = torch.tensor([1., 3., 3., 1.])
        kernel = kernel[:, None] * kernel[None, :] / 16
        self.register_buffer('kernel', kernel[None, None].repeat(channels, 1, 1, 1))

    def forward(self, x):
        out = F.conv_transpose2d(F.pad(x, (1, 1, 1, 1), mode='replicate'),
                                 self.kernel, stride=2, padding=2, groups=x.size(1))
        return out[:, :, 1:-1, 1:-1]


class TimeEmbedding(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        frequencies = torch.exp(torch.arange(width // 2) * (-math.log(10000) / (width // 2 - 1)))
        self.register_buffer('frequencies', frequencies)
        self.mlp = nn.Sequential(nn.Linear(width, output), nn.LeakyReLU(0.2),
                                 nn.Linear(output, output), nn.LeakyReLU(0.2))

    def forward(self, time):
        angles = time[:, None] * self.frequencies[None, :]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))


class ConditionalResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.conv1 = nn.Conv2d(channels, channels, 3)
        self.conv2 = nn.Conv2d(channels, channels, 3)
        self.norm1 = nn.InstanceNorm2d(channels)
        self.norm2 = nn.InstanceNorm2d(channels)
        self.time = nn.Linear(channels, channels)
        self.style = nn.Linear(channels, 2 * channels)

    def forward(self, x, time, z):
        # A spatially constant time bias before instance normalization vanishes.
        out = self.norm1(self.conv1(F.pad(x, (1, 1, 1, 1), mode='reflect')))
        scale, shift = self.style(z)[:, :, None, None].chunk(2, dim=1)
        out = F.relu(scale * out + shift + self.time(time)[:, :, None, None])
        out = self.norm2(self.conv2(F.pad(out, (1, 1, 1, 1), mode='reflect')))
        return x + out


def _decoder(channels, width):
    return nn.Sequential(
        Upsample(4 * width), nn.Conv2d(4 * width, 2 * width, 3, padding=1),
        nn.InstanceNorm2d(2 * width), nn.ReLU(),
        Upsample(2 * width), nn.Conv2d(2 * width, width, 3, padding=1),
        nn.InstanceNorm2d(width), nn.ReLU(), nn.ReflectionPad2d(3),
        nn.Conv2d(width, channels, 7))


class TimeResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3)
        self.conv2 = nn.Conv2d(channels, channels, 3)
        self.norm1 = nn.InstanceNorm2d(channels)
        self.norm2 = nn.InstanceNorm2d(channels)
        self.time = nn.Linear(channels, channels)

    def forward(self, x, time):
        out = self.norm1(self.conv1(F.pad(x, (1, 1, 1, 1), mode='reflect')))
        out = F.relu(out + self.time(time)[:, :, None, None])
        out = self.norm2(self.conv2(F.pad(out, (1, 1, 1, 1), mode='reflect')))
        return x + out


class NoiseHead(nn.Module):
    def __init__(self, channels, width, blocks):
        super().__init__()
        self.residual = nn.ModuleList([TimeResidual(4 * width) for _ in range(blocks)])
        self.up = _decoder(channels, width)

    def forward(self, x, time):
        for layer in self.residual:
            x = layer(x, time)
        return self.up(x)


class VelocityGenerator(nn.Module):
    def __init__(self, channels=1, width=64, blocks=9, latent_layers=3, noise_blocks=2):
        super().__init__()
        self.latent_dim = 4 * width
        self.stem = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(channels, width, 7),
                                  nn.InstanceNorm2d(width), nn.ReLU())
        self.down = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width * mult, width * mult * 2, 3, padding=1),
                          nn.InstanceNorm2d(width * mult * 2), nn.ReLU(),
                          Downsample(width * mult * 2)) for mult in (1, 2)])
        self.residual = nn.ModuleList([ConditionalResidual(4 * width) for _ in range(blocks)])
        self.up = _decoder(channels, width)
        self.time = TimeEmbedding(width, 4 * width)
        self.latent = nn.Sequential(*[
            layer for _ in range(latent_layers + 1)
            for layer in (nn.Linear(4 * width, 4 * width), nn.LeakyReLU(0.2))])
        self.feature_channels = [width, 2 * width, 4 * width, 4 * width]
        self.noise_head = NoiseHead(channels, width, noise_blocks)

    def _encode(self, x):
        x = self.stem(x)
        features = [x]
        for layer in self.down:
            x = layer(x)
            features.append(x)
        return features

    def _displacement_features(self, x, time, z):
        z = self.latent(z * torch.rsqrt(z.square().mean(1, keepdim=True) + 1e-8))
        for layer in self.residual:
            x = layer(x, time, z)
        return x

    def forward(self, x, time, z, encode_only=False):
        time = self.time(time)
        features = self._encode(x)
        x = self._displacement_features(features[-1], time, z)
        if encode_only:
            return features + [x]
        return self.up(x)

    def forward_fields(self, x, time, z):
        time = self.time(time)
        encoded = self._encode(x)[-1]
        displacement = self.up(self._displacement_features(encoded, time, z))
        return displacement, self.noise_head(encoded, time)

    def predict_noise(self, x, time):
        return self.noise_head(self._encode(x)[-1], self.time(time))


class DiscriminatorBlock(nn.Module):
    def __init__(self, inputs, outputs, time_width, normalize=True, downsample=True):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 4, padding=1)
        self.norm = nn.InstanceNorm2d(outputs) if normalize else nn.Identity()
        self.time = nn.Linear(time_width, outputs)
        self.down = Downsample(outputs) if downsample else nn.Identity()

    def forward(self, x, time):
        x = self.norm(self.conv(x)) + self.time(time)[:, :, None, None]
        return self.down(F.leaky_relu(x, 0.2))


class ConditionalDiscriminator(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        self.time = TimeEmbedding(4 * width, 4 * width)
        self.blocks = nn.ModuleList([
            DiscriminatorBlock(channels, width, 4 * width, normalize=False),
            DiscriminatorBlock(width, 2 * width, 4 * width),
            DiscriminatorBlock(2 * width, 4 * width, 4 * width),
            DiscriminatorBlock(4 * width, 8 * width, 4 * width, downsample=False)])
        self.output = nn.Conv2d(8 * width, 1, 4, padding=1)

    def forward(self, x, time, other=None):
        time = self.time(time)
        if other is not None:
            x = torch.cat([x, other], dim=1)
        for layer in self.blocks:
            x = layer(x, time)
        return self.output(x)


class PatchProjector(nn.Module):
    """Shared NCE projections, initialized before optimizer creation."""
    def __init__(self, channels, width=256):
        super().__init__()
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(c, width), nn.ReLU(),
                                                nn.Linear(width, width)) for c in channels])

    def forward(self, features, patches, indices=None):
        outputs, selected = [], []
        for i, (feature, mlp) in enumerate(zip(features, self.mlps)):
            feature = feature.flatten(2).transpose(1, 2)
            index = (torch.randperm(feature.size(1), device=feature.device)[:patches]
                     if indices is None else indices[i])
            outputs.append(F.normalize(mlp(feature[:, index]), dim=-1))
            selected.append(index)
        return outputs, selected
