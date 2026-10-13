"""Unpaired MRI training; filename-matched evaluation with fixed preprocessing."""
import random
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF


class IXIDataset(Dataset):
    def __init__(self, opt, phase='train', stream=0):
        self.opt, self.phase, self.stream = opt, phase, stream
        self.epoch = 0
        root = Path(opt.dataroot)
        self.a = sorted((root / (phase + 'A')).glob('*.png'))
        self.b = sorted((root / (phase + 'B')).glob('*.png'))
        if phase != 'train' and [p.name for p in self.a] != [p.name for p in self.b]:
            raise ValueError('Evaluation requires matching A/B filenames in sorted order')

    def __len__(self):
        return max(len(self.a), len(self.b))

    def transform(self, path, rng):
        with Image.open(path) as image:
            image = image.convert('L')
            size = self.opt.load_size if self.phase == 'train' else self.opt.crop_size
            image = image.resize((size, size), Image.Resampling.BICUBIC)
            if self.phase == 'train':
                offset = size - self.opt.crop_size
                x, y = rng.randint(0, offset), rng.randint(0, offset)
                image = image.crop((x, y, x + self.opt.crop_size, y + self.opt.crop_size))
                if not self.opt.no_flip and rng.random() < 0.5:
                    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return TF.to_tensor(image).mul(2).sub(1)

    def __getitem__(self, index):
        # Local RNG makes each stream/epoch reproducible even when resuming mid-epoch.
        rng = random.Random(self.opt.seed + self.epoch * 1000003 + self.stream * 1000033 + index)
        a = self.a[index % len(self.a)]
        b_index = rng.randrange(len(self.b)) if self.phase == 'train' else index
        b = self.b[b_index]
        return {'A': self.transform(a, rng), 'B': self.transform(b, rng),
                'A_path': str(a), 'B_path': str(b)}


def create_loader(opt, phase, epoch=0, stream=0):
    dataset = IXIDataset(opt, phase, stream)
    dataset.epoch = epoch
    generator = torch.Generator().manual_seed(opt.seed + epoch * 1000003 + stream)
    return DataLoader(dataset, batch_size=opt.batch_size if phase == 'train' else 1,
                      shuffle=phase == 'train', num_workers=opt.num_threads,
                      drop_last=phase == 'train', generator=generator,
                      pin_memory=opt.device.startswith('cuda'))
