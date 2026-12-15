"""Export native IXI training slices independently. Registration is used only in val/test."""
import argparse
import csv
import random
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image


def volumes(directory, suffix):
    return {p.name.split('-')[0]: p for p in sorted(directory.glob('*-' + suffix + '.nii.gz'))}


def planes(volume, count, reference=None):
    # Same per-volume rule in both domains. No mask/intersection from another modality.
    area = (volume > .15 * np.percentile(volume[::3, ::3, ::2], 99)).sum(axis=(0, 1))
    valid = area >= .75 * area.max()
    if reference is not None:  # Evaluation only, exclude slices outside the registered field.
        valid &= np.ptp(reference, axis=(0, 1)) > 0
    indices = np.flatnonzero(valid)
    if len(indices) < count:
        raise ValueError('Too few distinct axial slices for the requested count')
    return indices[np.linspace(0, len(indices)-1, count).round().astype(int)]


def export(out, writer, phase, domain, subject, volume, indices):
    folder = out / (phase + domain)
    folder.mkdir(exist_ok=True)
    for index in indices:
        pixels = volume[:, :, index].T[::-1]
        if not np.isfinite(pixels).all() or not np.ptp(pixels):
            raise ValueError(f'Invalid slice {subject} {domain} {index}')
        pixels = (pixels - pixels.min()) * (255 / np.ptp(pixels))
        name = f'{subject}_z{index:03}.png'
        Image.fromarray(pixels.clip(0, 255).astype('uint8')).resize(
            (256, 256), Image.Resampling.BICUBIC).save(folder / name)
        writer.writerow([phase, domain, name, subject, 'z', index])


def build(root, out, subjects, slices, seed, eval_subjects):
    splits = root / 'split_by_preprocess2'
    pools = {(s, m): volumes(splits / s / m, m) for s in ('train', 'val', 'test') for m in ('T1', 'T2')}
    ids = {s: set(pools[s, 'T1']) | set(pools[s, 'T2']) for s in ('train', 'val', 'test')}
    if sum(map(len, ids.values())) != len(set.union(*ids.values())):
        raise ValueError('Overlapping IXI patient partitions')
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'manifest.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'domain', 'file', 'subject', 'axis', 'position'])
        for j, (domain, modality) in enumerate(zip('AB', ('T1', 'T2'))):
            paths = volumes(root / ('IXI-' + modality), modality)
            patients = sorted(pools['train', modality])
            random.Random(seed+j).shuffle(patients)
            for subject in patients[:subjects or None]:
                native = nib.as_closest_canonical(nib.load(paths[subject]))
                volume = native.get_fdata(dtype=np.float32)
                export(out, writer, 'train', domain, subject, volume, planes(volume, slices))
            print(domain, 'native training subjects', len(patients[:subjects or None]), flush=True)
        for split in ('val', 'test'):
            reg = volumes(splits / split / 'reg', 'T2_reg')
            fixed = pools[split, 'T1']
            for subject in sorted(reg.keys() & fixed.keys())[:eval_subjects or None]:
                a, b = (nib.as_closest_canonical(nib.load(p)) for p in (fixed[subject], reg[subject]))
                if a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-3):
                    raise ValueError('Inconsistent evaluation grids for ' + subject)
                images = [v.get_fdata(dtype=np.float32) for v in (a, b)]
                indices = planes(images[0], slices, images[1])
                for domain, volume in zip('AB', images):
                    export(out, writer, split, domain, subject, volume, indices)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--subjects', type=int, default=0, help='per training domain, 0 = all')
    parser.add_argument('--slices', type=int, default=12)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--eval_subjects', type=int, default=0, help='per evaluation split, 0 = all')
    build(**vars(parser.parse_args()))
