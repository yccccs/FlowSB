"""Recover metadata of already exported IXI PNGs. Never writes or replaces images."""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def fingerprint(pixels):
    return hashlib.sha256(pixels.tobytes()).digest()


def registered_slices(path):
    # Reproduce the legacy NORMAL export only for same-domain pixel hash lookup.
    import nibabel as nib
    from scipy.ndimage import zoom

    volume = nib.load(path).get_fdata(dtype=np.float32, caching='unchanged')
    subject = path.name.split('-T')[0]
    rows = []
    for z in range(128, 153):
        x = zoom(volume[:, :, z], (256 / volume.shape[0], 1), order=1, mode='nearest')
        if np.ptp(x) < 1e-5:
            continue
        x = ((x - x.min()) / np.ptp(x) * 255).astype(np.uint8)
        rows.append((fingerprint(x), (subject, 'z', z)))
    return rows


def png_hash(path):
    with Image.open(path) as image:
        return fingerprint(np.asarray(image.convert('L')))


def index(root, registered=None, indexed=None, workers=4):
    """Look up each PNG in its original split and domain. Reject ambiguous matches."""
    out = root.with_name(root.name + '.slices.csv')
    if out.exists():
        raise FileExistsError(out)
    rows, patients = [], {}
    if indexed:
        with indexed.with_name(indexed.name + '.slices.csv').open(newline='') as src:
            source = list(csv.DictReader(src))
    for split in ('train', 'val', 'test'):
        for domain, subdir in [('A', 'T1'), ('B', 'reg')]:
            folder = split + domain
            lookup = {}
            if registered:
                volumes = sorted((registered / split / subdir).glob('*.nii.gz'))
                with ProcessPoolExecutor(workers) as pool:
                    for group in pool.map(registered_slices, volumes):
                        for key, identity in group:
                            if key in lookup:
                                raise ValueError(f'Ambiguous registered slice in {folder}')
                            lookup[key] = identity
            else:
                for r in source:
                    if r['split'] + r['domain'] == folder:
                        key = png_hash(indexed / folder / r['file'])
                        if key in lookup:
                            raise ValueError(f'Ambiguous indexed slice in {folder}')
                        lookup[key] = (r['subject'], r['axis'], r['position'])
            files = sorted((root / folder).glob('*.png'))
            if not files:
                raise FileNotFoundError(root / folder)
            for path in files:
                identity = lookup.pop(png_hash(path), None)
                if identity is None:
                    raise ValueError(f'No unique exact match for {path}')
                if patients.setdefault(identity[0], split) != split:
                    raise ValueError('Patient occurs in multiple splits')
                rows.append((split, domain, path.name, *identity))
            print(folder, len(files), 'exact matches', flush=True)
    with out.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'domain', 'file', 'subject', 'axis', 'position'])
        writer.writerows(rows)
    print(out, len(patients), 'subjects')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--registered', type=Path, help='split_by_preprocess2 with T1 and reg folders')
    inputs.add_argument('--indexed', type=Path, help='Previously indexed NORMAL PNG directory')
    parser.add_argument('--workers', type=int, default=4)
    index(**vars(parser.parse_args()))
