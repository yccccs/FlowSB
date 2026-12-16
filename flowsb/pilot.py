"""Copy a reproducible, train-only subset of registered IXI_APPEND PNGs byte for byte."""
import argparse
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path


def adjacent_pairs(rows, count):
    ordered = sorted(rows, key=lambda row: int(row['source_slice_index']))
    pairs = []
    i = 0
    while i+1 < len(ordered):
        a, b = ordered[i:i+2]
        if int(b['source_slice_index']) - int(a['source_slice_index']) == 1:
            pairs.append((a, b))
            i += 2
        else:
            i += 1
    if len(pairs) < count:
        raise ValueError('Not enough disjoint adjacent pairs')
    # Spread the pairs over the stack to keep a range of within-patient distances.
    for j in range(count):
        yield from pairs[(2*j+1)*len(pairs)//(2*count)]


def build(root, out, subjects=40, pairs=6, seed=17):
    stacks = defaultdict(list)
    with (root/'manifest.csv').open(encoding='utf-8-sig', newline='') as src:
        for row in csv.DictReader(src):
            if row['split'] == 'train' and row['axis'] == 'z':
                stacks[row['subject']].append(row)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'manifest.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'domain', 'file', 'subject', 'axis', 'position'])
        for j, d in enumerate('AB'):
            folder = 'train' + d
            (out / folder).mkdir()
            patients = sorted(stacks)
            random.Random(seed+j).shuffle(patients)
            for subject in patients[:subjects]:
                for row in adjacent_pairs(stacks[subject], pairs):
                    name = row['file']
                    data = (root / folder / name).read_bytes()
                    if hashlib.sha256(data).hexdigest() != row[f'sha256_t{j+1}']:
                        raise ValueError(f'PNG digest mismatch in {folder}/{name}')
                    (out / folder / name).write_bytes(data)
                    writer.writerow(['train', d, name, subject, 'z', row['source_slice_index']])
            print(folder, len(patients[:subjects]), 'patients,', 2*pairs, 'slices each')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--subjects', type=int, default=40)
    parser.add_argument('--pairs', type=int, default=6)
    parser.add_argument('--seed', type=int, default=17)
    build(**vars(parser.parse_args()))
