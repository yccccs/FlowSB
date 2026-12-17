"""Read-only checks for the installed PNG datasets. Report counts, never patient IDs."""
import json
import random
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flowsb.config import parse
from flowsb.data import Catalog, Evaluation, Negatives, Streams, loader
from flowsb.distributed import World


def audit(root):
    catalog = Catalog(root)
    pools = catalog.pools()
    report = dict(manifest=catalog.digest, groups={}, holdout={})
    for (phase, d), rows in catalog.groups.items():
        keys = {s.identity for s in rows}
        assert len(keys) == len(rows)
        report['groups'][phase+d] = dict(
            patients=len({s.subject for s in rows}), slices=len(rows),
            adjacent_pairs=sum((p, a, z+1) in keys for p, a, z in keys))

    fit, held = [catalog.pools(k) for k in ('fit', 'holdout')]
    assert not ({s.subject for rows in fit.values() for s in rows} &
                {s.subject for rows in held.values() for s in rows})
    for d in 'AB':
        report['holdout'][d] = [len(held[d]), len({s.subject for s in held[d]})]
        for rows in (pools[d], fit[d], held[d]):
            negatives = Negatives(rows)
            rng = random.Random(42)
            for x in rows:
                y, kind = negatives.choose(x, rng)
                assert y.path.parent == x.path.parent and x.axis == y.axis and x != y
                assert (kind == 'patient') == (x.subject != y.subject)
                if x.subject == y.subject:
                    assert (kind == 'adjacent') == (abs(x.position-y.position) == 1)

    cfg = parse('train', ['--device', 'cpu', '--batch_size', '2'])
    data = Streams(pools, cfg, 1, auxiliary=True, pairs=True)
    assert len(set(map(tuple, data.order.values()))) == 4
    shards = [set(loader(data, World('cpu', r, 2)).sampler) for r in (0, 1)]
    assert len(shards[0]) == len(shards[1]) and not shards[0] & shards[1]
    report['two_rank_per_rank'] = len(shards[0])
    for i in (0, len(data)//2, len(data)-1):
        sample = data[i]
        for d in 'AB':
            x = pools[d][data.order[d, 0][i]]
            with Image.open(x.path) as im:
                pixels = np.array(im.convert('L').resize((256,256), Image.Resampling.BICUBIC))
            expected = torch.from_numpy(pixels).float().div(255).mul(2).sub(1)
            assert torch.equal(sample[d][0], expected)
    for phase in ('val', 'test'):
        if (phase, 'A') in catalog.groups or (phase, 'B') in catalog.groups:
            evaluation = Evaluation(root, phase, cfg.size)
            a, b = ({s.path.name: s.identity for s in catalog.groups[phase, d]} for d in 'AB')
            assert a == b and len(a) == len(evaluation)
            matches = sum(x.path.name in a and y.path.name in b for x, y in evaluation.rows)
            assert matches == len(evaluation)
            report[phase+'_matches'] = [len(evaluation), matches]
            evaluation[0]
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps({root.name: audit(root) for root in args.roots}, indent=2))
