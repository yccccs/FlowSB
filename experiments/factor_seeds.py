"""Exploratory DT seed crossover. Reuse the two diagonal fits and never read confirm."""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch

from flowsb.distributed import launch
from flowsb.pretrain import scorer
from .factor_eval import dt_panel
from .factor_report import csv_file, read
from .factorial import DT, ROOT, population
from .scorer_eval import auc
from .scorer_study import config, fit


def trajectory(net, panel, path, original):
    log = read(path/'fit.json')['log']
    for epoch in range(1,9):
        net.load_state_dict(torch.load(path/f'epoch{epoch}.pt',map_location='cpu'))
        scores = {k:torch.cat([net(x) for x in panel[k][0].split(16)]).cpu().numpy()
                  for k in ('clean','g1.400','g0.650')}
        if original and epoch in (4,8):
            with np.load(path/f'screen{epoch}.npz') as prior:
                for k,v in scores.items():
                    np.testing.assert_array_equal(v,prior[k])
        a,b = np.split(scores['clean'],2)
        high = np.split(scores['g1.400'],2)[0]
        low = np.split(scores['g0.650'],2)[1]
        yield dict(epoch=epoch,train_loss=log[epoch-1]['loss'],T1_clean=(a<0).mean(),
                   T2_clean=(b>=0).mean(),T1_high=(high<0).mean(),T2_low=(low>=0).mean(),
                   T1_clean_score=a.mean(),T2_clean_score=b.mean(),T1_high_score=high.mean(),
                   T2_low_score=low.mean(),opposed_auc=auc(low,high))


def run(args):
    results = []
    with launch(config(args,'dt',0)) as world:
        if world.size!=1 or world.device.type!='cuda':
            raise ValueError('Seed crossover separates CPU initialization and single-GPU augmentation')
        def images(phase):
            rows,meta = population(args,phase)
            saved = read(args.root/f'dt_{phase}.json')
            if any(meta[k]!=saved[k] for k in ('catalog','cohort')):
                raise ValueError('Different DT cohort')
            return rows,torch.stack([s.read(256) for d in 'AB' for s in rows[d]]).to(world.device)
        train_rows,train_images = images('fit')
        _,screen_images = images('screen')
        panel = dt_panel(screen_images)
        for name in ('rich','rich_log'):
            for init,order,view in itertools.product((0,2),repeat=3):
                cfg = config(args,'dt',order)
                cfg.epochs = 8
                original = init==order==view
                if original:
                    path = args.root/'dt'/name/str(order)
                else:
                    path = args.root/'seed_cross'/name/f'i{init}o{order}v{view}'
                    fit(train_rows,train_images,cfg,world,name,path,DT[name],
                        init_seed=init,view_seed=view)
                net = scorer(cfg).to(world.device).eval().requires_grad_(False)
                for row in trajectory(net,panel,path,original):
                    results.append(dict(policy=name,init=init,order=order,view=view,**row))
                if args.pause:
                    time.sleep(args.pause)
    csv_file(args.out,results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--dataroot',default='dataset/IXI_APPEND')
    parser.add_argument('--out',type=Path,default=Path('reports/v3_factorial/dt_seed_screen.csv'))
    parser.add_argument('--pause',type=float,default=0.)
    run(parser.parse_args())
