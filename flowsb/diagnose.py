"""Local, real-only scorer diagnostics. No cross-modal pairs or generated samples."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from .data import Catalog, Streams, loader
from .distributed import World, seed_all
from .pretrain import pretrained
from .storage import write_json


def perturbations(x):
    background = x < -.90
    return {'clean':x, 'brightness':(x+.16).clamp(-1,1), 'contrast':.75*x,
            'gamma':2*((x+1)/2).pow(1.4)-1, 'noise04':(x+.04*torch.randn_like(x)).clamp(-1,1),
            'noise12':(x+.12*torch.randn_like(x)).clamp(-1,1),
            'bg_zero':x.masked_fill(background,-1), 'bg_only':x.masked_fill(~background,-1),
            'shift1':F.pad(x,(1,0,0,0),value=-1)[:,:,:,:-1],
            'shift3':F.pad(x,(3,0,0,0),value=-1)[:,:,:,:-3]}


def plot_scores(folder, out):
    fig, axes = plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    for i, name in enumerate(('dt','dc')):
        path = folder/name
        records = [json.loads(s) for s in (path/'train.jsonl').read_text().splitlines()]
        ax = axes[i,0]
        ax.plot([r['epoch'] for r in records],[r['train_loss'] for r in records], 'o-',label='Fit')
        ax.plot([r['epoch'] for r in records],[r['holdout']['loss'] for r in records], 'o-',label='Holdout')
        ax.set(yscale='log',xlabel='Epoch',ylabel='Class BCE '+('mean' if i==0 else 'sum'),title=name.upper()+' loss')
        ax.legend()
        ax = axes[i,1]
        scores = json.loads((path/'holdout_scores.json').read_text())
        for key, values in scores.items():
            ax.hist(values,bins=16,alpha=.65,label=key)
        ax.set(xlabel='Logit',ylabel='Count',title=name.upper()+' holdout')
        ax.legend()
    fig.savefig(out/'scores.png',dpi=145)
    plt.close(fig)


def run(folder, root, device, out):
    seed_all(21)
    world, cat = World(device), Catalog(root)
    out.mkdir(exist_ok=True,parents=True)
    plot_scores(folder, out)
    report = {}
    for name in ('dt','dc'):
        net, meta = pretrained(folder/name/'latest.pt',name,cat.digest)
        net.to(world.device)
        cfg = argparse.Namespace(**meta['options'])
        cfg.num_workers = 0
        held = cat.pools('holdout', cfg.holdout, cfg.split_seed)
        dataset = Streams(held,cfg,0,pairs=name=='dc',evaluation=True)
        values, examples = defaultdict(list), {}
        for batch in loader(dataset,world,training=False):
            for d in 'AB':
                if d not in batch:
                    continue
                x = batch[d].to(world.device)
                anchor = (2*((x+1)*.5).pow(.8)-1).detach()
                variants = perturbations(x)
                with torch.no_grad():
                    data = torch.cat(list(variants.values()))
                    scores = net(data) if name=='dt' else net(anchor.expand_as(data),data)
                    for key, score in zip(variants, scores.tolist()):
                        values[d+'/'+key].append(score)
                    if name == 'dc':
                        neg = batch[d+'_neg'].to(world.device)
                        values[d+'/neg_'+batch[d+'_kind'][0]].append(net(anchor,neg).item())
                        values[d+'/neg_noise12'].append(net(anchor,(neg+.12*torch.randn_like(neg)).clamp(-1,1)).item())
                x.requires_grad_()
                score = net(x) if name=='dt' else net(anchor,x)
                grad, = torch.autograd.grad(score.sum(),x)
                if not torch.isfinite(grad).all():
                    raise FloatingPointError('Nonfinite input gradient')
                bg = x.detach() < -.9
                g = grad.abs()
                values[d+'/grad_norm'].append(g.norm().item())
                values[d+'/bg_fraction'].append(bg.float().mean().item())
                values[d+'/bg_gradient_mass'].append((g[bg].sum()/g.sum().clamp_min(1e-12)).item())
                if name=='dc':
                    values[d+'/positive_loss_grad_norm'].append((g.norm()*torch.sigmoid(-score.detach())).item())
                if d not in examples:
                    examples[d] = (x.detach().cpu().squeeze().numpy(),g.cpu().squeeze().numpy())
        report[name] = {}
        for key, v in values.items():
            value = np.array(v)
            entry = dict(n=len(v),mean=float(value.mean()),std=float(value.std()))
            d, label = key.split('/')
            if label in variants or label.startswith('neg_'):
                target = d=='B' if name=='dt' else not label.startswith('neg_')
                entry['positive_rate'] = float((value>=0).mean())
                entry['expected_class_rate'] = float(((value>=0)==target).mean())
                if label in variants:
                    entry['abs_delta'] = float(np.abs(value-values[d+'/clean']).mean())
            report[name][key] = entry
        fig, axes = plt.subplots(2,2,figsize=(6,6),constrained_layout=True)
        for i,d in enumerate('AB'):
            image, grad = examples[d]
            axes[i,0].imshow(image,cmap='gray',vmin=-1,vmax=1)
            axes[i,1].imshow(grad,cmap='inferno',vmin=0,vmax=np.percentile(grad,99))
            axes[i,0].set_title(d+' (independent holdout)')
            axes[i,1].set_title(name.upper()+' |input gradient|, p99')
            for axis in axes[i]:
                axis.axis('off')
        fig.savefig(out/(name+'_gradients.png'),dpi=130)
        plt.close(fig)
    write_json(out/'diagnostics.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--device',default='cuda')
    run(**vars(parser.parse_args()))
