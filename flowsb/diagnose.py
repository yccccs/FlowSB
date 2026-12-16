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
    size = x.shape[-1]
    border = round(.025 * size)
    def scale(new_size):
        return F.interpolate(x, size=new_size, mode='bilinear', align_corners=False)
    variants = {'clean':x, 'brightness':(x+.16).clamp(-1,1), 'contrast':.75*x,
            'gamma':2*((x+1)/2).pow(1.4)-1, 'noise04':(x+.04*torch.randn_like(x)).clamp(-1,1),
            'noise12':(x+.12*torch.randn_like(x)).clamp(-1,1),
            'bg_zero':x.masked_fill(background,-1), 'bg_only':x.masked_fill(~background,-1),
            'smaller':F.pad(scale(size-2*border), (border,)*4, value=-1),
            'larger':scale(size+2*border)[:, :, border:-border, border:-border]}
    for px in (1, 2, 3, 6):
        variants[f'shift{px}'] = F.pad(x, (px,0,0,0), value=-1)[:, :, :, :-px]
        variants[f'down{px}'] = F.pad(x, (0,0,px,0), value=-1)[:, :, :-px, :]
    return variants


def plot_scores(paths, out):
    fig, axes = plt.subplots(len(paths), 2, figsize=(10, 3*len(paths)), constrained_layout=True)
    for i, (name, path) in enumerate(paths.items()):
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


def run(folder, root, device, out, dc_control=None):
    world, cat = World(device), Catalog(root)
    out.mkdir(exist_ok=True,parents=True)
    paths = {'dt': folder/'dt', 'dc': folder/'dc'}
    if dc_control:
        paths['dc_control'] = dc_control/'dc'
    plot_scores(paths, out)
    report = {}
    for run_name, path in paths.items():
        seed_all(21)
        name = 'dt' if run_name == 'dt' else 'dc'
        net, meta = pretrained(path/'latest.pt',name,cat.digest)
        net.to(world.device)
        cfg = argparse.Namespace(**meta['options'])
        cfg.num_workers = 0
        held = cat.pools('holdout', cfg.holdout, cfg.split_seed)
        dataset = Streams(held,cfg,0,pairs=name=='dc',evaluation=True)
        values, examples = defaultdict(list), {}
        lookup = {d: {s.identity: s for s in rows} for d, rows in held.items()}
        for i, batch in enumerate(loader(dataset,world,training=False)):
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
                        # Relative translation with a reflected edge, and the same
                        # translation on both views with the original black padding.
                        for px in (1, 3):
                            reflected = F.pad(x, (px,0,0,0), mode='reflect')[:, :, :, :-px]
                            shifted = F.pad(anchor, (px,0,0,0), value=-1)[:, :, :, :-px]
                            r, both = net(torch.cat([anchor, shifted]),
                                          torch.cat([reflected, variants[f'shift{px}']])).tolist()
                            values[f'{d}/reflect{px}'].append(r)
                            values[f'{d}/joint{px}'].append(both)
                        neg = batch[d+'_neg'].to(world.device)
                        values[d+'/neg_'+batch[d+'_kind'][0]].append(net(anchor,neg).item())
                        values[d+'/neg_noise12'].append(net(anchor,(neg+.12*torch.randn_like(neg)).clamp(-1,1)).item())
                        # Evaluate each true adjacent pair once per available direction.
                        row = held[d][dataset.order[d, 0][i]]
                        for step in (-1, 1):
                            other = lookup[d].get((row.subject, row.axis, row.position+step))
                            if other:
                                view = other.read(cfg.size)[None].to(world.device)
                                values[d+'/neg_all_adjacent'].append(net(anchor, view).item())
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
        report[run_name] = {}
        for key, v in values.items():
            value = np.array(v)
            entry = dict(n=len(v),mean=float(value.mean()),std=float(value.std()))
            d, label = key.split('/')
            if label in variants or label.startswith(('neg_', 'reflect', 'joint')):
                target = d=='B' if name=='dt' else not label.startswith('neg_')
                entry['positive_rate'] = float((value>=0).mean())
                entry['expected_class_rate'] = float(((value>=0)==target).mean())
                if not label.startswith('neg_'):
                    entry['abs_delta'] = float(np.abs(value-values[d+'/clean']).mean())
            report[run_name][key] = entry
        fig, axes = plt.subplots(2,2,figsize=(6,6),constrained_layout=True)
        for i,d in enumerate('AB'):
            image, grad = examples[d]
            axes[i,0].imshow(image,cmap='gray',vmin=-1,vmax=1)
            axes[i,1].imshow(grad,cmap='inferno',vmin=0,vmax=np.percentile(grad,99))
            axes[i,0].set_title(d+' (independent holdout)')
            axes[i,1].set_title(name.upper()+' |input gradient|, p99')
            for axis in axes[i]:
                axis.axis('off')
        fig.savefig(out/(run_name+'_gradients.png'),dpi=130)
        plt.close(fig)
    write_json(out/'diagnostics.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--dc_control',type=Path,help='Optional second run with a dc subfolder')
    parser.add_argument('--device',default='cuda')
    run(**vars(parser.parse_args()))
