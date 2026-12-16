"""Summarize held-out rates without exporting images, IDs or per-image logits."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from flowsb.storage import write_json
from .scorer_eval import auc
from .scorer_study import POLICIES


def cutpoint(pos, neg):
    # A screening-only operating point, never used by generator or BCE.
    cuts = np.unique(np.r_[pos, neg])
    tpr = (pos[:,None]>=cuts).mean(0)
    tnr = (neg[:,None]<cuts).mean(0)
    return float(cuts[np.minimum(tpr,tnr).argmax()])


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def metrics(path, task):
    data = read(path)
    log = read(path.parent/'fit.json')['log']
    with np.load(path.with_suffix('.npz')) as scores:
        v = {k:scores[k] for k in scores}
    result = dict(policy=path.parent.parent.name, seed=int(path.parent.name), epoch=data['epoch'],
                  train_loss=log[data['epoch']-1]['loss'], train_accuracy=log[data['epoch']-1]['accuracy'],
                  floor=data['floor'], **data['rate'])
    for name, entry in data.items():
        if isinstance(entry,dict) and 'auc' in entry:
            result.update({name+'_'+k:val for k,val in entry.items()})
    result.update({'grad_'+k:val for k,val in data['grad'].items()})
    if task == 'dt':
        result.update({k:data[k] for k in ('gap','margin','drift','drift_gt_margin')})
        for d,x in zip('AB',np.split(v['clean'],2)):
            result['logit_'+d] = float(x.mean())
        clustered = {k:np.r_[a<0,b>=0] for k in ('clean','blur','gamma','gamma_low','noise03','bias','zoom')
                     for a,b in [np.split(v[k],2)]}
        clustered['drift_gt_margin'] = abs(v['noise03']-v['clean'])>data['margin']
        axes = ('clean','blur','gamma','gamma_low')
    else:
        with np.load(path.parent/f"screen{data['epoch']}.npz") as screen:
            t = cutpoint(screen['shift1'],screen['adjacent'])
        result['cross_auc'] = auc(v['shift1'],v['adjacent'])
        result['screen_threshold'] = t
        result['adjacent_rate_fit'] = (sum(r['negatives'].get('adjacent',0) for r in log) /
                                       sum(sum(r['negatives'].values()) for r in log))
        clustered = {k:v[k]>=0 for k in ('shift1','down1','shift2','aug','noise03')}
        clustered.update(adjacent=v['adjacent']<0,adj_aug=v['adj_aug']<0)
        for k in ('shift1','down1','shift2','clean','aug','adjacent','adj_aug'):
            key = 'diagnostic_'+k
            clustered[key] = v[k]<t if k.startswith('adj') else v[k]>=t
            result[key] = float(clustered[key].mean())
        for k in ('clean','shift1','shift2','adjacent','layer','patient'):
            result['logit_'+k] = float(v[k].mean())
            result['same_loss_'+k] = float(np.logaddexp(0,-v[k]).mean())
        # The anchor is shared. These within-anchor comparisons complement pooled AUC.
        for k in ('clean','shift1','down1','shift2','noise03','blur'):
            key = 'outranks_adjacent_'+k
            clustered[key] = v[k]>v['adjacent']
            result[key] = float(clustered[key].mean())
        axes = ('shift1','adjacent','adj_aug')
    for k in axes:
        result.update({a+'_'+k:row[k] for a,row in data['axis'].items()})
        result.update({d+'_'+k:row[k] for d,row in data['domain'].items()})
    return result, {k:v.reshape(-1,12).mean(1) for k,v in clustered.items()}


def interval(patient_means):
    """Resample whole people separately by modality, preserving paired model comparisons."""
    a,b = np.split(patient_means,2)
    rng = np.random.default_rng(20261216)
    stats = np.stack([group[rng.integers(len(group),size=(5000,len(group)))].mean(1)
                      for group in (a,b)]).mean(0)
    return [float(patient_means.mean()), *np.quantile(stats,[.025,.975]).tolist()]


def aggregate(by_method):
    # Repeated initializations on the same people do not increase the patient count.
    avg = {name:{key:np.mean([item[key] for item in trials],axis=0)
                 for key in trials[0]} for name,trials in by_method.items()}
    out = {}
    for name, measures in avg.items():
        out[name] = {k:interval(v) for k,v in measures.items()}
        if name != 'base':
            out[name+'_minus_base'] = {k:interval(v-avg['base'][k]) for k,v in measures.items()}
    return out


def export(root, out, task, phase):
    lines, by_method = [], {}
    cohorts = set()
    for name in POLICIES[task]:
        files = sorted((root/task/name).glob('*/'+phase+'4.json'))
        for f in files:
            row, people = metrics(f,task)
            cohorts.add(read(f)['cohort'])
            lines.append(row)
            by_method.setdefault(name,[]).append(people)
    if len(cohorts)!=1:
        raise ValueError('Inconsistent evaluation populations')
    if phase=='confirm':
        for name in by_method:
            if [r['seed'] for r in lines if r['policy']==name] != [0,1,2]:
                raise ValueError('Expected three matched seeds for each confirmation arm')
        write_json(out/f'{task}_intervals.json',aggregate(by_method))
    with (out/f'{task}_{phase}.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)
    return lines


def training_log(root, out):
    histories = {}
    for path in sorted(root.glob('*/*/*/fit.json')):
        task,name,seed,_ = path.relative_to(root).parts
        log = read(path)['log']
        if len(log)!=4 or log[-1]['updates']!=144:
            raise ValueError('Incomplete training run')
        histories[f'{task}/{name}/{seed}'] = log
    write_json(out/'training.json', histories)


def scatter(screen, out):
    """Show the fixed-threshold trade-off and rank discrimination separately."""
    fig, ax = plt.subplots(figsize=(9,5), constrained_layout=True)
    selected = [r for r in screen if r['seed']==0]
    ix = np.arange(len(selected))
    for name,label,color,marker,offset in [
            ('adjacent','Adjacent rejected','#365B77','o',-.24),
            ('shift1','Right 1 px accepted','#D06A31','s',-.08),
            ('down1','Down 1 px accepted','#208566','^',.08),
            ('cross_auc','Right 1 px vs. adjacent AUROC','#81529E','D',.24)]:
        ax.scatter(ix+offset,[r[name] for r in selected],color=color,label=label,marker=marker,s=32)
    ax.set_xticks(ix,[r['policy'] for r in selected],rotation=35,ha='right')
    ax.set_ylim(-.04,1.06)
    ax.set_axisbelow(True)
    ax.grid(alpha=.2)
    ax.set_title('DC screening   /   16 patients, 192 slices, seed 0',loc='left')
    ax.legend(frameon=False,bbox_to_anchor=(.5,-.31),loc='upper center',ncol=2)
    fig.savefig(out/'screen.png',dpi=155)
    plt.close(fig)


def plot(dt, dc, out):
    fig, axes = plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    colors = ['#365B77','#D06A31','#208566','#81529E']
    for ax,rows,keys,labels,title in [
        (axes[0],dt,['clean_ba','floor','gamma','gamma_low','blur','zoom'],
         ['Clean','Worst\nof 8','Gamma\n1.4','Gamma\n0.65','Blur','Zoom'],'DT   |   balanced accuracy'),
        (axes[1],dc,['adjacent','shift1','down1','shift2','adj_aug'],
         ['Adjacent\nreject','Right 1\naccept','Down 1\naccept','Right 2\naccept','Aug. adj.\nreject'],
         'DC   |   fixed zero logit threshold')]:
        names = list(dict.fromkeys(row['policy'] for row in rows))
        for j,name in enumerate(names):
            values = np.array([[r[k]*100 for k in keys] for r in rows if r['policy']==name])
            x = np.arange(len(keys))+.8*(j-(len(names)-1)/2)/len(names)
            ax.bar(x,values.mean(0),width=.72/len(names),label=name,color=colors[j])
            ax.scatter(np.tile(x,3),values.ravel(),c='#202938',s=11,alpha=.7,zorder=3)
        ax.set_xticks(range(len(keys)),labels)
        ax.set_ylim(0,105)
        ax.set_ylabel('Percent')
        ax.set_title(title,loc='left')
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=len(names),frameon=False)
    fig.suptitle('IXI_APPEND   /   24 independent holdout patients   /   bars: mean, dots: three seeds')
    fig.savefig(out/'confirmation.png',dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/v3_scorer_study'))
    parser.add_argument('--out',type=Path,default=Path('reports/v3_study'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    training_log(args.root,args.out)
    for phase in ('screen','confirm'):
        dt,dc = (export(args.root,args.out,task,phase) for task in ('dt','dc'))
        if phase=='screen':
            scatter(dc,args.out)
    plot(dt,dc,args.out)
