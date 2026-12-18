"""Compare prespecified screening choices on new subjects, averaging seeds within patient."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from flowsb.storage import write_json
from .factorial import ARMS, DC, GAMMA_RANGES, ROOT
from .factor_eval import DIRECTIONS, GAMMAS
from .scorer_eval import auc
from .scorer_report import cutpoint


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def csv_file(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def shifts(v, px):
    return np.stack([v[d+str(px)] for d in DIRECTIONS])


def dc_metrics(v, screen):
    ref = v['adjacent']
    threshold = cutpoint(shifts(screen,1).ravel(),screen['adjacent'])
    def loss(s):
        return np.logaddexp(0.,-s)
    def pass_rate(key):
        return v[key]<0 if key in ('adjacent','layer','patient','adj_aug','shifted_adj') else v[key]>=0
    cases = {k:pass_rate(k) for k in ('clean','adjacent','adj_aug','layer','patient','aug',
                                        'diagonal','joint','noise03','shifted_adj')}
    cases.update(near_loss=loss(ref),clean_loss=loss(v['clean']),near_score=ref,
                 cal_reject=ref<threshold,grad1=v['grad_shift1_loss_l2'],
                 grad_cos=v['grad_noise03_cos'])
    row = dict(threshold=threshold)
    for px in (1,2):
        s = shifts(v,px)
        cases[f'accept{px}'] = (s>=0).mean(0)
        cases[f'rank{px}'] = (s>ref).mean(0)
        cases[f'both_correct{px}'] = ((s>=0)&(ref<0)).mean(0)
        cases[f'all{px}'] = (s>ref).all(0)
        cases[f'penalty{px}'] = loss(s).mean(0)
        cases[f'gap{px}'] = loss(ref)-loss(s).mean(0)
        cases[f'cal_accept{px}'] = (s>=threshold).mean(0)
        row[f'auc{px}'] = auc(s.ravel(),ref)
        for key in DIRECTIONS:
            cases[key+str(px)] = v[key+str(px)]>=0
    row.update({k:float(x.mean()) for k,x in cases.items()})
    row['floor'] = min(row[k] for k in ('clean','accept1','adjacent','patient','layer'))
    return row, cases


def logit_gap(x):
    a,b = np.split(x,2)
    return float(b.mean()-a.mean())


def dt_metrics(v, screen):
    margin = .1*logit_gap(screen['clean'])/5
    if margin<=0:
        raise ValueError('Non-positive DT gap on screen')
    row = dict(margin=margin,gap=logit_gap(v['clean']))
    cases = {}
    # A common Gamma can preserve ranking while different acquisition contrasts
    # invert the two distributions. Compare populations, never aligned subjects.
    high_a, _ = np.split(v['g1.400'],2)
    _, low_b = np.split(v['g0.650'],2)
    row['opposed_auc'] = auc(low_b,high_a)
    for k,s in v.items():
        if k.startswith('grad_'):
            cases[k] = s
            continue
        a,b = np.split(s,2)
        cases[k] = np.r_[a<0, b>=0]
        cases[k+'_score'] = s
        row[k+'_auc'] = auc(b,a)
        row[k+'_ba'] = float(cases[k].mean())
        if k in ('clean','g0.650','g1.400'):
            row[k+'_nll'] = float(np.logaddexp(0,np.r_[a,-b]).mean())
    # Positive progress for a T1 input is an increase in DT score, for T2 a decrease.
    for k in ('noise03','g0.650','g1.400'):
        diff = v[k] - v['clean']
        a,b = np.split(diff,2)
        cases[k+'_apparent_progress'] = np.r_[a,-b] >= margin
        cases[k+'_abs_drift'] = np.abs(diff)
        cases[k+'_relative_drift'] = np.abs(diff)/row['gap']
    cases['slope'] = (v['g1.111']-v['g0.900'])/(2*np.log(1/.9))
    for k,x in cases.items():
        for d,y in zip(('T1','T2'),np.split(x,2)):
            row[d+'_'+k] = float(y.mean())
    row['floor'] = min(row[d+'_'+k] for d in ('T1','T2')
                       for k in ['clean','noise03','bias','blur']+[f'g{g:.3f}' for g in GAMMAS])
    return row,cases


def summaries(root, task, phase, seeds=(0,1,2)):
    records,patients = [],defaultdict(list)
    meta = read(root/f'{task}_{phase}.json')
    n = sum(sum(counts.values()) for counts in meta['sites'].values())
    for name in ARMS[task]:
        for epoch in (4,8):
            for seed in seeds:
                path = root/task/name/str(seed)
                with np.load(path/f'{phase}{epoch}.npz') as v, np.load(path/f'screen{epoch}.npz') as prior:
                    metrics, cases = (dc_metrics if task=='dc' else dt_metrics)(v,prior)
                logs = read(path/'fit.json')['log'][:epoch]
                metrics.update(fit_loss=logs[-1]['loss'],fit_acc=logs[-1]['accuracy'])
                if task=='dc':
                    metrics['fraction_adjacent'] = sum(r['negatives']['adjacent'] for r in logs)/sum(
                        sum(r['negatives'].values()) for r in logs)
                records.append(dict(policy=name,epoch=epoch,seed=seed,**metrics))
                patients[name,epoch].append({k:x.reshape(n,12).mean(1) for k,x in cases.items()})
    # Repeated training seeds do not contribute additional patients.
    means = {arm:{k:np.mean([seed[k] for seed in trials],axis=0) for k in trials[0]}
             for arm,trials in patients.items()}
    return records,means


def average(rows):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row['policy'],row['epoch']].append(row)
    return {key:{k:float(np.mean([r[k] for r in trials])) for k in trials[0]
                 if k not in ('policy','epoch','seed')} for key,trials in by_arm.items()}


def choose(rows, task):
    means = average(rows)
    # Only screen metrics enter selection. A second, threshold-free DC criterion
    # measures relative ordering when the zero logit operating point is biased.
    keys = ['floor','rank1'] if task=='dc' else ['floor']
    return {metric:list(max(means,key=lambda key:means[key][metric])) for metric in keys}


def ci(vector, modality=None, difference=False):
    rng = np.random.default_rng(1607)
    groups = np.split(vector,2)
    if modality is not None:
        groups = [groups[modality]]
    draws = [group[rng.integers(len(group),size=(5000,len(group)))].mean(1) for group in groups]
    if difference:
        value = groups[1].mean()-groups[0].mean()
        samples = draws[1]-draws[0]
    else:
        value, samples = np.mean(groups), np.mean(draws,axis=0)
    return [float(value),*np.quantile(samples,[.025,.975]).tolist()]


def asymmetry(dt):
    """Clean-adjusted recall loss for T2 minus T1, at reciprocal Gamma values."""
    results = []
    for (arm,epoch),metrics in dt.items():
        for gamma in (.65,.75,.8):
            def losses(m):
                t1 = np.split(m['clean']-m[f'g{1/gamma:.3f}'],2)[0]
                t2 = np.split(m['clean']-m[f'g{gamma:.3f}'],2)[1]
                return np.r_[t1,t2]
            vector = losses(metrics)
            delta = vector-losses(dt['rich',epoch])
            a,b = np.split(vector,2)
            v,lo,hi = ci(vector,difference=True)
            change,cl,ch = ci(delta,difference=True)
            results.append(dict(policy=arm,epoch=epoch,gamma_t2=gamma,gamma_t1=1/gamma,
                                loss_t1=a.mean(),loss_t2=b.mean(),asymmetry=v,low=lo,high=hi,
                                change_vs_rich=change,change_low=cl,change_high=ch))
    return results


def effects(dc, dt):
    results = []
    def add(task,label,metric,diff,domain=None):
        avg,lo,hi = ci(diff,domain)
        results.append(dict(task=task,contrast=label,metric=metric,domain=['T1','T2'][domain]
                            if domain is not None else 'both',mean=avg,low=lo,high=hi))
    for k in ('accept1','adjacent','rank1','gap1','accept2','rank2','gap2'):
        for epoch in (4,8):
            cell = {(p.radius,p.shift_probability,p.adjacent_rate):dc[name,epoch][k]
                    for name,p in DC.items()}
            for idx,factor in enumerate(('radius','probability','adjacent_rate')):
                low,high = sorted({key[idx] for key in cell})
                diffs = []
                for key, v in cell.items():
                    if key[idx]==low:
                        high_key = key[:idx]+(high,)+key[idx+1:]
                        diffs.append(cell[high_key]-v)
                add('dc',f'{factor}_e{epoch}',k,np.mean(diffs,0))
            for p in (.25,2/3):
                add('dc',f'radius_at_{p:.2f}_a75_e{epoch}',k,cell[2,p,.75]-cell[1,p,.75])
            for r in (1,2):
                add('dc',f'probability_at_r{r}_a75_e{epoch}',k,cell[r,2/3,.75]-cell[r,.25,.75])
            interaction = (cell[2,2/3,.75]-cell[2,.25,.75])-(cell[1,2/3,.75]-cell[1,.25,.75])
            add('dc',f'radius_x_probability_a75_e{epoch}',k,interaction)
        add('dc','epoch8_minus4',k,np.mean([dc[name,8][k]-dc[name,4][k] for name in DC],0))
    for epoch in (4,8):
        for k in ('clean','g0.650','g1.400','g1.538','noise03_apparent_progress','slope'):
            b,l,h,w,g = (dt[name,epoch][k] for name in ('rich','rich_low','rich_high','rich_wide','rich_log'))
            for tag, diff in [('lower',((l-b)+(w-h))/2),('upper',((h-b)+(w-l))/2),
                              ('interaction',w-h-l+b),('log_vs_wide',g-w)]:
                for d in (0,1):
                    add('dt',f'{tag}_e{epoch}',k,diff,d)
    return results


def selection_intervals(people, chosen):
    comparisons = []
    for task, candidates in chosen.items():
        baseline = 'r2p67a75' if task=='dc' else 'rich'
        for objective,(name,epoch) in candidates.items():
            for arm in dict.fromkeys([(name,epoch),(baseline,epoch),(baseline,4)]):
                metrics = people[task][arm]
                for k in (('rank1','rank2','gap1','gap2','accept1','accept2','adjacent','grad1')
                          if task=='dc' else ('clean','g0.650','g1.400','g1.538',
                                              'noise03_apparent_progress','g0.650_relative_drift',
                                              'g1.400_relative_drift')):
                    for d in ([None] if task=='dc' else [0,1]):
                        x = people[task][name,epoch][k]
                        if arm != (name,epoch):
                            x = x - metrics[k]
                        m,l,h = ci(x,d)
                        comparisons.append(dict(task=task,objective=objective,policy=name,epoch=epoch,
                            estimate='absolute' if arm==(name,epoch) else f'minus_{arm[0]}_e{arm[1]}',
                            domain='both' if d is None else ['T1','T2'][d],metric=k,mean=m,low=l,high=h))
    return comparisons


def strata(root,meta):
    # Keep site results descriptive. Some scanner sites contribute very few people.
    rows = []
    for name in ARMS['dt']:
        for epoch in (4,8):
            source = []
            for seed in range(3):
                with np.load(root/'dt'/name/str(seed)/f'confirm{epoch}.npz') as v:
                    source.append({key:v[key].reshape(2,-1,3,4) for key in
                                   ('clean','g0.650','g1.400','g1.538','noise03')})
            for d,domain in enumerate('AB'):
                sites = meta['sites'][domain]
                site = np.repeat(list(sites),list(sites.values()))
                for group in [*sites,*'xyz']:
                    mask = site==group if group in sites else np.ones(len(site),bool)
                    dim = 'xyz'.index(group) if group in 'xyz' else slice(None)
                    result = dict(policy=name,epoch=epoch,modality=['T1','T2'][d],group=group,
                                  patients=int(mask.sum()))
                    for key in source[0]:
                        scores = np.stack([s[key][d,mask,dim] for s in source])
                        result[key] = float(((scores>=0)==d).mean())
                        result[key+'_score'] = float(scores.mean())
                    rows.append(result)
    return rows


def metadata(root):
    config = dict(seeds=[0,1,2],checkpoints=[4,8], gamma_ranges=dict(rich=(.75,1.25),**GAMMA_RANGES))
    for task,arms in ARMS.items():
        config[task] = {k:read(root/f'{task}_{k}.json') for k in ('fit','screen','confirm')}
        del config[task]['fit']['environment']['host']
        config[task]['training'] = {name:[read(root/task/name/str(seed)/'fit.json')
                                          for seed in range(3)] for name in arms}
    for stage in ('fit','screen','confirm'):
        assert config['dc'][stage]['cohort']==config['dt'][stage]['cohort']
    return config


def report(root, out, phase):
    out.mkdir(parents=True,exist_ok=True)
    choices, people = {},{}
    for task in ('dc','dt'):
        rows, people[task] = summaries(root,task,phase)
        csv_file(out/f'{task}_{phase}.csv',rows)
        if phase=='screen':
            choices[task] = choose(rows,task)
    if phase=='screen':
        write_json(root/'selection.json',choices)
        write_json(out/'selection.json',choices)
        print(choices)
    else:
        choices = read(root/'selection.json')
        if choices != read(out/'selection.json'):
            raise ValueError('Screening decisions differ')
        csv_file(out/'factor_effects.csv',effects(**people))
        csv_file(out/'dt_asymmetry.csv',asymmetry(people['dt']))
        csv_file(out/'chosen_intervals.csv',selection_intervals(people,choices))
        config = metadata(root)
        csv_file(out/'dt_strata.csv',strata(root,config['dt']['confirm']))
        write_json(out/'training.json',config)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['screen','confirm'])
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=Path('reports/v3_factorial'))
    args = p.parse_args()
    report(args.root,args.out,args.phase)
