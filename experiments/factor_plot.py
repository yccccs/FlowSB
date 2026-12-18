"""Draw the two held-out comparisons using only aggregate CSV logs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from .factor_report import average, read
from .factor_eval import GAMMAS


OUT = Path('reports/v3_factorial')
BLUE, ORANGE, INK = '#11659a', '#ca552a', '#152e40'


def table(task):
    with (OUT/f'{task}_confirm.csv').open() as f:
        return average([dict(r, **{k:int(v) if k in ('epoch','seed') else float(v)
                                   for k,v in r.items() if k!='policy'}) for r in csv.DictReader(f)])


def dc_figure():
    data = table('dc')
    fig,axs = plt.subplots(1,2,figsize=(12,5.7),layout='constrained')
    keys = ['accept1','adjacent','rank1','all1','accept2','rank2']
    labels = ['Accept\n1 px','Reject\nadj.','Rank\n1 px','Rank 1 px\nall 4','Accept\n2 px','Rank\n2 px']
    names = [n for n,e in data if e==8]
    tags = {'r1p25a75':'R1','r2p67a75':'R2'}
    for ax,e in zip(axs,[4,8]):
        values = np.array([[100*data[n,e][k] for k in keys] for n in names])
        ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        ax.set_title(f'Epoch {e}   /   {36*e} updates',loc='left',weight='bold',pad=12)
        ax.set_xticks(range(len(keys)),labels)
        ax.set_yticks(range(len(names)),[f'{tags.get(n,"")}   {n[1]}    {n[3:5]}    {n[-2:]}' for n in names])
        for i,j in np.ndindex(values.shape):
            ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',
                    color='white' if values[i,j]>60 else INK)
        ax.axhline(3.5,color='white',linewidth=3)
        ax.tick_params(length=0,pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle('DC   /   Translation tolerance and adjacent-slice discrimination',
                 fontsize=16,weight='bold',color=INK)
    fig.supxlabel('Row labels: radius (px), shift probability (%), adjacent negatives (%)    ·    Cells: % of cases, mean over three seeds',
                  fontsize=10,color=INK)
    fig.savefig(OUT/'dc.png',dpi=140)
    plt.close(fig)


def dt_figure():
    data = table('dt')
    name,epoch = read(OUT/'selection.json')['dt']['floor']
    fig,axs = plt.subplots(2,2,figsize=(11.2,6.9),layout='constrained',sharex=True,sharey='row')
    for j,(policy,e) in enumerate([('rich',epoch),(name,epoch)]):
        row = data[policy,e]
        axs[0,j].set_title(f'{policy}   /   epoch {e}',loc='left',weight='bold')
        for d,color in [('T1',BLUE),('T2',ORANGE)]:
            for i,suffix in enumerate(['','_score']):
                y = [row[f'{d}_g{g:.3f}'+suffix] for g in GAMMAS]
                axs[i,j].plot(GAMMAS,np.array(y)*(1 if i else 100),'o-',label=d,
                              color=color,lw=2,ms=5)
        axs[0,j].set_ylim(-2,104)
        axs[0,j].legend(loc='lower center',ncol=2,frameon=False)
        axs[1,j].axhline(0,color=INK,lw=1)
        axs[1,j].set_xlabel('Applied Gamma')
        for ax in axs[:,j]:
            ax.axvline(1,color=INK,lw=.9,ls='--',alpha=.6)
            ax.set_xticks([.65,.8,1.,1.25,1.4,1/.65],['.65','.80','1.00','1.25','1.40','1.54'])
            ax.spines[['right','top']].set_visible(False)
            ax.grid(axis='y',alpha=.16)
    axs[0,0].set_ylabel('Recall at logit zero (%)')
    axs[1,0].set_ylabel('Mean DT logit')
    fig.suptitle('DT   /   Modality-specific response to Gamma on unseen subjects',
                 fontsize=16,weight='bold',color=INK)
    fig.savefig(OUT/'dt.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    dc_figure()
    dt_figure()
