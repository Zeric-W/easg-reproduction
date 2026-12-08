import json,sys,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
r=Path(sys.argv[1]);d=json.loads((r/'summary.json').read_text())
colors={'frame':'#1b698b','tcp':'#be582e','official':'#53645a'}
labels={'frame':'Frame','tcp':'TCP','official':'Official'}
places=['Between plate and ramekin','Beside ramekin','Table center','On cookie box','Inside top drawer','On ramekin','Beside cookie box','On stove','Beside plate','On cabinet']
fig,ax=plt.subplots(figsize=(8.7,5.6))
for offset,(b,c) in zip((-.21,0,.21),colors.items()):
    ax.scatter([100*t[b]/48 for t in d['tasks']],[i+offset for i in range(10)],color=c,label=labels[b],s=36,zorder=4)
ax.set_yticks(range(10),places);ax.invert_yaxis();ax.set_xlim(-2,102);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
ax.set_xlabel('Environment success rate (%)  ·  48 rollouts per task and model')
ax.set_title('LIBERO-Spatial at 136,220 local optimizer updates',loc='left')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3,frameon=False)
fig.tight_layout();fig.savefig(r/'libero_tasks.png',dpi=170);plt.close(fig)
rows=list(csv.DictReader((r/'loss_windows.csv').open(encoding='utf-8-sig')))
fig,(a,h)=plt.subplots(1,2,figsize=(9,3.7),gridspec_kw={'width_ratios':[1.2,1]})
for b in ('frame','tcp'):
    subset=[x for x in rows if x['branch']==b]
    a.plot([int(x['end'])/1000 for x in subset],[float(x['mean_loss']) for x in subset],color=colors[b],label=labels[b],lw=2)
a.set_xlabel('Optimizer updates (thousands)');a.set_ylabel('Mean weighted training loss');a.set_yscale('log');a.grid(alpha=.2);a.legend(frameon=False)
for b in colors:
    z=d['seeds'][b];h.plot(range(3),[z[str(s)]['pct'] for s in (7,107,207)],'o-',color=colors[b],label=labels[b])
h.set_xticks(range(3),['7','107','207']);h.set_xlabel('Environment base seed');h.set_ylabel('Success rate (%)');h.set_ylim(0,101);h.grid(alpha=.2);h.legend(frameon=False)
fig.tight_layout();fig.savefig(r/'training_and_seeds.png',dpi=170);plt.close(fig)
