"""Plot one saved test trajectory using local evaluation files."""
import argparse
import json
from pathlib import Path

import numpy as np


def plot(run, slot, output, budget=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    evaluation=run/'evaluation'
    summary=json.loads((evaluation/'summary.json').read_text())
    if 'by_budget' in summary:
        options=summary['by_budget']
        selected=str(budget if budget is not None else max(map(int,options)))
        if selected not in options:
            raise ValueError(f'budget {selected}% was not evaluated; available: {list(options)}')
        path=evaluation/options[selected]['report']
        summary=json.loads(path.read_text())
        evaluation=path.parent
    elif budget is not None and summary.get('budget_percent')!=budget:
        raise ValueError('the requested budget differs from this report')
    folder=evaluation/Path(summary['records']).name
    files=sorted(folder.glob('*.npz'))
    archive=folder/f'{slot:06d}.npz' if slot is not None else next(iter(files),None)
    if archive is None or not archive.exists():
        raise ValueError('no saved field for this slot; choose a saved example or increase --save-examples')
    row=json.loads(archive.with_suffix('.json').read_text())
    with np.load(archive,allow_pickle=False) as z:
        projection=z['C'].sum(2).T  # field order is X,Y,Z; display axes are X,Y
    fig,axes=plt.subplots(1,3,figsize=(12.2,4.1),layout='constrained')
    path=row['path']
    boxes=[Rectangle(step['origin'][:2],step['side'],step['side']) for step in path]
    collection=PatchCollection(boxes,cmap='Blues',alpha=.75,edgecolors='#345268',linewidths=.45)
    collection.set_array(np.linspace(.2,1,len(boxes)))
    collection.set_clim(0,1)
    axes[0].add_collection(collection)
    start=np.array(path[0]['origin'])+path[0]['side']/2
    axes[0].scatter(*start[:2],c='darkorange',s=28,label='Start')
    axes[0].set_title('Acquired cubes projected onto XY')
    im=axes[1].imshow(projection,extent=(0,1024,0,1024),origin='lower',cmap='magma')
    fig.colorbar(im,ax=axes[1],shrink=.68,label='Mass per XY cell')
    axes[1].set_title('Final source-location field')
    sources=np.asarray(row['sources_xyz'])
    for ax in axes[:2]:
        ax.scatter(sources[:,0],sources[:,1],marker='+',c='turquoise',s=80,label='True source')
        ax.set(xlim=(0,1024),ylim=(0,1024),aspect='equal',xlabel='X (voxels)',ylabel='Y (voxels)')
    axes[0].legend(fontsize=8)
    for label,key in [('PPO','path'),('Random','random_path')]:
        steps=row[key]
        axes[2].plot([100*s['used']/row['voxels_per_arm'] for s in steps],
                     [100*s['scores']['mass128'] for s in steps],'.-',label=label)
    axes[2].set(xlabel='Observation budget spent (%)',ylabel='Mean source-neighborhood mass (%)',
                title='Mass within 128 voxels')
    axes[2].set_ylim(bottom=0)
    axes[2].ticklabel_format(axis='y',useOffset=False)
    axes[2].legend()
    fig.suptitle(f"Test scene {row['slot']}  |  {len(sources)} sources  |  {row['voxels_per_arm']:,} voxels")
    fig.savefig(output,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--slot',type=int)
    p.add_argument('--budget',type=int,choices=(5,10,15),help='percent of world volume; default: largest evaluated')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    plot(args.run,args.slot,args.output,args.budget)
