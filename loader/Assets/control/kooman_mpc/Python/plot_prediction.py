"""Plot 3-second prediction examples emitted by evaluate.py."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('examples',type=Path)
    parser.add_argument('image',type=Path)
    args = parser.parse_args()
    examples = json.loads(args.examples.read_text())
    fig,axes = plt.subplots(2,2,figsize=(10.2,7.0),layout='constrained')
    curves = (
        ('measured','AGX measurement','#222732','-'),
        ('deep_bilinear','Deep bilinear','#00798c','--'),
        ('deep_frozen','Deep frozen','#d26326','-.'),
        ('analytic_bilinear','Analytic baseline','#7c71b2',':'),
    )
    for direction,(position,speed) in zip(('forward','reverse'),axes):
        for key,label,color,style in curves:
            x = np.asarray(examples[direction][key])
            position.plot(x[:,0],x[:,1],style,color=color,lw=2,label=label)
            speed.plot(np.arange(len(x))*.05,x[:,3],style,color=color,lw=2)
        position.scatter(0,0,c='#222732',s=22,zorder=4)
        position.set_title(direction.capitalize()+' · front-axle path',loc='left')
        position.set(xlabel='Local longitudinal position (m)',ylabel='Local lateral position (m)')
        position.set_aspect('equal',adjustable='datalim')
        speed.set_title(direction.capitalize()+' · longitudinal speed',loc='left')
        speed.set(xlabel='Time (s)',ylabel='Signed speed (m/s)',xlim=(0,3))
        for ax in (position,speed):
            ax.grid(alpha=.23)
            ax.spines[['top','right']].set_visible(False)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=4,frameon=False)
    fig.suptitle('DL300 Koopman model · held-out 3 s predictions',fontsize=15,weight='bold')
    fig.savefig(args.image,dpi=180,facecolor='white')


if __name__=='__main__':
    main()
