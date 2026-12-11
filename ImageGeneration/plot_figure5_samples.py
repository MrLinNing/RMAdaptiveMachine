"""Editable three-task LoRA sample panel. Run directly; no GPU/model required."""
from pathlib import Path
import argparse

from figure5 import ROOT, SERIES, STYLES
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from PIL import Image

TITLES = ['Generated Samples of Learning', 'Generated Samples of Machine Unlearning',
          'Generated Samples of Continual Learning']
COLORS = ['#353a9b', '#157650', '#e36038']
# These symbols mark the intended task status, not measured classification accuracy.
STATUS = [[True, True, False], [False, True, False], [False, True, True]]

def status_mark(ax, ok):
    color = '#6b9b62' if ok else '#bb4541'
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_aspect('equal');ax.axis('off')
    ax.add_patch(Circle((.5,.5),.39,fill=False,edgecolor=color,linewidth=1.25))
    if ok:
        ax.plot([.26,.44,.76],[.51,.29,.75],color=color,lw=1.8,solid_capstyle='round')
    else:
        ax.plot([.29,.71],[.27,.73],color=color,lw=1.8,solid_capstyle='round')
        ax.plot([.29,.71],[.73,.27],color=color,lw=1.8,solid_capstyle='round')

def label(ax, x, width, text, color, strike=False):
    ax.add_patch(FancyBboxPatch((x,.015),width,.32,boxstyle='round,pad=0.018,rounding_size=0.05',
                               transform=ax.transAxes,facecolor='white',alpha=.87,edgecolor='none'))
    ax.text(x+width/2,.175,text,ha='center',va='center',transform=ax.transAxes,
            fontsize=11.5,color=color,zorder=4)
    if strike:
        ax.plot([x+.035,x+width-.035],[.175,.175],transform=ax.transAxes,
                color=color,lw=1.1,zorder=5)

def make_figure(samples, output):
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({'font.family':'Arial','font.size':11,'pdf.fonttype':42,
                         'ps.fonttype':42,'svg.fonttype':'none','image.composite_image':False}):
        fig=plt.figure(figsize=(17.5,4.1))
        left=.024; col_step=.327; strip_width=.289
        # Match square image geometry: each strip holds six square samples.
        strip_height=strip_width*17.5/(6*4.1)
        bottoms=[.69,.405,.12]
        fig.text(.007,.965,'d',fontweight='bold',fontsize=16,va='top')
        for col,task in enumerate(SERIES):
            x0=left+col*col_step
            fig.text(x0+strip_width/2,.955,TITLES[col],ha='center',va='top',
                     fontsize=12,fontweight='bold')
            for row,bottom in enumerate(bottoms):
                for k in range(6):
                    class_id=row*6+k
                    path=samples / task / f'{SERIES[task][1]}_class_{class_id:02d}.png'
                    with Image.open(path) as im:
                        pixels=im.convert('RGB').copy()
                    ax=fig.add_axes([x0+k*strip_width/6,bottom,strip_width/6,strip_height])
                    ax.imshow(pixels,interpolation='none');ax.set_xticks([]);ax.set_yticks([])
                    for spine in ax.spines.values():spine.set_linewidth(.45)
                overlay=fig.add_axes([x0,bottom,strip_width,strip_height],frameon=False)
                overlay.set_xlim(0,1);overlay.set_ylim(0,1);overlay.axis('off')
                if row==2 and col<2:
                    label(overlay,.25,.5,'Not learned yet',COLORS[col])
                else:
                    for j in range(2):
                        name=STYLES[row*2+j]
                        if row==2 and col==2:name='+'+name
                        label(overlay,.055+j*.5,.39,name,COLORS[col],strike=(row==0 and col>0))
                marker=fig.add_axes([x0+strip_width+.004,bottom+strip_height*.29,.021,strip_height*.48])
                status_mark(marker,STATUS[col][row])
        for ext in ('png','pdf','svg'):
            fig.savefig(output / f'Figure5_samples.{ext}',dpi=300,bbox_inches='tight',pad_inches=.06,facecolor='white')
        plt.close(fig)
    return output / "Figure5_samples.pdf"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/figure5d"))
    args = parser.parse_args()
    print(make_figure(args.samples, args.output))
