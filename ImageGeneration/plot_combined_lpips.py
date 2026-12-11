"""Plot saved LPIPS results; no sampling or metric recomputation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

ROOT = Path(__file__).resolve().parent
STYLES = ['Abstractionism', 'Cartoon', 'Dadaism', 'Expressionism', 'Impressionism', 'Monet']
LABELS = ['Abstract', 'Cartoon', 'Dadaism', 'Expressionism', 'Impressionism', 'Monet']
COLORS = ['#a99bbb', '#86b5c2']
from figure5 import ROOT as FIGURE_DATA, SERIES

DEFAULT_DIRS = [FIGURE_DATA / stage for stage in SERIES]

def load_table(directory, stages):
    df = pd.read_csv(Path(directory) / 'lpips_per_style.csv')
    table = df.pivot(index='style', columns='stage', values='lpips').reindex(STYLES)
    table = table[list(stages)]
    if table.isna().any().any() or not np.isfinite(table.to_numpy()).all():
        raise ValueError(f'Missing or nonfinite LPIPS values: {directory}')
    return table

def bars(ax, table, ymax):
    x = np.arange(6)
    for i, stage in enumerate(table.columns):
        heights = table[stage].to_numpy()
        rects = ax.bar(x + (i - .5) * .32, heights, .32,
                      color=COLORS[i], edgecolor='#737373', linewidth=.65)
        for rect, value in zip(rects, heights):
            inside = value >= .23
            ax.text(rect.get_x() + rect.get_width()/2,
                    value - .025 if inside else value + .015,
                    f'{value:.2f}', ha='center', va='top' if inside else 'bottom',
                    rotation=90, fontsize=10, color='white' if inside else '#262626')
    ax.set_xlim(-.6, 5.6)
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax, .2))
    ax.tick_params(axis='both', labelsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#ededed', linewidth=.6)
    ax.set_axisbelow(True)

def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(stem.with_suffix('.' + ext), dpi=240, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return stem.with_suffix('.png')

def plot_task1(directory, output_stem=None):
    table = load_table(directory, ('noisy', 'recovered'))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    bars(ax, table, max(.85, float(table.max().max()) + .15))
    ax.set_xticks(range(6), LABELS, rotation=15)
    ax.set_ylabel('LPIPS (AlexNet)')
    ax.set_title('Task 1: RRAM noisy vs LoRA recovered', fontsize=12)
    ax.legend(handles=[Patch(facecolor=c, label=l) for c,l in zip(COLORS, ['RRAM noisy', 'LoRA recovered'])], frameon=False)
    fig.tight_layout()
    return save(fig, output_stem or Path(directory) / 'lpips_noisy_vs_recovered')

def plot_combined(directories=None, output_dir=None):
    directories = [Path(p) for p in (directories or DEFAULT_DIRS)]
    output_dir = Path(output_dir or ROOT / 'outputs/figure5e')
    stages = [('noisy', 'recovered'), ('full_finetune', 'lora'), ('full_finetune', 'lora')]
    tables = [load_table(p, s) for p,s in zip(directories, stages)]
    manifests = [json.loads((p / 'sampling_manifest.json').read_text()) for p in directories]
    import matplotlib as mpl
    with mpl.rc_context({'font.family': 'Times New Roman', 'font.size': 11,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'svg.fonttype': 'none', 'axes.linewidth': .8}):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.0, 4.5))
        fig.subplots_adjust(left=.10, right=.88, bottom=.13, top=.88, hspace=.055)
        x = np.arange(6)
        width = .34
        colors = ['#B39BC2', '#8FBAC9']
        ymax = max(.9, max(float(t.max().max()) for t in tables) + .08)
        row_labels = ['Learn', 'Unlearn', 'Continual\nLearn']
        for row, (ax, table) in enumerate(zip(axes, tables)):
            for j, (stage, color, label) in enumerate(zip(
                    table.columns, colors, ['Noisy / Full FT', 'LoRA'])):
                values = table[stage].to_numpy()
                rects = ax.bar(x + (j-.5)*width, values, width,
                              color=color, edgecolor='#404040', linewidth=.6, label=label)
                for rect, value in zip(rects, values):
                    inside = value >= .36
                    ax.text(rect.get_x()+rect.get_width()/2,
                            value-.025 if inside else value+.014,
                            f'{value:.2f}', rotation=90, ha='center',
                            va='top' if inside else 'bottom',
                            color='white' if inside else '#222222', fontsize=9,
                            fontweight='bold' if inside else 'normal')
            ax.set_xlim(-.6, 5.6)
            ax.set_ylim(0, ymax)
            ticks = np.arange(0, ymax, .2)
            ax.set_yticks(ticks)
            ax.set_yticklabels([f'{v:.1f}' for v in ticks])
            ax.tick_params(axis='both', length=2.5, pad=2)
            ax.tick_params(axis='x', bottom=(row==2))
            ax.add_patch(Rectangle((1,0), .095, 1, transform=ax.transAxes,
                                  facecolor='#E8E8E8', edgecolor='#555555',
                                  linewidth=.8, clip_on=False))
            ax.text(1.0475,.5,row_labels[row],transform=ax.transAxes,rotation=90,
                    ha='center',va='center',fontweight='bold',fontsize=11)
        # Mark actual UL / CL styles without covering measured values.
        axes[1].add_patch(Rectangle((-.43,.01),1.86,ymax-.02,fill=False,
                                    edgecolor='#C95842',linestyle=(0,(4,3)),linewidth=1.1))
        axes[1].text(.5,ymax-.025,'UL classes',ha='center',va='top',fontsize=9,
                     bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':.5})
        axes[2].add_patch(Rectangle((3.57,.01),1.86,ymax-.02,fill=False,
                                    edgecolor='#C95842',linestyle=(0,(4,3)),linewidth=1.1))
        axes[2].text(4.5,.55*ymax,'CL classes',ha='center',va='center',fontsize=10)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(['Abstract', 'Cartoon', 'Dadaism', 'Expres-\nsionism',
                                 'Impres-\nsionism', 'Monet'], fontsize=10)
        axes[2].set_xlabel('Different Styles',fontsize=11, fontweight='bold',labelpad=3)
        fig.text(.025,.49,'LPIPS',rotation=90,va='center',ha='center',fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.49,.995),
                   ncol=2,frameon=False,handlelength=1.5,columnspacing=1.5)
        path = save(fig, output_dir / 'combined_lpips')
    export = pd.concat([t.assign(task=f'Task {i+1}') for i,t in enumerate(tables)]).reset_index()
    export.to_csv(output_dir / 'combined_lpips_values.csv', index=False)
    (output_dir / 'sources.json').write_text(json.dumps({
        'directories':list(map(str, directories)), 'manifests':manifests,
        'metric':'nearest-reference AlexNet LPIPS; equal class mean per style'}, indent=2))
    return path

if __name__ == '__main__':
    print(plot_combined())
