"""Generate paired-family intervals for the accepted RGB and geometric endpoint."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from layout import D

def draw():
    result = json.loads((D / 'test-results.json').read_text())
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.3), constrained_layout=True)
    colors = ['#155E75', '#367E63', '#755094']
    labels = ['Wiener + MHC', 'MHC', 'Bilinear']
    for i, light in enumerate(('1000', '50')):
        for j, (field, title, criterion) in enumerate((
            ('used_rgb', 'Выигрыш полного RGB к сроку, дБ', .20),
            ('used_epe', 'Снижение ошибки к сроку, px192', .020))):
            ax = axes[i,j]
            ax.axvline(0, color='#909598', linewidth=1)
            ax.axvline(criterion, color='#aa742a', ls='--', linewidth=1.1,label='Практический порог')
            for pos, (mode, c) in enumerate(zip(('wiener','mhc','bilinear'), colors)):
                q = result['effects'][light][mode][field]
                v, lo, hi = q['point'], q['lo'], q['hi']
                ax.errorbar(v, 2-pos, xerr=[[v-lo],[hi-v]],fmt='o',ms=6,capsize=3,color=c)
            ax.set(ylim=(-.6,2.6), yticks=[2,1,0], yticklabels=labels if j==0 else [], xlabel=title)
            ax.set_title('1000 e⁻ за 8 мс · затвор 8 мс' if light=='1000' else '50 e⁻ за 8 мс · затвор 20 мс',loc='left',size=10,weight='bold')
            ax.spines[['top','right','left']].set_visible(False)
            ax.grid(axis='x', color='#d3d8d8', alpha=.50)
            ax.tick_params(axis='y',length=0)
    fig.suptitle('Обученный ISP относительно трёх соперников · 33 парных мира', fontsize=13)
    fig.savefig(D/'paired-endpoint.png',dpi=180,facecolor='white')
    plt.close(fig)
if __name__ == '__main__':draw()
