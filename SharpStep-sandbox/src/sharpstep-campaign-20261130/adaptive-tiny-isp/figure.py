from shared import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    q=read(D/'test-results.json')['effects'];x=read(D/'external-results.json')['effects']
    sets=[('Обычная комната','normal'),('Смешанные материалы','mixed'),('Фотографические плоскости','photo'),('Фотографии ANYmal','external')]
    fig,ax=plt.subplots(figsize=(8,4.0),constrained_layout=True)
    colors=['#117B79','#8A5E26','#48468A']
    for ix,(ref,label) in enumerate([('wiener','Wiener + MHC'),('refit-fix-10','Фиксированная смесь'),('inner-3','Смесь двух условных фильтров')]):
        for j,(name,g) in enumerate(sets):
            v=x[ref] if g=='external' else q[ref][g];est=v.get('point',v.get('reduction'));lo=v['lo'];hi=v['hi']
            ax.errorbar(est,3-j+(ix-1)*.19,xerr=[[est-lo],[hi-est]],fmt='o',ms=4,capsize=2,color=colors[ix],label=label if j==0 else '')
    ax.set_yticks(range(4),[v[0] for v in sets][::-1]);ax.axvline(0,color='#899394',lw=1);ax.spines[['left','top','right']].set_visible(False)
    ax.set_xlabel('Выигрыш полного RGB, дБ · 95% интервалы по мирам или миссиям')
    ax.tick_params(axis='y',length=0);ax.legend(loc='lower right',bbox_to_anchor=(1,1.005),ncol=3,fontsize=7.5,frameon=False)
    ax.grid(axis='x',alpha=.15);fig.savefig(D/'optical-transfer.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
