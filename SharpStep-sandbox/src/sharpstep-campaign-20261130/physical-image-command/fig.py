from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    s=parse(P/'verification.json')['mean_gain_same_pre50_groups'];r=parse(P/'results.json')['pre50']['groups'];event=parse(P/'event/results.json')['event5']['all']
    fig,ax=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    ax[0].set_title('Добавление текущей команды');ax[1].set_title('Крупная смена: тот же набор окон')
    for axis,group in zip(ax,['all','changed']):
        a=s[group];p=np.array([a[t]['CI'][:3] for t in ('PRE','late_IMU','late_RGB','late_IMU_and_RGB')]);v=np.arange(4)
        axis.errorbar(v,p[:,0],yerr=[p[:,0]-p[:,1],p[:,2]-p[:,0]],fmt='o',capsize=4,lw=2)
        axis.axhline(.1,linestyle='--',color='#8c5a2a');axis.axhline(0,color='#687',lw=1);axis.grid(axis='y',alpha=.15)
        axis.set_ylim(-.03,.115);axis.set_xticks(v,['−50 мс','Поздняя\nIMU','После\nRGB','IMU и\nRGB']);axis.set_ylabel('Сокращение EPE, px480')
    fig.savefig(P/'command-pixel.png',dpi=180)
if __name__=='__main__':main()
