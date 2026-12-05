from acquire import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    main={r:io.read(P/(r+'.json')) for r in ('short','long')};inte={r:io.read(P/('integration-'+r+'.json')) for r in ('short','long')}
    for k,r in enumerate(('short','long')):
        m=main[r]['methods'];i=inte[r]['results']
        vals=[m['200-equal-gdis']['all']['db_vs_video'],m['200-extra-gdis']['all']['db_vs_video'],i['200']['best_short']['all']['delta'],i['200']['oracle_frame']['all']['delta'],i['50']['best_short']['all']['delta']]
        for l,(ind,data) in enumerate([(np.arange(2),vals[:2]),(np.arange(3),vals[2:])]):
            a=np.array(data);ax[l].errorbar(ind+(k-.5)*.24,a[:,0],yerr=[a[:,0]-a[:,1],a[:,2]-a[:,0]],fmt='o',label=r,capsize=4,lw=2)
    for a in ax:a.axhline(0,color='#445',lw=1);a.axhline(.2,color='#688',lw=1,linestyle='--');a.set_ylabel('Δ полного PSNR, дБ');a.grid(axis='y',alpha=.16);a.legend()
    ax[0].set_title('Последнее фото уже резкое');ax[0].set_xticks(range(2),['Равная сумма\n200 отсчётов','Дополнительная\nдоза на чтение'])
    ax[1].set_title('Ограниченный поток и движение');ax[1].set_xticks(range(3),['200, лучший\nрежим short','200, лучший режим\nна каждом кадре','50, лучший\nрежим short'])
    fig.savefig(P/'physical-burst.png',dpi=180)
if __name__=='__main__':main()
