from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    c=read(HERE/'results.json');n=read(HERE/'network-summary.json');clock=read(HERE/'clock-network-summary.json')
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.0),layout='constrained')
    xs=np.arange(3)
    for off,name,meth,src,color in [(-.23,'Классический стек', 'stereo_dis-dis',c,'#258679'),(0,'Сеть с той же историей','stereo_dis-dis',n,'#2d5477'),(.23,'Точные SE3, глубина и видимость','oracle_visible-dis',n,'#a55d2d')]:
        ar=np.array([(src[str(l)].get('comparisons') or src[str(l)]['contrasts'])[meth]['full'][:3] for l in (50,200,1000)])
        ax[0].errorbar(xs+off,ar[:,0],yerr=np.vstack((ar[:,0]-ar[:,1],ar[:,2]-ar[:,0])),fmt='o',label=name,c=color,capsize=3)
    ax[0].axhline(.2,ls='--',lw=1,c='grey');ax[0].axhline(0,lw=.7,c='grey')
    ax[0].set_xticks(xs,['50 / 20','200 / 8','1000 / 8'])
    ax[0].set(xlabel='Электроны белого / выдержка, мс',ylabel='Выигрыш к DIS, дБ')
    ax[0].legend(fontsize=8,frameon=False)
    for i,(l,col) in enumerate(((200,'#265b80'),(1000,'#b06132'))):
        keys=['clock_plain-dis','clock_gyro_dis-clock_plain','clock_fixed_dis-clock_gyro_dis','clock_stereo_dis-clock_fixed_dis']
        ar=np.array([clock[str(l)]['contrasts'][k]['full'][:3] for k in keys]);ix=np.arange(4)+(i-.5)*.24
        ax[1].errorbar(ix,ar[:,0],yerr=np.vstack((ar[:,0]-ar[:,1],ar[:,2]-ar[:,0])),fmt='o',label=f'{l} e⁻, GS8',c=col,capsize=3)
    ax[1].axhline(0,lw=.7,c='grey');ax[1].set_xticks(range(4),['Время\nв GS','Гироскоп\nперед DIS','Перенос,\n4 м','Измеренная\nглубина'])
    ax[1].set_ylabel('Дополнительный выигрыш сети, дБ');ax[1].legend(frameon=False,fontsize=8)
    fig.savefig(HERE/'geometry-gain.png',dpi=180)
if __name__=='__main__':main()
