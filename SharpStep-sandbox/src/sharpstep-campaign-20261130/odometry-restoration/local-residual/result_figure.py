from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
def read(p):return json.loads((P/p).read_text())
def main():
    d=read('factor-summary.json')['contrasts'];out=read('independent/results.json')['comparisons']
    fig,ax=plt.subplots(1,2,figsize=(11.2,4.0),layout='constrained')
    def draw(a,obs,offset,lab,col):
        y=np.arange(len(obs))+offset;v=np.array([p[:3] for p in obs]);a.errorbar(v[:,0],y,xerr=np.stack((v[:,0]-v[:,1],v[:,2]-v[:,0])),c=col,fmt='o',label=lab,capsize=3)
    keys=['factor_depth','factor_pose','factor_visibility']
    draw(ax[0],[d[k]['near1_db'] for k in keys],.1,'До 1 м','#237969')
    draw(ax[0],[d[k]['all_db'] for k in keys],-.1,'Все пиксели','#4c6284')
    ax[0].set_yticks(range(3),['Глубина','SE3','Видимость']);ax[0].invert_yaxis();ax[0].set_xlabel('Средняя прибавка от точной величины, дБ')
    keys=['select-g','select-s','zt_dis-g']
    draw(ax[1],[out[k]['near1_db'] for k in keys],.1,'До 1 м','#237969')
    draw(ax[1],[out[k]['all_db'] for k in keys],-.1,'Все пиксели','#4c6284')
    ax[1].set_yticks(range(3),['Селектор vs gyro','Селектор vs стерео','Уточнение DIS vs gyro']);ax[1].invert_yaxis();ax[1].set_xlabel('30 новых маршрутов, выигрыш сети, дБ')
    for a in ax:a.axvline(0,ls='-',c='grey',lw=.8);a.axvline(.2,ls='--',c='grey',lw=.75);a.legend(frameon=False,fontsize=8)
    fig.savefig(P/'local-geometry.png',dpi=180)
if __name__=='__main__':main()
