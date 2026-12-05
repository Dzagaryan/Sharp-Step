from physical_io import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    sh=read(P/'short-results.json');lo=read(P/'long-results.json');sim=read(P.parent/'local-residual/independent/results.json')
    fig,ax=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
    def dot(axis,values,names,colours):
        for j,(v,name,c) in enumerate(zip(values,names,colours)):
            axis.errorbar(v[0],j,xerr=np.array([[v[0]-v[1]],[v[2]-v[0]]]),fmt='o',color=c,capsize=3)
        axis.set_yticks(range(len(names)),names);axis.invert_yaxis();axis.axvline(0,color='.45',lw=.8)
    dot(ax[0],[sim['comparisons']['select-g']['all_db'],sh['central']['contrasts']['select-g']['all_db'],lo['central']['contrasts']['select-g']['all_db'],lo['lower']['contrasts']['select-g']['all_db']],['Симуляция, 30 стартов','Физическая short','Физическая long','Long, нижнее окно'],['#237c72','#ad6241','#ae523d','#aa6e42'])
    ax[0].set_xlabel('Селектор минус gyro+DIS, полный PSNR, дБ')
    depth=read(P/'lidar-summary.json')['central']['depth'];cats=['near1','one_three','three_eight','far']
    w=.24
    for j,(method,lab,color) in enumerate([('ref','Чистая стереопара','#50748b'),('base','Штатная SGBM','#b46d44'),('adv','Уточнённая глубина','#398674')]):
        vals=[depth[method][k].get('inv_abs_mean',0) for k in cats]
        ax[1].bar(np.arange(4)+w*(j-1),vals,w,label=lab,color=color)
    ax[1].set(xticks=range(4),xticklabels=['<1','1–3','3–8','≥8'],xlabel='Расстояние по физическому LiDAR, м',ylabel='MAE обратной глубины, м⁻¹')
    ax[1].legend(frameon=False,fontsize=8)
    fig.savefig(P/'physical-transfer.png',dpi=180)
if __name__=='__main__':main()
