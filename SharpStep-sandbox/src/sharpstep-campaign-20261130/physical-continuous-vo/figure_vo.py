from scorer_vo import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.3,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
colors={'raw':'#496a7b','clahe':'#16765e','first_blind':'#ad6233','raw+gyro':'#74567c'}
def load(ride,raw):
    name=raw.split('+')[0];g=int('+' in raw);root='short-31-111' if ride=='short' else 'long-404-524'
    with np.load(D/'test'/f'{root}-{name}-20-0.2-{g}.npz') as ar:return ar['ts'],ar['T']
def main():
    fig,ax=plt.subplots(1,3,figsize=(12,3.8))
    ts,t=load('short','raw');ref=read_lidar(ts);ss=ts-ts[0]
    ax[0].plot(ref[:,0,3],ref[:,2,3],color='#28282d',lw=2,label='Ouster RKO-LIO')
    names={'raw':'Исходный ISP','first_blind':'Photon + сеть','clahe':'CLAHE','raw+gyro':'ISP + гироскоп'}
    for m in names:
        t=load('short',m)[1];col=colors[m];ax[0].plot(t[:,0,3],t[:,2,3],c=col,lw=1,alpha=.86,label=names[m]);ax[0].scatter(t[-1,0,3],t[-1,2,3],c=col,s=9)
        err=np.linalg.norm(t[:,:3,3]-ref[:,:3,3],axis=1);ax[1].plot(ss,err,c=col,lw=1.2)
        if '+' not in m:
            st,lt=load('long',m);rg=gyro_traj('long',st,False);degrees=np.rad2deg(Rotation.from_matrix(lt[:,:3,:3].transpose(0,2,1)@rg).magnitude());ax[2].plot(st-st[0],degrees,c=col,lw=1.15)
    short_bias=np.array(read(D/'wheel/coefficients.json')['gyro_bias_rad_s'])
    st,lt=load('long','raw')
    gyro_times,rates=gyro_source('long')
    grid=np.unique(np.r_[st,gyro_times[(gyro_times>st[0])&(gyro_times<st[-1])]])
    rate_at=np.column_stack([np.interp(grid,gyro_times,axis) for axis in rates.T])
    step=Rotation.from_rotvec((.5*(rate_at[1:]+rate_at[:-1])-short_bias)*np.diff(grid)[:,None]).as_matrix()
    rotations=np.repeat(np.eye(3)[None],len(grid),axis=0)
    for i,inc in enumerate(step):rotations[i+1]=rotations[i]@inc
    debiased=rotations[np.searchsorted(grid,st)]
    disagreement=np.rad2deg(Rotation.from_matrix(lt[:,:3,:3].transpose(0,2,1)@debiased).magnitude())
    ax[2].plot(st-st[0],disagreement,'--',lw=1.5,c=colors['raw'],label='ISP, поправка IMU с короткого заезда')
    ax[2].legend(loc='upper left',fontsize=6.5)
    ax[0].scatter([0],[0],c='#222222',s=14,marker='s');ax[0].axis('equal');ax[0].set_xlabel('X начальной камеры, м');ax[0].set_ylabel('Z начальной камеры, м');ax[0].set_title('Стерео и независимый лидар\nGo2-W, 80 с');ax[0].legend(loc='best',fontsize=6.9)
    ax[1].set(xlabel='Время от начала, с',ylabel='Расхождение центра, м',title='Накопленная ошибка положения\nпри единственной начальной привязке')
    ax[2].set(xlabel='Время от начала, с',ylabel='Расхождение ориентации, °',title='Второй заезд, 120 с\nотносительно интеграла VectorNav')
    for a in ax:a.grid(alpha=.21)
    fig.subplots_adjust(left=.055,bottom=.16,right=.99,top=.83,wspace=.31)
    fig.savefig(D/'continuous-drift.pdf',bbox_inches='tight');fig.savefig(D/'continuous-drift.png',dpi=180,bbox_inches='tight')
if __name__=='__main__':main()
