from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
WHEEL=Path(__file__).resolve().parent
sys.path.insert(0,str(WHEEL.parent))
from scorer_vo import read_lidar

def main():
    with np.load(WHEEL/'output-paths.npz') as data:
        ts=data['ts']; reference=read_lidar(ts)[:,:3,3]
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.8))
        axes[0].plot(reference[:,0], reference[:,2], color='black', linewidth=2, label='Ouster RKO-LIO')
        for field,label,color in (
                ('raw_visual_gyro','Стерео + гироскоп','#8b668a'),
                ('wheel_gyro','Колёса + гироскоп','#c17a3c'),
                ('raw_fused','Стерео + колёса + гироскоп','#247663')):
            position=data[field][:,:3,3]
            axes[0].plot(position[:,0],position[:,2],color=color,lw=1.4,label=label)
            axes[0].scatter(position[-1,0],position[-1,2],s=13,color=color)
            axes[1].plot(ts-ts[0],np.linalg.norm(position-reference,axis=1),color=color,lw=1.2)
        axes[0].axis('equal')
        axes[0].set(xlabel='X начальной камеры, м',ylabel='Z начальной камеры, м',title='Траектория Go2-W в течение 80 с')
        axes[0].legend(fontsize=7)
        axes[1].set(xlabel='Время от начала, с',ylabel='Ошибка положения относительно LIO, м',title='Ошибка в трёх координатах')
        for ax in axes:ax.grid(alpha=.21)
        fig.tight_layout()
        for fmt in ['png','pdf']:fig.savefig(WHEEL/f'drift.{fmt}',dpi=180,bbox_inches='tight')
if __name__=='__main__':main()
