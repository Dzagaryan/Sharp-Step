from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((root/n).open()))
vals=read('field.csv');chart=read('chart.csv')
fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
labels=['Фиксированная','Сенсорный прогноз','Сенсоры + план ×1','Идеальные pan/tilt, цель','Идеальные 3 оси']
keys=['fixed','feedback','learned1.0','ideal2_center_depth','ideal3_inf'];ii=np.arange(len(keys))
for j,d in enumerate((.35,1.,3.)):
    vv=[next(float(r['common_rms']) for r in vals if r['profile']=='main' and float(r['depth'])==d and r['method']==key) for key in keys]
    axes[0].barh(ii+(j-1)*.23,vv,.23,color=['#bb6f43','#3b7792','#79a9ad'][j],label=f'{d:g} м')
axes[0].set_yticks(ii,labels);axes[0].invert_yaxis();axes[0].legend(frameon=False,fontsize=8)
axes[0].set_xlabel('RMS смаза на общих лучах, px192')
k2=['fixed20','feedback','plan1','burst4x5'];i2=np.arange(4)
for j,d in enumerate((.35,1.)):
    vv=[next(float(r['expected_db']) for r in chart if float(r['depth'])==d and r['label']==key) for key in k2]
    axes[1].barh(i2+(j-.5)*.32,vv,.32,color=['#bb6f43','#3b7792'][j],label=f'{d:g} м')
axes[1].set_yticks(i2,['Фиксированная','Сенсорный прогноз','Сенсоры + план ×1','Цифровые 4×5 мс'])
axes[1].set_xlim(20,25.5);axes[1].set_xlabel('PSNR по ожидаемой MSE таблицы, дБ');axes[1].invert_yaxis()
for ax in axes:ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.savefig(root/'controlled-optics.png',dpi=180);plt.close(fig)
z=np.load(root/'chart-example.npz');fig,axes=plt.subplots(2,3,figsize=(8,3.6),layout='constrained')
for ax,key,label in zip(axes.ravel(),['reference','fixed20','feedback','plan1','ideal2','burst4x5'],
    ['Эталон','GS20, фиксированная','GS20, сенсорный прогноз','GS20, сенсоры + план','Идеальные pan/tilt','Цифровые 4×5 мс']):
    ax.imshow(z[key].clip(0,1),interpolation='nearest');ax.set_title(label,fontsize=9);ax.set_axis_off()
fig.savefig(root/'chart-example.png',dpi=160);plt.close(fig)
