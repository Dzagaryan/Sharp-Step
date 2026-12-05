from pathlib import Path
import cv2
import importlib.util
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sensor_evaluate',HERE/'evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
def save(fig,path):
    fig.savefig(HERE/(path+'.png'),dpi=165,bbox_inches='tight',facecolor='white')
    fig.savefig(HERE/(path+'.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)
def science():
    r=json.loads((HERE/'optics-results.json').read_text())['results']
    b=json.loads((HERE/'bias-variance/results.json').read_text())['results']
    fig,ax=plt.subplots(1,3,figsize=(13.1,3.8),layout='constrained')
    xs=np.arange(3)
    for name,color,lab in [('selected_vs_all_standard_classical','#305f94','Компактная сеть к классике'),('selected_vs_spatial','#d47723','История к пространственной голове')]:
        values=[r[l]['comparisons'][name] for l in ('50','200','1000')]
        y=np.array([v['mean'][0] for v in values]);ci=np.array([v['ci'][0] for v in values]).T
        ax[0].errorbar(xs+(-.04 if 'classical' in name else .04),y,yerr=np.abs(ci-y),label=lab,color=color,marker='o',capsize=3)
    ax[0].axhline(.2,c='0.5',ls='--',lw=1);ax[0].set_ylabel('Прибавка полного PSNR, дБ');ax[0].legend(fontsize=8);ax[0].set_title('30 новых маршрутов RGGB12')
    for key,col,title in [('ideal_prior','#303942','Три измерения на пиксель'),('prior','#b15839','Те же веса, один фотосайт'),('cfa','#21816f','Переобучение на RGGB')]:
        ax[1].plot(xs,[r[l]['methods'][key]['means'][0] for l in ('50','200','1000')],marker='o',color=col,label=title)
    ax[1].set_ylabel('Полный линейный RGB, дБ');ax[1].legend(fontsize=8);ax[1].set_title('Цена допущения о сенсоре')
    for k,color,title in [('cfa','#21816f','Компактное видео'),('raw12_detail','#8f6849','Классическое видео'),('spatial','#637fac','Без видеопамяти')]:
        z=b['50']['Y']['absolute'][k]['contrast_transfer'];ax[2].plot(np.arange(5),z,marker='o',color=color,label=title)
    ax[2].set_xticks(range(5),['<0,08','0,08–0,20','0,20–0,35','0,35–0,50','>0,50'],rotation=26,ha='right');ax[2].legend(fontsize=8)
    ax[2].set_xlabel('Циклы на выходной пиксель');ax[2].set_ylabel('Передача истинного контраста');ax[2].set_title('Яркость при 50 e⁻ / 20 мс')
    for a in ax[:2]:
        a.set_xticks(xs,['50 / 20','200 / 12','1000 / 8']);a.set_xlabel('Электроны за 8 мс / выдержка, мс')
    for a in ax:
        a.spines[['top','right']].set_visible(False);a.grid(axis='y',color='.90',lw=.8);a.set_axisbelow(True)
    save(fig,'sensor-and-detail')
def example():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    model=ev.load_small()['cfa']
    with np.load(HERE/'images/0001/38.npz') as z:
        gt=z['sharp'][6];raw=z['raw_50'];codes=ev.to8(ev.corrected(raw));_,feat=ev.standalone(codes,50,20)
        rgb=ev.ev.output(model,feat,50,20,'video')[6];cls=ev.raw12_outputs(raw,50,20)['raw12_detail'][6]
        baseline=ev.ev.primary(codes[6],50,20)[0]
    gray=cv2.cvtColor(gt,cv2.COLOR_RGB2GRAY).astype('f4');energy=cv2.Sobel(gray,-1,1,0)**2+cv2.Sobel(gray,-1,0,1)**2
    patches=[(float(energy[y:y+48,x:x+64].mean()),x,y) for y in range(16,216-60,16) for x in range(16,384-80,16)]
    _,x,y=max(patches)
    def display(a):
        u=a.astype('f4')/255
        return np.where(u<=.0031308,12.92*u,1.055*np.power(u,1/2.4)-.055).clip(0,1)
    fig,ax=plt.subplots(2,4,figsize=(12,4.6),layout='constrained')
    for i,(tag,a) in enumerate([('Билинейная демозаика',baseline),('Классическое видео',cls),('Компактная CFA-сеть',rgb),('Мгновенный эталон',gt)]):
        ax[0,i].imshow(display(a));ax[0,i].add_patch(Rectangle((x,y),64,48,fill=False,edgecolor='#f6d54d',lw=1));ax[0,i].set_title(tag)
        ax[1,i].imshow(display(a[y:y+48,x:x+64]),interpolation='nearest')
        for q in ax[:,i]:q.axis('off')
    save(fig,'first-world-frame')
if __name__=='__main__':
    science();example()
