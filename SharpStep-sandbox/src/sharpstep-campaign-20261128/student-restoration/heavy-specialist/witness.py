"""Use the original prespecified VAL route 45/frame 97/central 128×96 witness."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'portable'))
from scorer import Scorer
def main():
    model=Scorer(threads=1);study=HERE.parent;key='45'
    with np.load(study.parent/'area-development/frames'/f'{key}.npz') as src,np.load(study/'cache'/f'{key}.npz') as native:
        i=int(np.flatnonzero(src['frame_id']==97)[0]);image=src['noisy'][i];target=src['sharp'][i];guide=native['gyro'][i]
    outputs=model.predict(image,guide,('inverse','shuffled','candidate','deepgyro'))
    items=[('Резкий эталон',target),('Шумный вход',image),('Исходная компактная',outputs['inverse']),
           ('Перемешаны при обучении',outputs['shuffled']),('Правильное поле',outputs['candidate']),('Авторский DeepGyro',outputs['deepgyro'])]
    fig,axes=plt.subplots(2,3,figsize=(8.5,4.8),layout='constrained')
    for ax,(title,pixels) in zip(axes.flat,items):
        ax.imshow(pixels[60:156,128:256],interpolation='nearest');ax.axis('off')
        if title!='Резкий эталон':
            mse=np.square(pixels.astype('i4')-target).mean(dtype='f8');title+=f' · {10*np.log10(255**2/mse):.2f} дБ'
        ax.set_title(title,fontsize=10)
    fig.suptitle('Старая валидация, маршрут 45, кадр 97. Одинаковый центральный фрагмент',fontsize=12)
    fig.savefig(HERE/'common-crop.png',dpi=165);plt.close(fig)
if __name__=='__main__':main()
