"""Generate a pixel-faithful diagnostic plate for the first assigned positive-branch frame."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
p=Path(__file__).resolve().parent; name='fork-01-positive'
def rgb(label):
    return np.asarray(Image.open(p/f'{name}-{label}.png').convert('RGB'))
ref=rgb('nominal-reference');early=rgb('early');warp=rgb('warped')
mask=np.asarray(Image.open(p/f'{name}-regions.png'))
colors=np.array([[37,68,81],[73,181,162],[228,66,94],[247,184,90],[138,98,189]],dtype='u1')
def hot(a):
    q=abs(a.astype('f4')-ref).mean(axis=2);i=np.rint(np.clip(q/32,0,1)*255).astype('u1')
    return cv2.cvtColor(cv2.applyColorMap(i,cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
panel=Image.new('RGB',(1216,660),'#f7f7f5');draw=ImageDraw.Draw(panel);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
F=lambda z:ImageFont.truetype(font,z)
def text(x,y,t,z=17):draw.text((x,y),t,font=F(z),fill='#172226')
text(18,13,'Смещение GS8 на 10⅔ мс и перенос к номинальному моменту',25)
text(18,51,'fork-01-positive · кадр 36 · физический поворот +0,85 рад/с',17)
items=[(ref,'Номинальная резкая цель'),(early,'Ранний шумный GS8'),(warp,'После переноса 6DoF и глубины'),
       (hot(early),'Ошибка до переноса'),(hot(warp),'Ошибка после переноса'),(colors[mask],'Видимость ранней поверхности')]
for i,(img,title) in enumerate(items):
    x=18+(i%3)*400;y=87+(i//3)*259;text(x,y,title);panel.paste(Image.fromarray(img),(x,y+27))
text(18,605,'Ошибка — средняя по RGB, шкала 0–32 уровней из 255. Светлое означает больший остаток.',15)
for n,lab in enumerate(('Полная опора','Частичная опора','Дизокклюзия','Край глубины','Вне раннего FOV')):
    x=18+n*223;draw.rectangle((x,638,x+15,652),fill=tuple(map(int,colors[n])));text(x+22,634,lab,15)
panel.save(p/'rendered-comparison.png')
